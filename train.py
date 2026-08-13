import os

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR

from tool import (
    NoamLR,
    get_label_scaler,
    get_loss,
    get_metric,
    get_task_name,
    load_data,
    load_model,
    save_model,
    save_training_curves,
    split_data,
)
from model import FPGNN


def resolve_device(args):
    if getattr(args, 'cuda', False) and torch.cuda.is_available():
        return torch.device(f"cuda:{getattr(args, 'gpu_id', 0)}")
    return torch.device('cpu')


def build_target_and_mask(label, scaler=None, device=None):
    target = np.array([[0 if x is None else x for x in task] for task in label], dtype=float)
    mask = np.array([[x is not None for x in task] for task in label], dtype=float)

    if scaler is not None:
        mean, std = scaler
        target = (target - mean) / std
        target = np.where(mask.astype(bool), target, 0.0)

    device = device or torch.device('cpu')
    return (
        torch.as_tensor(target, dtype=torch.float, device=device),
        torch.as_tensor(mask, dtype=torch.float, device=device),
    )


def epoch_train(model, data, loss_f, optimizer, scheduler, args, epoch=0):
    model.train()
    data.random_data(args.seed + epoch)
    loss_sum = 0.0
    num_iters = 0
    device = next(model.parameters()).device

    for start in range(0, len(data), args.batch_size):
        end = min(start + args.batch_size, len(data))
        indices = range(start, end)
        batch_features = [data[idx].features for idx in indices]
        label = [data[idx].label for idx in indices]
        target, mask = build_target_and_mask(label, device=device)
        observed = mask.sum()
        if observed.item() == 0:
            continue

        optimizer.zero_grad(set_to_none=True)
        pred = model(args, batch_features)
        loss = (loss_f(pred, target) * mask).sum() / observed
        loss.backward()
        optimizer.step()
        if isinstance(scheduler, NoamLR):
            scheduler.step()

        loss_sum += loss.item()
        num_iters += 1

    if isinstance(scheduler, ExponentialLR):
        scheduler.step()
    return loss_sum / num_iters if num_iters else float('nan')


def evaluate(model, data, loss_f, args, scaler=None):
    model.eval()
    loss_sum = 0.0
    num_iters = 0
    device = next(model.parameters()).device

    with torch.no_grad():
        for start in range(0, len(data), args.batch_size):
            end = min(start + args.batch_size, len(data))
            indices = range(start, end)
            batch_features = [data[idx].features for idx in indices]
            label = [data[idx].label for idx in indices]
            target, mask = build_target_and_mask(
                label,
                scaler if args.dataset_type == 'regression' else None,
                device,
            )
            observed = mask.sum()
            if observed.item() == 0:
                continue

            pred = model(args, batch_features)
            loss = (loss_f(pred, target) * mask).sum() / observed
            loss_sum += loss.item()
            num_iters += 1

    return loss_sum / num_iters if num_iters else float('nan')


def predict(model, data, batch_size, scaler, args):
    model.eval()
    predictions = []

    for start in range(0, len(data), batch_size):
        end = min(start + batch_size, len(data))
        batch_features = [data[idx].features for idx in range(start, end)]

        with torch.no_grad():
            pred_now = model(args, batch_features)
        if args.dataset_type == 'classification':
            pred_now = torch.sigmoid(pred_now)

        pred_now = pred_now.detach().cpu().numpy()
        if scaler is not None:
            mean, std = scaler
            pred_now = np.asarray(pred_now, dtype=float) * std + mean
        predictions.extend(pred_now.tolist())

    return predictions


def compute_score(pred, label, metric_f, args, log):
    if not pred:
        return [float('nan')] * args.task_num

    result = []
    for task_idx in range(args.task_num):
        pairs = [
            (label[row_idx][task_idx], pred[row_idx][task_idx])
            for row_idx in range(len(pred))
            if label[row_idx][task_idx] is not None
        ]
        if not pairs:
            log.info(f'Warning: Task {task_idx} has no observed labels.')
            result.append(float('nan'))
            continue

        label_values, pred_values = zip(*pairs)
        if args.dataset_type == 'classification' and len(set(label_values)) < 2:
            log.info(f'Warning: Task {task_idx} labels are constant; AUC is undefined.')
            result.append(float('nan'))
            continue
        result.append(metric_f(label_values, pred_values))
    return result


def fold_train(args, log, evaluate_test=True):
    """Train one repeated holdout seed.

    HPO callers pass evaluate_test=False. In that mode this function never
    scores the test split and returns the best validation result.
    """
    info, debug = log.info, log.debug
    args.task_names = get_task_name(args.data_path)
    data = load_data(args.data_path, args)
    data.precompute_all(args)

    args.task_num = data.task_num()
    if args.task_num > 1:
        args.is_multitask = 1

    train_data, val_data, test_data = split_data(
        data,
        args.split_type,
        args.split_ratio,
        args.seed,
        log,
        getattr(args, 'split_manifest', None),
    )
    if min(len(train_data), len(val_data), len(test_data)) == 0:
        raise ValueError(
            f'Empty split produced: train={len(train_data)}, '
            f'validation={len(val_data)}, test={len(test_data)}.'
        )
    args.train_data_size = len(train_data)
    debug(
        f'Train size: {len(train_data)}  Val size: {len(val_data)}  '
        f'Test size: {len(test_data)}'
    )

    label_scaler = get_label_scaler(train_data) if args.dataset_type == 'regression' else None
    metric_f = get_metric(args.metric)
    device = resolve_device(args)
    loss_f = get_loss(
        args.dataset_type,
        train_data,
        getattr(args, 'class_balance', 'none'),
    ).to(device)
    if hasattr(loss_f, 'negative_counts'):
        info(
            'Class-balanced BCE counts by task: '
            f'negative={loss_f.negative_counts}, '
            f'positive={loss_f.positive_counts}'
        )
        info(
            'Class-balanced BCE weights by task: '
            f'negative={loss_f.negative_weights.detach().cpu().tolist()}, '
            f'positive={loss_f.positive_weights.detach().cpu().tolist()}'
        )
    model = FPGNN(args).to(device)
    optimizer = Adam(model.parameters(), lr=args.init_lr, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, (args.train_data_size + args.batch_size - 1) // args.batch_size)
    scheduler = NoamLR(
        optimizer,
        [args.warmup_epochs],
        [args.epochs],
        steps_per_epoch,
        [args.init_lr],
        [args.max_lr],
        [args.final_lr],
    )

    save_curves = getattr(args, 'save_curves', True)
    save_checkpoint = getattr(args, 'save_checkpoint', True)
    if evaluate_test and not save_checkpoint:
        raise ValueError('Test evaluation requires save_checkpoint=True.')

    train_losses, val_losses, val_scores = [], [], []
    best_score = -float('inf') if args.dataset_type == 'classification' else float('inf')
    best_task_scores = None
    best_epoch = -1
    patience_counter = 0

    for epoch in range(args.epochs):
        info(f'Epoch {epoch}')
        train_loss = epoch_train(model, train_data, loss_f, optimizer, scheduler, args, epoch)
        val_loss = evaluate(model, val_data, loss_f, args, label_scaler)
        val_pred = predict(model, val_data, args.batch_size, label_scaler, args)
        task_scores = np.asarray(
            compute_score(val_pred, val_data.label(), metric_f, args, log), dtype=float
        )
        finite_scores = task_scores[np.isfinite(task_scores)]
        ave_val_score = float(np.mean(finite_scores)) if finite_scores.size else float('nan')

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_scores.append(ave_val_score)
        if save_curves:
            save_training_curves(
                train_losses, val_losses, val_scores, args.metric, args.save_path
            )
        info(f'Validation {args.metric} = {ave_val_score:.6f} | loss = {val_loss:.6f}')

        improved = np.isfinite(ave_val_score) and (
            (args.dataset_type == 'classification' and ave_val_score > best_score)
            or (args.dataset_type == 'regression' and ave_val_score < best_score)
        )
        if improved:
            best_score = ave_val_score
            best_task_scores = task_scores.tolist()
            best_epoch = epoch
            if save_checkpoint:
                save_model(os.path.join(args.save_path, 'model.pt'), model, label_scaler, args)
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            info(
                f'Early stopping at epoch {epoch}. '
                f'No improvement for {args.patience} epochs.'
            )
            break

    if save_curves:
        save_training_curves(train_losses, val_losses, val_scores, args.metric, args.save_path)
    if best_epoch < 0:
        raise RuntimeError('No finite validation score was produced for this seed.')

    info(f'Best Validation {args.metric} = {best_score:.6f} at Epoch {best_epoch}')
    validation_result = {
        'validation_score': float(best_score),
        'validation_task_scores': best_task_scores,
        'best_epoch': int(best_epoch),
        'epochs_ran': len(val_scores),
    }
    if not evaluate_test:
        return validation_result

    model = load_model(os.path.join(args.save_path, 'model.pt'), False, log).to(device)
    test_pred = predict(model, test_data, args.batch_size, label_scaler, args)
    test_score = compute_score(test_pred, test_data.label(), metric_f, args, log)
    info(f'Test {args.metric} = {np.nanmean(test_score):.6f}')
    return test_score
