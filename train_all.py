from argparse import Namespace
from logging import Logger
import csv
import numpy as np
import os
import random
import torch
from datetime import datetime
from train import fold_train
#from train_3cl import fold_train
from args import set_train_argument
from tool import set_log,  get_task_name, mkdir

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def safe_path_part(value):
    value = str(value or 'full').strip()
    safe_value = ''.join(ch if ch.isalnum() or ch in ['-', '_', '.'] else '_' for ch in value)
    return safe_value or 'full'


def build_run_dirs(save_root, result_root, log_root, dataset_name, split_type, ablation_name):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    suffix = 0

    while True:
        run_id = timestamp if suffix == 0 else f'{timestamp}_{suffix:02d}'
        relative_dir = os.path.join(dataset_name, split_type, ablation_name, run_id)
        save_dir = os.path.join(save_root, relative_dir)
        result_dir = os.path.join(result_root, relative_dir)
        log_dir = os.path.join(log_root, relative_dir)
        if not os.path.exists(save_dir) and not os.path.exists(result_dir) and not os.path.exists(log_dir):
            mkdir(save_dir)
            mkdir(result_dir)
            mkdir(log_dir)
            return run_id, save_dir, result_dir, log_dir
        suffix += 1


def prepare_run_dirs(args):
    dataset_name = os.path.splitext(os.path.basename(args.data_path))[0]
    args.dataset_name = dataset_name
    args.ablation_name = safe_path_part(getattr(args, 'ablation_name', 'full'))

    if all(hasattr(args, attr) for attr in ['run_id', 'run_save_root', 'run_result_root', 'run_log_root']):
        return

    run_id, run_save_root, run_result_root, run_log_root = build_run_dirs(
        args.save_path,
        args.result_path,
        args.log_path,
        dataset_name,
        args.split_type,
        args.ablation_name
    )

    args.run_id = run_id
    args.run_save_root = run_save_root
    args.run_result_root = run_result_root
    args.run_log_root = run_log_root


def save_run_results(result_dir, args, seed_first, score, score_ave, score_std, model_root):
    fold_result_file = os.path.join(result_dir, 'fold_results.csv')
    summary_file = os.path.join(result_dir, 'summary.txt')

    with open(fold_result_file, 'w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        header = ['seed', f'mean_{args.metric}'] + list(args.task_names)
        writer.writerow(header)
        for fold_idx, fold_score in enumerate(score):
            fold_values = np.asarray(fold_score, dtype=float).tolist()
            writer.writerow([seed_first + fold_idx, np.nanmean(fold_values)] + fold_values)

    with open(summary_file, 'w') as file:
        file.write(f'dataset={args.dataset_name}\n')
        file.write(f'split_type={args.split_type}\n')
        file.write(f'ablation_name={getattr(args, "ablation_name", "full")}\n')
        file.write(f'modalities={getattr(args, "modalities", "fp,gcn,egnn,gegnn")}\n')
        file.write(f'fusion_type={getattr(args, "fusion_type", "gat")}\n')
        file.write(f'fusion_variant={getattr(args, "fusion_variant", "legacy")}\n')
        file.write(f'geom_mode={getattr(args, "geom_mode", "full")}\n')
        file.write(f'split_manifest={getattr(args, "split_manifest", None)}\n')
        file.write(
            f'split_manifest_sha256='
            f'{getattr(args, "split_manifest_sha256", None)}\n'
        )
        file.write(
            f'paper_config_path={getattr(args, "paper_config_path", None)}\n'
        )
        file.write(
            f'paper_config_sha256='
            f'{getattr(args, "paper_config_sha256", None)}\n'
        )
        file.write(
            f'paper_selection_sha256='
            f'{getattr(args, "paper_selection_sha256", None)}\n'
        )
        file.write(f'run_id={args.run_id}\n')
        file.write(f'metric={args.metric}\n')
        file.write('test_evaluated=True\n')
        file.write(f'class_balance={getattr(args, "class_balance", "none")}\n')
        file.write(f'model_root={model_root}\n')
        file.write(f'result_root={result_dir}\n')
        file.write(f'log_root={args.run_log_root}\n')
        file.write(f'num_folds={args.num_folds}\n')
        file.write(f'seed_first={seed_first}\n')
        file.write(f'split_ratio={args.split_ratio}\n')
        for field in [
            'epochs', 'batch_size', 'patience',
            'dropout_egnn', 'dropout_fpn', 'dropout_gnn',
            'attention_dropout',
            'emb_egnn', 'emb_gegnn', 'emb_dim_gnn', 'hidden_gnn',
            'fp_2_dim', 'hidden_size', 'linear_dim',
            'fpn_layers', 'gcn_layers', 'egnn_layers', 'gegnn_layers',
            'pooling_type', 'align_layers', 'gat_heads', 'fusion_layers',
            'predictor_layers',
            'weight_decay', 'init_lr', 'max_lr', 'final_lr', 'warmup_epochs',
            'gpu_id'
        ]:
            file.write(f'{field}={getattr(args, field, None)}\n')
        file.write(f'final_mean={score_ave:.6f}\n')
        file.write(f'final_std={score_std:.6f}\n')
        if args.task_num > 1:
            for task_name, task_scores in zip(args.task_names, score.T):
                file.write(
                    f'task_{task_name}={np.nanmean(task_scores):.6f} +/- {np.nanstd(task_scores):.6f}\n'
                )


def training(args,log):
    info = log.info
    
    seed_first = args.seed
    data_path = args.data_path
    prepare_run_dirs(args)
    dataset_name = args.dataset_name
    args.task_names = get_task_name(data_path)
    run_save_root = args.run_save_root
    run_result_root = args.run_result_root
    
    score = []
    info(f'Dataset: {dataset_name} | Split type: {args.split_type}')
    info(f'Ablation: {getattr(args, "ablation_name", "full")}')
    info(
        f'Modalities: {getattr(args, "modalities", "fp,gcn,egnn,gegnn")} | '
        f'Fusion: {getattr(args, "fusion_type", "gat")} | '
        f'Fusion variant: {getattr(args, "fusion_variant", "legacy")} | '
        f'Geometry: {getattr(args, "geom_mode", "full")}'
    )
    if getattr(args, 'split_manifest', None):
        info(f'Fixed split manifest: {args.split_manifest}')
    if getattr(args, 'paper_config_sha256', None):
        info(f'Paper configuration SHA-256: {args.paper_config_sha256}')
        info(f'Study selection SHA-256: {args.paper_selection_sha256}')
    info(f'Class balance: {getattr(args, "class_balance", "none")}')
    info(f'Run ID: {args.run_id}')
    info(f'Model outputs: {run_save_root}')
    info(f'Result outputs: {run_result_root}')
    info(f'Log outputs: {args.run_log_root}')
    
    for num_fold in range(args.num_folds):
        args.seed = seed_first + num_fold
        info(f'Seed {args.seed}')
        set_random_seed(args.seed)
        args.save_path = os.path.join(run_save_root,f'Seed_{args.seed}')
        mkdir(args.save_path)
        
        fold_score = fold_train(args,log)  # 每个task的分数

        score.append(fold_score)
    score = np.array(score)   #n-折下的所有分数
    
    info(f'Running {args.num_folds} folds in total.')
    if args.num_folds > 1:
        for num_fold, fold_score in enumerate(score):
            info(f'Seed {seed_first + num_fold} : test {args.metric} = {np.nanmean(fold_score):.6f}')
            if args.task_num > 1:
                for one_name, one_score in zip(args.task_names, fold_score):
                    info(f' Task {one_name} {args.metric} = {one_score:.6f}')

    ave_task_score = np.nanmean(score, axis=1)  #每个任务在N——折下的分数
    score_ave = np.nanmean(ave_task_score)  #所有task的平均分
    score_std = np.nanstd(ave_task_score)
    info(f'final_all-task average test {args.metric} = {score_ave:.6f} +/- {score_std:.6f}') # 最终的分数，n-折-ntask下的一个平均值
    
    if args.task_num > 1:
        for i,one_name in enumerate(args.task_names):
            info(f'final every task Average test {one_name} {args.metric} = {np.nanmean(score[:, i]):.6f} +/- {np.nanstd(score[:, i]):.6f}')
            #每个task的平均值

    save_run_results(run_result_root, args, seed_first, score, score_ave, score_std, run_save_root)
    
    return score_ave, score_std

if __name__ == '__main__':
    args = set_train_argument()
    prepare_run_dirs(args)
    log = set_log(f'train_{args.run_id}', args.run_log_root)
    training(args,log)
