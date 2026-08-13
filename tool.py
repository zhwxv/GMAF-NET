import os
import csv
import hashlib
import json
import logging
import math
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import _LRScheduler
from sklearn.metrics import auc, mean_squared_error, precision_recall_curve, roc_auc_score,accuracy_score,f1_score
from data import (
    MoleDataSet,
    MoleData,
    scaffold_split,
    scaffold_split_balanced,
    stratified_split,
)
from model import FPGNN
import matplotlib.pyplot as plt

def mkdir(path,isdir = True):
    if isdir == False:
        path = os.path.dirname(path)
    if path != '':
        os.makedirs(path, exist_ok = True)

def set_log(name,save_path):
    log = logging.getLogger(name)
    log.setLevel(logging.DEBUG)
    log.propagate = False

    for handler in list(log.handlers):
        log.removeHandler(handler)
        handler.close()
    
    log_stream = logging.StreamHandler()
    log_stream.setLevel(logging.DEBUG)
    log.addHandler(log_stream)
    
    mkdir(save_path)
    
    log_file_d = logging.FileHandler(os.path.join(save_path, 'debug.log'))
    log_file_d.setLevel(logging.DEBUG)
    log.addHandler(log_file_d)
    
    return log

def get_header(path):
    with open(path) as file:
        header = next(csv.reader(file))
    
    return header

def get_task_name(path):
    task_name = get_header(path)[1:]
    
    return task_name

def load_data(path,args):
    with open(path) as file:
        reader = csv.reader(file)
        header = next(reader)
        data = []
        skipped_rows = []
        for row_number, line in enumerate(reader, start=2):
            if len(line) != len(header):
                skipped_rows.append((row_number, f'expected {len(header)} columns, got {len(line)}'))
                continue
            try:
                one = MoleData(line,args)
            except ValueError as exc:
                skipped_rows.append((row_number, str(exc)))
                continue
            data.append(one)
        if skipped_rows:
            print(f'Skipped {len(skipped_rows)} malformed row(s) in {path}:')
            for row_number, reason in skipped_rows[:10]:
                print(f'  row {row_number}: {reason}')
            if len(skipped_rows) > 10:
                print(f'  ... and {len(skipped_rows) - 10} more')
        data = MoleDataSet(data)
        
        fir_data_len = len(data)
        data_val = []
        smi_exist = []
        for i in range(fir_data_len):
            if data[i].mol is not None:
                smi_exist.append(i)
        data_val = MoleDataSet([data[i] for i in smi_exist])
        now_data_len = len(data_val)
        print('There are ',now_data_len,' smiles in total.')
        if fir_data_len - now_data_len > 0:
            print('There are ',fir_data_len , ' smiles first, but ',fir_data_len - now_data_len, ' smiles is invalid.  ')
        
    return data_val

def dataset_fingerprint(data):
    """Return a stable digest for the ordered SMILES/label table."""
    records = []
    for one in data:
        labels = [
            None if value is None else format(float(value), '.17g')
            for value in one.label
        ]
        records.append([one.smile, labels])
    serialized = json.dumps(
        records, ensure_ascii=False, separators=(',', ':')
    ).encode('utf-8')
    return hashlib.sha256(serialized).hexdigest()


def load_split_manifest(data, manifest_path, log=None):
    """Load and strictly validate an immutable split manifest."""
    with open(manifest_path, encoding='utf-8') as manifest_file:
        manifest = json.load(manifest_file)

    if manifest.get('version') != 1:
        raise ValueError(
            f'Unsupported split manifest version in {manifest_path}: '
            f'{manifest.get("version")!r}.'
        )
    if manifest.get('dataset_size') != len(data):
        raise ValueError(
            f'Split manifest dataset_size={manifest.get("dataset_size")} '
            f'does not match loaded dataset size {len(data)}.'
        )

    expected_fingerprint = manifest.get('dataset_fingerprint')
    actual_fingerprint = dataset_fingerprint(data)
    if expected_fingerprint != actual_fingerprint:
        raise ValueError(
            'Split manifest dataset fingerprint does not match the loaded '
            'SMILES/label table. Refusing to apply stale indices.'
        )

    partitions = manifest.get('partitions')
    if not isinstance(partitions, dict):
        raise ValueError('Split manifest must contain a partitions object.')

    partition_names = ('train', 'validation', 'test')
    validated = {}
    all_indices = []
    for name in partition_names:
        indices = partitions.get(name)
        if not isinstance(indices, list) or len(indices) == 0:
            raise ValueError(
                f'Split manifest partition {name!r} must be a non-empty list.'
            )
        if any(
            not isinstance(index, int) or isinstance(index, bool)
            for index in indices
        ):
            raise ValueError(
                f'Split manifest partition {name!r} contains a non-integer index.'
            )
        if len(indices) != len(set(indices)):
            raise ValueError(
                f'Split manifest partition {name!r} contains duplicate indices.'
            )
        validated[name] = indices
        all_indices.extend(indices)

    if len(all_indices) != len(set(all_indices)):
        raise ValueError('Split manifest partitions overlap.')
    if set(all_indices) != set(range(len(data))):
        missing = sorted(set(range(len(data))) - set(all_indices))
        extra = sorted(set(all_indices) - set(range(len(data))))
        raise ValueError(
            'Split manifest must partition every dataset row exactly once. '
            f'Missing={missing[:10]}, extra={extra[:10]}.'
        )

    if log is not None:
        log.info(
            f'Using fixed split manifest: {os.path.abspath(manifest_path)}'
        )
        log.info(
            'Fixed split sizes: '
            f'train={len(validated["train"])}, '
            f'validation={len(validated["validation"])}, '
            f'test={len(validated["test"])}'
        )

    return (
        MoleDataSet([data[index] for index in validated['train']]),
        MoleDataSet([data[index] for index in validated['validation']]),
        MoleDataSet([data[index] for index in validated['test']]),
    )


def split_data(data,type,size,seed,log,manifest_path=None):
    if len(size) != 3 or abs(sum(size) - 1.0) > 1e-8:
        raise ValueError('Split ratios must contain three values that sum to 1.')

    if manifest_path:
        return load_split_manifest(data, manifest_path, log)
    
    if type == 'random':
        data.random_data(seed)
        train_size = int(size[0] * len(data))
        val_size = int(size[1] * len(data))
        train_val_size = train_size + val_size
        train_data = data[:train_size]
        val_data = data[train_size:train_val_size]
        test_data = data[train_val_size:]
    
        return MoleDataSet(train_data),MoleDataSet(val_data),MoleDataSet(test_data)
    elif type == 'scaffold':
        return scaffold_split(data,size,seed,log)
    elif type=='balanced':
        return scaffold_split_balanced(data,size,seed,log)
    elif type == 'stratified':
        return stratified_split(data, size, seed, log)
    else:
        raise ValueError('Split_type is Error.')

def get_label_scaler(data):
    smile = data.smile()
    label = data.label()
    
    label = np.array(label).astype(float)
    ave = np.nanmean(label,axis=0)
    ave = np.where(np.isnan(ave),np.zeros(ave.shape),ave)
    std = np.nanstd(label,axis=0)
    std = np.where(np.isnan(std),np.ones(std.shape),std)
    std = np.where(std==0,np.ones(std.shape),std)
    
    change_1 = (label-ave)/std
    label_changed = np.where(np.isnan(change_1),None,change_1)
    label_changed.tolist()
    data.change_label(label_changed)
    
    return [ave,std]

class ClassBalancedBCEWithLogitsLoss(nn.Module):
    """BCE with equal total weight for both classes within every task."""

    def __init__(self, data):
        super().__init__()
        labels = data.label()
        task_num = data.task_num()
        negative_counts = []
        positive_counts = []
        negative_weights = []
        positive_weights = []

        for task_idx in range(task_num):
            observed = [
                row[task_idx] for row in labels
                if row[task_idx] is not None
            ]
            negative_count = sum(value == 0 for value in observed)
            positive_count = sum(value == 1 for value in observed)
            if negative_count + positive_count != len(observed):
                raise ValueError(
                    'Class-balanced BCE requires binary labels encoded as 0/1.'
                )
            if min(negative_count, positive_count) == 0:
                raise ValueError(
                    f'Task {task_idx} cannot be class-balanced: '
                    f'negative={negative_count}, positive={positive_count}.'
                )

            total = negative_count + positive_count
            negative_counts.append(negative_count)
            positive_counts.append(positive_count)
            negative_weights.append(total / (2.0 * negative_count))
            positive_weights.append(total / (2.0 * positive_count))

        self.negative_counts = negative_counts
        self.positive_counts = positive_counts
        self.register_buffer(
            'negative_weights',
            torch.tensor(negative_weights, dtype=torch.float),
        )
        self.register_buffer(
            'positive_weights',
            torch.tensor(positive_weights, dtype=torch.float),
        )

    def forward(self, pred, target):
        raw_loss = nn.functional.binary_cross_entropy_with_logits(
            pred, target, reduction='none'
        )
        weights = torch.where(
            target > 0.5,
            self.positive_weights.unsqueeze(0),
            self.negative_weights.unsqueeze(0),
        )
        return raw_loss * weights


def get_loss(type, data=None, class_balance='none'):
    if type == 'classification':
        if class_balance == 'balanced':
            if data is None:
                raise ValueError(
                    'Training data is required for class-balanced BCE.'
                )
            return ClassBalancedBCEWithLogitsLoss(data)
        return nn.BCEWithLogitsLoss(reduction='none')
    elif type == 'regression':
        return nn.MSELoss(reduction='none')
    else:
        raise ValueError('Data type Error.')

def prc_auc(label,pred):
    prec, recall, _ = precision_recall_curve(label,pred)
    aupr = auc(recall,prec)
    return aupr

def rmse(label,pred):
    result = mean_squared_error(label,pred)
    return math.sqrt(result)

def get_metric(metric):
    if metric == 'auc':
        return roc_auc_score
    elif metric == 'prc-auc':
        return prc_auc
    elif metric == 'rmse':
        return rmse
    else:
        raise ValueError('Metric Error.')

def save_model(path,model,scaler,args):
    if scaler != None:
        state = {
            'args':args,
            'state_dict':model.state_dict(),
            'data_scaler':{
                'means':scaler[0],
                'stds':scaler[1]
            }
        }
    else:
        state = {
            'args':args,
            'state_dict':model.state_dict(),
            'data_scaler':None
            }
    torch.save(state,path)

def load_model(path,cuda,log=None,pred_args=None):
    if log is not None:
        debug = log.debug
    else:
        debug = print
    
    state = torch.load(path,map_location=lambda storage, loc: storage, weights_only=False)
    args = state['args']
    
    if pred_args is not None:
        for key,value in vars(pred_args).items():
            if not hasattr(args,key):
                setattr(args, key, value)
    
    state_dict = state['state_dict']
    
    model = FPGNN(args)
    model_state_dict = model.state_dict()
    
    load_state_dict = {}
    for param in state_dict.keys():
        if param not in model_state_dict:
            debug(f'Parameter is not found: {param}.')
        elif model_state_dict[param].shape != state_dict[param].shape:
            debug(f'Shape of parameter is error: {param}.')
        else:
            load_state_dict[param] = state_dict[param]
            #debug(f'Load parameter: {param}.')
    
    model_state_dict.update(load_state_dict)
    model.load_state_dict(model_state_dict)
    
    if cuda:
        model = model.to(torch.device("cuda"))
    
    return model

def get_scaler(path):
    state = torch.load(path, map_location=lambda storage, loc: storage)
    if state['data_scaler'] is not None:
        ave = state['data_scaler']['means']
        std = state['data_scaler']['stds']
        return [ave,std]
    else:
        return None

def load_args(path):
    state = torch.load(path, map_location=lambda storage, loc: storage)
    
    return state['args']

def rmse(label,pred):
    result = mean_squared_error(label,pred)
    result = math.sqrt(result)
    return result


"""

Noam learning rate scheduler with piecewise linear increase and exponential decay.

The learning rate increases linearly from init_lr to max_lr over the course of
the first warmup_steps (where warmup_steps = warmup_epochs * steps_per_epoch).
Then the learning rate decreases exponentially from max_lr to final_lr over the
course of the remaining total_steps - warmup_steps (where total_steps =
total_epochs * steps_per_epoch). This is roughly based on the learning rate
schedule from Attention is All You Need, section 5.3 (https://arxiv.org/abs/1706.03762).

"""

class NoamLR(_LRScheduler):
    def __init__(self,optimizer,warmup_epochs,total_epochs,steps_per_epoch,
                 init_lr,max_lr,final_lr):
        assert len(optimizer.param_groups) == len(warmup_epochs) == len(total_epochs) == len(init_lr) == \
               len(max_lr) == len(final_lr)

        self.num_lrs = len(optimizer.param_groups)

        self.optimizer = optimizer
        self.warmup_epochs = np.array(warmup_epochs)
        self.total_epochs = np.array(total_epochs)
        self.steps_per_epoch = steps_per_epoch
        self.init_lr = np.array(init_lr)
        self.max_lr = np.array(max_lr)
        self.final_lr = np.array(final_lr)

        self.current_step = 0
        self.lr = init_lr
        self.warmup_steps = (self.warmup_epochs * self.steps_per_epoch).astype(int)
        self.total_steps = self.total_epochs * self.steps_per_epoch
        self.linear_increment = (self.max_lr - self.init_lr) / self.warmup_steps

        self.exponential_gamma = (self.final_lr / self.max_lr) ** (1 / (self.total_steps - self.warmup_steps))

        super(NoamLR, self).__init__(optimizer)

    def get_lr(self):
        return list(self.lr)

    def step(self,current_step=None):
        if current_step is not None:
            self.current_step = current_step
        else:
            self.current_step += 1

        for i in range(self.num_lrs):
            if self.current_step <= self.warmup_steps[i]:
                self.lr[i] = self.init_lr[i] + self.current_step * self.linear_increment[i]
            elif self.current_step <= self.total_steps[i]:
                self.lr[i] = self.max_lr[i] * (self.exponential_gamma[i] ** (self.current_step - self.warmup_steps[i]))
            else:  
                self.lr[i] = self.final_lr[i]

            self.optimizer.param_groups[i]['lr'] = self.lr[i]



def save_training_curves(train_losses, val_losses, val_scores, metric_name, save_path):
    """保存训练过程中的 Loss 和 Metric 曲线"""
    epochs = range(len(train_losses))
    
    # 清除之前的图像状态
    plt.clf()
    
    # 子图1: Loss 曲线
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label='Train Loss')
    plt.plot(epochs, val_losses, label='Val Loss')
    plt.title('Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # 子图2: 评价指标曲线 (如 AUC)
    plt.subplot(1, 2, 2)
    plt.plot(epochs, val_scores, label=f'Val {metric_name}', color='orange')
    plt.title(f'{metric_name.upper()} Curve')
    plt.xlabel('Epochs')
    plt.ylabel(metric_name)
    plt.legend()
    
    plt.tight_layout()
    # 图片保存到模型保存目录
    plot_file = os.path.join(save_path, 'training_curves.png')
    plt.savefig(plot_file)
    plt.close() # 【新增】显式关闭画布，释放内存并确保文件写入
