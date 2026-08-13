# data.py 完整修复版

from rdkit import Chem
import torch
from torch.utils.data.dataset import Dataset
from collections import defaultdict
import hashlib
import os
import random
import numpy as np
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import StratifiedShuffleSplit
from graph import get_two_graph, get_three_graph
from tqdm import tqdm

FEATURE_CACHE_VERSION = 'v2'

class MoleData:
    def __init__(self, line, args):
        self.args = args
        self.smile = line[0]
        self.mol = Chem.MolFromSmiles(self.smile)
        self.label = [float(x) if x != '' else None for x in line[1:]]
        self.features = None # 用于存放预计算的特征

    def task_num(self):
        return len(self.label)
    
    def change_label(self, label):
        self.label = label

class MoleDataSet(Dataset):
    def __init__(self, data):
        # 【修复关键点】增加自动解包逻辑，防止嵌套封装导致 shuffle 失败
        if isinstance(data, MoleDataSet):
            self.data = data.data
        else:
            self.data = data
            
        if len(self.data) > 0:
            self.args = self.data[0].args
        else:
            self.args = None
        self.morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

    def task_num(self):
        """返回任务数量，解决 AttributeError"""
        if len(self.data) > 0:
            return self.data[0].task_num()
        return 0

    def _build_feature_cache_path(self, args):
        data_path = getattr(args, 'data_path', None)
        cache_dir = getattr(args, 'feature_cache_dir', None)
        if not data_path or not cache_dir:
            return None

        abs_path = os.path.abspath(data_path)
        stat = os.stat(abs_path)
        cache_key = f"{FEATURE_CACHE_VERSION}|{abs_path}|{stat.st_size}|{stat.st_mtime_ns}"
        cache_hash = hashlib.md5(cache_key.encode('utf-8')).hexdigest()[:12]
        dataset_name = os.path.splitext(os.path.basename(abs_path))[0]
        os.makedirs(cache_dir, exist_ok=True)
        return os.path.join(cache_dir, f'{dataset_name}_{cache_hash}.pt')

    def _compute_features_for_one(self, one, args):
        fp = self.morgan_gen.GetFingerprintAsNumPy(one.mol)
        x_2d, _, edge_2d = get_two_graph(one.mol, args)
        x_3d, _, edge_3d, pos, a_idx, a_val, d_idx, d_val = get_three_graph(one.mol, args)
        return {
            'fp': torch.from_numpy(fp).float(),
            'g2d': {'x': x_2d, 'edge': edge_2d},
            'g3d': {
                'x': x_3d, 'edge': edge_3d, 'pos': pos,
                'a_idx': a_idx, 'a_val': a_val,
                'd_idx': d_idx, 'd_val': d_val
            }
        }

    def _load_cached_features(self, cache_path):
        payload = torch.load(cache_path, map_location='cpu', weights_only=False)
        cached_smiles = payload.get('smiles')
        cached_features = payload.get('features')

        if payload.get('version') != FEATURE_CACHE_VERSION:
            return False
        if cached_smiles != self.smile():
            return False
        if cached_features is None or len(cached_features) != len(self.data):
            return False

        for one, features in zip(self.data, cached_features):
            one.features = features
        return True

    def precompute_all(self, args):
        """预计算所有模态特征，解决 GPU 利用率低的问题"""
        cache_path = self._build_feature_cache_path(args)

        if cache_path is not None and os.path.exists(cache_path):
            try:
                if self._load_cached_features(cache_path):
                    print(f"Loading cached molecular features from {cache_path}")
                    return
                print(f"Feature cache mismatch at {cache_path}, recomputing...")
            except Exception as exc:
                print(f"Failed to load feature cache {cache_path}: {exc}. Recomputing...")

        print("Pre-computing molecular features (3D conformers, FP, Graphs)...")
        features = []
        for one in tqdm(self.data):
            if one.mol is None:
                features.append(None)
                continue
            one.features = self._compute_features_for_one(one, args)
            features.append(one.features)

        if cache_path is not None:
            payload = {
                'version': FEATURE_CACHE_VERSION,
                'smiles': self.smile(),
                'features': features
            }
            tmp_cache_path = f'{cache_path}.{os.getpid()}.tmp'
            try:
                torch.save(payload, tmp_cache_path)
                os.replace(tmp_cache_path, cache_path)
            finally:
                if os.path.exists(tmp_cache_path):
                    os.remove(tmp_cache_path)
            print(f"Saved molecular feature cache to {cache_path}")

    def smile(self): return [one.smile for one in self.data]
    def label(self): return [one.label for one in self.data]
    def mol(self): return [one.mol for one in self.data]
    def __len__(self): return len(self.data)
    
    def __getitem__(self, key): 
        """支持切片，但通过构造函数自动处理解包"""
        if isinstance(key, slice):
            return MoleDataSet(self.data[key])
        return self.data[key]
    
    # 新增 __setitem__ 使类更具列表特性，支持某些特殊 shuffle 操作
    def __setitem__(self, key, value):
        self.data[key] = value

    def random_data(self, seed):
        """打乱数据顺序"""
        random.seed(seed)
        # 此时 self.data 保证为 list，shuffle 将正常运行
        random.shuffle(self.data)

    def change_label(self, label):
        for i in range(len(label)):
            self.data[i].change_label(label[i])

# --- 骨架划分相关逻辑（补全 scaffold_split_balanced） ---

def generate_scaffold(mol, include_chirality=False):
    mol = Chem.MolFromSmiles(mol) if type(mol) == str else mol
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)

def scaffold_to_smiles(mols, use_indices=False):
    scaffolds = defaultdict(set)
    for i, mol in enumerate(mols):
        scaffold = generate_scaffold(mol)
        if use_indices:
            scaffolds[scaffold].add(i)
        else:
            scaffolds[scaffold].add(mol)
    return scaffolds

def _greedy_scaffold_assign(index_sets, train_size, val_size):
    train, val, test = [], [], []
    for index_set in index_sets:
        if len(train) + len(index_set) <= train_size:
            train += index_set
        elif len(val) + len(index_set) <= val_size:
            val += index_set
        else:
            test += index_set
    return train, val, test

def _classification_indices_valid(data, indices):
    if len(indices) == 0:
        return False

    for task_idx in range(data.task_num()):
        labels = [data[i].label[task_idx] for i in indices if data[i].label[task_idx] is not None]
        if len(set(labels)) < 2:
            return False

    return True

def _scaffold_split_valid(data, train, val, test):
    dataset_type = getattr(getattr(data, 'args', None), 'dataset_type', None)
    if dataset_type != 'classification':
        return True

    return (
        _classification_indices_valid(data, train)
        and _classification_indices_valid(data, val)
        and _classification_indices_valid(data, test)
    )

def _split_quality(data, train, val, test, train_size, val_size, test_size):
    invalid_count = 0
    for indices in (train, val, test):
        if not _classification_indices_valid(data, indices):
            invalid_count += 1

    size_gap = abs(len(train) - train_size) + abs(len(val) - val_size) + abs(len(test) - test_size)
    return invalid_count, size_gap

def scaffold_split(data, size, seed, log):
    assert sum(size) == 1
    train_size, val_size, test_size = size[0] * len(data), size[1] * len(data), size[2] * len(data)
    scaffold_to_indices = scaffold_to_smiles(data.mol(), use_indices=True)
    index_sets = [list(index_set) for index_set in scaffold_to_indices.values()]
    sorted_index_sets = sorted(index_sets, key=lambda index_set: len(index_set), reverse=True)

    train, val, test = _greedy_scaffold_assign(sorted_index_sets, train_size, val_size)
    if _scaffold_split_valid(data, train, val, test):
        return MoleDataSet([data[i] for i in train]), MoleDataSet([data[i] for i in val]), MoleDataSet([data[i] for i in test])

    rng = random.Random(seed)
    best_split = (train, val, test)
    best_quality = _split_quality(data, train, val, test, train_size, val_size, test_size)
    max_attempts = max(50, len(index_sets) * 5)

    for _ in range(max_attempts):
        shuffled_index_sets = index_sets[:]
        rng.shuffle(shuffled_index_sets)
        candidate = _greedy_scaffold_assign(shuffled_index_sets, train_size, val_size)

        if _scaffold_split_valid(data, *candidate):
            train, val, test = candidate
            break

        candidate_quality = _split_quality(data, *candidate, train_size, val_size, test_size)
        if candidate_quality < best_quality:
            best_split = candidate
            best_quality = candidate_quality
    else:
        train, val, test = best_split
        if log is not None:
            log.info('Warning: unable to find a fully class-balanced scaffold split; using the best available scaffold assignment.')

    return MoleDataSet([data[i] for i in train]), MoleDataSet([data[i] for i in val]), MoleDataSet([data[i] for i in test])

def scaffold_split_balanced(data, size, seed, log):
    assert sum(size) == 1
    train_size, val_size, test_size = size[0] * len(data), size[1] * len(data), size[2] * len(data)
    train, val, test = [], [], []
    scaffold_to_indices = scaffold_to_smiles(data.mol(), use_indices=True)
    index_sets = list(scaffold_to_indices.values())
    big_index_sets, small_index_sets = [], []
    for index_set in index_sets:
        if len(index_set) > val_size / 2 or len(index_set) > test_size / 2:
            big_index_sets.append(index_set)
        else:
            small_index_sets.append(index_set)
    random.seed(seed)
    random.shuffle(big_index_sets)
    random.shuffle(small_index_sets)
    index_sets = big_index_sets + small_index_sets
    for index_set in index_sets:
        if len(train) + len(index_set) <= train_size:
            train += index_set
        elif len(val) + len(index_set) <= val_size:
            val += index_set
        else:
            test += index_set
    return MoleDataSet([data[i] for i in train]), MoleDataSet([data[i] for i in val]), MoleDataSet([data[i] for i in test])


def _multitask_label_signature(one):
    """Encode one classification label vector for joint stratification."""
    return '|'.join(
        '?' if value is None else format(float(value), '.12g')
        for value in one.label
    )


def stratified_split(data, size, seed, log=None):
    """Create an exact-size, joint-label-stratified train/val/test split."""
    assert len(size) == 3
    assert abs(sum(size) - 1.0) < 1e-8

    data_size = len(data)
    train_size = int(size[0] * data_size)
    val_size = int(size[1] * data_size)
    test_size = data_size - train_size - val_size
    if min(train_size, val_size, test_size) <= 0:
        raise ValueError(
            f'Stratified split requires non-empty partitions, got '
            f'train={train_size}, validation={val_size}, test={test_size}.'
        )

    indices = np.arange(data_size)
    signatures = np.asarray(
        [_multitask_label_signature(data[index]) for index in indices]
    )

    try:
        first_split = StratifiedShuffleSplit(
            n_splits=1,
            train_size=train_size,
            test_size=val_size + test_size,
            random_state=seed,
        )
        train_pos, holdout_pos = next(
            first_split.split(np.zeros(data_size), signatures)
        )
        train_indices = indices[train_pos]
        holdout_indices = indices[holdout_pos]
        holdout_signatures = signatures[holdout_pos]

        second_split = StratifiedShuffleSplit(
            n_splits=1,
            train_size=val_size,
            test_size=test_size,
            random_state=seed + 1,
        )
        val_pos, test_pos = next(
            second_split.split(
                np.zeros(len(holdout_indices)), holdout_signatures
            )
        )
        val_indices = holdout_indices[val_pos]
        test_indices = holdout_indices[test_pos]
    except ValueError as exc:
        raise ValueError(
            'Unable to create a joint-label-stratified split. Every label '
            'signature needs enough examples for both split stages. '
            f'Original error: {exc}'
        ) from exc

    if log is not None:
        log.info(
            'Joint-label-stratified split sizes: '
            f'train={len(train_indices)}, validation={len(val_indices)}, '
            f'test={len(test_indices)}'
        )

    return (
        MoleDataSet([data[int(index)] for index in train_indices]),
        MoleDataSet([data[int(index)] for index in val_indices]),
        MoleDataSet([data[int(index)] for index in test_indices]),
    )
