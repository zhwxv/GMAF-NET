# GMAF-Net

A four-modal (FP / GCN / EGNN / GEGNN) GATv2 model for molecular property
prediction.

GMAF-Net 是一个以 SMILES 为输入、面向分子性质预测的多模态图神经网络。模型
将每个分子编码为四种互补表示——Morgan 指纹（FP）、二维分子图卷积（GCN）、
基于三维坐标与原子间距离的几何表示（EGNN），以及进一步加入键角和二面角的
高阶几何表示（GEGNN）——随后把这些表示视为四个“模态节点”，在完全连接的
模态图上使用多头 GATv2 动态计算模态间注意力，得到用于分类或回归的分子级
表示。

本仓库只包含 GMAF-Net 的核心源码与本说明文档；数据集、固定划分、模型权重
与实验产物均不随仓库分发，可按下方说明自行准备并重新生成。

## 主要特性

- 四模态编码：FP、GCN、EGNN、GEGNN，可通过 `--modalities` 自由组合；
- query-dependent 多头 GATv2 模态融合；
- 支持分类（AUC / PRC-AUC）与回归（RMSE）预测头；
- 类别平衡损失、早停与多随机种子重复训练；
- random / scaffold / balanced / stratified 多种确定性划分；
- 单一命令行入口，自动管理 checkpoint、日志与特征缓存。

## 模型结构

1. **模态编码**：四个分支各自编码分子后映射到统一维度；
2. **模态融合**：在完全连接的模态图上使用多头 GATv2 动态计算跨模态注意力；
3. **读出**：经过残差连接、层归一化、前馈网络与模态读出得到分子级表示；
4. **预测头**：线性预测头输出分类概率或回归值。

## 代码结构

```text
.
├── README.md        # 本说明文档
├── args.py          # 命令行参数定义与校验
├── data.py          # CSV 读取、特征缓存与数据划分
├── graph.py         # 二维、三维与高阶几何图特征
├── model.py         # FP、GCN、EGNN、GEGNN 分支与 GATv2 融合
├── tool.py          # 指标、损失、调度器与 checkpoint 读写
├── train.py         # 单随机种子训练、早停、预测与评估
└── train_all.py     # 多随机种子训练入口
```

## 环境要求

Python 3.10 及以上版本，主要依赖：

```text
torch
torch-geometric
rdkit
numpy
scikit-learn
matplotlib
tqdm
```

PyTorch、PyTorch Geometric 与 CUDA 版本需要相互匹配。CUDA 11.8 的示例安装：

```bash
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric==2.6.1 rdkit numpy scikit-learn matplotlib tqdm
```

## 数据格式

输入为两列单任务 CSV：第一列是 SMILES，第二列是标签，活动文件中不保留空
标签行。

```csv
smiles,target
CCO,0
CCN,1
```

分类标签使用 `0/1`，回归标签使用有限浮点数。建议按任务类型把文件放在
`data/classification/` 或 `data/regression/` 下。仓库不附带数据集，可从
MoleculeNet 等公开来源自行获取。

## 快速开始

分类示例：

```bash
python train_all.py \
  --data_path data/classification/BACE.csv \
  --dataset_type classification \
  --metric auc \
  --class_balance balanced \
  --modalities fp,gcn,egnn,gegnn \
  --fusion_type gat \
  --fusion_variant gatv2 \
  --geom_mode full \
  --split_type random \
  --num_folds 5
```

回归任务将 `--dataset_type` 改为 `regression`、`--metric` 改为 `rmse`，并把
`--class_balance` 设为 `none`：

```bash
python train_all.py \
  --data_path data/regression/ESOL.csv \
  --dataset_type regression \
  --metric rmse \
  --class_balance none \
  --modalities fp,gcn,egnn,gegnn \
  --fusion_type gat \
  --fusion_variant gatv2 \
  --geom_mode full \
  --split_type random \
  --num_folds 5
```

没有 GPU 时追加 `--no_cuda`。模型（`model.pt`）、日志与结果默认分别写入
`outputs/models/`、`outputs/logs/` 与 `outputs/results/`，预计算的分子特征
缓存在 `outputs/feature_cache/`。

## 主要参数

| 参数 | 可选值 / 默认 | 说明 |
| --- | --- | --- |
| `--data_path` | 必填 | 输入 CSV 路径 |
| `--dataset_type` | `classification` / `regression` | 任务类型 |
| `--metric` | `auc` / `prc-auc` / `rmse` | 评估指标，默认按任务类型自动选择 |
| `--class_balance` | `none` / `balanced` | 分类任务是否使用类别平衡损失 |
| `--modalities` | `fp,gcn,egnn,gegnn`（子集） | 启用的模态，逗号分隔 |
| `--fusion_type` | `gat` / `mean` / `concat` | 模态融合方式 |
| `--fusion_variant` | `gatv2` / `legacy` | GATv2 或历史静态注意力实现 |
| `--geom_mode` | `full` / `no_angle` / `no_dihedral` / `none` | GEGNN 使用的高阶几何信息 |
| `--split_type` | `random` / `scaffold` / `balanced` / `stratified` | 数据划分方式 |
| `--split_ratio` | `0.8 0.1 0.1` | 训练 / 验证 / 测试比例 |
| `--num_folds` | `1` | 连续随机种子的重复实验次数 |
| `--seed` | `0` | 随机种子 |
| `--epochs` | `50` | 训练轮数 |
| `--batch_size` | `30` | 批大小 |
| `--patience` | `10` | 早停耐心 |
| `--gpu_id` / `--no_cuda` | `0` | GPU 编号 / 强制 CPU 训练 |

其余模型维度、学习率调度与 dropout 参数见 `args.py`。

## 复现说明

训练随机性由 `--seed` 控制，划分由 `--split_type` 与 `--split_ratio` 确定。
论文实验使用 seed 2026 的固定划分与五个初始化种子重复训练；在相同数据、
环境与参数下结果可复现。完整的实验配置、划分清单与测试结果未随本仓库发布。
