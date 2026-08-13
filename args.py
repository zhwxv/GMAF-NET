from argparse import ArgumentParser, Namespace
import hashlib
import os
import torch
from tool import mkdir

VALID_MODALITIES = {'fp', 'gcn', 'egnn', 'gegnn'}

def normalize_ablation_args(args):
    modalities = [m.strip().lower() for m in args.modalities.split(',') if m.strip()]
    if len(modalities) == 0:
        raise ValueError('At least one modality must be selected in --modalities.')

    invalid_modalities = sorted(set(modalities) - VALID_MODALITIES)
    if invalid_modalities:
        raise ValueError(f'Invalid modalities: {invalid_modalities}. Choose from {sorted(VALID_MODALITIES)}.')

    if len(modalities) != len(set(modalities)):
        raise ValueError(f'Duplicate modalities are not allowed: {modalities}.')

    args.modalities = ','.join(
        modality
        for modality in ['fp', 'gcn', 'egnn', 'gegnn']
        if modality in modalities
    )
    args.ablation_name = (args.ablation_name or 'full').strip() or 'full'
    return args

def finalize_train_args(args):
    args = normalize_ablation_args(args)

    if not args.data_path:
        raise ValueError('--data_path is required.')
    if not args.dataset_type:
        raise ValueError('--dataset_type is required.')

    if args.metric is None:
        args.metric = 'auc' if args.dataset_type == 'classification' else 'rmse'
    if args.dataset_type == 'classification' and args.metric not in ['auc', 'prc-auc']:
        raise ValueError('Classification supports only auc and prc-auc.')
    if args.dataset_type == 'regression' and args.metric != 'rmse':
        raise ValueError('Regression supports only rmse.')
    if args.dataset_type == 'regression' and args.class_balance != 'none':
        raise ValueError('--class_balance is available only for classification.')
    if args.dataset_type == 'regression' and args.split_type == 'stratified':
        raise ValueError('--split_type stratified is available only for classification.')
    if args.split_manifest:
        args.split_manifest = os.path.abspath(args.split_manifest)
        if not os.path.isfile(args.split_manifest):
            raise ValueError(
                f'--split_manifest does not exist: {args.split_manifest}'
            )
        with open(args.split_manifest, 'rb') as manifest_file:
            args.split_manifest_sha256 = hashlib.sha256(
                manifest_file.read()
            ).hexdigest()
    else:
        args.split_manifest_sha256 = None

    if args.paper_config_path:
        args.paper_config_path = os.path.abspath(args.paper_config_path)
        if not os.path.isfile(args.paper_config_path):
            raise ValueError(
                f'--paper_config_path does not exist: {args.paper_config_path}'
            )
    for name in ['paper_config_sha256', 'paper_selection_sha256']:
        digest = getattr(args, name)
        if digest is not None and (
            len(digest) != 64
            or any(character not in '0123456789abcdef' for character in digest)
        ):
            raise ValueError(f'--{name} must be a lowercase SHA-256 digest.')

    if args.fp_dim != 1024:
        raise ValueError('--fp_dim must remain 1024 because cached Morgan fingerprints use 1024 bits.')
    if args.epochs <= 1:
        raise ValueError('--epochs must be greater than 1.')
    if args.batch_size <= 0 or args.patience <= 0 or args.num_folds <= 0:
        raise ValueError('--batch_size, --patience, and --num_folds must be positive.')
    if any(value <= 0 for value in [args.emb_egnn, args.emb_gegnn,
                                    args.emb_dim_gnn, args.hidden_gnn,
                                    args.fp_2_dim, args.hidden_size, args.linear_dim]):
        raise ValueError('All model dimensions must be positive.')
    if any(not 0 <= value < 1 for value in
           [args.dropout_egnn, args.dropout_fpn, args.dropout_gnn,
            args.attention_dropout]):
        raise ValueError('Dropout values must be in [0, 1).')
    if args.fpn_layers < 2 or args.gcn_layers < 2:
        raise ValueError('--fpn_layers and --gcn_layers must be at least 2.')
    if min(args.egnn_layers, args.gegnn_layers, args.align_layers,
           args.gat_heads, args.fusion_layers) < 1:
        raise ValueError('Message-passing, alignment, and fusion depths must be positive.')
    if args.predictor_layers < 2:
        raise ValueError('--predictor_layers must be at least 2.')
    if args.fusion_type == 'gat' and args.linear_dim % args.gat_heads != 0:
        raise ValueError('--linear_dim must be divisible by --gat_heads for GAT fusion.')
    if args.weight_decay < 0:
        raise ValueError('--weight_decay must be non-negative.')
    if not (0 < args.init_lr <= args.max_lr and 0 < args.final_lr <= args.max_lr):
        raise ValueError('Learning rates must satisfy 0 < init_lr/final_lr <= max_lr.')
    if not (1 <= args.warmup_epochs < args.epochs):
        raise ValueError('--warmup_epochs must satisfy 1 <= warmup_epochs < epochs.')

    split_total = sum(args.split_ratio)
    if any(value < 0 for value in args.split_ratio) or abs(split_total - 1.0) > 1e-8:
        raise ValueError('--split_ratio values must be non-negative and sum to 1.')

    args.cuda = torch.cuda.is_available() and not getattr(args, 'no_cuda', False)
    if args.cuda and not 0 <= args.gpu_id < torch.cuda.device_count():
        raise ValueError(
            f'--gpu_id {args.gpu_id} is invalid; visible CUDA device count is {torch.cuda.device_count()}.'
        )
    args.num_lrs = 1

    mkdir(args.save_path)
    mkdir(args.result_path)
    mkdir(args.feature_cache_dir)
    return args


def add_train_argument(p):
    p.add_argument('--data_path',type=str,
                   help='The path of input CSV file.')
    p.add_argument('--save_path',type=str,default='outputs/models',
                   help='The path to save output model.pt., default is "outputs/models/".')
    p.add_argument('--result_path',type=str,default='outputs/results',
                   help='The dir to save training summaries and run results.')
    p.add_argument('--log_path',type=str,default='outputs/logs',
                   help='The dir of output log file.')
    p.add_argument('--feature_cache_dir',type=str,default='outputs/feature_cache',
                   help='The dir used to cache precomputed molecular features.')
    p.add_argument('--paper_config_path', type=str, default=None,
                   help='Locked paper configuration used to launch this run.')
    p.add_argument('--paper_config_sha256', type=str, default=None,
                   help='Stable SHA-256 identity of the complete paper configuration.')
    p.add_argument('--paper_selection_sha256', type=str, default=None,
                   help='SHA-256 identity of this study selection from validation-only HPO.')
    p.add_argument('--dataset_type',type=str,choices=['classification', 'regression'],
                   help='The type of dataset.')
    p.add_argument('--is_multitask',type=int,default=0,
                   help='Whether the dataset is multi-task. 0:no  1:yes.')
    p.add_argument('--task_num',type=int,default=1,
                   help='The number of task in multi-task training.')
    p.add_argument('--split_type',type=str,choices=['random', 'scaffold', 'balanced', 'stratified'],default='random',
                   help='The type of data splitting.')
    p.add_argument('--split_ratio',type=float,nargs=3,default=[0.8,0.1,0.1],
                   help='The ratio of data splitting.[train,valid,test]')
    p.add_argument('--split_manifest', type=str, default=None,
                   help='JSON file containing a fixed train/validation/test partition. '
                        'When provided, it overrides seed-dependent splitting.')
    p.add_argument('--val_path',type=str,
                   help='The path of excess validation data.')
    p.add_argument('--test_path',type=str,
                   help='The path of excess testing data.')
    p.add_argument('--seed',type=int,default=0,
                   help='The random seed of model. Using in splitting data.')
    p.add_argument('--num_folds',type=int,default=1,
                   help='Number of consecutive-seed repeated holdout runs.')
    p.add_argument('--metric',type=str,choices=['auc', 'prc-auc', 'rmse'],default=None,
                   help='The metric of data evaluation.')
    p.add_argument('--class_balance', type=str, choices=['none', 'balanced'], default='none',
                   help='Use per-task, two-class-balanced BCE for classification.')
    p.add_argument('--epochs',type=int,default=50,
                   help='The number of epochs.')
    p.add_argument('--batch_size',type=int,default=30,
                   help='The size of batch.')
    p.add_argument('--gpu_id', type=int, default=0,
                   help='The visible CUDA device index used for training.')
    p.add_argument('--no_cuda', action='store_true',
                   help='Force CPU training even when CUDA is available.')
    p.add_argument('--fp_dim', type=int, default=1024,
                    help='Morgan fingerprint width; currently fixed at 1024.')
    #******************************超参数设置**************************
    p.add_argument('--dropout_egnn', type=float, default=0.5,
                   help='Dropout shared by the EGNN and GEGNN branches.')
    p.add_argument('--dropout_fpn',type=float,default=0.5,
                   help='The dropout of fpn and ffn.')
    p.add_argument('--dropout_gnn',type=float,default=0.5,
                   help='The dropout of gnn.')
    p.add_argument('--emb_egnn', type=int, default=64,
                   help='embedding dimensions of egnn (default: 300)')
    p.add_argument('--emb_gegnn', type=int, default=64,
                   help='Embedding dimension of the geometry-enhanced GNN.')
    p.add_argument('--emb_dim_gnn', type=int, default=32,
                    help='embedding dimensions of gnn (default: 300)')
    p.add_argument('--hidden_gnn', type=int, default=64,
                   help='The hidden dimension in gnn.')
    p.add_argument('--fp_2_dim',type=int,default=300,
                help='The dim of the second layer in fpn.')
    p.add_argument('--hidden_size',type=int,default=128,
                   help='The dim of hidden dim in model fpn.')
    p.add_argument('--linear_dim', type=int, default=128,
                    help='The Features dimension after all features are fusion,'
                             'It is also the final output dimension of each model.')
    p.add_argument('--fpn_layers', type=int, default=2,
                   help='Number of linear layers in the fingerprint branch.')
    p.add_argument('--gcn_layers', type=int, default=2,
                   help='Number of GCN message-passing layers.')
    p.add_argument('--egnn_layers', type=int, default=1,
                   help='Number of distance-based EGNN layers.')
    p.add_argument('--gegnn_layers', type=int, default=1,
                   help='Number of geometry-enhanced GNN layers.')
    p.add_argument('--pooling_type', type=str,
                   choices=['mean', 'sum', 'max', 'attention'], default='mean',
                   help='Graph-level pooling shared by the graph branches.')
    p.add_argument('--align_layers', type=int, default=1,
                   help='Number of modality-alignment layers.')
    p.add_argument('--gat_heads', type=int, default=1,
                   help='Number of modality GAT attention heads.')
    p.add_argument('--fusion_layers', type=int, default=1,
                   help='Number of stacked modality GAT layers.')
    p.add_argument('--attention_dropout', type=float, default=0.0,
                   help='Dropout applied to modality attention weights and blocks.')
    p.add_argument('--predictor_layers', type=int, default=2,
                   help='Number of linear layers in the prediction head.')
    p.add_argument('--weight_decay', type=float, default=0.1,
                   help='Adam weight decay.')
    p.add_argument('--init_lr', type=float, default=1e-4,
                   help='Initial learning rate for the Noam schedule.')
    p.add_argument('--max_lr', type=float, default=3e-4,
                   help='Peak learning rate for the Noam schedule.')
    p.add_argument('--final_lr', type=float, default=1e-4,
                   help='Final learning rate for the Noam schedule.')
    p.add_argument('--warmup_epochs', type=float, default=5.0,
                   help='Warmup epochs for the Noam schedule.')
    p.add_argument('--patience', type=int, default=10, 
                   help='Number of epochs to wait for improvement before early stopping.')
    p.add_argument('--ablation_name', type=str, default='full',
                   help='The name of ablation setting, used in logs and output directories.')
    p.add_argument('--modalities', type=str, default='fp,gcn,egnn,gegnn',
                   help='Comma-separated modalities to use. Choices: fp,gcn,egnn,gegnn.')
    p.add_argument('--fusion_type', type=str, choices=['gat', 'mean', 'concat'], default='gat',
                   help='The fusion method for selected modalities.')
    p.add_argument('--fusion_variant', type=str, choices=['gatv2', 'legacy'], default='gatv2',
                   help='Dynamic query-dependent GATv2 fusion (main method) or '
                        'the historical static-attention implementation (ablation).')
    p.add_argument('--geom_mode', type=str, choices=['full', 'no_angle', 'no_dihedral', 'none'], default='full',
                   help='The high-order geometry mode used by GEGNN.')
    #******************************超参数设置**************************
    p.add_argument('--dataset', type=str, default='drug_small', help='root directory of dataset.')

    
def add_predict_argument(p):
    p.add_argument('--predict_path', type=str,
                   help='The path of input CSV file to predict.')
    p.add_argument('--result_path', type=str,default='result.txt',
                   help='The path of output CSV file.')
    p.add_argument('--model_path', type=str,
                   help='The path of model.pt.')
    p.add_argument('--batch_size', type=int,default=30,
                   help='The size of batch.')

def add_hyper_argument(p):
    p.add_argument('--search_num', type=int, default=80,
                   help='Total number of Hyperopt trials.')
    p.add_argument('--model_path', type=str, default='outputs/hyper_models',
                   help='Deprecated compatibility option; use --study_dir.')
    p.add_argument('--study_dir', type=str, default=None,
                   help='Study directory. Existing state can be resumed with --resume.')
    p.add_argument('--study_name', type=str, default=None,
                   help='Optional study name used when --study_dir is omitted.')
    p.add_argument('--search_space', type=str, default='configs/hpo_search_space.json',
                   help='JSON search-space definition.')
    p.add_argument('--search_seed', type=int, default=2026,
                   help='Random seed for Hyperopt sampling.')
    p.add_argument('--startup_trials', type=int, default=12,
                   help='Random startup trials before TPE.')
    p.add_argument('--resume', action='store_true',
                   help='Resume a compatible study from --study_dir.')
    p.add_argument('--final_num_folds', type=int, default=0,
                   help='Repeated-seed test runs for the best config; 0 skips final test.')
    p.add_argument('--dry_run', action='store_true',
                   help='Validate inputs and sample one configuration without training.')

def add_interfp_argument(p):
    p.add_argument('--log_path', type=str,default='outputs/logs',
                   help='The path of log file.')

def add_intergraph_argument(p):
    p.add_argument('--predict_path', type=str,
                   help='The path of input CSV file to predict.')
    p.add_argument('--model_path', type=str,
                   help='The path of model.pt.')
    p.add_argument('--batch_size', type=int,default=50,
                   help='The size of batch.')

def set_train_argument():
    p = ArgumentParser()
    add_train_argument(p)
    return finalize_train_args(p.parse_args())

def set_predict_argument():
    p = ArgumentParser()
    add_predict_argument(p)
    args = p.parse_args()
    
    assert args.predict_path
    assert args.model_path
    
    args.cuda = torch.cuda.is_available()
    
    mkdir(args.result_path, isdir = False)
    
    return args

def set_hyper_argument():
    p = ArgumentParser()
    add_train_argument(p)
    add_hyper_argument(p)
    return finalize_train_args(p.parse_args())

def set_interfp_argument():
    p = ArgumentParser()
    add_predict_argument(p)
    add_interfp_argument(p)
    args = p.parse_args()
    
    assert args.predict_path
    assert args.model_path
    
    args.cuda = torch.cuda.is_available()
    args.fp_changebit = 0
    
    mkdir(args.result_path, isdir = False)
    
    return args

def set_intergraph_argument():
    p = ArgumentParser()
    add_intergraph_argument(p)
    args = p.parse_args()
    
    
    assert args.predict_path
    assert args.model_path
    
    args.cuda = torch.cuda.is_available()
    args.inter_graph = 1

    
    return args
