import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch_geometric.nn import GCNConv

num_atom_type = 120
num_chirality_tag = 4
MODALITY_ORDER = ['fp', 'gcn', 'egnn', 'gegnn']
MODALITY_DIMS = {
    'fp': 'hidden_size',
    'gcn': 'hidden_gnn',
    'egnn': 'emb_egnn',
    'gegnn': 'emb_gegnn'
}

def parse_modalities(modalities):
    if isinstance(modalities, str):
        parsed = [m.strip().lower() for m in modalities.split(',') if m.strip()]
    else:
        parsed = [str(m).strip().lower() for m in modalities if str(m).strip()]

    if len(parsed) == 0:
        raise ValueError('At least one modality must be selected.')

    invalid_modalities = sorted(set(parsed) - set(MODALITY_ORDER))
    if invalid_modalities:
        raise ValueError(f'Invalid modalities: {invalid_modalities}. Choose from {MODALITY_ORDER}.')

    if len(parsed) != len(set(parsed)):
        raise ValueError(f'Duplicate modalities are not allowed: {parsed}.')

    return [name for name in MODALITY_ORDER if name in parsed]


def get_modality_dim(args, modality):
    if modality == 'gegnn':
        return getattr(args, 'emb_gegnn', args.emb_egnn)
    return getattr(args, MODALITY_DIMS[modality])


class GraphPool(nn.Module):
    def __init__(self, dim, mode='mean'):
        super().__init__()
        if mode not in ['mean', 'sum', 'max', 'attention']:
            raise ValueError(f'Invalid pooling type: {mode}.')
        self.mode = mode
        self.score = None
        if mode == 'attention':
            hidden = max(16, dim // 2)
            self.score = nn.Sequential(
                nn.Linear(dim, hidden),
                nn.Tanh(),
                nn.Linear(hidden, 1),
            )

    def forward(self, features):
        if self.mode == 'mean':
            return features.mean(dim=0)
        if self.mode == 'sum':
            return features.sum(dim=0)
        if self.mode == 'max':
            return features.max(dim=0).values
        weights = F.softmax(self.score(features).squeeze(-1), dim=0)
        return torch.sum(weights.unsqueeze(-1) * features, dim=0)


class ResidualLinearBlock(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, features):
        return self.norm(features + self.block(features))

# --- 1. 分子指纹分支 (FPN) ---
class FPN(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(1024, args.fp_2_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(args.dropout_fpn),
            nn.Linear(args.fp_2_dim, args.hidden_size)
        )
        self.extra_layers = nn.ModuleList([
            ResidualLinearBlock(args.hidden_size, args.dropout_fpn)
            for _ in range(max(0, getattr(args, 'fpn_layers', 2) - 2))
        ])

    def forward(self, fps_tensor):
        hidden = self.fc(fps_tensor)
        for layer in self.extra_layers:
            hidden = layer(hidden)
        return hidden

# --- 2. 2D 拓扑分支 (GCN) ---
class GCN(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        # 嵌入原子序数和手性
        self.emb_atom = nn.Embedding(num_atom_type, args.emb_dim_gnn)
        self.emb_chiral = nn.Embedding(num_chirality_tag, args.emb_dim_gnn)
        self.conv1 = GCNConv(args.emb_dim_gnn, args.hidden_gnn)
        self.conv2 = GCNConv(args.hidden_gnn, args.hidden_gnn)
        self.extra_convs = nn.ModuleList([
            GCNConv(args.hidden_gnn, args.hidden_gnn)
            for _ in range(max(0, getattr(args, 'gcn_layers', 2) - 2))
        ])
        self.dropout = nn.Dropout(args.dropout_gnn)
        self.pool = GraphPool(args.hidden_gnn, getattr(args, 'pooling_type', 'mean'))

    def forward(self, batch_g2d):
        device = next(self.parameters()).device
        outs = []
        for g in batch_g2d:
            x = g['x'].to(device)
            h = self.emb_atom(x[:, 0]) + self.emb_chiral(x[:, 1])
            h = self.dropout(F.leaky_relu(self.conv1(h, g['edge'].to(device)), 0.2))
            h = self.dropout(F.leaky_relu(self.conv2(h, g['edge'].to(device)), 0.2))
            for conv in self.extra_convs:
                h = self.dropout(F.leaky_relu(conv(h, g['edge'].to(device)), 0.2))
            outs.append(self.pool(h))
        return torch.stack(outs)

# --- 3. 3D 基础等变分支 (EGNN) ---
class EGNNLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.phi_e = nn.Sequential(nn.Linear(dim * 2 + 1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.phi_h = nn.Sequential(nn.Linear(dim * 2, dim), nn.SiLU())

    def forward(self, h, edge_index, pos):
        # 仅基于距离的消息传递
        dist = torch.norm(pos[edge_index[0]] - pos[edge_index[1]], dim=1).view(-1, 1)
        m_ij = self.phi_e(torch.cat([h[edge_index[0]], h[edge_index[1]], dist], dim=-1))
        agg_e = torch.zeros_like(h).index_add_(0, edge_index[0], m_ij)
        return h + self.phi_h(torch.cat([h, agg_e], dim=-1))

class EGNN(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.emb = nn.Embedding(num_atom_type, args.emb_egnn)
        self.layer = EGNNLayer(args.emb_egnn)
        self.extra_layers = nn.ModuleList([
            EGNNLayer(args.emb_egnn)
            for _ in range(max(0, getattr(args, 'egnn_layers', 1) - 1))
        ])
        self.dropout = nn.Dropout(args.dropout_egnn)
        self.pool = GraphPool(args.emb_egnn, getattr(args, 'pooling_type', 'mean'))

    def forward(self, batch_g3d):
        device = next(self.parameters()).device
        outs = []
        for g in batch_g3d:
            edge = g['edge'].to(device)
            pos = g['pos'].to(device)
            h = self.emb(g['x'][:, 0].to(device))
            h = self.dropout(self.layer(h, edge, pos))
            for layer in self.extra_layers:
                h = self.dropout(layer(h, edge, pos))
            outs.append(self.pool(h))
        return torch.stack(outs)

# --- 4. 3D 高阶几何分支 (GEGNN) ---
class GEGNNLayer(nn.Module):
    def __init__(self, dim, geom_mode='full'):
        super().__init__()
        if geom_mode not in ['full', 'no_angle', 'no_dihedral', 'none']:
            raise ValueError(f'Invalid geom_mode: {geom_mode}.')
        self.geom_mode = geom_mode
        self.phi_angle = nn.Sequential(nn.Linear(dim * 3 + 1, dim), nn.SiLU())
        self.phi_dihedral = nn.Sequential(nn.Linear(dim * 4 + 1, dim), nn.SiLU())
        self.phi_h = nn.Linear(dim * 3, dim)

    def forward(self, h, a_idx, a_val, d_idx, d_val):
        # 捕捉键角消息
        agg_a = torch.zeros_like(h)
        if self.geom_mode in ['full', 'no_dihedral'] and a_idx.shape[0] > 0:
            m_ijk = self.phi_angle(torch.cat([h[a_idx[:,0]], h[a_idx[:,1]], h[a_idx[:,2]], a_val], dim=-1))
            agg_a.index_add_(0, a_idx[:, 1], m_ijk)
        # 捕捉二面角消息
        agg_d = torch.zeros_like(h)
        if self.geom_mode in ['full', 'no_angle'] and d_idx.shape[0] > 0:
            m_ijkl = self.phi_dihedral(torch.cat([h[d_idx[:,0]], h[d_idx[:,1]], h[d_idx[:,2]], h[d_idx[:,3]], d_val], dim=-1))
            agg_d.index_add_(0, d_idx[:, 1], m_ijkl)
        return h + self.phi_h(torch.cat([h, agg_a, agg_d], dim=-1))

class GEGNN(nn.Module):
    def __init__(self, args):
        super().__init__()
        dim = getattr(args, 'emb_gegnn', args.emb_egnn)
        self.emb = nn.Embedding(num_atom_type, dim)
        self.layer = GEGNNLayer(dim, getattr(args, 'geom_mode', 'full'))
        self.extra_layers = nn.ModuleList([
            GEGNNLayer(dim, getattr(args, 'geom_mode', 'full'))
            for _ in range(max(0, getattr(args, 'gegnn_layers', 1) - 1))
        ])
        self.dropout = nn.Dropout(args.dropout_egnn)
        self.pool = GraphPool(dim, getattr(args, 'pooling_type', 'mean'))

    def forward(self, batch_g3d):
        device = next(self.parameters()).device
        outs = []
        for g in batch_g3d:
            a_idx = g['a_idx'].to(device)
            a_val = g['a_val'].to(device)
            d_idx = g['d_idx'].to(device)
            d_val = g['d_val'].to(device)
            h = self.emb(g['x'][:, 0].to(device))
            h = self.dropout(self.layer(h, a_idx, a_val, d_idx, d_val))
            for layer in self.extra_layers:
                h = self.dropout(layer(h, a_idx, a_val, d_idx, d_val))
            outs.append(self.pool(h))
        return torch.stack(outs)



# --- 5. GAT 多模态融合模块 (优化版) ---
class GATFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.W = nn.Linear(dim, dim)
        self.a = nn.Parameter(torch.zeros(2 * dim, 1))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        self.leakyrelu = nn.LeakyReLU(0.2)

    def forward(self, features):
        batch_size = features.size(0)
        num_m = features.size(1)
        h = self.W(features)
        h_i = h.repeat_interleave(num_m, dim=1)
        h_j = h.repeat(1, num_m, 1)

        # 计算注意力权重
        e = self.leakyrelu(torch.matmul(torch.cat([h_i, h_j], dim=-1), self.a).view(batch_size, num_m, num_m))
        alpha = F.softmax(e, dim=-1)

        # 【修改关键点】由 sum 改为 mean，防止多模态特征叠加导致数值爆炸
        # 这样可以将特征维持在相同的量级，有助于 Loss 的下降
        return torch.matmul(alpha, h).mean(dim=1)


class MultiHeadGATLayer(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f'linear_dim={dim} must be divisible by gat_heads={heads}.')
        self.heads = heads
        self.head_dim = dim // heads
        self.proj = nn.Linear(dim, dim, bias=False)
        self.attn_src = nn.Parameter(torch.empty(heads, self.head_dim))
        self.attn_dst = nn.Parameter(torch.empty(heads, self.head_dim))
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.leaky_relu = nn.LeakyReLU(0.2)
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)

    def forward(self, features):
        batch_size, modalities, dim = features.shape
        hidden = self.proj(features).view(
            batch_size, modalities, self.heads, self.head_dim
        ).permute(0, 2, 1, 3)
        src = torch.sum(hidden * self.attn_src[None, :, None, :], dim=-1)
        dst = torch.sum(hidden * self.attn_dst[None, :, None, :], dim=-1)
        scores = self.leaky_relu(src.unsqueeze(-1) + dst.unsqueeze(-2))
        attention = self.dropout(F.softmax(scores, dim=-1))
        fused = torch.matmul(attention, hidden).permute(0, 2, 1, 3)
        fused = fused.reshape(batch_size, modalities, dim)
        features = self.norm1(features + self.dropout(self.out_proj(fused)))
        return self.norm2(features + self.dropout(self.ffn(features)))


class MultiHeadGATFusion(nn.Module):
    def __init__(self, dim, heads, layers, dropout):
        super().__init__()
        self.layers = nn.ModuleList([
            MultiHeadGATLayer(dim, heads, dropout) for _ in range(layers)
        ])

    def forward(self, features):
        for layer in self.layers:
            features = layer(features)
        return features.mean(dim=1)


class DynamicMultiHeadGATLayer(nn.Module):
    """GATv2-style message passing on the fully connected modality graph.

    Unlike the legacy scalar ``src + dst`` score, the non-linearity is applied
    before reducing the head dimension. Consequently, neighbour rankings can
    depend on the querying modality instead of collapsing to a static ranking.
    """

    def __init__(self, dim, heads, dropout):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f'linear_dim={dim} must be divisible by gat_heads={heads}.')
        self.heads = heads
        self.head_dim = dim // heads
        self.src_proj = nn.Linear(dim, dim, bias=False)
        self.dst_proj = nn.Linear(dim, dim, bias=False)
        self.value_proj = nn.Linear(dim, dim, bias=False)
        self.attn = nn.Parameter(torch.empty(heads, self.head_dim))
        self.out_proj = nn.Linear(dim, dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.block_dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.last_attention = None
        nn.init.xavier_uniform_(self.attn)

    def _split_heads(self, features):
        batch_size, modalities, _ = features.shape
        return features.view(
            batch_size, modalities, self.heads, self.head_dim
        ).permute(0, 2, 1, 3)

    def forward(self, features):
        src = self._split_heads(self.src_proj(features))
        dst = self._split_heads(self.dst_proj(features))
        values = self._split_heads(self.value_proj(features))

        pairwise = self.leaky_relu(src.unsqueeze(3) + dst.unsqueeze(2))
        scores = torch.sum(
            pairwise * self.attn[None, :, None, None, :], dim=-1
        ) / math.sqrt(self.head_dim)
        attention = F.softmax(scores, dim=-1)
        self.last_attention = attention.detach()

        messages = torch.matmul(
            self.attention_dropout(attention), values
        ).permute(0, 2, 1, 3)
        messages = messages.reshape(features.size(0), features.size(1), -1)
        features = self.norm1(
            features + self.block_dropout(self.out_proj(messages))
        )
        return self.norm2(
            features + self.block_dropout(self.ffn(features))
        )


class DynamicMultiHeadGATFusion(nn.Module):
    """Stacked dynamic GAT layers followed by learned modality readout."""

    def __init__(self, dim, heads, layers, dropout):
        super().__init__()
        self.layers = nn.ModuleList([
            DynamicMultiHeadGATLayer(dim, heads, dropout)
            for _ in range(layers)
        ])
        self.readout_query = nn.Parameter(torch.empty(heads, dim // heads))
        self.readout_key = nn.Linear(dim, dim, bias=False)
        self.readout_value = nn.Linear(dim, dim, bias=False)
        self.readout_norm = nn.LayerNorm(dim)
        self.heads = heads
        self.head_dim = dim // heads
        self.last_readout_attention = None
        nn.init.xavier_uniform_(self.readout_query)

    def forward(self, features):
        for layer in self.layers:
            features = layer(features)

        batch_size, modalities, dim = features.shape
        keys = self.readout_key(features).view(
            batch_size, modalities, self.heads, self.head_dim
        ).permute(0, 2, 1, 3)
        values = self.readout_value(features).view(
            batch_size, modalities, self.heads, self.head_dim
        ).permute(0, 2, 1, 3)
        scores = torch.sum(
            keys * self.readout_query[None, :, None, :], dim=-1
        ) / math.sqrt(self.head_dim)
        attention = F.softmax(scores, dim=-1)
        self.last_readout_attention = attention.detach()
        fused = torch.sum(attention.unsqueeze(-1) * values, dim=2)
        fused = fused.reshape(batch_size, dim)
        return self.readout_norm(fused + features.mean(dim=1))

# --- 6. 总体整合模型 ---
class FpgnnModel(nn.Module):
    def __init__(self, is_classif, args):
        super().__init__()
        self.is_classif = is_classif
        self.modalities = parse_modalities(getattr(args, 'modalities', ','.join(MODALITY_ORDER)))
        self.fusion_type = getattr(args, 'fusion_type', 'gat')
        # Checkpoints created before fusion_variant existed must retain the
        # original parameter layout. New CLI runs explicitly receive "gatv2".
        self.fusion_variant = getattr(args, 'fusion_variant', 'legacy')
        if self.fusion_type not in ['gat', 'mean', 'concat']:
            raise ValueError(f'Invalid fusion_type: {self.fusion_type}.')
        if self.fusion_variant not in ['legacy', 'gatv2']:
            raise ValueError(f'Invalid fusion_variant: {self.fusion_variant}.')

        self.fpn = FPN(args)
        self.gcn = GCN(args)
        self.egnn = EGNN(args)   # 开题报告分支 3
        self.gegnn = GEGNN(args) # 开题报告分支 4

        # 维度对齐与层归一化
        self.modality_index = {name: idx for idx, name in enumerate(MODALITY_ORDER)}
        self.align = nn.ModuleList([
            nn.Linear(get_modality_dim(args, name), args.linear_dim)
            for name in MODALITY_ORDER
        ])
        self.ln = nn.ModuleList([nn.LayerNorm(args.linear_dim) for _ in range(4)])
        align_layers = getattr(args, 'align_layers', 1)
        self.align_extra = nn.ModuleList([
            nn.ModuleList([
                ResidualLinearBlock(args.linear_dim, args.dropout_fpn)
                for _ in range(max(0, align_layers - 1))
            ])
            for _ in MODALITY_ORDER
        ])
        self.modality_embeddings = None

        if self.fusion_type == 'gat':
            if self.fusion_variant == 'gatv2':
                self.modality_embeddings = nn.Parameter(
                    torch.empty(len(MODALITY_ORDER), args.linear_dim)
                )
                nn.init.normal_(self.modality_embeddings, std=0.02)
                self.fusion = DynamicMultiHeadGATFusion(
                    args.linear_dim,
                    args.gat_heads,
                    args.fusion_layers,
                    args.attention_dropout,
                )
            elif hasattr(args, 'gat_heads'):
                self.fusion = MultiHeadGATFusion(
                    args.linear_dim,
                    args.gat_heads,
                    args.fusion_layers,
                    args.attention_dropout,
                )
            else:
                self.fusion = GATFusion(args.linear_dim)
        else:
            self.fusion = None
        predict_input_dim = args.linear_dim * len(self.modalities) if self.fusion_type == 'concat' else args.linear_dim
        predictor_layers = getattr(args, 'predictor_layers', 2)
        predictor = [
            nn.Linear(predict_input_dim, args.linear_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(args.dropout_fpn),
        ]
        for _ in range(max(0, predictor_layers - 2)):
            predictor.extend([
                nn.Linear(args.linear_dim, args.linear_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(args.dropout_fpn),
            ])
        predictor.append(nn.Linear(args.linear_dim, args.task_num))
        self.predict_head = nn.Sequential(*predictor)
        if self.is_classif: self.sigmoid = nn.Sigmoid()

    def _align_feature(self, modality, feature):
        idx = self.modality_index[modality]
        feature = self.ln[idx](self.align[idx](feature))
        for layer in self.align_extra[idx]:
            feature = layer(feature)
        return feature

    def _fuse_features(self, features):
        stacked_features = torch.stack(features, dim=1)
        if self.fusion_type == 'gat':
            if self.modality_embeddings is not None:
                selected_indices = [
                    self.modality_index[name] for name in self.modalities
                ]
                stacked_features = stacked_features + self.modality_embeddings[
                    selected_indices
                ].unsqueeze(0)
            return self.fusion(stacked_features)
        if self.fusion_type == 'mean':
            return stacked_features.mean(dim=1)
        if self.fusion_type == 'concat':
            return stacked_features.reshape(stacked_features.size(0), -1)
        raise ValueError(f'Invalid fusion_type: {self.fusion_type}.')

    def forward(self, args, batch_features):
        device = next(self.parameters()).device
        features = []

        if 'fp' in self.modalities:
            fps = torch.stack([f['fp'] for f in batch_features]).to(device)
            features.append(self._align_feature('fp', self.fpn(fps)))

        if 'gcn' in self.modalities:
            g2ds = [f['g2d'] for f in batch_features]
            features.append(self._align_feature('gcn', self.gcn(g2ds)))

        if 'egnn' in self.modalities or 'gegnn' in self.modalities:
            g3ds = [f['g3d'] for f in batch_features]
            if 'egnn' in self.modalities:
                features.append(self._align_feature('egnn', self.egnn(g3ds)))
            if 'gegnn' in self.modalities:
                features.append(self._align_feature('gegnn', self.gegnn(g3ds)))

        z = self._fuse_features(features)
        logits = self.predict_head(z)
        return logits

def FPGNN(args):
    return FpgnnModel(args.dataset_type == 'classification', args)
