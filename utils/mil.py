import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


MIL_METHODS = ['additive', 'attention', 'millet', 'timemil']



def masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor]):
    if mask is None:
        return x.mean(dim=1)
    weight = mask.float().unsqueeze(-1)
    denom = weight.sum(dim=1).clamp_min(1.0)
    return (x * weight).sum(dim=1) / denom


class SinusoidalPositionEncoding(nn.Module):
    def forward(self, x: torch.Tensor):
        # x: [B, T, D]
        T, D = x.size(1), x.size(2)
        pe = x.new_zeros(T, D)
        pos = torch.arange(T, device=x.device, dtype=x.dtype).unsqueeze(1)
        div = torch.exp(torch.arange(0, D, 2, device=x.device, dtype=x.dtype) * (-math.log(10000.0) / D))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return x + pe.unsqueeze(0)


class BasePooling(nn.Module):
    def __init__(self, emb_dim: int, n_class: int, attn_dim: int = 8):
        super().__init__()
        self.pos = SinusoidalPositionEncoding()
        self.dropout = nn.Dropout(0.1)
        self.emb_dim = emb_dim
        self.n_class = n_class
        self.attn_head = nn.Sequential(
            nn.Linear(emb_dim, attn_dim),
            nn.Tanh(),
            nn.Linear(attn_dim, 1),
            nn.Sigmoid(),
        )
        self.classifier = nn.Linear(emb_dim, n_class)

    def prepare(self, embeddings: torch.Tensor):
        return self.dropout(self.pos(embeddings))


class AttentionPooling(BasePooling):
    def forward(self, embeddings: torch.Tensor, mask: Optional[torch.Tensor] = None):
        embeddings = self.prepare(embeddings)
        attn = self.attn_head(embeddings)
        if mask is not None:
            attn = attn * mask.float().unsqueeze(-1)
        bag_embedding = masked_mean(attn * embeddings, mask)
        return {
            'bag_logits': self.classifier(bag_embedding),
            'attention': attn.squeeze(-1),
        }


class AdditivePooling(BasePooling):
    def forward(self, embeddings: torch.Tensor, mask: Optional[torch.Tensor] = None):
        embeddings = self.prepare(embeddings)
        attn = self.attn_head(embeddings)
        if mask is not None:
            attn = attn * mask.float().unsqueeze(-1)
        weighted_embeddings = attn * embeddings
        instance_logits = self.classifier(weighted_embeddings)
        return {
            'bag_logits': masked_mean(instance_logits, mask),
            'instance_logits': instance_logits,
            'attention': attn.squeeze(-1),
        }


class MILLETPooling(BasePooling):
    def forward(self, embeddings: torch.Tensor, mask: Optional[torch.Tensor] = None):
        embeddings = self.prepare(embeddings)
        attn = self.attn_head(embeddings)
        if mask is not None:
            attn = attn * mask.float().unsqueeze(-1)
        instance_logits = self.classifier(embeddings)
        weighted_instance_logits = attn * instance_logits
        return {
            'bag_logits': masked_mean(weighted_instance_logits, mask),
            'instance_logits': instance_logits,
            'weighted_instance_logits': weighted_instance_logits,
            'attention': attn.squeeze(-1),
        }


def _choose_num_heads(dim: int, max_heads: int = 8) -> int:
    for h in range(min(max_heads, dim), 0, -1):
        if dim % h == 0:
            return h
    return 1


class LearnableWaveletPositionEncoding(nn.Module):
    """Input-conditioned learnable wavelet positional encoding.

    This follows the useful part of the TimeMIL WPE idea but keeps it self-contained
    for this project: no external NystromAttention dependency and no hard-coded
    `.cuda()` calls. The convolution is depth-wise over the embedding dimension.
    """

    def __init__(self, dim: int, n_wavelets: int = 3, kernel_size: int = 19, dropout: float = 0.1):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError('kernel_size must be odd for same-length wavelet encoding.')
        self.dim = dim
        self.n_wavelets = n_wavelets
        self.kernel_size = kernel_size
        self.log_scale = nn.Parameter(torch.zeros(n_wavelets, dim))
        self.shift = nn.Parameter(torch.zeros(n_wavelets, dim))
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def _mexican_hat_kernel(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        # [K]
        t = torch.linspace(
            -(self.kernel_size - 1) / 2,
            (self.kernel_size - 1) / 2,
            self.kernel_size,
            device=device,
            dtype=dtype,
        )
        # [W, D, K]
        t = t.view(1, 1, -1)
        scale = F.softplus(self.log_scale).to(dtype=dtype, device=device).unsqueeze(-1) + 1e-4
        shift = self.shift.to(dtype=dtype, device=device).unsqueeze(-1)
        u = (t - shift) / scale
        c = 2.0 / (math.sqrt(3.0) * math.pi ** 0.25)
        kernel = c * (1.0 - u.pow(2)) * torch.exp(-0.5 * u.pow(2)) / torch.sqrt(scale)
        return kernel

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B, N, D], without cls token.
        B, N, D = x.shape
        if N <= 1:
            return x
        x_t = x.transpose(1, 2)  # [B, D, N]
        if mask is not None:
            x_t = x_t * mask.to(dtype=x.dtype, device=x.device).unsqueeze(1)

        kernels = self._mexican_hat_kernel(x.dtype, x.device)  # [W, D, K]
        pos = x_t.new_zeros(x_t.shape)
        for w in range(self.n_wavelets):
            # conv1d weight: [D, 1, K], groups=D
            pos = pos + F.conv1d(x_t, kernels[w].unsqueeze(1), padding=self.kernel_size // 2, groups=D)
        pos = pos.transpose(1, 2)  # [B, N, D]
        return x + self.dropout(self.proj(pos))


class TimeMILTransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        hidden = max(dim, int(dim * mlp_ratio))
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None):
        h = self.norm1(x)
        attn_out, _ = self.attn(
            h,
            h,
            h,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class TimeMILPooling(nn.Module):
    """TimeMIL-style time-aware MIL pooling for subject-level EEG bags.

    Time-aware transformer pooling over a sequence of EEG-window embeddings.
    """

    def __init__(
        self,
        emb_dim: int,
        n_class: int,
        model_dim: Optional[int] = None,
        depth: int = 2,
        heads: Optional[int] = None,
        dropout: float = 0.1,
        n_wavelets: int = 3,
    ):
        super().__init__()
        if model_dim is None:
                model_dim = emb_dim if emb_dim <= 512 else 512
        self.emb_dim = emb_dim
        self.model_dim = model_dim
        self.input_proj = nn.Identity() if emb_dim == model_dim else nn.Linear(emb_dim, model_dim)
        heads = _choose_num_heads(model_dim) if heads is None else heads
        self.cls_token = nn.Parameter(torch.zeros(1, 1, model_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.wpe_layers = nn.ModuleList([
            LearnableWaveletPositionEncoding(model_dim, n_wavelets=n_wavelets, dropout=dropout)
            for _ in range(depth)
        ])
        self.blocks = nn.ModuleList([
            TimeMILTransformerBlock(model_dim, heads=heads, dropout=dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(model_dim)
        self.classifier = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim, n_class),
        )

    def forward(self, embeddings: torch.Tensor, mask: Optional[torch.Tensor] = None):
        B, N, _ = embeddings.shape
        if mask is None:
            mask = torch.ones(B, N, dtype=torch.bool, device=embeddings.device)
        else:
            mask = mask.to(device=embeddings.device, dtype=torch.bool)

        x_inst = self.input_proj(embeddings)
        x_inst = x_inst * mask.to(dtype=x_inst.dtype).unsqueeze(-1)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x_inst], dim=1)

        key_padding_mask = torch.cat(
            [torch.zeros(B, 1, dtype=torch.bool, device=embeddings.device), ~mask],
            dim=1,
        )

        for wpe, block in zip(self.wpe_layers, self.blocks):
            inst = wpe(x[:, 1:], mask)
            x = torch.cat([x[:, :1], inst], dim=1)
            x = block(x, key_padding_mask=key_padding_mask)

        cls_out = self.norm(x[:, 0])
        logits = self.classifier(cls_out)

        return {
            'bag_logits': logits,
            'bag_embedding': cls_out,
            'attention': None,
        }



class BackboneEncoder(nn.Module):
    def __init__(self, backbone: nn.Module, model_name: str):
        super().__init__()
        self.backbone = backbone
        self.model_name = model_name

    def forward(self, x: torch.Tensor):
        if self.model_name == 'EEGNet':
            x = self.backbone.block1(x)
            x = self.backbone.block2(x)
            return x.reshape(x.size(0), -1)

        if self.model_name == 'Conformer':
            x = self.backbone[0](x)
            x = self.backbone[1](x)
            return x.contiguous().view(x.size(0), -1)

        if self.model_name == 'MTDNet':
            x = x.squeeze(1)
            B, _, signal_len = x.shape
            x = self.backbone.multiscaleFE(x)
            x, _ = self.backbone.lstm(x.view(B, signal_len // 10, -1).contiguous())
            x = self.backbone.time_norm(x[:, -1, :])
            return x

        if self.model_name == 'DSAINet':
            fmap = self.backbone.patch(x)
            a0 = fmap.squeeze(2).transpose(1, 2)
            a0 = self.backbone.proj(a0)
            a0 = a0 * math.sqrt(self.backbone.emb_size)
            a0 = self.backbone.pos(a0)
            z0 = a0.transpose(1, 2)
            a1 = self.backbone.branch1(z0).transpose(1, 2)
            a2 = self.backbone.branch2(z0).transpose(1, 2)
            if self.backbone.big_residual:
                a1 = a1 + self.backbone.alpha1 * a0
                a2 = a2 + self.backbone.alpha2 * a0
            for idx in range(self.backbone.attn_depth):
                a1 = self.backbone.self_1[idx](a1)
                a2 = self.backbone.self_2[idx](a2)
                a1, a2 = self.backbone.cross[idx](a1, a2)
            stacked = torch.stack([a1, a2], dim=1)
            weight = torch.softmax(self.backbone.token_attn(stacked).squeeze(-1), dim=2)
            pooled = (stacked * weight.unsqueeze(-1)).sum(dim=2)
            return pooled.reshape(x.shape[0], -1)

        if self.model_name == 'LCADNet':
            x = self.backbone.features(x)
            return x.reshape(x.size(0), -1)

        raise ValueError(f'Unsupported model: {self.model_name}')


@torch.no_grad()
def infer_embedding_dim(backbone: nn.Module, model_name: str, n_channels: int, n_times: int, device):
    encoder = BackboneEncoder(backbone, model_name).to(device)
    dummy = torch.zeros(2, 1, n_channels, n_times, device=device)
    feat = encoder(dummy)
    return int(feat.shape[1])


class SubjectMILModel(nn.Module):
    def __init__(self, backbone: nn.Module, model_name: str, pooling_name: str, n_class: int, n_channels: int, n_times: int, device):
        super().__init__()
        if pooling_name not in MIL_METHODS:
            raise ValueError(f'Unknown MIL method: {pooling_name}')
        self.encoder = BackboneEncoder(backbone, model_name)
        emb_dim = infer_embedding_dim(backbone, model_name, n_channels, n_times, device)
        if pooling_name == 'attention':
            self.pooling = AttentionPooling(emb_dim, n_class)
        elif pooling_name == 'additive':
            self.pooling = AdditivePooling(emb_dim, n_class)
        elif pooling_name == 'millet':
            self.pooling = MILLETPooling(emb_dim, n_class)
        elif pooling_name == 'timemil':
            self.pooling = TimeMILPooling(emb_dim, n_class)
        else:
            raise ValueError(f'Unknown MIL method: {pooling_name}')
        self.embedding_dim = emb_dim

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        B, N = x.shape[:2]
        flat_x = x.reshape(B * N, *x.shape[2:])
        if mask is None:
            embeddings = self.encoder(flat_x).reshape(B, N, self.embedding_dim)
        else:
            flat_mask = mask.reshape(-1)
            flat_embeddings = flat_x.new_zeros((B * N, self.embedding_dim))
            if flat_mask.any():
                flat_embeddings[flat_mask] = self.encoder(flat_x[flat_mask])
            embeddings = flat_embeddings.reshape(B, N, self.embedding_dim)
        return self.pooling(embeddings, mask)
