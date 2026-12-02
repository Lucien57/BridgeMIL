"""Convolutional Transformer backbone for EEG classification."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.backends import cudnn
from einops import rearrange
from einops.layers.torch import Rearrange, Reduce

cudnn.benchmark = False
cudnn.deterministic = True


class PatchEmbedding(nn.Module):
    def __init__(self, chn=22, emb_size=40, dropout=0.5):
        super().__init__()

        self.shallownet = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.Conv2d(40, 40, (chn, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.AvgPool2d((1, 75), (1, 15)),
            nn.Dropout(dropout),
        )

        self.projection = nn.Sequential(
            nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)),
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.shallownet(x)
        x = self.projection(x)
        return x

    @staticmethod
    def output_tokens(n_times: int) -> int:
        """Return the temporal token count produced by ``shallownet``.

        The temporal Conv2d uses kernel 25 with no padding, followed by an
        AvgPool2d with kernel 75 and stride 15. Keeping this calculation beside
        the layers prevents the classifier width from being created lazily on
        the first forward pass.
        """
        conv_times = int(n_times) - 25 + 1
        tokens = (conv_times - 75) // 15 + 1
        if tokens <= 0:
            raise ValueError(
                f'Conformer requires at least 99 time points, got {n_times}.'
            )
        return tokens


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)
        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys)
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy.mask_fill(~mask, fill_value)

        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum('bhal, bhlv -> bhav ', att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.projection(out)
        return out


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x


class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )



class TransformerEncoderBlock(nn.Sequential):
    def __init__(self,
                 emb_size,
                 drop_p,
                 forward_drop_p,
                 num_heads=10,
                 forward_expansion=4):
        super().__init__(
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttention(emb_size, num_heads, drop_p),
                nn.Dropout(drop_p)
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(
                    emb_size, expansion=forward_expansion, drop_p=forward_drop_p),
                nn.Dropout(drop_p)
            )
            ))


class TransformerEncoder(nn.Sequential):
    def __init__(self, depth, emb_size, drop_p, forward_drop_p, num_heads=10):
        super().__init__(*[TransformerEncoderBlock(emb_size, drop_p=drop_p, forward_drop_p=forward_drop_p, num_heads=num_heads, forward_expansion=4) for _ in range(depth)])


class ClassificationHead(nn.Sequential):
    def __init__(self, args, emb_size, n_classes, dropout, in_features):
        super().__init__()

        self.clshead = nn.Sequential(
            Reduce('b n e -> b e', reduction='mean'),
            nn.LayerNorm(emb_size),
            nn.Linear(emb_size, n_classes)
        )
        
        self.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 32),
            nn.ELU(),
            nn.Dropout(0.25),
            nn.Linear(32, n_classes)
        )

    def forward(self, x):
        x = x.contiguous().view(x.size(0), -1)
        out = self.fc(x)
        return out


class Conformer(nn.Sequential):
    def __init__(self, args, emb_size=40, depth=6, chn=-1, n_classes=2,
                 n_times=1000, num_heads=10, dropout=0.5, drop_p=0.5,
                 forward_drop_p=0.5, **kwargs):
        n_tokens = PatchEmbedding.output_tokens(n_times)
        super().__init__(

            PatchEmbedding(chn, emb_size, dropout),
            TransformerEncoder(depth, emb_size, drop_p, forward_drop_p, num_heads),
            ClassificationHead(args, emb_size, n_classes, dropout, n_tokens * emb_size)
        )
