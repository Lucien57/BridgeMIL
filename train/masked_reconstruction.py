"""Masked-reconstruction pretraining followed by the BridgeMIL Stage-2 protocol."""

import torch
import torch.nn.functional as F

import bridgemil as shared
from utils.mil import BackboneEncoder, infer_embedding_dim


class ReconstructionHead(torch.nn.Module):
    def __init__(self, embedding_dim, hidden_dim, n_channels, n_times):
        super().__init__()
        self.n_channels = n_channels
        self.n_times = n_times
        self.net = torch.nn.Sequential(
            torch.nn.Linear(embedding_dim, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_dim, n_channels * n_times),
        )

    def forward(self, features):
        return self.net(features).reshape(-1, 1, self.n_channels, self.n_times)


def configure_parser(parser):
    parser.add_argument('--mask-ratio', type=float, default=0.15)
    parser.add_argument('--mask-span', type=int, default=16)
    parser.add_argument('--reconstruction-hidden-dim', type=int, default=0)


def contiguous_channel_mask(x, ratio, span):
    if not 0 < ratio < 1:
        raise ValueError('--mask-ratio must be between 0 and 1.')
    if span < 1:
        raise ValueError('--mask-span must be positive.')
    batch, _, channels, times = x.shape
    span = min(span, times)
    target = max(1, round(times * ratio))
    draws = max(1, (target + span - 1) // span)
    mask = torch.zeros_like(x, dtype=torch.bool)
    offsets = torch.arange(span, device=x.device)
    for _ in range(draws):
        starts = torch.randint(0, times - span + 1, (batch, channels), device=x.device)
        indices = (starts[..., None] + offsets).clamp_max(times - 1)
        mask[:, 0].scatter_(2, indices, True)
    return mask


def train_masked_reconstruction_stage1(
    backbone, train_loader, train_data, train_idx, args, config,
    n_channels, n_times, device, logger, fold_id,
):
    del train_data, train_idx
    encoder = BackboneEncoder(backbone, config['model']['name']).to(device)
    embedding_dim = infer_embedding_dim(
        backbone, config['model']['name'], n_channels, n_times, device
    )
    hidden_dim = (
        args.reconstruction_hidden_dim
        if args.reconstruction_hidden_dim > 0
        else min(512, 4 * embedding_dim)
    )
    decoder = ReconstructionHead(
        embedding_dim, hidden_dim, n_channels, n_times
    ).to(device)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=args.ssl_lr,
        weight_decay=config['train']['weight_decay'],
    )
    scheduler = shared.build_warmup_cosine_scheduler(
        optimizer, args.ssl_epochs, args.ssl_warmup_epochs
    )

    for epoch in range(args.ssl_epochs):
        encoder.train()
        decoder.train()
        loss_sum = 0.0
        for x, _ in train_loader:
            x = x.to(device, non_blocking=True)
            mask = contiguous_channel_mask(x, args.mask_ratio, args.mask_span)
            reconstruction = decoder(encoder(x.masked_fill(mask, 0.0)))
            loss = F.mse_loss(reconstruction[mask], x[mask])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        logger.info(
            f'Fold {fold_id} | Stage 1 Masked Reconstruction | '
            f'Epoch {epoch + 1}/{args.ssl_epochs} | '
            f'loss {loss_sum / max(len(train_loader), 1):.4f}'
        )
        scheduler.step()


shared.PIPELINE_KEY = 'masked_reconstruction'
shared.PIPELINE_DESCRIPTION = 'Masked Reconstruction'
shared.STAGE1_DESCRIPTION = 'masked reconstruction'
shared.train_stage1 = train_masked_reconstruction_stage1
shared.configure_parser = configure_parser


if __name__ == '__main__':
    shared.main()
