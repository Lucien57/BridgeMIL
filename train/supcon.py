"""SupCon pretraining followed by the BridgeMIL Stage-2 protocol."""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

import bridgemil as shared
from utils.mil import BackboneEncoder, infer_embedding_dim


class SupConAugmentor:
    def __init__(self, methods='jitter,scaling,time_shift', probability=0.5,
                 noise_std=0.05, scale_min=0.8, scale_max=1.2,
                 shift_ratio=0.05):
        self.methods = [item.strip() for item in methods.split(',') if item.strip()]
        self.probability = probability
        self.noise_std = noise_std
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.shift_ratio = shift_ratio

    def __call__(self, x):
        output = x.clone()
        for method in self.methods:
            if torch.rand((), device=output.device).item() > self.probability:
                continue
            if method == 'jitter':
                scale = output.std(dim=-1, keepdim=True).clamp_min(1e-6)
                output = output + torch.randn_like(output) * scale * self.noise_std
            elif method == 'scaling':
                factor = torch.empty(
                    output.size(0), 1, 1, 1, device=output.device, dtype=output.dtype
                ).uniform_(self.scale_min, self.scale_max)
                output = output * factor
            elif method == 'time_shift':
                max_shift = max(1, int(output.size(-1) * self.shift_ratio))
                shifts = torch.randint(
                    -max_shift, max_shift + 1, (output.size(0),), device=output.device
                )
                output = torch.stack([
                    torch.roll(sample, shifts=int(shift), dims=-1)
                    for sample, shift in zip(output, shifts)
                ])
            else:
                raise ValueError(f'Unknown SupCon augmentation {method!r}.')
        return output


def configure_parser(parser):
    parser.add_argument('--supcon-temperature', type=float, default=0.07)
    parser.add_argument('--ssl-aug', default='jitter,scaling,time_shift')
    parser.add_argument('--ssl-aug-probability', type=float, default=0.5)
    parser.add_argument('--ssl-noise-std', type=float, default=0.05)
    parser.add_argument('--ssl-scale-min', type=float, default=0.8)
    parser.add_argument('--ssl-scale-max', type=float, default=1.2)
    parser.add_argument('--ssl-shift-ratio', type=float, default=0.05)


def supervised_contrastive_loss(features, labels, temperature=0.07):
    batch_size, views, _ = features.shape
    features = F.normalize(features, dim=-1).reshape(batch_size * views, -1)
    labels = labels.repeat_interleave(views)
    logits = features @ features.T / temperature
    self_mask = torch.eye(logits.size(0), dtype=torch.bool, device=logits.device)
    positives = labels[:, None].eq(labels[None, :]) & ~self_mask
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    log_prob = logits - torch.logsumexp(
        logits.masked_fill(self_mask, float('-inf')), dim=1, keepdim=True
    )
    positive_count = positives.sum(dim=1)
    valid = positive_count > 0
    return -(
        log_prob.masked_fill(~positives, 0).sum(dim=1)[valid] / positive_count[valid]
    ).mean()


def balanced_loader(loader):
    labels = loader.dataset.tensors[1]
    counts = torch.bincount(labels)
    weights = counts.clamp_min(1).reciprocal().float()[labels]
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    return DataLoader(
        loader.dataset,
        batch_size=loader.batch_size,
        sampler=sampler,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
        persistent_workers=loader.num_workers > 0,
    )


def train_supcon_stage1(backbone, train_loader, train_data, train_idx, args, config,
                        n_channels, n_times, device, logger, fold_id):
    del train_data, train_idx
    encoder = BackboneEncoder(backbone, config['model']['name']).to(device)
    embedding_dim = infer_embedding_dim(
        backbone, config['model']['name'], n_channels, n_times, device
    )
    projector = shared.ProjectionHead(
        embedding_dim, args.ssl_hidden_dim, args.ssl_proj_dim
    ).to(device)
    augment = SupConAugmentor(
        methods=args.ssl_aug,
        probability=args.ssl_aug_probability,
        noise_std=args.ssl_noise_std,
        scale_min=args.ssl_scale_min,
        scale_max=args.ssl_scale_max,
        shift_ratio=args.ssl_shift_ratio,
    )
    loader = balanced_loader(train_loader)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(projector.parameters()),
        lr=args.ssl_lr,
        weight_decay=config['train']['weight_decay'],
    )
    scheduler = shared.build_warmup_cosine_scheduler(
        optimizer, args.ssl_epochs, args.ssl_warmup_epochs
    )

    for epoch in range(args.ssl_epochs):
        encoder.train()
        projector.train()
        loss_sum = 0.0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            first = projector(encoder(augment(x)))
            second = projector(encoder(augment(x)))
            loss = supervised_contrastive_loss(
                torch.stack((first, second), dim=1), y, args.supcon_temperature
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        logger.info(
            f'Fold {fold_id} | Stage 1 SupCon | Epoch {epoch + 1}/{args.ssl_epochs} | '
            f'loss {loss_sum / max(len(loader), 1):.4f}'
        )
        scheduler.step()


shared.PIPELINE_KEY = 'supcon'
shared.PIPELINE_DESCRIPTION = 'SupCon'
shared.STAGE1_DESCRIPTION = 'supervised contrastive learning with inherited instance labels'
shared.train_stage1 = train_supcon_stage1
shared.configure_parser = configure_parser


if __name__ == '__main__':
    shared.main()
