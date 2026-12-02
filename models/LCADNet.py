import torch
import torch.nn as nn


class LCADNet(nn.Module):
    """
    Project-compatible PyTorch rewrite of LCADNet without LazyLinear.
    Input : (B, 1, C, T)
    Output: logits, shape (B, n_classes)
    """

    def __init__(
        self,
        n_classes: int,
        n_channels: int,
        n_times: int,
        dropout: float = 0.0,
        conv1_out: int = 20,
        conv2_out: int = 10,
        conv_kernel=(3, 3),
        pool_kernel=(2, 21),
    ):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, conv1_out, kernel_size=conv_kernel, bias=True),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool_kernel),
            nn.Conv2d(conv1_out, conv2_out, kernel_size=conv_kernel, bias=True),
            nn.ReLU(inplace=True),
        )

        # compute flattened feature dim explicitly
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            feat = self.features(dummy)
            flat_dim = feat.numel()

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 50),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(50, 80),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(80, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x
