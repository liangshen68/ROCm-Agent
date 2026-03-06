import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, alpha: float, beta: float, gamma: float) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, a, b, c, d, e):
        x = self.alpha * a + b
        x = F.relu(x)
        y = torch.sigmoid(self.beta * x + c) * d
        z = torch.clamp(y + self.gamma * e, -1.0, 1.0)
        return z


def get_inputs(batch: int = 512, width: int = 4096):
    a = torch.randn(batch, width)
    b = torch.randn(batch, width)
    c = torch.randn(batch, width)
    d = torch.randn(batch, width)
    e = torch.randn(batch, width)
    return [a, b, c, d, e]


def get_init_inputs():
    return [2.0, 1.5, 0.25]
