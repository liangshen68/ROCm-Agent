import torch
import torch.nn as nn

import cuda_extension


class ModelNew(nn.Module):
    def __init__(
        self,
        alpha: float,
        beta: float,
        gamma: float,
        config_e2e: int = 0,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.config_e2e = config_e2e

    def forward(self, a, b, c, d, e):
        return cuda_extension.fused_e2e_forward(
            a,
            b,
            c,
            d,
            e,
            self.alpha,
            self.beta,
            self.gamma,
            self.config_e2e,
        )
