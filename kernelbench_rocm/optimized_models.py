from __future__ import annotations

import torch
import torch.nn as nn

from .kb_rocm_extension import get_extension_module


class KBOptL1P5(nn.Module):
    """KernelBench L1-5 Matrix scalar multiplication."""

    def __init__(self, config: int = 0) -> None:
        super().__init__()
        self.config = config
        self.ext = get_extension_module()

    def forward(self, A: torch.Tensor, s: float) -> torch.Tensor:
        return self.ext.scale_forward(A, float(s), self.config)


class KBOptL1P19(nn.Module):
    """KernelBench L1-19 ReLU."""

    def __init__(self, config: int = 0) -> None:
        super().__init__()
        self.config = config
        self.ext = get_extension_module()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ext.relu_forward(x, self.config)


class KBOptL2P9(nn.Module):
    """KernelBench L2-9 Matmul -> subtract -> multiply -> ReLU."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        subtract_value: float,
        multiply_value: float,
        config: int = 0,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value
        self.config = config
        self.ext = get_extension_module()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.linear(x)
        return self.ext.affine_relu_forward(
            y,
            float(self.subtract_value),
            float(self.multiply_value),
            self.config,
        )


class KBOptL2P14(nn.Module):
    """
    KernelBench L2-14 Gemm -> Divide -> Sum -> Scaling.

    Algebraic simplification:
    sum_j ((x @ W^T)_ij / 2) * sf
    = (x @ sum_rows(W)^T) * (sf/2)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        scaling_factor: float,
        config: int = 0,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.scaling_factor = scaling_factor
        self.config = config
        self.ext = get_extension_module()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight_sum = self.weight.sum(dim=0)  # [input_size]
        y = torch.matmul(x, weight_sum.unsqueeze(1))  # [batch, 1]
        return self.ext.scale_forward(y, float(self.scaling_factor * 0.5), self.config)


class KBOptL2P40(nn.Module):
    """
    KernelBench L2-40 Matmul -> scale -> residual add.

    Simplification:
    x = matmul(x)
    x*sf + x = x*(1+sf)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        scaling_factor: float,
        config: int = 0,
    ) -> None:
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor
        self.config = config
        self.ext = get_extension_module()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.matmul(x)
        return self.ext.scale_forward(y, float(1.0 + self.scaling_factor), self.config)


class KBOptL2P76(nn.Module):
    """KernelBench L2-76 Gemm -> Add -> ReLU with fused add+relu."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias_shape: tuple[int, ...],
        config: int = 0,
    ) -> None:
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.config = config
        self.ext = get_extension_module()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.gemm(x)
        return self.ext.add_relu_forward(y, self.bias, self.config)


class KBOptL2P12(nn.Module):
    """KernelBench L2-12 Gemm -> Multiply -> LeakyReLU with fused epilogue."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        multiplier: float,
        negative_slope: float,
        config: int = 0,
    ) -> None:
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = multiplier
        self.negative_slope = negative_slope
        self.config = config
        self.ext = get_extension_module()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.gemm(x)
        return self.ext.affine_leaky_relu_forward(
            y,
            0.0,
            float(self.multiplier),
            float(self.negative_slope),
            self.config,
        )


class KBOptL2P63(nn.Module):
    """KernelBench L2-63 Gemm -> ReLU -> Divide with fused epilogue."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        divisor: float,
        config: int = 0,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.divisor = divisor
        self.config = config
        self.ext = get_extension_module()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.linear(x)
        return self.ext.relu_divide_forward(y, float(self.divisor), self.config)


class KBOptL2P68(nn.Module):
    """KernelBench L2-68 Matmul -> Min(constant) -> Subtract(constant), fused."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        constant: float,
        config: int = 0,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.constant = nn.Parameter(torch.tensor(constant))
        self.config = config
        self.ext = get_extension_module()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.linear(x)
        return self.ext.clamp_sub_forward(y, self.constant, self.config)


class KBOptL2P70(nn.Module):
    """KernelBench L2-70 Gemm -> Sigmoid -> Scale -> ResidualAdd, fused."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        scaling_factor: float,
        config: int = 0,
    ) -> None:
        super().__init__()
        self.gemm = nn.Linear(input_size, hidden_size)
        self.scaling_factor = scaling_factor
        self.config = config
        self.ext = get_extension_module()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.gemm(x)
        return self.ext.sigmoid_scale_residual_forward(y, float(self.scaling_factor), self.config)


OPTIMIZED_MODEL_REGISTRY = {
    (1, 5): KBOptL1P5,
    (1, 19): KBOptL1P19,
    (2, 12): KBOptL2P12,
    (2, 9): KBOptL2P9,
    (2, 14): KBOptL2P14,
    (2, 40): KBOptL2P40,
    (2, 63): KBOptL2P63,
    (2, 68): KBOptL2P68,
    (2, 70): KBOptL2P70,
    (2, 76): KBOptL2P76,
}
