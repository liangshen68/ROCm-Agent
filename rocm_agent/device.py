from __future__ import annotations

import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ROCmDeviceInfo:
    device_index: int
    device_name: str
    gcn_arch_name: str
    total_memory_mb: int
    multiprocessor_count: int


def get_rocm_device_info(device_index: int = 0) -> ROCmDeviceInfo:
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm/CUDA device is not available in torch.cuda")

    props = torch.cuda.get_device_properties(device_index)
    gcn_arch_name = getattr(props, "gcnArchName", "unknown")
    total_memory_mb = int(props.total_memory / (1024 * 1024))

    return ROCmDeviceInfo(
        device_index=device_index,
        device_name=props.name,
        gcn_arch_name=gcn_arch_name,
        total_memory_mb=total_memory_mb,
        multiprocessor_count=props.multi_processor_count,
    )


def export_rocm_arch_env(device_index: int = 0) -> ROCmDeviceInfo:
    info = get_rocm_device_info(device_index=device_index)
    if info.gcn_arch_name != "unknown":
        os.environ["PYTORCH_ROCM_ARCH"] = info.gcn_arch_name
    return info

