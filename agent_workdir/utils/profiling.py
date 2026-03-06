#!/usr/bin/env python3

from __future__ import annotations

import argparse
import statistics
from typing import Callable

import torch

from model import Model, get_init_inputs, get_inputs
from model_new import ModelNew


def transform_tensors(tensors, fn):
    if isinstance(tensors, torch.Tensor):
        return fn(tensors)
    if isinstance(tensors, (list, tuple)):
        return [transform_tensors(x, fn) for x in tensors]
    if isinstance(tensors, dict):
        return {key: transform_tensors(value, fn) for key, value in tensors.items()}
    return tensors


def initialize_models(
    config_e2e: int,
):
    init_inputs = get_init_inputs()
    if not isinstance(init_inputs, (list, tuple)):
        init_inputs = [init_inputs]

    eager_model = Model(*init_inputs).eval().cuda()
    opt_model = ModelNew(
        *init_inputs,
        config_e2e=config_e2e,
    ).eval().cuda()
    opt_model.load_state_dict(eager_model.state_dict())
    compile_model = torch.compile(eager_model)
    return eager_model, compile_model, opt_model


def build_inputs(batch: int, width: int):
    inputs = get_inputs(batch=batch, width=width)
    if not isinstance(inputs, (list, tuple)):
        inputs = [inputs]
    inputs = transform_tensors(inputs, lambda x: x.cuda())
    return inputs


def benchmark_us(fn: Callable[[], None], warmup: int, iters: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)

    return statistics.mean(times), statistics.pstdev(times)


def main():
    parser = argparse.ArgumentParser(description="Profile eager / compile / extension")
    parser.add_argument("--config-e2e", type=int, default=0)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    eager_model, compile_model, opt_model = initialize_models(
        config_e2e=args.config_e2e,
    )
    inputs = build_inputs(batch=args.batch, width=args.width)

    with torch.no_grad():
        eager_mean, eager_std = benchmark_us(
            lambda: eager_model(*inputs), args.warmup, args.iters
        )
        compile_mean, compile_std = benchmark_us(
            lambda: compile_model(*inputs), args.warmup, args.iters
        )
        opt_mean, opt_std = benchmark_us(
            lambda: opt_model(*inputs), args.warmup, args.iters
        )

    print(
        "Torch Eager: {:.3f}us (std {:.3f}), Torch Compile: {:.3f}us (std {:.3f}), "
        "ROCm Extension: {:.3f}us (std {:.3f})".format(
            eager_mean,
            eager_std,
            compile_mean,
            compile_std,
            opt_mean,
            opt_std,
        )
    )


if __name__ == "__main__":
    main()
