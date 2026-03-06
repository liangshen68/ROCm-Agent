#!/usr/bin/env python3

from __future__ import annotations

import argparse
from contextlib import contextmanager

import torch
import torch.nn.functional as F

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


def check_equal(actual, expected):
    assert type(actual) == type(expected), f"Type mismatch: {type(actual)} vs {type(expected)}"
    if isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for x, y in zip(actual, expected):
            check_equal(x, y)
    elif isinstance(actual, dict):
        for key, value in expected.items():
            assert key in actual
            check_equal(actual[key], value)
    elif isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
    else:
        assert actual == expected


@contextmanager
def block_torch_functional(excludes: set[str] | None = None):
    if excludes is None:
        excludes = set()

    originals = {}
    for name in dir(F):
        attr = getattr(F, name)
        if callable(attr) and not name.startswith("_") and name not in excludes:
            originals[name] = attr

            def wrapper(*args, __name=name, **kwargs):
                raise RuntimeError(f"torch.nn.functional.{__name} is forbidden")

            setattr(F, name, wrapper)

    try:
        yield
    finally:
        for name, attr in originals.items():
            setattr(F, name, attr)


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
    return eager_model, opt_model


def build_inputs(batch: int, width: int):
    baseline_inputs = get_inputs(batch=batch, width=width)
    if not isinstance(baseline_inputs, (list, tuple)):
        baseline_inputs = [baseline_inputs]

    baseline_inputs = transform_tensors(baseline_inputs, lambda x: x.cuda())
    extension_inputs = transform_tensors(baseline_inputs, lambda x: x.clone())
    return baseline_inputs, extension_inputs


def main():
    parser = argparse.ArgumentParser(description="Verify ROCm extension correctness")
    parser.add_argument("--config-e2e", type=int, default=0)
    parser.add_argument("--checks", type=int, default=5)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--width", type=int, default=4096)
    args = parser.parse_args()

    eager_model, opt_model = initialize_models(
        config_e2e=args.config_e2e,
    )

    with torch.no_grad():
        for i in range(args.checks):
            eager_inputs, extension_inputs = build_inputs(batch=args.batch, width=args.width)
            eager_output = eager_model(*eager_inputs)
            with block_torch_functional(excludes={"relu"}):
                extension_output = opt_model(*extension_inputs)
            check_equal(extension_output, eager_output)
            print(f"[PASS] check {i + 1}/{args.checks}")

    torch.cuda.synchronize()
    print("[PASS] verify success")


if __name__ == "__main__":
    main()
