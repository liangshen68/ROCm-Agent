#!/usr/bin/env python3

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
import torch.utils.cpp_extension as cpp_ext


def find_sources() -> list[str]:
    root = Path(".")
    kernels_dir = Path("kernels")
    allowed_kernel_stems = {"fused_e2e_pipeline", "fused_e2e_pipeline_binding"}

    root_sources = [str(path) for path in root.glob("*.cu")] + [
        str(path) for path in root.glob("*.cpp") if not path.name.endswith("_hip.cpp")
    ]
    kernel_sources = []
    if kernels_dir.is_dir():
        kernel_sources = [
            str(path)
            for path in kernels_dir.glob("*.cu")
            if path.stem in allowed_kernel_stems
        ] + [
            str(path)
            for path in kernels_dir.glob("*.cpp")
            if not path.name.endswith("_hip.cpp") and path.stem in allowed_kernel_stems
        ]

    return sorted(set(root_sources + kernel_sources))


def detect_rocm_arch() -> str | None:
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(0)
    return getattr(props, "gcnArchName", None)


def compile_extension(verbose: bool = False) -> int:
    build_dir = Path("build/rocm_compile")
    output_so = Path("cuda_extension.so")
    sources = find_sources()

    if not sources:
        print("Error: no source files found")
        return 1

    rocm_arch = detect_rocm_arch()
    if rocm_arch:
        import os
        os.environ["PYTORCH_ROCM_ARCH"] = rocm_arch
        print(f"Detected ROCm arch: {rocm_arch}")

    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    if output_so.exists():
        output_so.unlink()

    print(f"Compiling {len(sources)} files: {', '.join(sources)}")

    try:
        cpp_ext.load(
            name="cuda_extension",
            sources=sources,
            build_directory=str(build_dir),
            verbose=verbose,
            with_cuda=True,
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=["-O3"],
        )
    except Exception as exc:
        print("Compilation failed")
        print(exc)
        return 1

    built = build_dir / "cuda_extension.so"
    if not built.exists():
        print("Compilation finished but module was not found")
        return 1

    shutil.copy2(built, output_so)
    print(f"Compile success: {output_so}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile ROCm extension")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    return compile_extension(verbose=args.verbose)


if __name__ == "__main__":
    sys.exit(main())
