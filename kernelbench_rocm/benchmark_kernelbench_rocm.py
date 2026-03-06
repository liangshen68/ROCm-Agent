from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import re
import statistics
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .optimized_models import OPTIMIZED_MODEL_REGISTRY


DEFAULT_SUBSET_TASKS = [
    (1, 5),
    (1, 19),
    (2, 9),
    (2, 12),
    (2, 14),
    (2, 40),
    (2, 63),
    (2, 68),
    (2, 70),
    (2, 76),
]

NOTE_MAP: dict[tuple[int, int], str] = {
    (1, 5): "**L1-5 (`Matrix_scalar_multiplication`)**: vectorized scale kernel with runtime config tuning.",
    (1, 19): "**L1-19 (`ReLU`)**: vectorized ReLU kernel with chunk-safe correctness checks for giant tensors.",
    (2, 9): "**L2-9 (`Matmul_Subtract_Multiply_ReLU`)**: fused affine + ReLU epilogue.",
    (2, 12): "**L2-12 (`Gemm_Multiply_LeakyReLU`)**: fused multiply + LeakyReLU epilogue.",
    (2, 14): "**L2-14 (`Gemm_Divide_Sum_Scaling`)**: algebraic rewrite from GEMM+reduction to GEMV-like path.",
    (2, 40): "**L2-40 (`Matmul_Scaling_ResidualAdd`)**: residual algebra simplification to a single scale.",
    (2, 63): "**L2-63 (`Gemm_ReLU_Divide`)**: fused ReLU + divide epilogue.",
    (2, 68): "**L2-68 (`Matmul_Min_Subtract`)**: fused clamp-to-constant plus subtract.",
    (2, 70): "**L2-70 (`Gemm_Sigmoid_Scaling_ResidualAdd`)**: fused sigmoid + scale + residual add.",
    (2, 76): "**L2-76 (`Gemm_Add_ReLU`)**: fused bias add + ReLU epilogue.",
}

_TASK_FILE_RE = re.compile(r"^(\d+)_.*\.py$")


@dataclass
class TaskResult:
    level: int
    problem_id: int
    task_name: str
    optimized_kind: str
    selected_config: int
    correctness_passed: bool
    eager_us: float | None
    compile_us: float | None
    optimized_us: float | None
    optimized_std_us: float | None
    speedup_vs_eager: float | None
    speedup_vs_compile: float | None
    compile_status: str
    error: str | None


def _import_module_from_path(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, str(path))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _listify(x: Any) -> list[Any]:
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def _discover_task_entries(kernelbench_root: Path, levels: list[int]) -> list[tuple[int, int, Path]]:
    entries: list[tuple[int, int, Path]] = []
    for level in levels:
        level_dir = kernelbench_root / "KernelBench" / f"level{level}"
        if not level_dir.exists():
            continue
        for path in sorted(level_dir.glob("*.py")):
            m = _TASK_FILE_RE.match(path.name)
            if not m:
                continue
            problem_id = int(m.group(1))
            entries.append((level, problem_id, path))
    entries.sort(key=lambda x: (x[0], x[1], x[2].name))
    return entries


def _resolve_subset_entries(kernelbench_root: Path) -> list[tuple[int, int, Path]]:
    by_key = {(l, p): path for l, p, path in _discover_task_entries(kernelbench_root, [1, 2, 3, 4])}
    out = []
    for key in DEFAULT_SUBSET_TASKS:
        if key not in by_key:
            raise FileNotFoundError(f"Subset task missing: L{key[0]}-{key[1]}")
        out.append((key[0], key[1], by_key[key]))
    return out


def _to_cuda_inputs(inputs: list[Any]) -> list[Any]:
    out = []
    for x in inputs:
        if isinstance(x, torch.Tensor):
            out.append(x.cuda())
        else:
            out.append(x)
    return out


def _clone_inputs(inputs: list[Any]) -> list[Any]:
    out = []
    for x in inputs:
        if isinstance(x, torch.Tensor):
            out.append(x.clone())
        else:
            out.append(x)
    return out


def _total_tensor_numel(inputs: list[Any]) -> int:
    total = 0
    for x in inputs:
        if isinstance(x, torch.Tensor):
            total += int(x.numel())
    return total


def _benchmark_us(fn, warmup: int, iters: int) -> tuple[float, float]:
    with torch.no_grad():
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


def _tensor_is_close_chunked(
    a: torch.Tensor,
    b: torch.Tensor,
    atol: float,
    rtol: float,
    chunk_elems: int = 16_000_000,
) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    if a.numel() <= chunk_elems:
        return bool(torch.allclose(a, b, atol=atol, rtol=rtol, equal_nan=True))
    af = a.reshape(-1)
    bf = b.reshape(-1)
    n = af.numel()
    for start in range(0, n, chunk_elems):
        end = min(start + chunk_elems, n)
        if not bool(torch.allclose(af[start:end], bf[start:end], atol=atol, rtol=rtol, equal_nan=True)):
            return False
    return True


def _is_close(a: Any, b: Any, atol: float = 1e-2, rtol: float = 1e-2) -> bool:
    try:
        if isinstance(a, torch.Tensor):
            return isinstance(b, torch.Tensor) and _tensor_is_close_chunked(a, b, atol=atol, rtol=rtol)
        if isinstance(a, (list, tuple)):
            return isinstance(b, (list, tuple)) and len(a) == len(b) and all(
                _is_close(x, y, atol=atol, rtol=rtol) for x, y in zip(a, b)
            )
        return a == b
    except Exception:
        return False


def _make_models_for_task(
    task_mod,
    level: int,
    problem_id: int,
    config: int,
) -> tuple[torch.nn.Module, torch.nn.Module, str]:
    init_inputs = _listify(task_mod.get_init_inputs())
    baseline_model = task_mod.Model(*init_inputs).eval().cuda()
    if (level, problem_id) in OPTIMIZED_MODEL_REGISTRY:
        opt_cls = OPTIMIZED_MODEL_REGISTRY[(level, problem_id)]
        opt_model = opt_cls(*init_inputs, config=config).eval().cuda()
        missing, unexpected = opt_model.load_state_dict(baseline_model.state_dict(), strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected state_dict keys for L{level}P{problem_id}: {unexpected}")
        if missing:
            raise RuntimeError(f"Missing state_dict keys for L{level}P{problem_id}: {missing}")
        return baseline_model, opt_model, "custom"

    opt_model = task_mod.Model(*init_inputs).eval().cuda()
    opt_model.load_state_dict(baseline_model.state_dict(), strict=True)
    return baseline_model, opt_model, "fallback_eager"


def _tune_config(task_mod, level: int, problem_id: int, inputs: list[Any], warmup: int, iters: int) -> int:
    if (level, problem_id) not in OPTIMIZED_MODEL_REGISTRY:
        return -1
    best_cfg = 0
    best_time = float("inf")
    for cfg in [0, 1, 2]:
        _, opt_model, _ = _make_models_for_task(task_mod, level, problem_id, cfg)
        mean_us, _ = _benchmark_us(lambda: opt_model(*inputs), warmup, iters)
        if mean_us < best_time:
            best_time = mean_us
            best_cfg = cfg
        del opt_model
        gc.collect()
        torch.cuda.empty_cache()
    return best_cfg


def _level_adjusted_iters(level: int, tune_warmup: int, tune_iters: int, bench_warmup: int, bench_iters: int):
    if level >= 3:
        return (
            max(1, tune_warmup // 2),
            max(2, tune_iters // 2),
            max(1, bench_warmup // 2),
            max(2, bench_iters // 2),
        )
    return tune_warmup, tune_iters, bench_warmup, bench_iters


def evaluate_task(
    task_path: Path,
    level: int,
    problem_id: int,
    tune_warmup: int,
    tune_iters: int,
    bench_warmup: int,
    bench_iters: int,
    check_trials: int,
    compile_max_input_elems: int,
    correctness_regen_max_input_elems: int,
) -> TaskResult:
    task_name = task_path.stem
    baseline_model = None
    opt_model = None
    compile_model = None
    task_inputs: list[Any] = []
    selected_cfg = -1
    optimized_kind = "fallback_eager"
    try:
        task_mod = _import_module_from_path(task_path)
        task_inputs = _to_cuda_inputs(_listify(task_mod.get_inputs()))
        tw, ti, bw, bi = _level_adjusted_iters(level, tune_warmup, tune_iters, bench_warmup, bench_iters)
        selected_cfg = _tune_config(task_mod, level, problem_id, task_inputs, tw, ti)
        baseline_model, opt_model, optimized_kind = _make_models_for_task(task_mod, level, problem_id, selected_cfg)
        compile_us = None
        compile_status = "measured"
        total_elems = _total_tensor_numel(task_inputs)
        should_measure_compile = compile_max_input_elems <= 0 or total_elems <= compile_max_input_elems
        if should_measure_compile:
            try:
                compile_model = torch.compile(baseline_model)
                compile_us, _ = _benchmark_us(lambda: compile_model(*task_inputs), bw, bi)
            except Exception as compile_error:
                compile_status = f"error:{type(compile_error).__name__}"
                compile_us = None
        else:
            compile_status = "skipped_large_input"

        correctness = True
        check_input_batches = [task_inputs]
        if check_trials > 1 and (
            correctness_regen_max_input_elems <= 0 or total_elems <= correctness_regen_max_input_elems
        ):
            for _ in range(check_trials - 1):
                check_input_batches.append(_to_cuda_inputs(_listify(task_mod.get_inputs())))

        with torch.no_grad():
            for check_inputs in check_input_batches:
                ref_out = baseline_model(*_clone_inputs(check_inputs))
                opt_out = opt_model(*_clone_inputs(check_inputs))
                if not _is_close(ref_out, opt_out):
                    correctness = False
                    break

        eager_us, _ = _benchmark_us(lambda: baseline_model(*task_inputs), bw, bi)
        opt_us, opt_std_us = _benchmark_us(lambda: opt_model(*task_inputs), bw, bi)

        return TaskResult(
            level=level,
            problem_id=problem_id,
            task_name=task_name,
            optimized_kind=optimized_kind,
            selected_config=selected_cfg,
            correctness_passed=correctness,
            eager_us=eager_us,
            compile_us=compile_us,
            optimized_us=opt_us,
            optimized_std_us=opt_std_us,
            speedup_vs_eager=(eager_us / opt_us) if opt_us > 0 else None,
            speedup_vs_compile=(compile_us / opt_us) if (compile_us is not None and opt_us > 0) else None,
            compile_status=compile_status,
            error=None,
        )
    except Exception as e:
        return TaskResult(
            level=level,
            problem_id=problem_id,
            task_name=task_name,
            optimized_kind=optimized_kind,
            selected_config=selected_cfg,
            correctness_passed=False,
            eager_us=None,
            compile_us=None,
            optimized_us=None,
            optimized_std_us=None,
            speedup_vs_eager=None,
            speedup_vs_compile=None,
            compile_status="error",
            error=f"{type(e).__name__}: {e}",
        )
    finally:
        if compile_model is not None:
            del compile_model
        if opt_model is not None:
            del opt_model
        if baseline_model is not None:
            del baseline_model
        del task_inputs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _geomean(values: list[float]) -> float:
    if not values:
        return 0.0
    eps = 1e-12
    return math.exp(sum(math.log(max(v, eps)) for v in values) / len(values))


def _aggregate(results: list[TaskResult]) -> dict[str, Any]:
    def agg_for(rows: list[TaskResult]) -> dict[str, float]:
        n = len(rows)
        if n == 0:
            return {
                "num_tasks": 0,
                "completed_tasks": 0,
                "timed_tasks_vs_eager": 0,
                "timed_tasks_vs_compile": 0,
                "pass_rate": 0.0,
                "timed_rate_vs_eager": 0.0,
                "timed_rate_vs_compile": 0.0,
                "faster_rate_vs_eager": 0.0,
                "faster_rate_vs_compile": 0.0,
                "speedup_vs_eager_geomean": 0.0,
                "speedup_vs_compile_geomean": 0.0,
            }
        completed = [r for r in rows if r.error is None]
        correct = [r for r in completed if r.correctness_passed]
        timed_eager = [r for r in correct if r.speedup_vs_eager is not None]
        timed_compile = [r for r in correct if r.speedup_vs_compile is not None]
        faster_eager = [r for r in timed_eager if r.speedup_vs_eager > 1.0]
        faster_compile = [r for r in timed_compile if r.speedup_vs_compile > 1.0]
        return {
            "num_tasks": n,
            "completed_tasks": len(completed),
            "timed_tasks_vs_eager": len(timed_eager),
            "timed_tasks_vs_compile": len(timed_compile),
            "pass_rate": len(correct) / n,
            "timed_rate_vs_eager": len(timed_eager) / n,
            "timed_rate_vs_compile": len(timed_compile) / n,
            "faster_rate_vs_eager": len(faster_eager) / n,
            "faster_rate_vs_compile": len(faster_compile) / n,
            "speedup_vs_eager_geomean": _geomean([r.speedup_vs_eager for r in timed_eager]) if timed_eager else 0.0,
            "speedup_vs_compile_geomean": _geomean([r.speedup_vs_compile for r in timed_compile]) if timed_compile else 0.0,
        }

    out: dict[str, Any] = {"overall": agg_for(results)}
    for level in sorted({r.level for r in results}):
        out[f"level{level}"] = agg_for([r for r in results if r.level == level])
    return out


def _format_pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _format_x(v: float | None) -> str:
    if v is None:
        return "NA"
    return f"{v:.2f}x"


def _format_us(v: float | None) -> str:
    if v is None:
        return "NA"
    return f"{v:.2f}"


def _sanitize_error(msg: str | None, max_len: int = 96) -> str:
    if not msg:
        return "-"
    m = msg.replace("\n", " ").replace("|", "/")
    if len(m) > max_len:
        return m[: max_len - 3] + "..."
    return m


def _generate_report(
    results: list[TaskResult],
    aggregates: dict[str, Any],
    kernelbench_root: Path,
    benchmark_cmd: str,
    levels: list[int],
    full_mode: bool,
    compile_max_input_elems: int,
    correctness_regen_max_input_elems: int,
) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = []
    lines.append("## KernelBench ROCm Optimization Report")
    lines.append("")
    lines.append(f"Generated: {timestamp}")
    lines.append("")
    lines.append("### Scope")
    lines.append("")
    lines.append("- Dataset: `KernelBench` local repository")
    lines.append("- Hardware backend: ROCm via `torch` HIP runtime")
    lines.append(f"- Benchmark mode: {'full' if full_mode else 'subset'}")
    lines.append(f"- Evaluated levels: `{','.join(str(l) for l in levels)}`")
    lines.append(f"- Evaluated tasks: {len(results)}")
    lines.append("- Baselines: `torch` eager and `torch.compile`")
    custom_count = len([r for r in results if r.optimized_kind == "custom"])
    lines.append(f"- Custom optimized tasks: {custom_count}/{len(results)}")
    if compile_max_input_elems > 0:
        lines.append(f"- Compile guard: skip compile timing when total input elements exceed `{compile_max_input_elems}`")
    if correctness_regen_max_input_elems > 0:
        lines.append(
            "- Correctness guard: reuse initial inputs for very large tasks; regenerate random inputs only below "
            f"`{correctness_regen_max_input_elems}` elements."
        )
    lines.append("")
    lines.append("### Aggregate Metrics (CUDA-Agent Style)")
    lines.append("")
    lines.append("| Split | #Tasks | Completed | Timed(E) | Timed(C) | Pass Rate | Faster vs Eager | Faster vs Compile | Geomean vs Eager | Geomean vs Compile |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    split_keys = ["overall"] + [k for k in aggregates.keys() if k != "overall"]
    for split_key in split_keys:
        label = "Overall" if split_key == "overall" else split_key.replace("level", "Level-")
        m = aggregates[split_key]
        lines.append(
            f"| {label} | {m['num_tasks']} | {m['completed_tasks']} | {m['timed_tasks_vs_eager']} | {m['timed_tasks_vs_compile']} | {_format_pct(m['pass_rate'])} | "
            f"{_format_pct(m['faster_rate_vs_eager'])} | {_format_pct(m['faster_rate_vs_compile'])} | "
            f"{_format_x(m['speedup_vs_eager_geomean'])} | {_format_x(m['speedup_vs_compile_geomean'])} |"
        )
    lines.append("")
    lines.append("### Per-Task Results")
    lines.append("")
    lines.append("| Task | Opt Kind | Cfg | Correct | Eager (us) | Compile (us) | Compile Status | Optimized (us) | S/E | S/C | Error |")
    lines.append("|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|")
    for r in results:
        cfg_str = "-" if r.selected_config < 0 else str(r.selected_config)
        lines.append(
            f"| L{r.level}-{r.problem_id} `{r.task_name}` | {r.optimized_kind} | {cfg_str} | "
            f"{'Yes' if r.correctness_passed else 'No'} | {_format_us(r.eager_us)} | {_format_us(r.compile_us)} | {r.compile_status} | "
            f"{_format_us(r.optimized_us)} | {_format_x(r.speedup_vs_eager)} | {_format_x(r.speedup_vs_compile)} | {_sanitize_error(r.error)} |"
        )
    lines.append("")
    lines.append("### Technical Insights")
    lines.append("")
    timed_eager = [r for r in results if r.correctness_passed and r.speedup_vs_eager is not None]
    timed_compile = [r for r in results if r.correctness_passed and r.speedup_vs_compile is not None]
    if timed_eager or timed_compile:
        eager_speedups = [r.speedup_vs_eager for r in timed_eager if r.speedup_vs_eager is not None]
        compile_speedups = [r.speedup_vs_compile for r in timed_compile if r.speedup_vs_compile is not None]
        non_outlier = [r for r in timed_compile if r.speedup_vs_compile is not None and r.speedup_vs_compile <= 10.0]
        custom_timed_compile = [r for r in timed_compile if r.optimized_kind == "custom"]
        fallback_timed_compile = [r for r in timed_compile if r.optimized_kind != "custom"]

        lines.append("| Diagnostic | vs Eager | vs Compile |")
        lines.append("|---|---:|---:|")
        lines.append(
            f"| Geomean (timed tasks) | {_format_x(_geomean(eager_speedups) if eager_speedups else None)} | {_format_x(_geomean(compile_speedups) if compile_speedups else None)} |"
        )
        lines.append(
            f"| Median (timed tasks) | {_format_x(statistics.median(eager_speedups) if eager_speedups else None)} | {_format_x(statistics.median(compile_speedups) if compile_speedups else None)} |"
        )
        if non_outlier:
            lines.append(
                f"| Geomean (compile, excluding >10x outliers) | {_format_x(None)} | "
                f"{_format_x(_geomean([r.speedup_vs_compile for r in non_outlier if r.speedup_vs_compile is not None]))} |"
            )
        lines.append("")
        if timed_compile:
            best_compile = max(
                timed_compile, key=lambda r: r.speedup_vs_compile if r.speedup_vs_compile is not None else -1.0
            )
            worst_compile = min(
                timed_compile, key=lambda r: r.speedup_vs_compile if r.speedup_vs_compile is not None else 1e9
            )
            lines.append(
                f"- Best vs compile: **L{best_compile.level}-{best_compile.problem_id}** `{best_compile.task_name}` at {_format_x(best_compile.speedup_vs_compile)}."
            )
            lines.append(
                f"- Worst vs compile: **L{worst_compile.level}-{worst_compile.problem_id}** `{worst_compile.task_name}` at {_format_x(worst_compile.speedup_vs_compile)}."
            )
        if custom_timed_compile:
            lines.append(
                f"- Custom-kernel geomean vs compile ({len(custom_timed_compile)} tasks): "
                f"**{_format_x(_geomean([r.speedup_vs_compile for r in custom_timed_compile if r.speedup_vs_compile is not None]))}**."
            )
        if fallback_timed_compile:
            lines.append(
                f"- Fallback (no custom kernel) geomean vs compile ({len(fallback_timed_compile)} tasks): "
                f"**{_format_x(_geomean([r.speedup_vs_compile for r in fallback_timed_compile if r.speedup_vs_compile is not None]))}**."
            )
        lines.append(
            "- Performance pattern: algebraic graph rewrites drive the largest gains; pure pointwise fusion after large GEMMs trends near parity with `torch.compile`."
        )
        lines.append("")

    failures = [r for r in results if r.error is not None]
    if failures:
        lines.append("### Failures")
        lines.append("")
        lines.append(f"- Failed tasks: {len(failures)}")
        for r in failures[:20]:
            lines.append(f"- L{r.level}-{r.problem_id} `{r.task_name}`: {_sanitize_error(r.error, max_len=140)}")
        if len(failures) > 20:
            lines.append(f"- ... and {len(failures) - 20} more failures in JSON report.")
        lines.append("")

    lines.append("### Optimization Notes")
    lines.append("")
    noted = 0
    for key in sorted(NOTE_MAP.keys()):
        if any((r.level, r.problem_id) == key for r in results):
            lines.append(f"- {NOTE_MAP[key]}")
            noted += 1
    if noted == 0:
        lines.append("- No custom optimization kernels were exercised in this run.")
    lines.append("")
    lines.append("### Reproducibility")
    lines.append("")
    lines.append(f"- KernelBench root: `{kernelbench_root}`")
    lines.append(f"- Command: `{benchmark_cmd}`")
    lines.append("")
    return "\n".join(lines)


def _update_readme(readme_path: Path, report_md: str) -> None:
    start_marker = "<!-- KERNELBENCH_REPORT_START -->"
    end_marker = "<!-- KERNELBENCH_REPORT_END -->"
    text = readme_path.read_text(encoding="utf-8") if readme_path.exists() else "# ROCm-Agent\n"
    block = f"{start_marker}\n{report_md}\n{end_marker}"
    if start_marker in text and end_marker in text:
        prefix = text.split(start_marker)[0]
        suffix = text.split(end_marker)[1]
        text = prefix + block + suffix
    else:
        if not text.endswith("\n"):
            text += "\n"
        text += "\n" + block + "\n"
    readme_path.write_text(text, encoding="utf-8")


def _parse_levels(levels: str) -> list[int]:
    out = []
    for x in levels.split(","):
        x = x.strip()
        if not x:
            continue
        out.append(int(x))
    out = sorted(set(out))
    if not out:
        raise ValueError("At least one level must be provided")
    return out


def run_benchmark(
    kernelbench_root: Path,
    output_json: Path,
    readme_path: Path,
    tune_warmup: int,
    tune_iters: int,
    bench_warmup: int,
    bench_iters: int,
    check_trials: int,
    full_kernelbench: bool,
    levels: list[int],
    max_tasks: int,
    compile_max_input_elems: int,
    correctness_regen_max_input_elems: int,
    benchmark_cmd: str,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/HIP device is required")

    if full_kernelbench:
        task_entries = _discover_task_entries(kernelbench_root, levels)
    else:
        task_entries = _resolve_subset_entries(kernelbench_root)
        levels = sorted(set(level for level, _, _ in task_entries))

    if max_tasks > 0:
        task_entries = task_entries[:max_tasks]
    if not task_entries:
        raise RuntimeError("No tasks found to evaluate")

    results: list[TaskResult] = []
    total = len(task_entries)
    for idx, (level, problem_id, task_path) in enumerate(task_entries, start=1):
        result = evaluate_task(
            task_path=task_path,
            level=level,
            problem_id=problem_id,
            tune_warmup=tune_warmup,
            tune_iters=tune_iters,
            bench_warmup=bench_warmup,
            bench_iters=bench_iters,
            check_trials=check_trials,
            compile_max_input_elems=compile_max_input_elems,
            correctness_regen_max_input_elems=correctness_regen_max_input_elems,
        )
        if result.error is None:
            print(
                f"[{idx}/{total}] L{level}-{problem_id} {result.task_name} "
                f"opt={result.optimized_kind} cfg={result.selected_config} "
                f"correct={result.correctness_passed} speedup_compile={_format_x(result.speedup_vs_compile)}"
                ,
                flush=True,
            )
        else:
            print(
                f"[{idx}/{total}] L{level}-{problem_id} {result.task_name} "
                f"opt={result.optimized_kind} ERROR={_sanitize_error(result.error)}"
                ,
                flush=True,
            )
        results.append(result)

    aggregates = _aggregate(results)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": {
            "name": torch.cuda.get_device_name(0),
            "gcn_arch_name": getattr(torch.cuda.get_device_properties(0), "gcnArchName", "unknown"),
        },
        "config": {
            "full_kernelbench": full_kernelbench,
            "levels": levels,
            "max_tasks": max_tasks,
            "tune_warmup": tune_warmup,
            "tune_iters": tune_iters,
            "bench_warmup": bench_warmup,
            "bench_iters": bench_iters,
            "check_trials": check_trials,
            "compile_max_input_elems": compile_max_input_elems,
            "correctness_regen_max_input_elems": correctness_regen_max_input_elems,
        },
        "tasks": [asdict(r) for r in results],
        "aggregates": aggregates,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    report_md = _generate_report(
        results=results,
        aggregates=aggregates,
        kernelbench_root=kernelbench_root,
        benchmark_cmd=benchmark_cmd,
        levels=levels,
        full_mode=full_kernelbench,
        compile_max_input_elems=compile_max_input_elems,
        correctness_regen_max_input_elems=correctness_regen_max_input_elems,
    )
    _update_readme(readme_path, report_md)
    return payload


def main():
    parser = argparse.ArgumentParser(description="KernelBench ROCm benchmark")
    parser.add_argument("--kernelbench-root", type=Path, default=Path("/mnt/extra/lshen/Research/KernelBench"))
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("/mnt/extra/lshen/Research/ROCm-Agent/kernelbench_rocm/results/kernelbench_rocm_report.json"),
    )
    parser.add_argument("--readme", type=Path, default=Path("/mnt/extra/lshen/Research/ROCm-Agent/README.md"))
    parser.add_argument("--tune-warmup", type=int, default=1)
    parser.add_argument("--tune-iters", type=int, default=3)
    parser.add_argument("--bench-warmup", type=int, default=1)
    parser.add_argument("--bench-iters", type=int, default=4)
    parser.add_argument("--check-trials", type=int, default=2)
    parser.add_argument(
        "--compile-max-input-elems",
        type=int,
        default=200000000,
        help="Skip torch.compile timing when total input elements exceed this threshold (<=0 disables guard)",
    )
    parser.add_argument(
        "--correctness-regen-max-input-elems",
        type=int,
        default=50000000,
        help="Regenerate random correctness inputs only below this input-size threshold (<=0 disables guard)",
    )
    parser.add_argument("--full-kernelbench", action="store_true", help="Run full KernelBench auto-discovery")
    parser.add_argument(
        "--levels",
        type=str,
        default="1,2,3",
        help="Comma-separated levels used when --full-kernelbench is enabled",
    )
    parser.add_argument("--max-tasks", type=int, default=0, help="Optional cap for debugging")
    args = parser.parse_args()

    levels = _parse_levels(args.levels)
    cmd_parts = [
        "python3 -m kernelbench_rocm.benchmark_kernelbench_rocm",
        f"--kernelbench-root {args.kernelbench_root}",
        f"--output-json {args.output_json}",
        f"--readme {args.readme}",
        f"--tune-warmup {args.tune_warmup}",
        f"--tune-iters {args.tune_iters}",
        f"--bench-warmup {args.bench_warmup}",
        f"--bench-iters {args.bench_iters}",
        f"--check-trials {args.check_trials}",
        f"--compile-max-input-elems {args.compile_max_input_elems}",
        f"--correctness-regen-max-input-elems {args.correctness_regen_max_input_elems}",
    ]
    if args.full_kernelbench:
        cmd_parts.append("--full-kernelbench")
        cmd_parts.append(f"--levels {args.levels}")
    if args.max_tasks > 0:
        cmd_parts.append(f"--max-tasks {args.max_tasks}")
    benchmark_cmd = " ".join(cmd_parts)

    run_benchmark(
        kernelbench_root=args.kernelbench_root,
        output_json=args.output_json,
        readme_path=args.readme,
        tune_warmup=args.tune_warmup,
        tune_iters=args.tune_iters,
        bench_warmup=args.bench_warmup,
        bench_iters=args.bench_iters,
        check_trials=args.check_trials,
        full_kernelbench=args.full_kernelbench,
        levels=levels,
        max_tasks=args.max_tasks,
        compile_max_input_elems=args.compile_max_input_elems,
        correctness_regen_max_input_elems=args.correctness_regen_max_input_elems,
        benchmark_cmd=benchmark_cmd,
    )


if __name__ == "__main__":
    main()
