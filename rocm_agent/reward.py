from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardInput:
    correctness_passed: bool
    eager_us: float
    compile_us: float
    candidate_us: float
    candidate_std_us: float


def _speedup_ratio(baseline_us: float, candidate_us: float) -> float:
    return baseline_us / candidate_us


def robust_reward(inp: RewardInput) -> float:
    if not inp.correctness_passed:
        return -1.0

    improve_vs_eager = (inp.eager_us - inp.candidate_us) / max(inp.eager_us, 1e-12)
    improve_vs_compile = (inp.compile_us - inp.candidate_us) / max(inp.compile_us, 1e-12)

    if improve_vs_eager > 0.05 and improve_vs_compile > 0.05:
        base = 3.0
    elif improve_vs_eager > 0.05:
        base = 2.0
    else:
        base = 1.0

    jitter_penalty = min(0.5, inp.candidate_std_us / max(inp.candidate_us, 1e-12))
    return base - jitter_penalty


def summarize_speedups(eager_us: float, compile_us: float, candidate_us: float) -> dict[str, float]:
    return {
        "speedup_vs_eager": _speedup_ratio(eager_us, candidate_us),
        "speedup_vs_compile": _speedup_ratio(compile_us, candidate_us),
    }

