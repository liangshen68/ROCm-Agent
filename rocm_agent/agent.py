from __future__ import annotations

import importlib
import json
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from .device import ROCmDeviceInfo, export_rocm_arch_env
from .reward import RewardInput, robust_reward, summarize_speedups
from .search import UCBSearcher


@dataclass
class TrialResult:
    config_id: int
    config: int
    reward: float
    correctness_passed: bool
    eager_us: float
    compile_us: float
    candidate_us: float
    candidate_std_us: float
    speedup_vs_eager: float
    speedup_vs_compile: float


@dataclass
class AgentRunSummary:
    device: ROCmDeviceInfo
    trials: list[TrialResult]
    best_config: int
    best_config_by_reward: int
    best_reward: float


class ROCmKernelAgent:
    def __init__(
        self,
        workdir: str,
        config_ids: list[int] | None = None,
        exploration: float = 1.0,
        warmup: int = 20,
        iters: int = 60,
    ):
        self.workdir = Path(workdir).resolve()
        self.config_values = sorted(set(config_ids or [0, 1, 2]))
        self.config_space = list(self.config_values)
        self.arm_ids = list(range(len(self.config_space)))
        self.search = UCBSearcher(config_ids=self.arm_ids, exploration=exploration)
        self.warmup = warmup
        self.iters = iters
        self.device_info = export_rocm_arch_env(0)

    def _run_compile(self) -> None:
        subprocess.run(
            [sys.executable, "-m", "utils.compile"],
            cwd=self.workdir,
            check=True,
        )

    def _load_extension(self):
        import sys

        if str(self.workdir) not in sys.path:
            sys.path.insert(0, str(self.workdir))

        ext_path = self.workdir / "cuda_extension.so"
        if not ext_path.exists():
            raise RuntimeError(f"Extension not found at {ext_path}")

        for mod_name in ["cuda_extension", "model", "model_new"]:
            if mod_name in sys.modules:
                del sys.modules[mod_name]

        importlib.invalidate_caches()
        return importlib.import_module("cuda_extension")

    def _initialize_models(self, config: int):
        import sys

        if str(self.workdir) not in sys.path:
            sys.path.insert(0, str(self.workdir))

        model_mod = importlib.import_module("model")
        model_new_mod = importlib.import_module("model_new")

        init_inputs = model_mod.get_init_inputs()
        if not isinstance(init_inputs, (list, tuple)):
            init_inputs = [init_inputs]

        eager_model = model_mod.Model(*init_inputs).eval().cuda()
        extension_model = model_new_mod.ModelNew(
            *init_inputs,
            config_e2e=config,
        ).eval().cuda()
        extension_model.load_state_dict(eager_model.state_dict())
        compile_model = torch.compile(eager_model)
        return model_mod, eager_model, compile_model, extension_model

    def _build_inputs(self, model_mod, batch: int = 512, width: int = 4096):
        data = model_mod.get_inputs(batch=batch, width=width)
        if not isinstance(data, (list, tuple)):
            data = [data]
        return [item.cuda() if isinstance(item, torch.Tensor) else item for item in data]

    def _bench(self, fn) -> tuple[float, float]:
        with torch.no_grad():
            for _ in range(self.warmup):
                fn()
            torch.cuda.synchronize()

            times = []
            for _ in range(self.iters):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                fn()
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end) * 1000.0)

        return statistics.mean(times), statistics.pstdev(times)

    def _verify_correctness(self, eager_model, extension_model, inputs) -> bool:
        with torch.no_grad():
            eager_out = eager_model(*inputs)
            ext_out = extension_model(*[x.clone() if isinstance(x, torch.Tensor) else x for x in inputs])
            try:
                torch.testing.assert_close(ext_out, eager_out, atol=1e-3, rtol=1e-3)
            except AssertionError:
                return False
        return True

    def evaluate_config(self, arm_id: int) -> TrialResult:
        config = self.config_space[arm_id]
        self._load_extension()
        model_mod, eager_model, compile_model, extension_model = self._initialize_models(config=config)
        inputs = self._build_inputs(model_mod)

        correctness = self._verify_correctness(eager_model, extension_model, inputs)

        eager_us, _ = self._bench(lambda: eager_model(*inputs))
        compile_us, _ = self._bench(lambda: compile_model(*inputs))
        candidate_us, candidate_std_us = self._bench(lambda: extension_model(*inputs))

        reward = robust_reward(
            RewardInput(
                correctness_passed=correctness,
                eager_us=eager_us,
                compile_us=compile_us,
                candidate_us=candidate_us,
                candidate_std_us=candidate_std_us,
            )
        )
        speedups = summarize_speedups(eager_us=eager_us, compile_us=compile_us, candidate_us=candidate_us)

        return TrialResult(
            config_id=arm_id,
            config=config,
            reward=reward,
            correctness_passed=correctness,
            eager_us=eager_us,
            compile_us=compile_us,
            candidate_us=candidate_us,
            candidate_std_us=candidate_std_us,
            speedup_vs_eager=speedups["speedup_vs_eager"],
            speedup_vs_compile=speedups["speedup_vs_compile"],
        )

    def run(self, steps: int = 9) -> AgentRunSummary:
        self._run_compile()

        trials: list[TrialResult] = []
        for _ in range(steps):
            arm_id = self.search.select()
            result = self.evaluate_config(arm_id=arm_id)
            self.search.update(config_id=arm_id, reward=result.reward)
            trials.append(result)

        valid_trials = [trial for trial in trials if trial.correctness_passed]
        if valid_trials:
            best_latency_trial = min(valid_trials, key=lambda x: x.candidate_us)
        else:
            best_latency_trial = min(trials, key=lambda x: x.candidate_us)

        best_reward_trial = max(trials, key=lambda x: x.reward)
        best_config = best_latency_trial.config
        best_reward = best_latency_trial.reward
        best_config_by_reward_arm = self.search.best_config()
        best_config_by_reward = self.config_space[best_config_by_reward_arm]

        output = {
            "best_config": best_config,
            "best_config_arm": best_latency_trial.config_id,
            "best_reward": best_reward,
            "best_config_by_reward": best_config_by_reward,
            "best_config_by_reward_arm": best_config_by_reward_arm,
            "best_reward_value": best_reward_trial.reward,
            "device": {
                "name": self.device_info.device_name,
                "gcn_arch_name": self.device_info.gcn_arch_name,
                "total_memory_mb": self.device_info.total_memory_mb,
                "multiprocessor_count": self.device_info.multiprocessor_count,
            },
            "trials": [
                {
                    "config_id": item.config_id,
                    "config": item.config,
                    "reward": item.reward,
                    "correctness_passed": item.correctness_passed,
                    "eager_us": item.eager_us,
                    "compile_us": item.compile_us,
                    "candidate_us": item.candidate_us,
                    "candidate_std_us": item.candidate_std_us,
                    "speedup_vs_eager": item.speedup_vs_eager,
                    "speedup_vs_compile": item.speedup_vs_compile,
                }
                for item in trials
            ],
        }

        with (self.workdir / "best_config.json").open("w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)

        return AgentRunSummary(
            device=self.device_info,
            trials=trials,
            best_config=best_config,
            best_config_by_reward=best_config_by_reward,
            best_reward=best_reward,
        )
