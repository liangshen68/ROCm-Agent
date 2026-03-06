from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class UCBArmState:
    config_id: int
    pulls: int = 0
    cumulative_reward: float = 0.0
    best_reward: float = float("-inf")

    @property
    def mean_reward(self) -> float:
        if self.pulls == 0:
            return 0.0
        return self.cumulative_reward / self.pulls


@dataclass
class UCBSearcher:
    config_ids: list[int]
    exploration: float = 1.0
    arms: dict[int, UCBArmState] = field(init=False)
    total_pulls: int = 0

    def __post_init__(self) -> None:
        self.arms = {config_id: UCBArmState(config_id=config_id) for config_id in self.config_ids}

    def select(self) -> int:
        for config_id, arm in self.arms.items():
            if arm.pulls == 0:
                return config_id

        best_score = float("-inf")
        best_config = self.config_ids[0]
        for config_id in self.config_ids:
            arm = self.arms[config_id]
            bonus = self.exploration * math.sqrt(
                math.log(max(self.total_pulls, 1)) / arm.pulls
            )
            score = arm.mean_reward + bonus
            if score > best_score:
                best_score = score
                best_config = config_id
        return best_config

    def update(self, config_id: int, reward: float) -> None:
        arm = self.arms[config_id]
        arm.pulls += 1
        arm.cumulative_reward += reward
        arm.best_reward = max(arm.best_reward, reward)
        self.total_pulls += 1

    def best_config(self) -> int:
        best = max(self.arms.values(), key=lambda x: x.mean_reward if x.pulls > 0 else float("-inf"))
        return best.config_id

