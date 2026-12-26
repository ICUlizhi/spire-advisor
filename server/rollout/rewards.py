from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class StepPenalty:
    value: float = -0.0001

    def __post_init__(self) -> None:
        if not math.isfinite(self.value) or self.value > 0:
            raise ValueError("step penalty must be finite and non-positive; use 0 for its ablation")

    def for_decisions(self, count: int) -> float:
        if count < 0:
            raise ValueError("decision count cannot be negative")
        return self.value * count

    def apply(self, rewards: Sequence[float], decision_mask: Sequence[bool] | None = None) -> tuple[float, ...]:
        if decision_mask is None:
            decision_mask = (True,) * len(rewards)
        if len(rewards) != len(decision_mask):
            raise ValueError("one reward and one decision flag per transition are required")
        return tuple(float(r) + (self.value if decision else 0.0)
                     for r, decision in zip(rewards, decision_mask))


def add_step_penalty(targets: Any, penalty: StepPenalty = StepPenalty()) -> Any:
    """Add one team penalty per policy transition to spire.rewards.EpisodeTargets.

    The upstream trainer's R_PROG critic component must also include components64["step"].
    This wrapper does not silently alter that separate grouping function.
    """
    if getattr(targets.outcome, "dropped", False):
        raise ValueError("aborted and overflow episodes are not training rewards")
    if "step" in targets.components64:
        raise ValueError("step penalty has already been applied")
    rewards = targets.rewards
    step64 = np.full(rewards.shape, penalty.value, dtype=np.float64)
    step = step64.astype(rewards.dtype)
    components = {name: values.copy() for name, values in targets.components.items()}
    components64 = {name: values.copy() for name, values in targets.components64.items()}
    components["step"] = step
    components64["step"] = step64
    return replace(
        targets, rewards=rewards + step, components=components, components64=components64,
    )
