"""Reproducible rollout records for the existing SpireNet host and trainer."""

from .contract import (
    ActionRef,
    Candidate,
    DecisionRecord,
    EnvironmentSpec,
    EpisodeResult,
    EpisodeSpec,
    Outcome,
    observation_fingerprint,
    scheduled_seed,
    verify_replay_step,
)
from .rewards import StepPenalty, add_step_penalty

__all__ = [
    "ActionRef", "Candidate", "DecisionRecord", "EnvironmentSpec", "EpisodeResult",
    "EpisodeSpec", "Outcome", "StepPenalty", "add_step_penalty", "observation_fingerprint",
    "scheduled_seed", "verify_replay_step",
]
