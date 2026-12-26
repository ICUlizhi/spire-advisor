from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from .contract import DecisionRecord, EpisodeSpec, canonicalize_display_record, display_only_var_ids
from .storage import TrajectoryArchive


def compare_prefix(
    left_spec: EpisodeSpec, left: Sequence[DecisionRecord],
    right_spec: EpisodeSpec, right: Sequence[DecisionRecord], *,
    tolerance: float = 1e-6, require_close_outputs: bool = False,
    display_ids: Sequence[int] = (),
) -> dict[str, Any]:
    left_identity = left_spec.to_dict()
    right_identity = right_spec.to_dict()
    left_penalty = left_identity.pop("step_penalty")
    right_penalty = right_identity.pop("step_penalty")
    if left_identity != right_identity:
        raise ValueError("ablation episodes differ in environment, seed or policy identity")
    max_probability_delta = 0.0
    max_logp_delta = 0.0
    max_value_delta = 0.0
    max_entropy_delta = 0.0
    for index, (old, new) in enumerate(zip(left, right)):
        if canonicalize_display_record(old, display_ids).observation_sha256 != \
                canonicalize_display_record(new, display_ids).observation_sha256 or \
                old.action_index != new.action_index or old.policy_version != new.policy_version or \
                old.skill_id != new.skill_id:
            raise ValueError(f"ablation policy diverged at decision {index}")
        if len(old.candidates) != len(new.candidates):
            raise ValueError(f"ablation legal action count diverged at decision {index}")
        for a, b in zip(old.candidates, new.candidates):
            if a.action != b.action:
                raise ValueError(f"ablation legal actions diverged at decision {index}")
            delta = abs(a.probability - b.probability)
            max_probability_delta = max(max_probability_delta, delta)
            if require_close_outputs and not math.isclose(a.probability, b.probability,
                                                           rel_tol=tolerance, abs_tol=tolerance):
                raise ValueError(f"ablation action distribution diverged at decision {index}")
        for name in ("logp", "value", "entropy"):
            delta = abs(getattr(old, name) - getattr(new, name))
            if name == "logp":
                max_logp_delta = max(max_logp_delta, delta)
            elif name == "value":
                max_value_delta = max(max_value_delta, delta)
            else:
                max_entropy_delta = max(max_entropy_delta, delta)
            if require_close_outputs and not math.isclose(getattr(old, name), getattr(new, name),
                                                           rel_tol=tolerance, abs_tol=tolerance):
                raise ValueError(f"ablation {name} diverged at decision {index}")
    return {
        "seed": left_spec.seed, "experiment": left_spec.experiment,
        "left_step_penalty": left_penalty, "right_step_penalty": right_penalty,
        "identical_prefix": True, "common_decisions": min(len(left), len(right)),
        "left_decisions": len(left), "right_decisions": len(right),
        "float_tolerance": tolerance, "require_close_outputs": require_close_outputs,
        "max_probability_delta": max_probability_delta, "max_logp_delta": max_logp_delta,
        "max_value_delta": max_value_delta, "max_entropy_delta": max_entropy_delta,
        "note": "Public-state/action prefix is matched; model output deltas are reported separately, not as win-rate evidence.",
    }


def compare_first_training_episode(left_root: Path, right_root: Path) -> dict[str, Any]:
    def read(root: Path) -> tuple[EpisodeSpec, list[DecisionRecord]]:
        manifest = json.loads((root / "trajectories" / "manifest.json").read_text(encoding="utf-8"))
        episode_ids = list(manifest["episodes"])
        if len(episode_ids) != 1:
            raise ValueError(f"expected one completed training episode in {root}, got {len(episode_ids)}")
        spec, records, _ = TrajectoryArchive(root / "trajectories").read(episode_ids[0])
        return spec, records

    left_spec, left = read(left_root)
    right_spec, right = read(right_root)
    display_ids = ()
    vocab_path = left_root / "vocab" / "vocab.json"
    if vocab_path.is_file():
        from spire.vocab import Vocab

        display_ids = display_only_var_ids(Vocab.load(vocab_path))
    return compare_prefix(left_spec, left, right_spec, right, display_ids=display_ids)
