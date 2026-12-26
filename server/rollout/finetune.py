from __future__ import annotations

import hashlib
import importlib
import json
import shutil
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .conditioning import sample_legal_mask
from .contract import EpisodeResult, EpisodeSpec, Outcome
from .policy import LocalPolicy, PolicyPoint, PolicyPool
from .runner import TrainingStack
from .storage import atomic_write


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if hasattr(value, "item"):
        return _plain(value.item())
    return str(value)


def build_segments(
    stack: TrainingStack, points: Sequence[PolicyPoint], facts: Sequence[Any],
    terminal_facts: Any, spec: EpisodeSpec, policy_version: int, *,
    seed_index: int = -1, result: EpisodeResult | None = None,
) -> list[Any]:
    if not points or len(points) != len(facts) or len({point.owner for point in points}) != 1:
        raise ValueError("segments need matched decisions and facts from exactly one policy")
    rollout_module = importlib.import_module(stack.package + ".rollout")
    reward_module = importlib.import_module(stack.package + ".rewards")
    segments = []
    store = rollout_module.RolloutStore(
        segments.append, reward_module.RoomIds.from_vocab(stack.vocab),
        config=rollout_module.RolloutConfig(segment_len=256),
        rewards=reward_module.RewardConfig(step=spec.step_penalty),
    )
    store.begin_episode(0, tuple(stack.vocab.id("character", name) for name in spec.characters),
                        spec.ascension, seed_index)
    layout = getattr(getattr(getattr(points[0].owner, "model", None), "tok", None), "layout", None)
    for point, fact in zip(points, facts):
        legal = sample_legal_mask(point.sample, layout)
        if not legal.any() or not legal[point.action]:
            raise ValueError("a training action violates the encoded skill condition")
        fact = fact._replace(n_actions=int(legal.sum()))
        store.add_step(0, fact, point.sample, point.action, point.logp, point.value, policy_version)
    outcome = store.end_episode(0, terminal_facts, bootstrap_value=points[-1].value,
                                bootstrap_sample=points[-1].sample)
    if outcome.dropped or not segments or sum(map(len, segments)) != len(points):
        raise RuntimeError("the rollout store did not release every eligible policy decision")
    if result is not None:
        expected = {Outcome.WIN: {"WIN"}, Outcome.LOSS: {"LOSS"},
                    Outcome.TRUNCATED: {"TRUNCATED", "LOSS"}, Outcome.ABORTED: set()}[result.outcome]
        if outcome.name not in expected:
            raise RuntimeError(f"reward outcome {outcome.name} does not match host result {result.outcome.name}")
    return segments


def validate_ppo_report(report: dict[str, Any]) -> dict[str, Any]:
    losses = [float(value) for key, value in report.items() if key.startswith("loss_")]
    if not losses or not all(np.isfinite(value) for value in [*losses, float(report["approx_kl"]),
                                                               float(report["entropy"])]):
        raise RuntimeError(f"non-finite PPO diagnostics: {report}")
    if int(report["nonfinite_skipped"]) or int(report["illegal_chosen"]):
        raise RuntimeError(f"PPO skipped non-finite gradients or recorded illegal actions: {report}")
    return _plain(report)


def _train_owner(
    owner: LocalPolicy, stack: TrainingStack, points: Sequence[PolicyPoint], facts: Sequence[Any],
    terminal_facts: Any, spec: EpisodeSpec, output: Path,
) -> dict[str, Any]:
    device = torch.device("cuda")
    source_ckpt = torch.load(owner.model.ckpt_path, map_location="cpu", weights_only=True)
    counters = source_ckpt["counters"]
    source_hash = hashlib.sha256(owner.model.ckpt_path.read_bytes()).hexdigest()
    segments = build_segments(stack, points, facts, terminal_facts, spec, int(counters["version"]))
    net = owner.model.net.to(device).eval().requires_grad_(True)
    cfg = learner_module.PPOConfig(
        epochs=1, minibatch=len(points), micro_batch=len(points), lr=1e-5,
        ent_coef=0.001, ent_coef_seat_scaled=len(spec.characters) > 1,
        grad_clip=0.5, bf16=True,
        gae=rollout_module.GAEConfig(gamma=0.9998, lam=0.99, macro_micro=len(spec.characters) > 1),
    )
    learner = learner_module.Learner(
        net, owner.model.tok, cfg, device=device, fast=False, graphs=False, compile_model=False,
        plan_k=int(getattr(net.config, "plan_slots", 0)),
    )
    learner.version = int(counters["version"])
    learner.updates = int(counters["updates"])
    learner.samples_seen = int(counters["samples_seen"])
    learner.ema_steps = int(counters.get("ema_steps", 0))
    report = validate_ppo_report(learner.update(segments))
    extra = dict(owner.model.extra)
    extra["rollout_finetune"] = {
        "method": "upstream_ppo_shared_team_reward" if len(spec.characters) > 1 else "upstream_ppo",
        "fresh_optimizer": True, "source_sha256": source_hash,
        "skill_id": spec.skill_id, "step_penalty": spec.step_penalty, "decision_cap": spec.decision_cap,
        "metrics": _plain(report),
    }
    learner.save(output, extra=extra)
    if hashlib.sha256(owner.model.ckpt_path.read_bytes()).hexdigest() != source_hash:
        raise RuntimeError("the source checkpoint changed during fine-tuning")
    return {"file": output.name, "source_sha256": source_hash, "metrics": _plain(report)}


def run_ppo_pilot(
    policy: LocalPolicy | PolicyPool, stack: TrainingStack, points: Sequence[PolicyPoint],
    facts: Sequence[Any], terminal_facts: Any, spec: EpisodeSpec, output: Path,
) -> dict[str, Any]:
    if not points or len(points) != len(facts):
        raise ValueError("PPO needs one encoded policy point per decision")
    if spec.skill_id != "unconditioned" or spec.skill_id != policy.skill_id:
        raise ValueError("PPO pilot needs the ordinary policy without an external card-ban mask")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the PPO pilot; the existing CPU inference environment is unchanged")
    owners = list(dict.fromkeys(point.owner for point in points))
    by_owner = {
        owner: ([point for point in points if point.owner is owner],
                [fact for point, fact in zip(points, facts) if point.owner is owner])
        for owner in owners
    }
    team = len(owners) > 1
    results = {}
    for owner in owners:
        owner_points, owner_facts = by_owner[owner]
        target = output / f"{owner.model.ckpt_path.stem}.pt" if team else output
        results[owner.model.effective_character or owner.model.ckpt_path.stem] = _train_owner(
            owner, stack, owner_points, owner_facts, terminal_facts, spec, target,
        )
    source_vocab = owners[0].model.vocab_path.parent if owners[0].model.vocab_path is not None else None
    if source_vocab is None:
        raise ValueError("the source checkpoint has no resolved vocabulary directory")
    vocab_out = (output if team else output.parent) / "vocab"
    for name in ("vocab.json", "catalog.json"):
        target = vocab_out / name
        if target.exists() and target.read_bytes() != (source_vocab / name).read_bytes():
            raise FileExistsError(f"different vocabulary already exists at {target}")
    shutil.copytree(source_vocab, vocab_out, dirs_exist_ok=True)
    from infer import load_model

    for owner in owners:
        path = output / f"{owner.model.ckpt_path.stem}.pt" if team else output
        load_model(path, device=torch.device("cpu"), vocab_dir=vocab_out)
    if team:
        manifest = {
            "method": "upstream_ppo_shared_team_reward", "characters": list(spec.characters),
            "decision_cap": spec.decision_cap, "skill_id": spec.skill_id, "step_penalty": spec.step_penalty,
            "fresh_optimizer": True, "verified_loader": True, "models": results,
        }
        atomic_write(output / "team.json", (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return {
        "checkpoint": str(output / "team.json" if team else output), "vocab_dir": str(vocab_out),
        "decisions": len(points), "fresh_optimizer": True, "verified_loader": True,
        "shared_team_reward": len(spec.characters) > 1, "models": results,
    }
