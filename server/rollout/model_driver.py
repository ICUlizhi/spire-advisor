"""Run migrated local checkpoints through the real SpireNet host.

    PYTHONPATH=server python -m rollout.model_driver \
        --launch .rollout/spirenet-v01150/rollout-host.json \
        --checkpoint .rollout/checkpoints-v01150/IRONCLAD-v01150-ema.pt \
        --vocab .rollout/checkpoints-v01150/vocab --max-decisions 3

For co-op, pass one --model CHARACTER=CHECKPOINT per seat character. --joint-seat
selects the preferred model for shared combat frames; if it has no legal action,
the lowest seat with one is used. This is protocol validation, not a win-rate
estimate or a claim of native multi-agent training.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contract import EpisodeResult, EpisodeSpec, Outcome, ReplayMismatch, verify_replay_step
from .policy import LocalPolicy, PolicyPoint, PolicyPool, SkillCondition
from .runner import TrainingStack, load_launch, make_spec, read_dread_result, scheduled_seed
from .storage import TrajectoryArchive
from .upstream import result_from_terminal


@dataclass
class EpisodeRollout:
    spec: EpisodeSpec
    points: list[PolicyPoint]
    facts: list[Any]
    terminal_facts: Any
    result: EpisodeResult
    entry: dict[str, Any]
    values: list[float]
    entropies: list[float]
    seed_index: int = -1


def run_episode(
    policy: LocalPolicy | PolicyPool, stack: TrainingStack, spec: EpisodeSpec,
    archive: TrajectoryArchive, *, collect_training: bool = False,
) -> EpisodeRollout:
    writer = archive.begin(spec)
    if writer is None:
        raise FileExistsError(f"episode already recorded: {spec.episode_id}")
    values: list[float] = []
    entropies: list[float] = []
    points: list[PolicyPoint] = []
    facts: list[Any] = []
    with writer:
        assert stack.host is not None
        frame = stack.reset(spec, spec.decision_cap)
        while frame.is_obs:
            record = policy.act(frame)
            if collect_training:
                points.append(policy.training_point())
                facts.append(stack.rewards.frame_facts(frame))
            writer.append(record)
            policy.record_action(record)
            values.append(record.value)
            entropies.append(record.entropy)
            frame = stack.host.step(record.action_index)
        result = read_dread_result(result_from_terminal(frame), spec, stack.telemetry_path,
                                   after=stack.telemetry_after)
        entry = writer.finish(result)
    return EpisodeRollout(
        spec, points, facts, stack.rewards.frame_facts(frame), result, entry, values, entropies,
    )


def replay_training_episode(
    policy: LocalPolicy | PolicyPool, stack: TrainingStack, spec: EpisodeSpec,
    archive: TrajectoryArchive,
) -> EpisodeRollout:
    recorded_spec, records, expected = archive.read(spec.episode_id)
    if recorded_spec != spec or not records or expected.outcome is Outcome.ABORTED:
        raise ValueError("only a matching, non-empty, eligible completed trajectory can be restored")
    assert stack.host is not None
    points: list[PolicyPoint] = []
    facts: list[Any] = []
    frame = stack.reset(spec, spec.decision_cap)
    for record in records:
        if not frame.is_obs:
            raise ReplayMismatch(f"step {record.step_id}: host ended before the recorded prefix")
        verify_replay_step(record, frame)
        points.append(policy.replay_point(frame, record))
        facts.append(stack.rewards.frame_facts(frame))
        policy.record_action(record)
        frame = stack.host.step(record.action_index)
    result = read_dread_result(result_from_terminal(frame), spec, stack.telemetry_path,
                               after=stack.telemetry_after)
    if result != expected:
        raise ReplayMismatch(f"terminal mismatch: {result.to_dict()} != {expected.to_dict()}")
    return EpisodeRollout(
        spec, points, facts, stack.rewards.frame_facts(frame), result,
        {"episode_id": spec.episode_id, "decisions": len(records), "replayed": True},
        [record.value for record in records], [record.entropy for record in records],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--launch", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model", action="append", default=[], metavar="CHARACTER=CHECKPOINT")
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=Path(".rollout/trajectories/model-smoke"))
    parser.add_argument("--characters", default="IRONCLAD")
    parser.add_argument("--joint-seat", type=int, default=0)
    parser.add_argument("--mode", choices=("standard", "dread"), default="dread")
    parser.add_argument("--ascension", type=int, default=10)
    parser.add_argument("--experiment")
    parser.add_argument("--seed")
    parser.add_argument("--attempt", type=int, default=0)
    parser.add_argument("--max-decisions", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--ban", action="append", default=[], metavar="CARD")
    parser.add_argument("--step-penalty", type=float, default=-0.0001)
    parser.add_argument("--finetune", type=Path, metavar="OUTPUT.pt")
    args = parser.parse_args()
    characters = tuple(name.strip().upper() for name in args.characters.split(","))
    condition = SkillCondition(args.ban)
    if args.checkpoint and args.model:
        raise ValueError("use --checkpoint for one character or --model for a lineup, not both")
    if args.model:
        models = {}
        for item in args.model:
            name, sep, checkpoint = item.partition("=")
            if not sep:
                raise ValueError(f"--model needs CHARACTER=CHECKPOINT: {item}")
            models[name.upper()] = LocalPolicy(Path(checkpoint), args.vocab, temperature=args.temperature, condition=condition)
    elif args.checkpoint:
        models = {characters[0]: LocalPolicy(args.checkpoint, args.vocab, temperature=args.temperature, condition=condition)}
    else:
        raise ValueError("pass --checkpoint or at least one --model")
    policy = PolicyPool(models, characters, joint_seat=args.joint_seat)
    launch, environment = load_launch(args.launch, policy.reset_flags)
    experiment = args.experiment or "model-smoke-" + args.mode
    spec = make_spec(environment, list(characters), args.mode, args.ascension,
                     args.seed or scheduled_seed(experiment, 0), args.attempt,
                     policy_version=policy.version, skill_id=policy.skill_id,
                     step_penalty=args.step_penalty, decision_cap=args.max_decisions,
                     experiment=experiment)
    archive = TrajectoryArchive(args.archive)
    try:
        with TrainingStack(launch, mode=args.mode, log_path=args.archive / "host.stderr.log") as stack:
            rollout = run_episode(policy, stack, spec, archive, collect_training=args.finetune is not None)
    except FileExistsError:
        print(json.dumps({"status": "already_recorded", "episode_id": spec.episode_id}))
        return 0
    if rollout.result.outcome is Outcome.ABORTED:
        raise RuntimeError(f"host aborted: {rollout.result.failure}")
    finetune_report = None
    if args.finetune:
        from .finetune import run_ppo_pilot

        finetune_report = run_ppo_pilot(policy._last, stack, rollout.points, rollout.facts,
                                       rollout.terminal_facts, spec, args.finetune)
    print(json.dumps({
        "status": "completed", "episode_id": spec.episode_id, "policy_version": policy.version,
        "finetune": finetune_report,
        "decisions": rollout.entry["decisions"],
        "mean_value": sum(rollout.values) / len(rollout.values) if rollout.values else None,
        "mean_entropy": sum(rollout.entropies) / len(rollout.entropies) if rollout.entropies else None,
        "result": rollout.result.to_dict(), "note": "protocol validation, not a win-rate estimate",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
