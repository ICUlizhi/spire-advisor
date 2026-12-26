"""Small real-host smoke runs and exact-prefix replay, not model evaluation.

Example (from the repository root):
    PYTHONPATH=server python -m rollout.runner smoke \
        --launch .rollout/spirenet-v01150/rollout-host.json --max-decisions 3
    PYTHONPATH=server python -m rollout.runner replay \
        --launch .rollout/spirenet-v01150/rollout-host.json --episode EPISODE_ID

The smoke policy is uniform over legal actions; its zero values are placeholders,
not network predictions. The resulting archives are protocol checks, not win-rate data.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import random
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from .contract import DecisionRecord, EnvironmentSpec, EpisodeResult, EpisodeSpec, Outcome, ReplayMismatch, display_only_var_ids, scheduled_seed, verify_replay_step
from .storage import TrajectoryArchive
from .upstream import result_from_terminal, validate_initial_frame


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_launch(path: str | Path, reset_flags: int) -> tuple[dict[str, Any], EnvironmentSpec]:
    source = Path(path).resolve()
    launch = json.loads(source.read_text(encoding="utf-8"))
    if launch.get("format") != 1 or "dist_manifest_sha256" not in launch:
        raise ValueError("an immutable host_build launch manifest is required")
    for key, expected in (("dist_manifest_sha256", "dist_manifest_sha256"),
                          ("vocab_sha256", "vocab_sha256"), ("catalog_sha256", "catalog_sha256")):
        target = Path(launch["dist"]) / "dist.json" if key == "dist_manifest_sha256" else Path(launch[key.removesuffix("_sha256")])
        if sha256(target) != launch[expected]:
            raise ValueError(f"immutable host file changed: {target}")
    game = launch["game"]
    environment = EnvironmentSpec(
        game["version"], game["sts2_sha256"], launch["dist_manifest_sha256"],
        launch["vocab_sha256"], launch["catalog_sha256"], reset_flags,
    )
    return launch, environment


class TrainingStack:
    def __init__(self, launch: dict[str, Any], *, mode: str, log_path: Path) -> None:
        source = Path(launch["dist"]).parents[2]
        py = source / "py"
        package = "_spirenet_host_" + hashlib.sha256(str(source).encode()).hexdigest()[:12]
        if package not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                package, py / "spire/__init__.py", submodule_search_locations=[str(py / "spire")],
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"cannot load host Python stack from {py}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[package] = module
            spec.loader.exec_module(module)
        self.package = package
        self.proto = importlib.import_module(package + ".proto")
        self.actor = importlib.import_module(package + ".actor")
        self.rewards = importlib.import_module(package + ".rewards")
        host_module = importlib.import_module(package + ".host")
        vocab_module = importlib.import_module(package + ".vocab")
        self.vocab = vocab_module.Vocab.load(launch["vocab"])
        catalog = vocab_module.Catalog.load(launch["catalog"], self.vocab)
        command = [*launch["command"]]
        self.telemetry_path = log_path.with_name("dread-telemetry.jsonl")
        if mode == "dread":
            command += ["--dread", "--dread-telemetry", str(self.telemetry_path)]
        self.config = host_module.HostConfig(
            command=tuple(command), env=launch["env"], verify_hashes=True,
            expected_hashes=(self.vocab.hash, catalog.hash), start_timeout=120.0,
            reset_timeout=60.0, step_timeout=30.0, log_path=str(log_path), name="rollout-smoke",
        )
        self.host_module = host_module
        self.host = None

    def __enter__(self) -> TrainingStack:
        self.host = self.host_module.HostProcess(self.config)
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self.host is not None:
            self.host.close()
            self.host = None

    def reset(self, spec: EpisodeSpec, max_decisions: int) -> Any:
        assert self.host is not None
        characters = tuple(self.vocab.id("character", name) for name in spec.characters)
        if any(index <= 1 for index in characters):
            raise ValueError(f"unknown character in {spec.characters}")
        if spec.decision_cap and max_decisions != spec.decision_cap:
            raise ValueError("the RESET decision cap differs from EpisodeSpec")
        self.telemetry_after = self.telemetry_path.stat().st_size if self.telemetry_path.exists() else 0
        command = self.proto.ResetCmd(
            characters, spec.ascension, self.actor.seed_to_wire(spec.seed),
            flags=spec.environment.reset_flags, max_decisions=max_decisions,
        )
        frame = self.host.reset_with(command)
        validate_initial_frame(frame, spec, self.vocab)
        return frame


def read_dread_result(result: EpisodeResult, spec: EpisodeSpec, telemetry_path: Path,
                      *, after: int = 0, timeout_s: float = 5.0) -> EpisodeResult:
    if spec.mode != "dread":
        return result
    deadline = time.monotonic() + timeout_s
    while True:
        records = []
        if telemetry_path.is_file():
            with telemetry_path.open("rb") as stream:
                stream.seek(after)
                data = stream.read()
            if data.endswith(b"\n"):
                records = [json.loads(line) for line in data.splitlines() if line.strip()]
        if records:
            record = records[-1]
            break
        if time.monotonic() >= deadline:
            raise ValueError(f"Dread telemetry is missing or incomplete: {telemetry_path}")
        time.sleep(0.01)
    expected = {
        "seed": spec.seed, "characters": list(spec.characters), "dread": True,
        "ascension": spec.ascension, "floor": result.total_floor, "result": result.outcome.name.lower(),
    }
    for key, value in expected.items():
        actual = record.get(key)
        if key == "result":
            actual = str(actual).lower()
        if actual != value:
            raise ValueError(f"Dread telemetry {key} mismatch: {actual!r} != {value!r}")
    domains = record.get("domains")
    if not isinstance(domains, list) or any(domain is not None and not isinstance(domain, str) for domain in domains):
        raise ValueError("Dread telemetry has invalid act domains")
    return replace(result, killer=record.get("killer"), death_room=record.get("death_room"),
                   act_dominions=tuple(domains))


def make_spec(environment: EnvironmentSpec, characters: list[str], mode: str, ascension: int, seed: str,
              attempt: int = 0, policy_version: str = "uniform-smoke-v1",
              skill_id: str = "protocol-check", step_penalty: float = -0.0001,
              decision_cap: int = 0, experiment: str | None = None) -> EpisodeSpec:
    return EpisodeSpec(environment, seed, tuple(characters), mode, ascension,
                       policy_version=policy_version, skill_id=skill_id,
                       experiment=experiment or f"host-smoke-{mode}", attempt=attempt, step_penalty=step_penalty,
                       decision_cap=decision_cap)


def smoke(args: argparse.Namespace) -> dict[str, Any]:
    launch, environment = load_launch(args.launch, args.reset_flags)
    seed = args.seed or scheduled_seed(f"host-smoke-{args.mode}", 0)
    policy = "uniform-smoke-v1" if args.prefer_seat is None else f"seat-{args.prefer_seat}-preference-smoke-v1"
    spec = make_spec(environment, args.characters.split(","), args.mode, args.ascension, seed, args.attempt, policy,
                     decision_cap=args.max_decisions)
    rng = random.Random(spec.seed)
    archive = TrajectoryArchive(args.archive)
    writer = archive.begin(spec)
    if writer is None:
        return {"status": "already_recorded", "episode_id": spec.episode_id}
    seen_seats = set()
    log_path = Path(args.archive) / "host.stderr.log"
    with writer, TrainingStack(launch, mode=args.mode, log_path=log_path) as stack:
        assert stack.host is not None
        from spire.schema import ActionCol

        frame = stack.reset(spec, args.max_decisions)
        while frame.is_obs:
            count = frame.n_actions
            if count <= 0:
                raise RuntimeError("OBS with no legal action")
            probabilities = (1.0 / count,) * count
            refs = tuple(range(count))
            if args.prefer_seat is not None:
                refs = tuple(i for i, row in enumerate(frame.actions)
                             if int(row[int(ActionCol.SEAT)]) == args.prefer_seat)
            action = refs[0] if refs else rng.randrange(count)
            record = DecisionRecord.from_frame(
                frame, probabilities=probabilities, action_index=action,
                logp=-math.log(count), value=0.0, entropy=math.log(count),
                policy_version=spec.policy_version, skill_id=spec.skill_id,
                volatile_var_ids=display_only_var_ids(stack.vocab),
            )
            seen_seats.add((record.acting_seat, record.chosen.action.seat))
            writer.append(record)
            frame = stack.host.step(action)
        result = read_dread_result(result_from_terminal(frame), spec, stack.telemetry_path,
                                   after=stack.telemetry_after)
        entry = writer.finish(result)
        if result.outcome is Outcome.ABORTED:
            raise RuntimeError(f"host aborted: {result.failure}")
    return {"status": "completed", "episode_id": spec.episode_id, "mode": args.mode,
            "seats": spec.characters, "decisions": entry["decisions"],
            "acting_and_chosen_seats": sorted(seen_seats), "result": result.to_dict(),
            "policy": spec.policy_version + "; not a model evaluation"}


def replay(args: argparse.Namespace) -> dict[str, Any]:
    launch, environment = load_launch(args.launch, args.reset_flags)
    archive = TrajectoryArchive(args.archive)
    spec, records, expected_result = archive.read(args.episode)
    spec.environment.require_same(environment)
    if not records or expected_result.outcome is Outcome.ABORTED:
        raise ValueError("only non-empty resolved episodes can be replayed")
    if expected_result.outcome is Outcome.TRUNCATED and expected_result.truncated_by != "decision_cap":
        raise ValueError("this smoke replay expects a host decision-cap termination")
    log_path = Path(args.archive) / "replay-host.stderr.log"
    with TrainingStack(launch, mode=spec.mode, log_path=log_path) as stack:
        assert stack.host is not None
        frame = stack.reset(spec, spec.decision_cap or len(records))
        for expected in records:
            if not frame.is_obs:
                raise ReplayMismatch(f"step {expected.step_id}: host ended before the action prefix")
            verify_replay_step(expected, frame)
            frame = stack.host.step(expected.action_index)
        if not frame.is_terminal:
            raise ReplayMismatch("the action prefix did not reach the recorded terminal")
        actual = read_dread_result(result_from_terminal(frame), spec, stack.telemetry_path,
                                   after=stack.telemetry_after)
        if (actual.outcome, actual.total_floor, actual.truncated_by) != (
                expected_result.outcome, expected_result.total_floor, expected_result.truncated_by):
            raise ReplayMismatch(f"terminal mismatch: {actual.to_dict()} != {expected_result.to_dict()}")
    return {"status": "replayed", "episode_id": spec.episode_id,
            "decisions": len(records), "result": actual.to_dict()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "replay"):
        command = commands.add_parser(name)
        command.add_argument("--launch", type=Path, required=True)
        command.add_argument("--archive", type=Path, default=Path(".rollout/trajectories/host-smoke"))
        command.add_argument("--reset-flags", type=int, default=795)
        if name == "smoke":
            command.add_argument("--characters", default="IRONCLAD,SILENT")
            command.add_argument("--mode", choices=("standard", "dread"), default="dread")
            command.add_argument("--ascension", type=int, default=10)
            command.add_argument("--seed")
            command.add_argument("--attempt", type=int, default=0)
            command.add_argument("--prefer-seat", type=int, choices=(0, 1, 2, 3))
            command.add_argument("--max-decisions", type=int, default=3)
            command.set_defaults(func=smoke)
        else:
            command.add_argument("--episode", required=True)
            command.set_defaults(func=replay)
    args = parser.parse_args()
    print(json.dumps(args.func(args), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
