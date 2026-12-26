"""Paired, greedy evaluation on a seed schedule disjoint from PPO training."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from .contract import EpisodeSpec, Outcome
from .metrics import (
    card_usage, conditional_action_jsd, decision_diagnostics, jensen_shannon, merge_card_usage,
    paired_mcnemar, summarize,
)
from .model_driver import run_episode
from .policy import LocalPolicy, PolicyPool, SkillCondition
from .runner import TrainingStack, load_launch, make_spec, scheduled_seed, sha256
from .storage import TrajectoryArchive, atomic_write


@dataclass(frozen=True)
class EvaluationConfig:
    launch: Path
    vocab: Path
    output: Path
    baseline: Mapping[str, Path]
    candidate: Mapping[str, Path]
    characters: tuple[str, ...]
    experiment: str
    training_experiment: str
    episodes: int = 1
    start_index: int = 0
    mode: str = "dread"
    ascension: int = 10
    joint_seat: int = 0
    decision_cap: int = 0
    step_penalty: float = -0.0001
    banned_cards: tuple[str, ...] = ()
    baseline_weights: str = "ema"
    baseline_step_penalty: float | None = None

    def __post_init__(self) -> None:
        if self.baseline_step_penalty is not None and (
                not math.isfinite(self.baseline_step_penalty) or self.baseline_step_penalty > 0):
            raise ValueError("baseline step penalty must be finite and non-positive")
        if self.baseline_weights not in ("ema", "online"):
            raise ValueError("baseline weights must be ema or online")
        object.__setattr__(self, "banned_cards", tuple(sorted({name.strip().upper() for name in self.banned_cards
                                                                if name.strip()})))
        object.__setattr__(self, "characters", tuple(sorted(name.upper() for name in self.characters)))
        for name in ("baseline", "candidate"):
            models = getattr(self, name)
            object.__setattr__(self, name, {character.upper(): Path(path).resolve()
                                            for character, path in models.items()})
            if set(getattr(self, name)) != set(self.characters):
                raise ValueError(f"{name} checkpoints must exactly match the evaluation lineup")
        if not self.experiment or self.experiment == self.training_experiment:
            raise ValueError("the evaluation seed namespace must differ from the training namespace")
        if self.episodes < 1 or self.start_index < 0 or self.decision_cap < 0:
            raise ValueError("invalid evaluation panel or decision cap")
        if not 1 <= len(self.characters) <= 4 or not 0 <= self.joint_seat < len(self.characters):
            raise ValueError("invalid evaluation lineup or joint seat")
        if self.mode not in ("standard", "dread") or not 0 <= self.ascension <= 20 or (
                self.mode == "dread" and self.ascension != 10):
            raise ValueError("invalid evaluation mode or ascension")
        if not math.isfinite(self.step_penalty) or self.step_penalty > 0:
            raise ValueError("step penalty must be finite and non-positive")


def from_training_state(path: Path, output: Path, experiment: str | None, episodes: int,
                        start_index: int, decision_cap: int, mode: str | None = None,
                        ascension: int | None = None, baseline_step_penalty: float | None = None) -> EvaluationConfig:
    state_path = path.resolve()
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("format") != 1:
        raise ValueError("unsupported training state")
    cfg = state["config"]
    characters = tuple(cfg["characters"])
    baseline = {}
    candidate = {}
    for character in characters:
        source = cfg["sources"][character]
        source_path = Path(source["path"])
        if sha256(source_path) != source["sha256"]:
            raise ValueError(f"baseline checkpoint changed: {source_path}")
        record = state["learners"][character]
        latest = state_path.parent / record["checkpoint"]
        if sha256(latest) != record["sha256"]:
            raise ValueError(f"candidate checkpoint changed: {latest}")
        baseline[character] = source_path
        candidate[character] = latest
    return EvaluationConfig(
        Path(cfg["launch"]), Path(cfg["vocab"]), output, baseline, candidate, characters,
        experiment or "eval-" + cfg["experiment"], cfg["experiment"], episodes, start_index,
        cfg["mode"] if mode is None else mode, cfg["ascension"] if ascension is None else ascension,
        cfg["joint_seat"], decision_cap, cfg["step_penalty"],
        banned_cards=tuple(cfg.get("banned_cards", ())), baseline_weights=cfg.get("source_weights", "ema"),
        baseline_step_penalty=baseline_step_penalty,
    )


def _panel_resume_allowed(previous: Any, current: Any) -> bool:
    if previous == current:
        return True
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return False
    if previous.get("start_index") != current.get("start_index"):
        return False
    if any(previous.get(key) != current.get(key) for key in set(previous) | set(current)
           if key not in ("episodes", "seeds")):
        return False
    old_count = previous.get("episodes")
    new_count = current.get("episodes")
    return isinstance(old_count, int) and isinstance(new_count, int) and new_count > old_count and \
        current.get("seeds", [])[:old_count] == previous.get("seeds")


def _snapshot_checkpoint(source: Path, target: Path, expected_sha256: str) -> Path:
    source, target = source.resolve(), target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256(target) != expected_sha256:
            raise FileExistsError(f"an immutable evaluation checkpoint has different content: {target}")
        return target
    atomic_write(target, source.read_bytes())
    if sha256(target) != expected_sha256:
        raise ValueError(f"checkpoint changed while creating its evaluation snapshot: {source}")
    return target


def _validate_baseline_reuse(previous: Mapping[str, Any], current: Mapping[str, Any], *,
                             source_role: str = "baseline") -> None:
    if source_role not in ("baseline", "candidate"):
        raise ValueError("baseline reuse source role must be baseline or candidate")
    if previous.get("format") != 1:
        raise ValueError("baseline reuse needs a versioned evaluation report")
    old = previous["config"]
    new = current.get("config", current)
    fields = ("environment", "characters", "mode", "ascension", "joint_seat", "decision_cap",
              "temperature", "evaluation_experiment")
    if any(old.get(key) != new.get(key) for key in fields) or \
            old.get("banned_cards", []) != new.get("banned_cards", []) or \
            old.get("step_penalty") != new.get("baseline_step_penalty", new.get("step_penalty")):
        raise ValueError("baseline reuse requires the same environment, mode, seeds and skill condition")
    old_model = old["models"][source_role]
    new_model = new["models"]["baseline"]
    if old_model["weights"] != new_model["weights"] or old_model["checkpoints"].keys() != new_model["checkpoints"].keys():
        raise ValueError("baseline reuse requires the same model lineup and weight kind")
    for character, record in new_model["checkpoints"].items():
        if old_model["checkpoints"][character]["sha256"] != record["sha256"]:
            raise ValueError(f"baseline reuse checkpoint differs for {character}")


class PairedEvaluation:
    def __init__(self, cfg: EvaluationConfig, training_state: Path, reuse_baseline: Path | None = None,
                 reuse_baseline_role: str = "baseline") -> None:
        self.cfg = cfg
        self.root = cfg.output.resolve()
        state_path = training_state.resolve()
        if self.root.exists() and any(self.root.iterdir()) and not (self.root / "evaluation.json").is_file():
            raise FileExistsError(f"refusing to write evaluation over an unrecognized directory: {self.root}")
        self.root.mkdir(parents=True, exist_ok=True)
        self.archive = TrajectoryArchive(self.root / "trajectories", include_frames=True)
        self.recovered_interruptions = self.archive.recover_incomplete()
        state = json.loads(state_path.read_text(encoding="utf-8"))
        self.policies: dict[str, PolicyPool] = {}
        model_config = {}
        condition = SkillCondition(cfg.banned_cards)
        for role, weights in (("baseline", cfg.baseline_weights), ("candidate", "online")):
            checkpoints = {}
            records = {}
            for character, source in getattr(cfg, role).items():
                expected = state["config"]["sources"][character]["sha256"] if role == "baseline" \
                    else state["learners"][character]["sha256"]
                target = self.root / "checkpoints" / role / character / source.name
                checkpoints[character] = _snapshot_checkpoint(source, target, expected)
                records[character] = {"path": str(checkpoints[character]), "source_path": str(source),
                                      "sha256": sha256(checkpoints[character])}
            models = {character: LocalPolicy(path, cfg.vocab, temperature=0, weights=weights, condition=condition)
                      for character, path in checkpoints.items()}
            self.policies[role] = PolicyPool(models, cfg.characters, joint_seat=cfg.joint_seat)
            self.vocab = models[cfg.characters[0]].model.vocab
            model_config[role] = {"weights": weights, "checkpoints": records}
        self.launch, self.environment = load_launch(cfg.launch, self.policies["baseline"].reset_flags)
        if self.environment.reset_flags != self.policies["candidate"].reset_flags:
            raise ValueError("baseline and candidate require different host observations")
        self.training_next_seed = int(state["next_seed_index"])
        self.training_seeds = {scheduled_seed(cfg.training_experiment, i) for i in range(self.training_next_seed)}
        self.seeds = [scheduled_seed(cfg.experiment, i) for i in range(cfg.start_index, cfg.start_index + cfg.episodes)]
        if self.training_seeds.intersection(self.seeds):
            raise ValueError("evaluation seeds overlap completed training episodes")
        self.config = {
            "launch": str(cfg.launch.resolve()), "vocab": str(cfg.vocab.resolve()),
            "training_state": str(state_path), "training_state_sha256": sha256(state_path),
            "training_experiment": cfg.training_experiment, "evaluation_experiment": cfg.experiment,
            "seed_schedule": "scheduled_seed(evaluation_experiment, index)",
            "start_index": cfg.start_index, "episodes": cfg.episodes, "seeds": self.seeds,
            "characters": list(cfg.characters), "mode": cfg.mode, "ascension": cfg.ascension,
            "joint_seat": cfg.joint_seat, "decision_cap": cfg.decision_cap,
            "step_penalty": cfg.step_penalty, "temperature": 0, "environment": self.environment.to_dict(),
            "models": model_config, "include_frames": True,
        }
        if cfg.banned_cards:
            self.config["skill_id"] = condition.id
            self.config["banned_cards"] = list(cfg.banned_cards)
        if cfg.baseline_step_penalty is not None:
            self.config["baseline_step_penalty"] = cfg.baseline_step_penalty
        previous = self.root / "evaluation.json"
        if previous.is_file():
            report = json.loads(previous.read_text(encoding="utf-8"))
            if not _panel_resume_allowed(report.get("config"), self.config):
                raise ValueError("evaluation configuration, checkpoints or seed panel differs; refusing to resume")
        self.baseline_reuse = previous.get("baseline_reuse") if previous.is_file() else None
        if reuse_baseline is not None:
            self._reuse_baseline(reuse_baseline, reuse_baseline_role)
        self.records: dict[str, list[dict[str, Any]]] = {"baseline": [], "candidate": []}
        self.completed = 0
        self._record_cache: dict[str, list[Any]] = {}
        self._diagnostic_cache: dict[str, dict[str, Any]] = {}
        self._usage_cache: dict[str, dict[str, Any]] = {}

    def _reuse_baseline(self, report_path: Path, source_role: str = "baseline") -> None:
        report_path = report_path.resolve()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        _validate_baseline_reuse(report, self.config, source_role=source_role)
        source_archive = TrajectoryArchive(report_path.parent / "trajectories")
        copied = []
        for seed in self.seeds:
            spec = self._spec(seed, self.policies["baseline"], baseline=True)
            try:
                recorded_spec, _, _ = source_archive.read(spec.episode_id)
            except KeyError:
                continue
            if recorded_spec != spec:
                raise ValueError("baseline trajectory does not match the requested specification")
            source = source_archive.root / f"{spec.episode_id}.jsonl.gz"
            target = self.archive.root / source.name
            if target.exists() and sha256(target) != sha256(source):
                raise ValueError(f"refusing to overwrite a different baseline trajectory: {target}")
            if not target.exists():
                atomic_write(target, source.read_bytes())
            copied.append(spec.episode_id)
        if not copied:
            raise ValueError("no matching completed baseline episodes were found")
        self.archive = TrajectoryArchive(self.archive.root, include_frames=True)
        self.baseline_reuse = {"source": str(report_path), "source_role": source_role,
                               "baseline_step_penalty": self.cfg.baseline_step_penalty, "episodes": copied}

    def _episode_records(self, episode_id: str) -> list[Any]:
        if episode_id not in self._record_cache:
            self._record_cache[episode_id] = self.archive.read(episode_id)[1]
        return self._record_cache[episode_id]

    def _spec(self, seed: str, policy: PolicyPool, *, baseline: bool = False) -> EpisodeSpec:
        penalty = self.cfg.baseline_step_penalty if baseline and self.cfg.baseline_step_penalty is not None \
            else self.cfg.step_penalty
        return make_spec(self.environment, list(self.cfg.characters), self.cfg.mode, self.cfg.ascension,
                         seed, policy_version=policy.version, skill_id=policy.skill_id,
                         step_penalty=penalty, decision_cap=self.cfg.decision_cap,
                         experiment=self.cfg.experiment)

    def _one(self, role: str, seed: str, stack: TrainingStack) -> dict[str, Any]:
        policy = self.policies[role]
        spec = self._spec(seed, policy, baseline=(role == "baseline"))
        try:
            recorded_spec, records, result = self.archive.read(spec.episode_id)
            self._record_cache[spec.episode_id] = records
            if recorded_spec != spec:
                raise ValueError("an evaluation episode ID collided with another specification")
            entry = {"decisions": len(records)}
            reused = True
        except KeyError:
            rollout = run_episode(policy, stack, spec, self.archive)
            records = self._episode_records(spec.episode_id)
            result = rollout.result
            entry = rollout.entry
            reused = False
        self._diagnostic_cache[spec.episode_id] = decision_diagnostics(records)
        self._usage_cache[spec.episode_id] = card_usage(records, self.vocab)
        return {
            "role": role, "seed": seed, "episode_id": spec.episode_id, "decisions": entry["decisions"],
            "reused": reused,
            "mean_entropy": math.fsum(record.entropy for record in records) / len(records) if records else None,
            "mean_value": math.fsum(record.value for record in records) / len(records) if records else None,
            **result.to_dict(),
        }

    def run(self, stack: TrainingStack) -> dict[str, Any]:
        self.records = {"baseline": [], "candidate": []}
        for seed in self.seeds:
            for role in ("baseline", "candidate"):
                item = self._one(role, seed, stack)
                self.records[role].append(item)
                self.completed += 1
                print(json.dumps({"evaluation": role, "seed": seed, "outcome": item["outcome"],
                                  "floor": item["total_floor"], "decisions": item["decisions"],
                                  "reused": item["reused"]}), flush=True)
                self._save()
        return self._save()

    def _save(self) -> dict[str, Any]:
        natural = lambda items: [item for item in items if Outcome[str(item["outcome"]).upper()]
                                in (Outcome.WIN, Outcome.LOSS)]
        summaries = {}
        for role, items in self.records.items():
            killers = Counter(item["killer"] for item in items if item["killer"] is not None)
            rooms = Counter(item["death_room"] for item in items if item["death_room"] is not None)
            truncations = Counter(item["truncated_by"] for item in items if item["truncated_by"] is not None)
            dominions = Counter(domain for item in items for domain in item["act_dominions"] if domain is not None)
            summaries[role] = {
                "natural": summarize(natural(items)), "including_truncated": summarize(items),
                "truncated_by": dict(sorted(truncations.items())), "killers": dict(sorted(killers.items())),
                "death_rooms": dict(sorted(rooms.items())), "act_dominions": dict(sorted(dominions.items())),
            }
        baseline_by_seed = {item["seed"]: item for item in self.records["baseline"]}
        candidate_by_seed = {item["seed"]: item for item in self.records["candidate"]}
        diagnostics = {}
        for role, items in self.records.items():
            diagnostics[role] = []
            for item in items:
                if item["outcome"] == Outcome.WIN.name.lower():
                    continue
                diagnostics[role].append({"seed": item["seed"], "episode_id": item["episode_id"],
                                          "outcome": item["outcome"], **self._diagnostic_cache[item["episode_id"]]})
        pairs = [{"seed": seed, "baseline": baseline_by_seed.get(seed),
                  "candidate": candidate_by_seed.get(seed)} for seed in self.seeds]
        report = {
            "format": 1, "complete": self.completed == 2 * self.cfg.episodes, "completed_runs": self.completed,
            "recovered_interrupted_episodes": [entry["episode_id"] for entry in self.recovered_interruptions],
            "baseline_reuse": self.baseline_reuse,
            "model_versions": {role: {character: model.model.version for character, model in self.policies[role].models.items()}
                               for role in ("baseline", "candidate")},
            "config": self.config, "summaries": summaries,
            "paired_natural": paired_mcnemar(self.records["baseline"], self.records["candidate"], natural_only=True),
            "paired_including_truncated": paired_mcnemar(self.records["baseline"], self.records["candidate"]),
            "policy_comparison": self._policy_comparison(), "failure_diagnostics": diagnostics, "pairs": pairs,
            "interpretation": "Natural WIN/LOSS is primary; TRUNCATED is not a win and ABORTED is excluded. "
                              "Small paired panels are diagnostics, not evidence of improved win rate or policy diversity.",
        }
        atomic_write(self.root / "evaluation.json", (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode())
        return report

    def _policy_comparison(self) -> dict[str, Any]:
        tagged = []
        observations = {}
        by_seed = {"baseline": defaultdict(list), "candidate": defaultdict(list)}
        for role in ("baseline", "candidate"):
            observations[role] = {}
            for item in self.records[role]:
                records = self._episode_records(item["episode_id"])
                by_seed[role][item["seed"]].append(self._usage_cache[item["episode_id"]])
                for record in records:
                    tagged.append(replace(record, skill_id=role))
                    observations[role][record.observation_sha256] = record
        shared = set(observations["baseline"]) & set(observations["candidate"])
        changed = sum(observations["baseline"][key].chosen.action.key != observations["candidate"][key].chosen.action.key
                      for key in shared)

        def usage_jsd(left: dict[str, int], right: dict[str, int]) -> float | None:
            if not left or not right:
                return None
            l_total, r_total = math.fsum(left.values()), math.fsum(right.values())
            return jensen_shannon({key: value / l_total for key, value in left.items()},
                                  {key: value / r_total for key, value in right.items()})

        usage_pairs = []
        for seed in sorted(set(by_seed["baseline"]) & set(by_seed["candidate"])):
            left = merge_card_usage(by_seed["baseline"][seed])
            right = merge_card_usage(by_seed["candidate"][seed])
            usage_pairs.append({"seed": seed, "baseline": left, "candidate": right,
                                "play_action_jsd": usage_jsd(left["played_card_actions"], right["played_card_actions"]),
                                "card_pick_jsd": usage_jsd(left["picked_cards"], right["picked_cards"])})
        return {
            "shared_observations": len(shared), "paired_action_changes": changed,
            "conditional_action_jsd": conditional_action_jsd(tagged) if shared else None,
            "card_usage_pairs": usage_pairs,
            "note": "Shared-state action differences and card histograms are diagnostics, not proof of run-level "
                    "build diversity; different decisions also change subsequent card opportunities.",
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--training-state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-decisions", type=int, default=0)
    parser.add_argument("--mode", choices=("standard", "dread"))
    parser.add_argument("--ascension", type=int)
    parser.add_argument("--reuse-baseline", type=Path, metavar="EVALUATION.json")
    parser.add_argument("--reuse-baseline-role", choices=("baseline", "candidate"), default="baseline")
    parser.add_argument("--baseline-step-penalty", type=float)
    args = parser.parse_args()
    cfg = from_training_state(args.training_state, args.output, args.experiment, args.episodes,
                              args.start_index, args.max_decisions, args.mode, args.ascension,
                              args.baseline_step_penalty)
    evaluator = PairedEvaluation(cfg, args.training_state, args.reuse_baseline, args.reuse_baseline_role)
    with TrainingStack(evaluator.launch, mode=cfg.mode, log_path=cfg.output / "host.stderr.log") as stack:
        report = evaluator.run(stack)
    comparison = dict(report["policy_comparison"])
    comparison["card_usage_pairs"] = [
        {"seed": pair["seed"], "play_action_jsd": pair["play_action_jsd"],
         "card_pick_jsd": pair["card_pick_jsd"],
         **{role: {key: pair[role][key] for key in ("play_actions", "card_picks",
                                                     "unique_played_cards", "unique_picked_cards")}
            for role in ("baseline", "candidate")}}
        for pair in report["policy_comparison"]["card_usage_pairs"]
    ]
    summary = {"complete": report["complete"], "model_versions": report["model_versions"],
               "summaries": report["summaries"],
               "paired_natural": report["paired_natural"],
               "paired_including_truncated": report["paired_including_truncated"],
               "policy_comparison": comparison, "report": str(cfg.output / "evaluation.json")}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
