"""Persistent on-policy PPO for the isolated, real-game rollout host.

The original Advisor installation and source checkpoints are read-only. Each
character has its own public-observation learner; co-op rewards use the complete
team facts. This is independent per-character PPO, not centralized-critic MAPPO.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from .conditioning import conditioned_learner_class
from .contract import EpisodeSpec, Outcome
from .finetune import _plain, build_segments, validate_ppo_report
from .model_driver import EpisodeRollout, replay_training_episode, run_episode
from .policy import LocalPolicy, PolicyPool, SkillCondition
from .runner import TrainingStack, load_launch, make_spec, scheduled_seed, sha256
from .storage import TrajectoryArchive, atomic_write


def _configs_match(saved: Any, current: Any) -> bool:
    return saved == json.loads(json.dumps(current))


@dataclass(frozen=True)
class TrainerConfig:
    launch: Path
    vocab: Path
    output: Path
    sources: Mapping[str, Path]
    characters: tuple[str, ...] = ("IRONCLAD", "SILENT")
    experiment: str = "continuous-coop-dread-v1"
    mode: str = "dread"
    ascension: int = 10
    joint_seat: int = 0
    decision_cap: int = 0
    step_penalty: float = -0.0001
    temperature: float = 1.0
    episodes_per_update: int = 1
    checkpoint_every: int = 10
    lr: float = 1e-5
    ent_coef: float = 0.001
    micro_batch: int = 64
    banned_cards: tuple[str, ...] = ()
    source_weights: str = "ema"

    def __post_init__(self) -> None:
        characters = tuple(sorted(name.upper() for name in self.characters))
        object.__setattr__(self, "banned_cards", tuple(sorted({name.strip().upper() for name in self.banned_cards
                                                                if name.strip()})))
        object.__setattr__(self, "characters", characters)
        object.__setattr__(self, "sources", {name.upper(): Path(path).resolve()
                                             for name, path in self.sources.items()})
        if not 1 <= len(characters) <= 4 or len(set(characters)) != len(characters):
            raise ValueError("one to four distinct character policies are required")
        if set(self.sources) != set(characters) or not self.experiment:
            raise ValueError("sources must match the lineup and the experiment must be named")
        if not 0 <= self.joint_seat < len(characters) or self.mode not in ("standard", "dread"):
            raise ValueError("invalid joint seat or game mode")
        if not 0 <= self.ascension <= 20 or (self.mode == "dread" and self.ascension != 10):
            raise ValueError("Dread training requires GameMode.Dread at ascension 10")
        if self.decision_cap < 0 or self.episodes_per_update < 1 or self.checkpoint_every < 1:
            raise ValueError("invalid decision cap, batch size or checkpoint interval")
        if self.micro_batch < 1 or not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("invalid PPO micro-batch or sampling temperature")
        if self.source_weights not in ("ema", "online"):
            raise ValueError("source weights must be ema or online")
        if not math.isfinite(self.step_penalty) or self.step_penalty > 0:
            raise ValueError("step penalty must be finite and non-positive; use zero for ablation")
        if not math.isfinite(self.lr) or self.lr <= 0 or not math.isfinite(self.ent_coef) or self.ent_coef < 0:
            raise ValueError("invalid PPO learning rate or entropy coefficient")


class CharacterTrainer:
    def __init__(
        self, character: str, owner: LocalPolicy, stack: TrainingStack, cfg: TrainerConfig,
        ppo_config: Any, *, resume: Path | None = None,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; the existing CPU inference environment is unchanged")
        self.character = character
        self.owner = owner
        self.stack = stack
        self.source = cfg.sources[character]
        self.source_sha256 = sha256(self.source)
        learner_module = importlib.import_module(stack.package + ".learner")
        net = copy.deepcopy(owner.model.net).to(torch.device("cuda")).eval().requires_grad_(True)
        learner_type = conditioned_learner_class(learner_module.Learner)
        self.learner = learner_type(
            net, owner.model.tok, ppo_config, device=torch.device("cuda"),
            fast=False, graphs=False, compile_model=False,
            plan_k=int(getattr(net.config, "plan_slots", 0)),
        )
        self.fresh_optimizer = resume is None
        if resume is None:
            counters = torch.load(self.source, map_location="cpu", weights_only=True)["counters"]
            self.learner.version = int(counters["version"])
            self.learner.updates = int(counters["updates"])
            self.learner.samples_seen = int(counters["samples_seen"])
            self.learner.ema_steps = int(counters.get("ema_steps", 0))
        else:
            self.learner.load(resume)
            if not self.learner.opt.state:
                raise RuntimeError(f"{resume}: restored optimizer has no state")
        self.sync_policy()

    @property
    def version(self) -> int:
        return self.learner.version

    def sync_policy(self) -> None:
        self.owner.sync_weights(self.learner.acting_state_dict(), self.learner.version)

    def update(self, episodes: Sequence[EpisodeRollout]) -> dict[str, Any] | None:
        if not episodes:
            raise ValueError("a learner update needs at least one episode")
        specs = {(episode.spec.step_penalty, episode.spec.skill_id) for episode in episodes}
        if len(specs) != 1 or any(episode.spec.skill_id != self.owner.skill_id for episode in episodes):
            raise ValueError("episodes must share the learner's reward and skill-condition configuration")
        before = self.learner.version
        segments = []
        decisions = 0
        used_episodes = 0
        for episode in episodes:
            if episode.result.outcome is Outcome.ABORTED:
                continue
            points = [point for point in episode.points if point.owner is self.owner]
            if not points:
                continue
            facts = [fact for point, fact in zip(episode.points, episode.facts) if point.owner is self.owner]
            segments.extend(build_segments(
                self.stack, points, facts, episode.terminal_facts, episode.spec, before,
                seed_index=episode.seed_index, result=episode.result,
            ))
            decisions += len(points)
            used_episodes += 1
        if not segments:
            return None
        report = validate_ppo_report(self.learner.update(segments))
        if self.learner.version != before + 1 or self.learner.negative_staleness_samples:
            raise RuntimeError("learner version or staleness accounting is inconsistent")
        if report["staleness_max"] != 0 or not self.learner.opt.state:
            raise RuntimeError("synchronous PPO must have zero staleness and a populated optimizer")
        self.sync_policy()
        return {**report, "version_before": before, "version_after": self.learner.version,
                "decisions": decisions, "episodes": used_episodes, "segments": len(segments)}

    def save(self, path: Path, *, experiment: str, step_penalty: float, decision_cap: int,
             report: Mapping[str, Any] | None) -> None:
        if sha256(self.source) != self.source_sha256:
            raise RuntimeError(f"source checkpoint changed during training: {self.source}")
        extra = dict(self.owner.model.extra)
        extra["rollout_finetune"] = {
            "method": "persistent_upstream_ppo_shared_team_reward",
            "experiment": experiment, "fresh_optimizer": self.fresh_optimizer,
            "source_sha256": self.source_sha256, "step_penalty": step_penalty,
            "decision_cap": decision_cap, "critic": "independent_per_character_public",
            "skill_id": self.owner.skill_id, "banned_cards": sorted(self.owner.condition.banned_cards),
            "metrics": _plain(dict(report)) if report is not None else None,
        }
        self.learner.save(path, extra=extra)


class PPOTrainer:
    def __init__(self, cfg: TrainerConfig) -> None:
        self.cfg = cfg
        self.root = cfg.output.resolve()
        state_path = self.root / "train_state.json"
        if self.root.exists() and not state_path.is_file():
            recoverable = {"vocab", "trajectories", "host.stderr.log", "dread-telemetry.jsonl"}
            unexpected = sorted(path.name for path in self.root.iterdir() if path.name not in recoverable)
            if unexpected:
                raise FileExistsError(f"refusing to initialize over unrecognized files in {self.root}: {unexpected}")
        self.root.mkdir(parents=True, exist_ok=True)
        self.archive = TrajectoryArchive(self.root / "trajectories")
        self.recovered_interruptions = self.archive.recover_incomplete()
        self.vocab_dir = self.root / "vocab"
        source_vocab = cfg.vocab.resolve()
        if self.vocab_dir.exists():
            for name in ("vocab.json", "catalog.json"):
                if sha256(self.vocab_dir / name) != sha256(source_vocab / name):
                    raise ValueError("the experiment vocabulary differs from its source vocabulary")
        else:
            shutil.copytree(source_vocab, self.vocab_dir)
        self.next_iteration = 0
        self.next_seed_index = 0
        self.history: list[dict[str, Any]] = []
        saved = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else None
        models: dict[str, LocalPolicy] = {}
        condition = SkillCondition(cfg.banned_cards)
        for character in cfg.characters:
            checkpoint = self.root / "ckpt" / character / "latest.pt" if saved else cfg.sources[character]
            models[character] = LocalPolicy(checkpoint, self.vocab_dir, temperature=cfg.temperature, condition=condition,
                                            weights="ema" if saved else cfg.source_weights)
        self.policy = PolicyPool(models, cfg.characters, joint_seat=cfg.joint_seat)
        self.launch, environment = load_launch(cfg.launch, self.policy.reset_flags)
        self.environment = environment
        if sha256(self.vocab_dir / "vocab.json") != environment.vocab_sha256 or \
                sha256(self.vocab_dir / "catalog.json") != environment.catalog_sha256:
            raise ValueError("model vocabulary and immutable host vocabulary differ")
        self.stack = TrainingStack(self.launch, mode=cfg.mode, log_path=self.root / "host.stderr.log")
        learner_module = importlib.import_module(self.stack.package + ".learner")
        rollout_module = importlib.import_module(self.stack.package + ".rollout")
        team = len(cfg.characters) > 1
        self.ppo_config = learner_module.PPOConfig(
            epochs=1, minibatch=1024, micro_batch=cfg.micro_batch,
            lr=cfg.lr, ent_coef=cfg.ent_coef, ent_coef_seat_scaled=team,
            grad_clip=0.5, bf16=True,
            gae=rollout_module.GAEConfig(gamma=0.9998, lam=0.99, macro_micro=team),
        )
        self.run_config = {
            "launch": str(cfg.launch.resolve()), "vocab": str(source_vocab),
            "sources": {name: {"path": str(cfg.sources[name]), "sha256": sha256(cfg.sources[name])}
                        for name in cfg.characters},
            "environment": environment.to_dict(), "experiment": cfg.experiment,
            "seed_schedule": "scheduled_seed(experiment, index)", "characters": list(cfg.characters),
            "mode": cfg.mode, "ascension": cfg.ascension, "joint_seat": cfg.joint_seat,
            "decision_cap": cfg.decision_cap, "step_penalty": cfg.step_penalty,
            "temperature": cfg.temperature, "episodes_per_update": cfg.episodes_per_update,
            "checkpoint_every": cfg.checkpoint_every, "ppo": self.ppo_config.to_dict(),
            "host_dist": self.launch["dist"], "shared_team_reward": team,
            "critic": "independent_per_character_public", "fast_path": False,
        }
        if cfg.banned_cards:
            self.run_config["skill_id"] = self.policy.skill_id
            self.run_config["banned_cards"] = list(cfg.banned_cards)
        if cfg.source_weights != "ema":
            self.run_config["source_weights"] = cfg.source_weights
        self.run_config = json.loads(json.dumps(self.run_config))
        if saved is not None:
            if saved.get("format") != 1 or not _configs_match(saved.get("config"), self.run_config):
                raise ValueError("training configuration or immutable environment differs; refusing to resume")
            self.next_iteration = saved["next_iteration"]
            self.next_seed_index = saved["next_seed_index"]
            if self.next_iteration < 0 or self.next_seed_index != self.next_iteration * cfg.episodes_per_update:
                raise ValueError("invalid seed schedule position in train_state.json")
        self.learners: dict[str, CharacterTrainer] = {}
        for character, owner in models.items():
            resume = None
            if saved is not None:
                record = saved["learners"][character]
                resume = self.root / record["checkpoint"]
                if sha256(resume) != record["sha256"]:
                    raise ValueError(f"checkpoint hash mismatch while restoring {character}: {resume}")
            trainer = CharacterTrainer(character, owner, self.stack, cfg, self.ppo_config, resume=resume)
            self.learners[character] = trainer
            if saved is not None:
                record = saved["learners"][character]
                if trainer.version != record["version"] or trainer.learner.updates != record["updates"]:
                    raise ValueError(f"learner counters differ from train_state.json for {character}")
        self.resumed = saved is not None
        history_path = self.root / "history.jsonl"
        if history_path.is_file():
            self.history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines()
                            if line.strip()]
            if len(self.history) != self.next_iteration:
                raise ValueError("history and train_state.json disagree about completed iterations")

    def _spec(self, seed: str) -> EpisodeSpec:
        return make_spec(
            self.environment, list(self.cfg.characters), self.cfg.mode, self.cfg.ascension, seed,
            policy_version=self.policy.version, skill_id=self.policy.skill_id,
            step_penalty=self.cfg.step_penalty, decision_cap=self.cfg.decision_cap,
            experiment=self.cfg.experiment,
        )

    def run_iteration(self) -> dict[str, Any]:
        rollouts: list[EpisodeRollout] = []
        for offset in range(self.cfg.episodes_per_update):
            index = self.next_seed_index + offset
            seed = scheduled_seed(self.cfg.experiment, index)
            spec = self._spec(seed)
            try:
                _, records, result = self.archive.read(spec.episode_id)
            except KeyError:
                rollout = run_episode(self.policy, self.stack, spec, self.archive, collect_training=True)
            else:
                if result.outcome is Outcome.ABORTED:
                    rollout = EpisodeRollout(spec, [], [], None, result,
                                             {"episode_id": spec.episode_id, "decisions": len(records)}, [], [])
                else:
                    rollout = replay_training_episode(self.policy, self.stack, spec, self.archive)
            rollout.seed_index = index
            rollouts.append(rollout)
        reports = {character: learner.update(rollouts) for character, learner in self.learners.items()}
        iteration = self.next_iteration + 1
        for character, learner in self.learners.items():
            directory = self.root / "ckpt" / character
            learner.save(directory / "latest.pt", experiment=self.cfg.experiment,
                         step_penalty=self.cfg.step_penalty, decision_cap=self.cfg.decision_cap,
                         report=reports[character])
            if iteration % self.cfg.checkpoint_every == 0 and reports[character] is not None:
                learner.save(directory / f"u{learner.version}.pt", experiment=self.cfg.experiment,
                             step_penalty=self.cfg.step_penalty, decision_cap=self.cfg.decision_cap,
                             report=reports[character])
        entry = {
            "iteration": iteration, "seed_indices": list(range(self.next_seed_index,
                                                               self.next_seed_index + len(rollouts))),
            "seeds": [rollout.spec.seed for rollout in rollouts],
            "episode_ids": [rollout.spec.episode_id for rollout in rollouts],
            "outcomes": [rollout.result.outcome.name.lower() for rollout in rollouts],
            "truncated_by": [rollout.result.truncated_by for rollout in rollouts],
            "floors": [rollout.result.total_floor for rollout in rollouts],
            "decisions": [rollout.entry["decisions"] for rollout in rollouts],
            "replayed": [bool(rollout.entry.get("replayed")) for rollout in rollouts],
            "entropy": [sum(rollout.entropies) / len(rollout.entropies) if rollout.entropies else None
                        for rollout in rollouts],
            "models": reports,
            "note": "training diagnostics only; use independent fixed-seed natural outcomes for evaluation",
        }
        self.history.append(entry)
        self.next_iteration = iteration
        self.next_seed_index += len(rollouts)
        self._save_state()
        return entry

    def _save_state(self) -> None:
        learners = {}
        for character, learner in self.learners.items():
            checkpoint = self.root / "ckpt" / character / "latest.pt"
            learners[character] = {
                "checkpoint": str(checkpoint.relative_to(self.root)), "sha256": sha256(checkpoint),
                "version": learner.version, "updates": learner.learner.updates,
                "samples_seen": learner.learner.samples_seen,
                "optimizer_entries": len(learner.learner.opt.state),
                "fresh_optimizer": learner.fresh_optimizer,
            }
        state = {"format": 1, "config": self.run_config, "next_iteration": self.next_iteration,
                 "next_seed_index": self.next_seed_index, "learners": learners}
        atomic_write(self.root / "history.jsonl",
                     ("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in self.history)).encode("utf-8"))
        atomic_write(self.root / "train_state.json",
                     (json.dumps(state, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))

    def verify_restore(self) -> dict[str, Any]:
        if not self.resumed:
            raise ValueError("no checkpoint was restored")
        for character, learner in self.learners.items():
            if learner.fresh_optimizer or not learner.learner.opt.state:
                raise RuntimeError(f"{character}: restore did not preserve the optimizer")
            cpu = learner.owner.model.net.state_dict()
            for name, value in learner.learner.model.state_dict().items():
                if not torch.equal(cpu[name], value.detach().cpu()):
                    raise RuntimeError(f"{character}: acting weights differ from the restored learner: {name}")
        return {"restored": True, "next_iteration": self.next_iteration, "next_seed_index": self.next_seed_index,
                "models": {name: {"version": learner.version, "updates": learner.learner.updates,
                                  "optimizer_entries": len(learner.learner.opt.state), "fresh_optimizer": False}
                           for name, learner in self.learners.items()}}


def _parse_models(items: Sequence[str]) -> dict[str, Path]:
    models = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not path:
            raise ValueError(f"--model needs CHARACTER=CHECKPOINT: {item}")
        models[name.upper()] = Path(path)
    return models


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--launch", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, metavar="CHARACTER=CHECKPOINT")
    parser.add_argument("--characters", default="IRONCLAD,SILENT")
    parser.add_argument("--experiment")
    parser.add_argument("--mode", choices=("standard", "dread"), default="dread")
    parser.add_argument("--ascension", type=int, default=10)
    parser.add_argument("--joint-seat", type=int, default=0)
    parser.add_argument("--max-decisions", type=int, default=0)
    parser.add_argument("--step-penalty", type=float, default=-0.0001)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--episodes-per-update", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--ent-coef", type=float, default=0.001)
    parser.add_argument("--micro-batch", type=int, default=64)
    parser.add_argument("--ban", action="append", default=[], metavar="CARD")
    parser.add_argument("--source-weights", choices=("ema", "online"), default="ema")
    parser.add_argument("--verify-restore", action="store_true")
    args = parser.parse_args()
    if args.iterations < 0:
        raise ValueError("iterations must be non-negative")
    experiment = args.experiment or ("conditional-coop-dread-v1" if args.ban else "continuous-coop-dread-v1")
    cfg = TrainerConfig(
        args.launch, args.vocab, args.output, _parse_models(args.model),
        tuple(name.strip().upper() for name in args.characters.split(",")), experiment,
        args.mode, args.ascension, args.joint_seat, args.max_decisions, args.step_penalty,
        args.temperature, args.episodes_per_update, args.checkpoint_every, args.lr,
        args.ent_coef, args.micro_batch, banned_cards=tuple(args.ban), source_weights=args.source_weights,
    )
    trainer = PPOTrainer(cfg)
    if args.verify_restore:
        print(json.dumps(trainer.verify_restore(), indent=2))
        return 0
    print(json.dumps({"status": "resumed" if trainer.resumed else "initialized",
                      "experiment": cfg.experiment, "next_iteration": trainer.next_iteration,
                      "next_seed_index": trainer.next_seed_index,
                      "recovered_interrupted_episodes": len(trainer.recovered_interruptions),
                      "versions": {name: learner.version for name, learner in trainer.learners.items()},
                      "fresh_optimizers": {name: learner.fresh_optimizer
                                           for name, learner in trainer.learners.items()}}), flush=True)
    with trainer.stack:
        for _ in range(args.iterations):
            entry = trainer.run_iteration()
            console = dict(entry)
            console["models"] = {
                name: None if report is None else {
                    key: report[key] for key in ("version_before", "version_after", "decisions", "approx_kl",
                                                 "loss_pi", "loss_v", "entropy", "grad_norm", "nonfinite_skipped",
                                                 "illegal_chosen", "staleness_max")
                } for name, report in entry["models"].items()
            }
            print(json.dumps(console, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
