from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_SERVER = Path(__file__).resolve().parents[1]
if str(_SERVER) not in sys.path:
    sys.path.insert(0, str(_SERVER))

from rollout.contract import (
    ActionRef,
    Candidate,
    DecisionRecord,
    EnvironmentSpec,
    EpisodeResult,
    EpisodeSpec,
    Outcome,
    ReplayMismatch,
    observation_fingerprint,
    scheduled_seed,
    verify_replay_step,
)
from rollout.explain import compare_candidates
from rollout.metrics import (
    conditional_action_jsd,
    entropy,
    jensen_shannon,
    mcnemar_exact,
    paired_mcnemar,
    skill_condition_report,
    summarize,
    wilson_interval,
)
from rollout.rewards import StepPenalty, add_step_penalty
from rollout.runner import read_dread_result
from rollout.policy import PolicyPool, SkillCondition, project_for_seat, strip_calc6r6
from rollout.storage import StorageError, TrajectoryArchive
from rollout.upstream import result_from_terminal, validate_initial_frame
from spire import schema as S
from spire.proto import fnv1a32, parse_frame


def _i32(value: int) -> int:
    return value - (1 << 32) if value >= (1 << 31) else value


def make_frame(
    *, step: int = 0, n_seats: int = 2, acting: int = 1, action_seats: tuple[int, ...] = (0, 1),
    result: int = int(S.Result.IN_PROGRESS), reason: int = 0, mode: int = 2,
    ascension: int = 10, episode_id: int = 3, host_us: int = 0, hp: int = 50,
    card_ids: tuple[int, ...] | None = None, verbs: tuple[int, ...] | None = None,
    entrant_number: int | None = None,
) -> object:
    tables = [np.zeros((0, int(S.N_COLS[tid])), dtype=np.int32) for tid in range(int(S.N_TABLES))]
    seats = np.zeros((n_seats, int(S.N_COLS[S.Table.SEATS])), dtype=np.int32)
    seats[:, int(S.SeatCol.HP)] = hp
    seats[:, int(S.SeatCol.MAX_HP)] = 80
    tables[int(S.Table.SEATS)] = seats
    cards = np.zeros((len(action_seats), int(S.N_COLS[S.Table.CARDS])), dtype=np.int32)
    cards[:, int(S.CardCol.ZONE)] = int(S.Zone.HAND)
    cards[:, int(S.CardCol.SEAT)] = np.arange(len(action_seats))
    cards[:, int(S.CardCol.POS)] = np.arange(len(action_seats))
    cards[:, int(S.CardCol.COUNT)] = 1
    if card_ids is not None:
        cards[:, int(S.CardCol.CARD_ID)] = card_ids
    tables[int(S.Table.CARDS)] = cards
    if entrant_number is not None:
        values = np.zeros((2, int(S.N_COLS[int(S.Table.VARS)])), dtype=np.int32)
        values[:, int(S.VarCol.OWNER_TABLE)] = int(S.Table.OPTIONS)
        values[:, int(S.VarCol.OWNER_ROW)] = [0, 1]
        values[:, int(S.VarCol.VAR_ID)] = 135
        values[:, int(S.VarCol.SHOWN)] = entrant_number
        values[:, int(S.VarCol.BASE)] = entrant_number
        values[:, int(S.VarCol.ENCHANTED)] = entrant_number
        tables[int(S.Table.VARS)] = values
    actions = np.zeros((len(action_seats), int(S.N_COLS[S.Table.ACTIONS])), dtype=np.int32)
    for i, seat in enumerate(action_seats):
        actions[i] = [int(verbs[i]) if verbs is not None else int(S.Verb.PLAY_CARD) + i,
                      seat, int(S.Table.CARDS), i, i + 1, 2, 0]
    tables[int(S.Table.ACTIONS)] = actions
    header = np.zeros(int(S.HEADER_LEN), dtype="<i4")
    header[int(S.H.MAGIC)] = _i32(int(S.FRAME_MAGIC))
    header[int(S.H.SCHEMA_VERSION)] = int(S.SCHEMA_VERSION)
    header[int(S.H.MSG_TYPE)] = int(S.MsgType.OBS if result == S.Result.IN_PROGRESS else S.MsgType.TERMINAL)
    header[int(S.H.VOCAB_HASH)] = 123
    header[int(S.H.CATALOG_HASH)] = 456
    header[int(S.H.EPISODE_ID)] = episode_id
    header[int(S.H.STEP_ID)] = step
    header[int(S.H.FRAME_BYTES)] = int(S.DATA_OFFSET) + sum(t.nbytes for t in tables)
    header[int(S.H.N_TABLES)] = int(S.N_TABLES)
    header[int(S.H.GLOBAL_LEN)] = int(S.GLOBAL_LEN)
    header[int(S.H.FLAGS)] = 0 if result == S.Result.IN_PROGRESS else int(S.FrameFlag.TERMINAL)
    header[int(S.H.RESULT)] = result
    header[int(S.H.N_ACTIONS)] = len(action_seats)
    header[int(S.H.HOST_US)] = host_us
    glob = np.zeros(int(S.GLOBAL_LEN), dtype="<i4")
    glob[int(S.G.N_SEATS)] = n_seats
    glob[int(S.G.ACTING_SEAT)] = acting
    glob[int(S.G.GAME_MODE)] = mode
    glob[int(S.G.ASCENSION)] = ascension
    glob[int(S.G.TERMINAL_REASON)] = reason
    glob[int(S.G.ABORT_REASON)] = 4 if result == S.Result.ABORTED else 0
    directory = np.zeros((int(S.N_TABLES), int(S.DIR_STRIDE)), dtype="<i4")
    offset = int(S.DATA_OFFSET)
    blobs = []
    for tid, table in enumerate(tables):
        raw = table.tobytes()
        directory[tid] = [tid, len(table), int(S.N_COLS[tid]), offset, _i32(fnv1a32(raw))]
        blobs.append(raw)
        offset += len(raw)
    return parse_frame(header.tobytes() + glob.tobytes() + directory.tobytes() + b"".join(blobs),
                       verify_hashes=True)


def env(*, reset_flags: int = 795) -> EnvironmentSpec:
    return EnvironmentSpec("v0.115.0", "1" * 64, "2" * 64, "3" * 64, "4" * 64, reset_flags)


def spec(*, seed: str = "000000000001", mode: str = "dread", ascension: int = 10,
         skill: str = "unconditioned", reset_flags: int = 795) -> EpisodeSpec:
    return EpisodeSpec(env(reset_flags=reset_flags), seed, ("IRONCLAD", "SILENT"), mode, ascension,
                       skill_id=skill)


def decision(*, frame: object | None = None, skill: str = "unconditioned",
             probabilities: tuple[float, ...] = (0.8, 0.2)) -> DecisionRecord:
    frame = make_frame() if frame is None else frame
    chosen = min(1, len(probabilities) - 1) if probabilities[min(1, len(probabilities) - 1)] > 0 else 0
    return DecisionRecord.from_frame(frame, probabilities=probabilities, action_index=chosen,
                                     logp=math.log(probabilities[chosen]), value=0.2,
                                     entropy=entropy(probabilities), policy_version="v1", skill_id=skill)


class ContractTests(unittest.TestCase):
    def test_seed_schedule_is_stable_and_dread_is_explicit(self) -> None:
        self.assertEqual(scheduled_seed("coop-dread", 3), scheduled_seed("coop-dread", 3))
        self.assertNotEqual(scheduled_seed("coop-dread", 3), scheduled_seed("coop-standard", 3))
        self.assertRegex(scheduled_seed("coop-dread", 3), r"^[0-9A-HJ-NP-Z]{12}$")
        self.assertEqual(spec().characters, ("IRONCLAD", "SILENT"))
        self.assertNotIn("decision_cap", spec().to_dict())
        capped = EpisodeSpec.from_dict({**spec().to_dict(), "decision_cap": 16})
        self.assertEqual(capped.decision_cap, 16)
        self.assertNotEqual(capped.episode_id, spec().episode_id)
        with self.assertRaisesRegex(ValueError, "not ordinary A10"):
            spec(mode="dread", ascension=0)

    def test_multiseat_action_masks_survive_recording(self) -> None:
        record = decision()
        self.assertEqual(record.acting_seat, 1)
        self.assertEqual(record.chosen.action.seat, 1)
        self.assertEqual(record.seat_masks(2), ((True, False), (False, True)))
        self.assertEqual(DecisionRecord.from_dict(record.to_dict()), record)

    def test_joint_combat_preserves_per_action_seats(self) -> None:
        record = decision(frame=make_frame(acting=-1, action_seats=(0, 1)))
        self.assertEqual(record.acting_seat, -1)
        self.assertEqual(record.chosen.action.seat, 1)
        self.assertEqual(record.seat_masks(2), ((True, False), (False, True)))

    def test_duplicate_character_seats_have_independent_trackers(self) -> None:
        model = SimpleNamespace(reset_flags=795, version="test", skill_id="unconditioned",
                                model=SimpleNamespace(make_trackers=object))
        pool = PolicyPool({"IRONCLAD": model}, ("IRONCLAD", "IRONCLAD"))
        self.assertIsNot(pool._states[0], pool._states[1])

    def test_replay_checks_the_acting_character_version(self) -> None:
        marker = object()
        model = SimpleNamespace(reset_flags=795, version="v1", skill_id="unconditioned",
                                model=SimpleNamespace(make_trackers=object),
                                replay_point=lambda *args, **kwargs: marker)
        pool = PolicyPool({"IRONCLAD": model}, ("IRONCLAD", "IRONCLAD"))
        self.assertIs(pool.replay_point(make_frame(), decision()), marker)
        mismatched = DecisionRecord.from_dict({**decision().to_dict(), "policy_version": "other"})
        with self.assertRaisesRegex(ValueError, "character learner"):
            pool.replay_point(make_frame(), mismatched)

    def test_skill_condition_filters_only_banned_card_actions(self) -> None:
        from spire.vocab import Vocab

        vocab = Vocab.load(_SERVER.parent / "vocab/vocab.json")
        frame = make_frame(card_ids=(vocab.id("card", "SHIV"), vocab.id("card", "STRIKE_SILENT")))
        condition = SkillCondition(["shiv"])
        self.assertEqual(condition.id, "ban_SHIV")
        condition.validate(vocab)
        self.assertEqual(condition.legal_mask(frame, vocab).tolist(), [False, True])
        conditions = {"unconditioned": SkillCondition(), "ban_SHIV": condition}
        report = skill_condition_report([
            decision(frame=frame, probabilities=(1.0, 0.0)),
            decision(frame=frame, skill="ban_SHIV", probabilities=(0.0, 1.0)),
        ], vocab, conditions)
        self.assertEqual(report["conditions"]["ban_SHIV"]["affected_decisions"], 1)
        self.assertEqual(report["conditions"]["ban_SHIV"]["masked_candidates"], 1)
        self.assertEqual(report["shared_contexts"], 1)
        self.assertAlmostEqual(report["jsd"], math.log(2))
        with self.assertRaisesRegex(ValueError, "unknown cards"):
            SkillCondition(["NOT_A_CARD"]).validate(vocab)

    def test_joint_policy_filters_actions_before_inference(self) -> None:
        from spire.vocab import Vocab

        projected = project_for_seat(make_frame(acting=-1, action_seats=(0, 1)), 1,
                                     Vocab.load(_SERVER.parent / "vocab/vocab.json"))
        self.assertEqual(projected.proj_to_orig, (1,))
        self.assertEqual(projected.frame.n_actions, 1)
        self.assertEqual(projected.frame.actions[0, 1], 0)

    def test_fingerprint_ignores_transport_counters_not_state(self) -> None:
        first = make_frame(step=0, host_us=1)
        second = make_frame(step=0, host_us=999, episode_id=999)
        self.assertEqual(observation_fingerprint(first.payload), observation_fingerprint(second.payload))
        changed = make_frame(step=0, hp=49)
        self.assertNotEqual(observation_fingerprint(first.payload), observation_fingerprint(changed.payload))

    def test_display_only_entrant_number_is_normalized_not_other_state(self) -> None:
        from rollout.contract import display_only_var_ids
        from spire.vocab import Vocab

        vocab = Vocab.load(_SERVER.parent / ".rollout/checkpoints-v01150/vocab/vocab.json")
        ids = display_only_var_ids(vocab)
        self.assertEqual(ids, (135,))
        first = make_frame(entrant_number=895)
        second = make_frame(entrant_number=851)
        self.assertNotEqual(observation_fingerprint(first.payload), observation_fingerprint(second.payload))
        self.assertEqual(observation_fingerprint(first.payload, ids), observation_fingerprint(second.payload, ids))
        record = DecisionRecord.from_frame(first, probabilities=(0.8, 0.2), action_index=1,
                                           logp=math.log(0.2), value=0.2, entropy=0.5,
                                           policy_version="v1", volatile_var_ids=ids)
        self.assertEqual(DecisionRecord.from_dict(record.to_dict()), record)
        verify_replay_step(record, second)
        with self.assertRaises(ReplayMismatch):
            verify_replay_step(record, make_frame(hp=49, entrant_number=895))

    def test_replay_checks_observation_and_typed_actions(self) -> None:
        expected = decision()
        verify_replay_step(expected, make_frame(step=0, episode_id=100))
        with self.assertRaisesRegex(ReplayMismatch, "fingerprint mismatch"):
            verify_replay_step(expected, make_frame(step=0, ascension=9))
        with self.assertRaisesRegex(ReplayMismatch, "step 0"):
            verify_replay_step(expected, make_frame(step=1))

    def test_probabilities_cover_all_legal_actions(self) -> None:
        with self.assertRaisesRegex(ValueError, "one entry per legal"):
            decision(probabilities=(1.0,))
        with self.assertRaisesRegex(ValueError, "sum to one"):
            decision(probabilities=(0.9, 0.9))


class StorageTests(unittest.TestCase):
    def test_resume_dedup_and_orphan_manifest_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive = TrajectoryArchive(tmp)
            writer = archive.begin(spec())
            assert writer is not None
            writer.append(decision())
            writer.close()
            writer.partial.write_bytes(writer.partial.read_bytes() + b'{"incomplete":')
            resumed = TrajectoryArchive(tmp).begin(spec())
            assert resumed is not None
            self.assertEqual(resumed.resume_from, 1)
            resumed.append(decision(frame=make_frame(step=1)))
            entry = resumed.finish(EpisodeResult(Outcome.WIN, total_floor=42))
            self.assertEqual(entry["decisions"], 2)
            self.assertIsNone(TrajectoryArchive(tmp).begin(spec()))
            _, records, result = TrajectoryArchive(tmp).read(spec().episode_id)
            self.assertEqual(len(records), 2)
            self.assertIs(result.outcome, Outcome.WIN)
            Path(tmp, "manifest.json").unlink()
            recovered = TrajectoryArchive(tmp)
            self.assertEqual(recovered.read(spec().episode_id)[1], records)
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])

    def test_truncated_and_aborted_are_not_wins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive = TrajectoryArchive(tmp)
            writer = archive.begin(spec())
            assert writer is not None
            writer.append(decision())
            entry = writer.truncate("max_policy_decisions", floor=9)
            self.assertNotEqual(entry["result"]["outcome"], "win")
            self.assertTrue(entry["training_eligible"])
            other = spec(seed="000000000002")
            writer = archive.begin(other)
            assert writer is not None
            aborted = writer.abort("host timeout")
            self.assertFalse(aborted["training_eligible"])
            summary = summarize([entry["result"], aborted["result"]])
            self.assertEqual(summary["win_rate"], 0.0)
            self.assertEqual(summary["evaluated"], 1)

    def test_interrupted_partials_are_published_without_fabricating_outcomes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive = TrajectoryArchive(tmp)
            writer = archive.begin(spec())
            assert writer is not None
            writer.append(decision())
            writer.close()
            completed = spec(seed="000000000002")
            writer = archive.begin(completed)
            assert writer is not None
            writer.append(decision())
            result = EpisodeResult(Outcome.LOSS, total_floor=7)
            assert writer._stream is not None
            writer._stream.write((json.dumps({"record": "result", "data": result.to_dict()}) + "\n").encode())
            writer.close()
            recovered = TrajectoryArchive(tmp).recover_incomplete()
            self.assertEqual(len(recovered), 2)
            archive = TrajectoryArchive(tmp)
            interrupted = archive.read(spec().episode_id)[2]
            self.assertIs(interrupted.outcome, Outcome.ABORTED)
            self.assertEqual(interrupted.failure, "process_interrupted")
            self.assertFalse(interrupted.training_eligible)
            self.assertEqual(archive.read(completed.episode_id)[2], result)
            self.assertEqual(list(Path(tmp).glob("*.partial")), [])

    def test_hash_validation_and_private_hidden_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "private archive"):
                TrajectoryArchive(tmp).begin(spec(reset_flags=795 | (1 << 10)))
            writer = TrajectoryArchive(tmp, private=True).begin(spec(reset_flags=795 | (1 << 10)))
            assert writer is not None
            entry = writer.truncate("test")
            Path(tmp, entry["file"]).write_bytes(b"corrupt")
            with self.assertRaises(StorageError):
                TrajectoryArchive(tmp, private=True).read(spec(reset_flags=795 | (1 << 10)).episode_id)


@dataclass
class FakeTargets:
    rewards: np.ndarray
    components: dict
    components64: dict
    outcome: object


class RewardAndMetricTests(unittest.TestCase):
    def test_step_penalty_once_and_zero_ablation(self) -> None:
        penalty = StepPenalty()
        self.assertEqual(penalty.for_decisions(4), -0.0004)
        adjusted = penalty.apply([0.2, 0.3], [True, False])
        self.assertAlmostEqual(adjusted[0], 0.1999)
        self.assertEqual(adjusted[1], 0.3)
        self.assertEqual(StepPenalty(0).apply([0.2]), (0.2,))
        with self.assertRaises(ValueError):
            StepPenalty(0.1)
        base = np.array([0.1, 0.2], dtype=np.float32)
        target = FakeTargets(base, {"floor": base.copy()}, {"floor": base.astype(np.float64)},
                             SimpleNamespace(dropped=False))
        changed = add_step_penalty(target, penalty)
        np.testing.assert_allclose(changed.rewards, base - 0.0001, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(target.rewards, base)
        self.assertEqual(changed.components64["step"].dtype, np.float64)
        with self.assertRaisesRegex(ValueError, "already"):
            add_step_penalty(changed, penalty)

    def test_statistics_and_diversity(self) -> None:
        lo, hi = wilson_interval(50, 100)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertEqual(wilson_interval(0, 0), (0.0, 0.0))
        self.assertAlmostEqual(mcnemar_exact(1, 9), 22 / 1024)
        self.assertAlmostEqual(jensen_shannon({"a": 1.0}, {"b": 1.0}), math.log(2))
        shiv = decision(skill="shiv", probabilities=(1.0, 0.0))
        poison = decision(skill="poison", probabilities=(0.0, 1.0))
        self.assertAlmostEqual(conditional_action_jsd([shiv, poison]), math.log(2))
        before = [{"seed": str(i), "outcome": "win"} for i in range(4)]
        after = [{"seed": "0", "outcome": "loss"}, {"seed": "1", "outcome": "truncated"},
                 {"seed": "2", "outcome": "win"}, {"seed": "3", "outcome": "aborted"}]
        paired = paired_mcnemar(before, after)
        self.assertEqual(paired["win_to_nonwin"], 2)
        self.assertEqual(paired["excluded_incomplete"], 1)
        self.assertEqual(paired["mcnemar_exact_p"], 0.5)
        natural = paired_mcnemar(before, after, natural_only=True)
        self.assertEqual(natural["excluded_incomplete"], 2)
        self.assertEqual(natural["win_to_nonwin"], 1)
        self.assertEqual(natural["nonwin_to_win"], 0)

    def test_explanation_is_not_a_causal_claim(self) -> None:
        comparison = compare_candidates(decision(), {0: 0.4, 1: 0.2})
        self.assertEqual(comparison.top.index, 0)
        self.assertAlmostEqual(comparison.probability_gap, 0.6)
        self.assertAlmostEqual(comparison.value_gap, 0.2)
        self.assertEqual(comparison.evidence, "model_revaluation")
        self.assertFalse(comparison.causal)


class UpstreamAdapterTests(unittest.TestCase):
    def test_dread_seat_and_terminal_semantics(self) -> None:
        vocab = SimpleNamespace(categories={"enum:GameMode": SimpleNamespace(index={"Standard": 1, "Dread": 2})})
        validate_initial_frame(make_frame(), spec(), vocab)
        with self.assertRaisesRegex(ValueError, "ordinary A10"):
            validate_initial_frame(make_frame(mode=1), spec(), vocab)
        with self.assertRaisesRegex(ValueError, "expected 2 seats"):
            validate_initial_frame(make_frame(n_seats=1), spec(), vocab)
        truncated = result_from_terminal(make_frame(result=int(S.Result.LOSS),
                                                   reason=int(S.TerminalReason.OTHER_TRUNCATION)))
        self.assertIs(truncated.outcome, Outcome.TRUNCATED)
        aborted = result_from_terminal(make_frame(result=int(S.Result.ABORTED),
                                                 reason=int(S.TerminalReason.ABORTED)))
        self.assertIs(aborted.outcome, Outcome.ABORTED)
        self.assertEqual(aborted.final_hps, (50, 50))

    def test_calc6r6_trailer_stripping_preserves_calc6(self) -> None:
        sys.path.insert(0, str(_SERVER / "tests"))
        from test_multiseat import _pack_frame
        from spire.vocab import Vocab

        vocab = Vocab.load(_SERVER.parent / "vocab/vocab.json")
        tables = [np.zeros((0, int(S.N_COLS[tid])), dtype=np.int32) for tid in range(int(S.N_TABLES))]
        tables[int(S.Table.ACTIONS)] = np.array([
            [int(S.Verb.END_TURN), 0, -1, -1, -1, 0, 0],
            [int(S.Verb.PLAY_CARD), 0, int(S.Table.CARDS), 0, 2, 0, 0],
        ], dtype=np.int32)
        extra = [(16, np.zeros((0, int(S.FORECAST_N_COLS)), dtype=np.int32))]
        extra += [(17 + i, np.zeros((0, int(S.CALC_N_COLS[i])), dtype=np.int32)) for i in range(3)]
        extra += [(20, np.zeros((0, int(S.STRUCT_REF_N_COLS)), dtype=np.int32))]
        extra += [(21 + i, np.zeros((0, int(S.PUB_V2_N_COLS[i])), dtype=np.int32)) for i in range(6)]
        extra += [(27 + i, np.zeros((0, int(S.CALC5_N_COLS[i])), dtype=np.int32)) for i in range(3)]
        extra += [(30 + i, np.zeros((0, int(S.CALC6_N_COLS[i])), dtype=np.int32)) for i in range(2)]
        extra += [(32 + i, np.zeros((0, int(S.CALC6R6_N_COLS[i])), dtype=np.int32)) for i in range(2)]
        glob = np.zeros(int(S.GLOBAL_LEN), dtype=np.int32)
        glob[int(S.G.N_SEATS)] = 1
        frame = _pack_frame(vocab=vocab, catalog_hash=123, gvals=glob, tables=tables, extra_trailers=extra)
        stripped = strip_calc6r6(frame)
        self.assertEqual(stripped.header[int(S.H.N_TABLES)], 32)
        self.assertIsNone(stripped.c6r6_off)
        self.assertIsNotNone(stripped.calc6_table(0))
        self.assertEqual(stripped.n_actions, 2)
        self.assertEqual(stripped.gvals, frame.gvals)
        self.assertEqual(len(stripped.payload), frame.c6r6_off[0] * 4 - int(S.DIR_STRIDE * S.WORD))

    def test_dread_telemetry_is_bound_to_episode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dread.jsonl"
            episode = spec()
            record = {"seed": episode.seed, "characters": list(episode.characters), "dread": True,
                      "ascension": 10, "result": "Loss", "floor": 7, "domains": ["AEONGLASS", None],
                      "killer": "CULTISTS_NORMAL", "death_room": "Combat"}
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            result = read_dread_result(EpisodeResult(Outcome.LOSS, total_floor=7), episode, path)
            self.assertEqual(result.act_dominions, ("AEONGLASS", None))
            self.assertEqual(result.killer, "CULTISTS_NORMAL")
            self.assertEqual(result.death_room, "Combat")
            record["dread"] = False
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dread mismatch"):
                read_dread_result(result, episode, path)


class PersistentTrainingTests(unittest.TestCase):
    def _trainer(self):
        from rollout.training import CharacterTrainer

        trainer = CharacterTrainer.__new__(CharacterTrainer)
        trainer.owner = SimpleNamespace(skill_id="unconditioned")
        trainer.stack = object()
        trainer.learner = SimpleNamespace(version=244775, negative_staleness_samples=0,
                                         opt=SimpleNamespace(state={"parameter": {}}))
        calls = []
        updates = []

        def update(segments):
            calls.append([int(segment.policy_version[0]) for segment in segments])
            assert all(int(segment.policy_version[0]) == trainer.learner.version for segment in segments)
            trainer.learner.version += 1
            updates.append(segments)
            return {"loss_pi": 0.1, "approx_kl": 0.0, "entropy": 0.2,
                    "nonfinite_skipped": 0, "illegal_chosen": 0, "staleness_max": 0}

        trainer.learner.update = update
        optimizer = trainer.learner.opt
        synced = []
        trainer.sync_policy = lambda: synced.append(trainer.learner.version)
        return trainer, calls, updates, optimizer, synced

    def _episode(self, owner, index: int, outcome: Outcome = Outcome.TRUNCATED):
        return SimpleNamespace(
            spec=spec(seed=f"{index + 1:012d}"), points=[SimpleNamespace(owner=owner)],
            facts=[SimpleNamespace(n_actions=2)], terminal_facts=object(),
            result=EpisodeResult(outcome, truncated_by="decision_cap" if outcome is Outcome.TRUNCATED else None,
                                 failure="test abort" if outcome is Outcome.ABORTED else None),
            seed_index=index,
        )

    def test_updates_share_version_and_keep_optimizer(self) -> None:
        trainer, calls, updates, optimizer, synced = self._trainer()
        episodes = [self._episode(trainer.owner, 0), self._episode(trainer.owner, 1)]
        with patch("rollout.training.build_segments", side_effect=lambda *args, **kwargs: [
                SimpleNamespace(policy_version=np.asarray([args[5]]))]) as segments:
            report = trainer.update(episodes)
        assert report is not None
        self.assertEqual(calls, [[244775, 244775]])
        self.assertEqual(report["decisions"], 2)
        self.assertEqual(report["version_after"], 244776)
        self.assertIs(trainer.learner.opt, optimizer)
        self.assertEqual(synced, [244776])
        self.assertEqual(len(updates[0]), 2)
        self.assertEqual(segments.call_args_list[0].kwargs["seed_index"], 0)
        self.assertEqual(segments.call_args_list[1].kwargs["seed_index"], 1)
        with patch("rollout.training.build_segments", return_value=[SimpleNamespace(
                policy_version=np.asarray([trainer.learner.version]))]):
            trainer.update([self._episode(trainer.owner, 2)])
        self.assertEqual(calls[-1], [244776])
        self.assertIs(trainer.learner.opt, optimizer)

    def test_long_episode_segments_preserve_every_decision_and_step_penalty(self) -> None:
        from rollout.finetune import build_segments
        from rollout.policy import PolicyPoint
        from rollout.runner import TrainingStack

        with tempfile.TemporaryDirectory() as tmp:
            launch = json.loads((_SERVER.parent / ".rollout/spirenet-v01150/rollout-host.json").read_text())
            stack = TrainingStack(launch, mode="dread", log_path=Path(tmp) / "host.log")
            owner = object()
            points = [PolicyPoint(owner, 0, SimpleNamespace(n_actions=1), 0, 0.0, 0.1)
                      for _ in range(257)]
            facts = [stack.rewards.frame_facts(make_frame(step=i)) for i in range(257)]
            terminal = stack.rewards.frame_facts(make_frame(
                step=257, action_seats=(), result=int(S.Result.LOSS),
                reason=int(S.TerminalReason.DEATH), hp=0,
            ))
            result = EpisodeResult(Outcome.LOSS, final_hps=(0, 0))
            segments = build_segments(stack, points, facts, terminal, spec(), 777, seed_index=9, result=result)
            self.assertEqual([len(segment) for segment in segments], [256, 1])
            self.assertTrue(all(segment.meta.seed_id == 9 for segment in segments))
            for segment in segments:
                np.testing.assert_array_equal(segment.policy_version, np.full(len(segment), 777))
            zero = EpisodeSpec.from_dict({**spec().to_dict(), "step_penalty": 0})
            ablation = build_segments(stack, points, facts, terminal, zero, 777, seed_index=9, result=result)
            reward = math.fsum(float(value) for segment in segments for value in segment.rewards)
            without_penalty = math.fsum(float(value) for segment in ablation for value in segment.rewards)
            self.assertAlmostEqual(reward - without_penalty, -0.0257, delta=2e-7)

    def test_aborted_history_preserves_archive_decision_count(self) -> None:
        from rollout.model_driver import EpisodeRollout
        from rollout.training import PPOTrainer

        trainer = PPOTrainer.__new__(PPOTrainer)
        episode = spec()
        result = EpisodeResult(Outcome.ABORTED, failure="test")
        trainer.next_iteration = 0
        trainer.next_seed_index = 0
        trainer.history = []
        trainer.cfg = SimpleNamespace(episodes_per_update=1, characters=episode.characters,
                                      mode=episode.mode, ascension=episode.ascension, joint_seat=0,
                                      decision_cap=0, step_penalty=episode.step_penalty,
                                      experiment=episode.experiment, checkpoint_every=1)
        trainer._spec = lambda seed: episode
        trainer.root = Path(".")
        trainer.archive = SimpleNamespace(read=lambda episode_id: (episode, [decision()] * 80, result))
        trainer.learners = {"IRONCLAD": SimpleNamespace(update=lambda rollouts: None,
                                                         save=lambda *args, **kwargs: None)}
        trainer._save_state = lambda: setattr(trainer, "state_saved", True)
        trainer.run_iteration()
        self.assertEqual(trainer.history[0]["decisions"], [80])
        self.assertEqual(trainer.history[0]["outcomes"], ["aborted"])
        self.assertEqual(trainer.next_iteration, 1)
        self.assertEqual(trainer.next_seed_index, 1)
        self.assertTrue(trainer.state_saved)

    def test_aborted_episode_is_not_trained(self) -> None:
        trainer, calls, _, _, _ = self._trainer()
        with patch("rollout.training.build_segments") as segments:
            self.assertIsNone(trainer.update([self._episode(trainer.owner, 0, Outcome.ABORTED)]))
        segments.assert_not_called()
        self.assertEqual(calls, [])
        self.assertEqual(trainer.learner.version, 244775)

    def test_config_keeps_step_penalty_ablation_explicit(self) -> None:
        from rollout.training import TrainerConfig

        sources = {"IRONCLAD": Path("ironclad.pt"), "SILENT": Path("silent.pt")}
        cfg = TrainerConfig(Path("launch.json"), Path("vocab"), Path("output"), sources, step_penalty=0)
        self.assertEqual(cfg.step_penalty, 0)
        self.assertEqual(cfg.temperature, 1.0)
        self.assertEqual(cfg.source_weights, "ema")
        with self.assertRaisesRegex(ValueError, "source weights"):
            TrainerConfig(Path("launch.json"), Path("vocab"), Path("output"), sources, source_weights="invalid")
        with self.assertRaisesRegex(ValueError, "non-positive"):
            TrainerConfig(Path("launch.json"), Path("vocab"), Path("output"), sources, step_penalty=0.1)

    def test_step_penalty_ablation_shares_seed_but_not_episode_identity(self) -> None:
        negative = spec()
        zero = EpisodeSpec.from_dict({**negative.to_dict(), "step_penalty": 0})
        self.assertEqual(negative.seed, zero.seed)
        self.assertEqual(negative.experiment, zero.experiment)
        self.assertEqual(scheduled_seed(negative.experiment, 4), scheduled_seed(zero.experiment, 4))
        self.assertNotEqual(negative.episode_id, zero.episode_id)

    def test_resume_compares_json_config_without_relaxing_values(self) -> None:
        from rollout.training import _configs_match

        current = {"betas": (0.9, 0.999), "kickstart": {"smooth": ()}, "step_penalty": -0.0001}
        saved = json.loads(json.dumps(current))
        self.assertTrue(_configs_match(saved, current))
        self.assertFalse(_configs_match({**saved, "step_penalty": 0}, current))
        self.assertFalse(_configs_match({**saved, "betas": [0.9, 0.99]}, current))


class ConditioningTests(unittest.TestCase):
    def test_learner_mask_covers_direct_and_option_card_references(self) -> None:
        import torch
        from rollout.conditioning import conditioned_learner_class, pack_skill_cards, sample_legal_mask
        from spire.tokenize import Ent, Tokenizer, TokenizerConfig
        from spire.vocab import Vocab

        vocab = Vocab.load(_SERVER.parent / "vocab/vocab.json")
        tok = Tokenizer(vocab, TokenizerConfig())
        types = np.array([Ent.CARD, Ent.CARD, Ent.OPTION, Ent.ACTION, Ent.ACTION], dtype=np.int8)
        raw = np.zeros((5, tok.width), dtype=np.int16)
        rel = np.full((5, 3), -1, dtype=np.int16)
        raw[0, tok.layout.slot(Ent.CARD, S.CardCol.CARD_ID)] = vocab.id("card", "SHIV")
        raw[1, tok.layout.slot(Ent.CARD, S.CardCol.CARD_ID)] = vocab.id("card", "STRIKE_SILENT")
        raw[3, tok.layout.slot(Ent.ACTION, S.ActionCol.VERB)] = int(S.Verb.PLAY_CARD)
        raw[4, tok.layout.slot(Ent.ACTION, S.ActionCol.VERB)] = int(S.Verb.CHOOSE_OPTION)
        rel[3, 0], rel[4, 0], rel[2, 1] = 0, 2, 1
        packed = pack_skill_cards(vocab, ["SHIV"])
        sample = SimpleNamespace(types=types, raw=raw, rel=rel, counts=(3, 0, 0, 2),
                                 n_actions=2, ban_cards=packed)
        self.assertEqual(sample_legal_mask(sample, tok.layout).tolist(), [False, True])

        class Base:
            def _forward(self, model, samples, teacher=None, crit=None):
                return {"logits": torch.tensor([[1.0, 2.0, 3.0]]),
                        "teacher_logits": torch.tensor([[3.0, 2.0, 1.0]])}

        learner = conditioned_learner_class(Base).__new__(conditioned_learner_class(Base))
        learner.tokenizer = SimpleNamespace(layout=tok.layout)
        out = learner._forward(None, [sample])
        self.assertTrue(torch.isneginf(out["logits"][0, 0]))
        self.assertEqual(out["logits"][0, 1], 2.0)
        self.assertTrue(torch.isneginf(out["logits"][0, 2]))
        self.assertTrue(torch.isneginf(out["teacher_logits"][0, 0]))
        sample.ban_cards = None
        unchanged = learner._forward(None, [sample])
        self.assertEqual(unchanged["logits"].tolist(), [[1.0, 2.0, 3.0]])
        with self.assertRaisesRegex(ValueError, "unknown"):
            pack_skill_cards(vocab, ["NOT_A_CARD"])


class ConditioningSafetyTests(unittest.TestCase):
    def test_last_legal_action_is_preserved_and_marked_relaxed(self) -> None:
        from rollout.conditioning import pack_skill_cards, sample_legal_mask
        from rollout.metrics import skill_condition_report
        from rollout.policy import LocalPolicy, SkillCondition
        from spire.proto import parse_frame
        from spire.tokenize import Ent, Tokenizer, TokenizerConfig
        from spire.vocab import Vocab

        vocab = Vocab.load(_SERVER.parent / "vocab/vocab.json")
        strike = vocab.id("card", "STRIKE_SILENT")
        shiv = vocab.id("card", "SHIV")
        condition = SkillCondition(["STRIKE_SILENT"])
        policy = LocalPolicy.__new__(LocalPolicy)
        policy.model = SimpleNamespace(vocab=vocab, tok=SimpleNamespace(config=SimpleNamespace(calc6r6_inputs=False)),
                                       accepted_vocab_hashes={123})
        policy.condition = condition
        policy._parse = parse_frame
        frame = make_frame(acting=1, action_seats=(0, 1), card_ids=(shiv, strike),
                           verbs=(int(S.Verb.SELECT_CARD), int(S.Verb.SELECT_CARD)))
        _, projection, local, relaxed = policy._prepare_frame(frame, 1)
        self.assertTrue(relaxed)
        self.assertEqual(projection.proj_to_orig, (1,))
        self.assertEqual(local.n_actions, 1)
        tok = Tokenizer(vocab, TokenizerConfig())
        types = np.array([Ent.CARD, Ent.ACTION], dtype=np.int8)
        raw = np.zeros((2, tok.width), dtype=np.int16)
        raw[0, tok.layout.slot(Ent.CARD, S.CardCol.CARD_ID)] = strike
        raw[1, tok.layout.slot(Ent.ACTION, S.ActionCol.VERB)] = int(S.Verb.SELECT_CARD)
        rel = np.full((2, 3), -1, dtype=np.int16)
        rel[1, 0] = 0
        sample = SimpleNamespace(types=types, raw=raw, rel=rel, counts=(1, 0, 0, 1),
                                 n_actions=1, ban_cards=pack_skill_cards(vocab, ["STRIKE_SILENT"]))
        self.assertEqual(sample_legal_mask(sample, tok.layout).tolist(), [True])
        record = DecisionRecord.from_frame(local, probabilities=(1.0,), action_index=0, logp=0.0,
                                           value=0.0, entropy=0.0, policy_version="v1", skill_id=condition.id,
                                           condition_relaxed=True)
        report = skill_condition_report([record], vocab, {condition.id: condition})
        self.assertEqual(report["conditions"][condition.id]["relaxed_decisions"], 1)
        self.assertEqual(report["conditions"][condition.id]["affected_decisions"], 0)
        self.assertEqual(report["conditions"][condition.id]["masked_candidates"], 0)


class EvaluationTests(unittest.TestCase):
    def test_evaluation_checkpoint_snapshot_is_immutable(self) -> None:
        from rollout.evaluation import _snapshot_checkpoint
        from rollout.runner import sha256

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "latest.pt"
            target = root / "snapshots" / "latest.pt"
            source.write_bytes(b"weights")
            expected = sha256(source)
            snapshot = _snapshot_checkpoint(source, target, expected)
            source.write_bytes(b"new training")
            self.assertEqual(snapshot.read_bytes(), b"weights")
            self.assertEqual(sha256(snapshot), expected)
            with self.assertRaises(FileExistsError):
                _snapshot_checkpoint(source, target, sha256(source))
            with self.assertRaisesRegex(ValueError, "changed"):
                _snapshot_checkpoint(source, root / "other.pt", expected)

    def test_panel_can_only_append_with_identical_conditions(self) -> None:
        from rollout.evaluation import _panel_resume_allowed

        old = {"episodes": 2, "seeds": ["A", "B"], "start_index": 0, "checkpoint": "v1", "cap": 0}
        extended = {**old, "episodes": 4, "seeds": ["A", "B", "C", "D"]}
        self.assertTrue(_panel_resume_allowed(old, old))
        self.assertTrue(_panel_resume_allowed(old, extended))
        self.assertFalse(_panel_resume_allowed(old, {**extended, "checkpoint": "v2"}))
        self.assertFalse(_panel_resume_allowed(old, {**extended, "seeds": ["X", "B", "C", "D"]}))
        self.assertFalse(_panel_resume_allowed(extended, old))
        self.assertFalse(_panel_resume_allowed(old, {**extended, "cap": 16}))

    def test_card_usage_distinguishes_build_picks_from_play_actions(self) -> None:
        from rollout.metrics import card_usage, merge_card_usage
        from spire.vocab import Vocab

        vocab = Vocab.load(_SERVER.parent / "vocab/vocab.json")
        strike = vocab.id("card", "STRIKE_SILENT")
        shiv = vocab.id("card", "SHIV")
        played = decision(frame=make_frame(action_seats=(0,), card_ids=(strike,)), probabilities=(1.0,))
        picked = decision(frame=make_frame(action_seats=(0,), card_ids=(shiv,),
                                           verbs=(int(S.Verb.PICK_OFFER_CARD),)), probabilities=(1.0,))
        report = card_usage([played, picked], vocab)
        self.assertEqual(report["played_card_actions"], {"STRIKE_SILENT": 1})
        self.assertEqual(report["picked_cards"], {"SHIV": 1})
        self.assertEqual(report["by_seat"]["0"]["picked_cards"], {"SHIV": 1})
        self.assertEqual(report["unique_played_cards"], 1)
        self.assertEqual(report["unique_picked_cards"], 1)
        self.assertEqual(merge_card_usage([card_usage([played], vocab), card_usage([picked], vocab)]), report)
        without_frame = DecisionRecord.from_dict({key: value for key, value in played.to_dict().items()
                                                   if key != "frame_b64"})
        with self.assertRaisesRegex(ValueError, "public frames"):
            card_usage([without_frame], vocab)

    def test_failure_diagnostics_count_repeated_states_without_calling_them_loops(self) -> None:
        from rollout.metrics import decision_diagnostics

        records = [decision(frame=make_frame(step=0)), decision(frame=make_frame(step=1)),
                   decision(frame=make_frame(step=2, hp=49))]
        report = decision_diagnostics(records)
        self.assertEqual(report["decisions"], 3)
        self.assertEqual(report["unique_observations"], 2)
        self.assertEqual(report["repeated_observation_decisions"], 1)
        self.assertTrue(report["frames_included"])
        self.assertEqual(report["last_decision"]["step_id"], 2)
        self.assertIsNone(report["max_combat_round"])

    def test_baseline_reuse_copies_only_matching_public_trajectories(self) -> None:
        from rollout.evaluation import PairedEvaluation

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episode = spec()
            source = TrajectoryArchive(root / "source" / "trajectories")
            writer = source.begin(episode)
            assert writer is not None
            writer.append(decision())
            writer.finish(EpisodeResult(Outcome.LOSS, total_floor=10))
            config = {
                "environment": episode.environment.to_dict(), "characters": list(episode.characters),
                "mode": episode.mode, "ascension": episode.ascension, "joint_seat": 0,
                "decision_cap": 0, "step_penalty": episode.step_penalty, "temperature": 0,
                "evaluation_experiment": episode.experiment, "banned_cards": [],
                "models": {"baseline": {"weights": "ema", "checkpoints": {
                    character: {"sha256": "same"} for character in episode.characters}}},
            }
            report_path = root / "source" / "evaluation.json"
            report_path.write_text(json.dumps({"format": 1, "config": config}), encoding="utf-8")
            evaluator = PairedEvaluation.__new__(PairedEvaluation)
            evaluator.config = config
            evaluator.cfg = SimpleNamespace(baseline_step_penalty=None)
            evaluator.seeds = [episode.seed]
            evaluator.policies = {"baseline": object()}
            evaluator.archive = TrajectoryArchive(root / "target")
            evaluator._spec = lambda seed, policy, **kwargs: episode
            evaluator._reuse_baseline(report_path)
            _, records, result = evaluator.archive.read(episode.episode_id)
            self.assertEqual(len(records), 1)
            self.assertIs(result.outcome, Outcome.LOSS)
            self.assertEqual(evaluator.baseline_reuse["episodes"], [episode.episode_id])
            config["models"]["baseline"]["weights"] = "online"
            config["models"]["candidate"] = {"weights": "online", "checkpoints":
                                               config["models"]["baseline"]["checkpoints"]}
            report_path.write_text(json.dumps({"format": 1, "config": config}), encoding="utf-8")
            evaluator._reuse_baseline(report_path, source_role="candidate")
            self.assertEqual(evaluator.baseline_reuse["source_role"], "candidate")
            report_path.write_text(json.dumps({"format": 1, "config": {**config, "mode": "standard"}}),
                                   encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "same environment"):
                evaluator._reuse_baseline(report_path)

    def test_step_penalty_ablation_has_explicit_baseline_identity(self) -> None:
        from rollout.evaluation import PairedEvaluation, _validate_baseline_reuse

        evaluator = PairedEvaluation.__new__(PairedEvaluation)
        evaluator.cfg = SimpleNamespace(characters=("IRONCLAD", "SILENT"), mode="dread", ascension=10,
                                        step_penalty=0, baseline_step_penalty=-0.0001,
                                        decision_cap=0, experiment="default")
        evaluator.environment = env()
        policy = SimpleNamespace(version="v1", skill_id="unconditioned")
        baseline = evaluator._spec("000000000001", policy, baseline=True)
        candidate = evaluator._spec("000000000001", policy)
        self.assertEqual(baseline.step_penalty, -0.0001)
        self.assertEqual(candidate.step_penalty, 0)
        self.assertEqual(baseline.seed, candidate.seed)
        config = {"environment": baseline.environment.to_dict(), "characters": list(baseline.characters),
                  "mode": baseline.mode, "ascension": baseline.ascension, "joint_seat": 0,
                  "decision_cap": 0, "temperature": 0, "evaluation_experiment": "default",
                  "banned_cards": [], "step_penalty": -0.0001,
                  "models": {"baseline": {"weights": "ema", "checkpoints": {}}}}
        previous = {"format": 1, "config": config}
        _validate_baseline_reuse(previous, {"config": {**config, "baseline_step_penalty": -0.0001,
                                                       "step_penalty": 0}})
        with self.assertRaisesRegex(ValueError, "same environment"):
            _validate_baseline_reuse(previous, {"config": {**config, "step_penalty": 0}})

    def test_evaluation_interleaves_baseline_and_candidate_per_seed(self) -> None:
        from rollout.evaluation import PairedEvaluation

        evaluator = PairedEvaluation.__new__(PairedEvaluation)
        evaluator.cfg = SimpleNamespace(episodes=2)
        evaluator.seeds = ["A", "B"]
        evaluator.completed = 0
        calls = []
        evaluator._one = lambda role, seed, stack: calls.append((role, seed)) or {
            "outcome": "loss", "total_floor": 0, "decisions": 1, "reused": False}
        evaluator._save = lambda: {"complete": True}
        evaluator.run(object())
        self.assertEqual(calls, [("baseline", "A"), ("candidate", "A"), ("baseline", "B"), ("candidate", "B")])
        self.assertEqual(evaluator.completed, 4)

    def test_training_state_binds_both_sides_and_rejects_tampering(self) -> None:
        from rollout.evaluation import EvaluationConfig, from_training_state
        from rollout.runner import sha256

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = root / "baseline.pt"
            candidate = root / "candidate.pt"
            baseline.write_bytes(b"baseline")
            candidate.write_bytes(b"candidate")
            state = {
                "format": 1,
                "config": {
                    "characters": ["IRONCLAD"], "experiment": "train-v1", "launch": "launch.json",
                    "vocab": "vocab", "mode": "standard", "ascension": 0, "joint_seat": 0,
                    "step_penalty": -0.0001,
                    "sources": {"IRONCLAD": {"path": str(baseline), "sha256": sha256(baseline)}},
                },
                "learners": {"IRONCLAD": {"checkpoint": "candidate.pt", "sha256": sha256(candidate)}},
            }
            state["config"]["source_weights"] = "online"
            path = root / "train_state.json"
            path.write_text(json.dumps(state), encoding="utf-8")
            cfg = from_training_state(path, root / "evaluation", None, 2, 3, 0)
            self.assertEqual(cfg.baseline_weights, "online")
            self.assertEqual(cfg.experiment, "eval-train-v1")
            self.assertEqual(cfg.baseline["IRONCLAD"], baseline)
            self.assertEqual(cfg.candidate["IRONCLAD"], candidate)
            self.assertEqual(cfg.start_index, 3)
            self.assertEqual(cfg.mode, "standard")
            dread = from_training_state(path, root / "dread-evaluation", "eval-dread-v1", 2, 3, 0,
                                        mode="dread", ascension=10)
            self.assertEqual((dread.mode, dread.ascension), ("dread", 10))
            with self.assertRaisesRegex(ValueError, "namespace"):
                EvaluationConfig(cfg.launch, cfg.vocab, cfg.output, cfg.baseline, cfg.candidate,
                                 cfg.characters, "train-v1", "train-v1")
            candidate.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "candidate checkpoint changed"):
                from_training_state(path, root / "evaluation", None, 2, 3, 0)


class ComparisonTests(unittest.TestCase):
    def test_cross_version_comparison_requires_matching_decision_traces(self) -> None:
        from rollout.compare import compare_evaluations

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episode = spec()
            archive = TrajectoryArchive(root / "template" / "trajectories")
            writer = archive.begin(episode)
            assert writer is not None
            writer.append(decision())
            writer.finish(EpisodeResult(Outcome.LOSS, total_floor=10))
            baseline = (root / "template" / "trajectories" / f"{episode.episode_id}.jsonl.gz").read_bytes()

            def report(name: str, outcome: str, floor: int, version: int) -> Path:
                directory = root / name
                directory.mkdir()
                (directory / "trajectories").mkdir()
                (directory / "trajectories" / f"{episode.episode_id}.jsonl.gz").write_bytes(baseline)
                data = {
                    "format": 1, "complete": True, "model_versions": {"candidate": {"IRONCLAD": version}},
                    "config": {
                        "environment": episode.environment.to_dict(), "characters": list(episode.characters),
                        "mode": episode.mode, "ascension": episode.ascension, "joint_seat": 0,
                        "decision_cap": 0, "step_penalty": episode.step_penalty, "temperature": 0,
                        "evaluation_experiment": episode.experiment, "seeds": [episode.seed], "banned_cards": [],
                        "models": {
                            "baseline": {"weights": "ema", "checkpoints": {
                                character: {"sha256": "baseline"} for character in episode.characters}},
                            "candidate": {"checkpoints": {
                                character: {"sha256": f"candidate-{version}"} for character in episode.characters}},
                        },
                    },
                    "pairs": [{
                        "seed": episode.seed,
                        "baseline": {"episode_id": episode.episode_id, "seed": episode.seed,
                                     "outcome": "loss", "total_floor": 10},
                        "candidate": {"episode_id": f"candidate-{version}", "seed": episode.seed,
                                      "outcome": outcome, "total_floor": floor},
                    }],
                }
                path = directory / "evaluation.json"
                path.write_text(json.dumps(data), encoding="utf-8")
                return path

            first = report("first", "win", 46, 2)
            second = report("second", "loss", 10, 4)
            comparison = compare_evaluations([first, second])
            self.assertEqual(comparison["baseline_trajectories_verified"], 1)
            self.assertEqual(comparison["versions"][0]["paired_with_baseline"]["nonwin_to_win"], 1)
            self.assertEqual(comparison["successive_candidates"][0]["win_to_nonwin"], 1)
            self.assertEqual(comparison["successive_candidates"][0]["mean_floor_delta"], -36)
            import base64
            import gzip

            _, records, result = archive.read(episode.episode_id)
            target = second.parent / "trajectories" / f"{episode.episode_id}.jsonl.gz"
            with gzip.open(target, "wb") as stream:
                stream.write((json.dumps({"record": "header", "data": {"version": 1, "spec": episode.to_dict()}}) + "\n").encode())
                for record in records:
                    payload = bytearray(record.frame)
                    struct.pack_into("<i", payload, 14 * 4, 999999)
                    changed = DecisionRecord.from_dict({**record.to_dict(),
                                                        "frame_b64": base64.b64encode(payload).decode()})
                    stream.write((json.dumps({"record": "decision", "data": changed.to_dict()}) + "\n").encode())
                stream.write((json.dumps({"record": "result", "data": result.to_dict()}) + "\n").encode())
            target.with_name("manifest.json").unlink()
            comparison = compare_evaluations([first, second])
            self.assertEqual(comparison["baseline_trajectories_verified"], 1)
            self.assertEqual(comparison["baseline_byte_identical"], 0)
            target.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "decision trace differs|cannot validate"):
                compare_evaluations([first, second])


class AblationTests(unittest.TestCase):
    def test_output_deltas_are_reported_not_confused_with_action_divergence(self) -> None:
        from rollout.ablation import compare_prefix

        result = compare_prefix(spec(), [decision(probabilities=(0.8, 0.2))],
                                EpisodeSpec.from_dict({**spec().to_dict(), "step_penalty": 0}),
                                [decision(probabilities=(0.79, 0.21))])
        self.assertTrue(result["identical_prefix"])
        self.assertAlmostEqual(result["max_probability_delta"], 0.01)
        with self.assertRaisesRegex(ValueError, "distribution"):
            compare_prefix(spec(), [decision(probabilities=(0.8, 0.2))],
                           EpisodeSpec.from_dict({**spec().to_dict(), "step_penalty": 0}),
                           [decision(probabilities=(0.79, 0.21))], require_close_outputs=True)

    def test_step_penalty_prefix_matches_semantics_not_transport_timing(self) -> None:
        import base64
        from rollout.ablation import compare_first_training_episode, compare_prefix

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episode = spec()
            for name, penalty in (("negative", -0.0001), ("zero", 0)):
                current = EpisodeSpec.from_dict({**episode.to_dict(), "step_penalty": penalty})
                archive = TrajectoryArchive(root / name / "trajectories")
                writer = archive.begin(current)
                assert writer is not None
                for index in range(2):
                    record = decision(frame=make_frame(step=index))
                    if name == "zero" and index == 1:
                        payload = bytearray(record.frame)
                        struct.pack_into("<i", payload, 14 * 4, 987654)
                        record = DecisionRecord.from_dict({**record.to_dict(),
                                                           "frame_b64": base64.b64encode(payload).decode()})
                    writer.append(record)
                writer.finish(EpisodeResult(Outcome.LOSS, total_floor=10))
            result = compare_first_training_episode(root / "negative", root / "zero")
            self.assertTrue(result["identical_prefix"])
            self.assertEqual(result["common_decisions"], 2)
            self.assertEqual(result["right_step_penalty"], 0)
            with self.assertRaisesRegex(ValueError, "decision 0"):
                compare_prefix(episode, [decision()],
                               EpisodeSpec.from_dict({**episode.to_dict(), "step_penalty": 0}),
                               [decision(probabilities=(1.0, 0.0))])


if __name__ == "__main__":
    unittest.main()
