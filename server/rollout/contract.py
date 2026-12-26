from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass, field, replace
from enum import IntEnum
from typing import Any, Mapping, Sequence

_SEED_ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
_SEED_RE = re.compile(r"[0-9A-HJ-NP-Z]{12}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
# H.EPISODE_ID, H.STEP_ID, H.AUTO_STEPS and H.HOST_US are not observation content.
_VOLATILE_HEADER_WORDS = (5, 6, 13, 14)


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def scheduled_seed(experiment: str, index: int) -> str:
    if not experiment or index < 0:
        raise ValueError("a non-empty experiment and a non-negative seed index are required")
    digest = hashlib.blake2b(_json_bytes([experiment, index]), digest_size=8, person=b"spire-rl").digest()
    value = int.from_bytes(digest, "big")
    out = []
    for _ in range(12):
        value, digit = divmod(value, len(_SEED_ALPHABET))
        out.append(_SEED_ALPHABET[digit])
    return "".join(reversed(out))


def _display_ids(values: Sequence[int]) -> tuple[int, ...]:
    if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in values):
        raise ValueError("display-only variable IDs must be positive integers")
    return tuple(sorted(set(values)))


def display_only_var_ids(vocab: Any) -> tuple[int, ...]:
    # Trial.CalculateVars draws EntrantNumber from Rng.Chaotic for display text only.
    index = int(vocab.id("var_name", "EntrantNumber"))
    return (index,) if index > 1 else ()


def observation_fingerprint(payload: bytes | bytearray | memoryview, volatile_var_ids: Sequence[int] = ()) -> str:
    raw = bytearray(payload)
    if len(raw) < 640 or struct.unpack_from("<I", raw, 0)[0] != 0x424F5053:
        raise ValueError("not a SpireHost observation frame")
    declared = struct.unpack_from("<i", raw, 28)[0]
    if declared != len(raw):
        raise ValueError("frame byte count does not match its header")
    for word in _VOLATILE_HEADER_WORDS:
        struct.pack_into("<i", raw, word * 4, 0)
    display_ids = _display_ids(volatile_var_ids)
    if display_ids:
        from spire.proto import fnv1a32, parse_frame
        from spire.schema import DIR_OFFSET, DIR_STRIDE, WORD, Table, VarCol

        frame = parse_frame(bytes(raw), verify_hashes=False)
        values = frame.table(Table.VARS).copy()
        for row in values:
            if int(row[int(VarCol.VAR_ID)]) in display_ids:
                for column in (VarCol.SHOWN, VarCol.BASE, VarCol.ENCHANTED):
                    row[int(column)] = 0
        offset = int(frame.offsets[int(Table.VARS)]) * 4
        raw[offset:offset + values.nbytes] = values.tobytes()
        digest = fnv1a32(values.tobytes())
        struct.pack_into("<I", raw, DIR_OFFSET + (int(Table.VARS) * DIR_STRIDE + 4) * WORD, digest)
    return hashlib.sha256(raw).hexdigest()


def canonicalize_display_record(record: "DecisionRecord", volatile_var_ids: Sequence[int]) -> "DecisionRecord":
    ids = _display_ids(volatile_var_ids)
    if not ids or record.frame is None:
        return record
    return replace(record, observation_sha256=observation_fingerprint(record.frame, ids), volatile_var_ids=ids)


def frame_step_id(payload: bytes | bytearray | memoryview) -> int:
    if len(payload) < 28:
        raise ValueError("truncated frame header")
    return struct.unpack_from("<i", payload, 24)[0]


@dataclass(frozen=True)
class EnvironmentSpec:
    game_version: str
    sts2_sha256: str
    host_manifest_sha256: str
    vocab_sha256: str
    catalog_sha256: str
    reset_flags: int
    schema_version: int = 1

    def __post_init__(self) -> None:
        for name in ("sts2_sha256", "host_manifest_sha256", "vocab_sha256", "catalog_sha256"):
            if not _SHA256_RE.fullmatch(getattr(self, name)):
                raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
        if not self.game_version or self.reset_flags < 0 or self.schema_version != 1:
            raise ValueError("invalid game version, reset flags or schema version")

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_version": self.game_version, "sts2_sha256": self.sts2_sha256,
            "host_manifest_sha256": self.host_manifest_sha256,
            "vocab_sha256": self.vocab_sha256, "catalog_sha256": self.catalog_sha256,
            "reset_flags": self.reset_flags, "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EnvironmentSpec:
        return cls(**dict(data))

    def require_same(self, other: EnvironmentSpec) -> None:
        if self != other:
            raise ValueError("the rollout environment differs from the recorded immutable build")


class Outcome(IntEnum):
    WIN = 1
    LOSS = 2
    TRUNCATED = 3
    ABORTED = 4

    @property
    def counts_in_evaluation(self) -> bool:
        return self is not Outcome.ABORTED

    @property
    def training_eligible(self) -> bool:
        return self is not Outcome.ABORTED


@dataclass(frozen=True)
class EpisodeResult:
    outcome: Outcome
    total_floor: int = 0
    killer: str | None = None
    death_room: str | None = None
    truncated_by: str | None = None
    failure: str | None = None
    final_hps: tuple[int, ...] = ()
    act_dominions: tuple[str | None, ...] = ()

    def __post_init__(self) -> None:
        if self.total_floor < 0:
            raise ValueError("floor cannot be negative")
        if self.outcome is Outcome.TRUNCATED and not self.truncated_by:
            raise ValueError("a truncation must name its cause")
        if self.outcome is not Outcome.TRUNCATED and self.truncated_by is not None:
            raise ValueError("only a truncated episode has truncated_by")
        if self.outcome is Outcome.ABORTED and not self.failure:
            raise ValueError("an aborted episode must name its failure")

    @property
    def training_eligible(self) -> bool:
        return self.outcome.training_eligible

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome.name.lower(), "total_floor": self.total_floor,
            "killer": self.killer, "death_room": self.death_room,
            "truncated_by": self.truncated_by, "failure": self.failure,
            "final_hps": list(self.final_hps), "act_dominions": list(self.act_dominions),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpisodeResult:
        values = dict(data)
        values["outcome"] = Outcome[str(values["outcome"]).upper()]
        values.setdefault("death_room", None)
        values["final_hps"] = tuple(values.get("final_hps", ()))
        values["act_dominions"] = tuple(values.get("act_dominions", ()))
        return cls(**values)


@dataclass(frozen=True)
class EpisodeSpec:
    environment: EnvironmentSpec
    seed: str
    characters: tuple[str, ...]
    mode: str = "standard"
    ascension: int = 0
    policy_version: str = "baseline"
    skill_id: str = "unconditioned"
    experiment: str = "default"
    attempt: int = 0
    step_penalty: float = -0.0001
    decision_cap: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "characters", tuple(c.upper() for c in self.characters))
        object.__setattr__(self, "characters", tuple(sorted(self.characters)))
        if not _SEED_RE.fullmatch(self.seed):
            raise ValueError("seed must be a canonical 12-character uppercase game seed")
        if not 1 <= len(self.characters) <= 4 or any(not c for c in self.characters):
            raise ValueError("one to four named seats are required")
        if self.mode not in ("standard", "dread"):
            raise ValueError("mode must be standard or dread")
        if not 0 <= self.ascension <= 20 or (self.mode == "dread" and self.ascension != 10):
            raise ValueError("Dread is GameMode.Dread at ascension 10, not ordinary A10")
        if self.attempt < 0 or self.decision_cap < 0 or not self.policy_version or not self.skill_id or not self.experiment:
            raise ValueError("invalid episode identity")
        if not math.isfinite(self.step_penalty) or self.step_penalty > 0:
            raise ValueError("step_penalty must be finite and non-positive")

    @property
    def episode_id(self) -> str:
        return hashlib.sha256(_json_bytes(self.to_dict())).hexdigest()[:24]

    def to_dict(self) -> dict[str, Any]:
        out = {
            "environment": self.environment.to_dict(), "seed": self.seed,
            "characters": list(self.characters), "mode": self.mode, "ascension": self.ascension,
            "policy_version": self.policy_version, "skill_id": self.skill_id,
            "experiment": self.experiment, "attempt": self.attempt, "step_penalty": self.step_penalty,
        }
        if self.decision_cap:
            out["decision_cap"] = self.decision_cap
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpisodeSpec:
        values = dict(data)
        values["environment"] = EnvironmentSpec.from_dict(values["environment"])
        values["characters"] = tuple(values["characters"])
        return cls(**values)


@dataclass(frozen=True, order=True)
class ActionRef:
    index: int
    verb: int
    seat: int
    source_table: int
    source_row: int
    target_row: int
    aux: int
    flags: int

    def __post_init__(self) -> None:
        if self.index < 0 or self.seat < -1:
            raise ValueError("invalid action index or seat")

    @property
    def key(self) -> str:
        return ":".join(str(x) for x in self.typed_key)

    @property
    def typed_key(self) -> tuple[int, int, int, int, int, int, int]:
        return (self.verb, self.seat, self.source_table, self.source_row, self.target_row, self.aux, self.flags)

    def to_dict(self) -> dict[str, int]:
        return {
            "index": self.index, "verb": self.verb, "seat": self.seat,
            "source_table": self.source_table, "source_row": self.source_row,
            "target_row": self.target_row, "aux": self.aux, "flags": self.flags,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionRef:
        return cls(**{k: int(v) for k, v in data.items()})


@dataclass(frozen=True)
class Candidate:
    action: ActionRef
    probability: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.probability) or self.probability < 0:
            raise ValueError("candidate probabilities must be finite and non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action.to_dict(), "probability": self.probability}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Candidate:
        return cls(ActionRef.from_dict(data["action"]), float(data["probability"]))


def action_refs(frame: Any) -> tuple[ActionRef, ...]:
    from spire.schema import ActionCol, Table

    rows = frame.table(Table.ACTIONS)
    if len(rows) != frame.n_actions:
        raise ValueError("ACTIONS must not be elided or partially observed")
    return tuple(ActionRef(
        index=i,
        verb=int(row[int(ActionCol.VERB)]), seat=int(row[int(ActionCol.SEAT)]),
        source_table=int(row[int(ActionCol.SRC_TABLE)]), source_row=int(row[int(ActionCol.SRC_ROW)]),
        target_row=int(row[int(ActionCol.TGT_ROW)]), aux=int(row[int(ActionCol.AUX)]),
        flags=int(row[int(ActionCol.FLAGS)]),
    ) for i, row in enumerate(rows))


@dataclass(frozen=True)
class DecisionRecord:
    """A policy decision; acting_seat=-1 is a shared combat decision with per-action seats."""

    step_id: int
    acting_seat: int
    observation_sha256: str
    candidates: tuple[Candidate, ...]
    action_index: int
    logp: float
    value: float
    entropy: float
    policy_version: str
    skill_id: str = "unconditioned"
    frame: bytes | None = field(default=None, repr=False, compare=False)
    volatile_var_ids: tuple[int, ...] = field(default=(), compare=False)
    condition_relaxed: bool = field(default=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "volatile_var_ids", _display_ids(self.volatile_var_ids))
        if not isinstance(self.condition_relaxed, bool):
            raise ValueError("condition_relaxed must be a boolean")
        if self.step_id < 0 or not -1 <= self.acting_seat < 4:
            raise ValueError("acting seat must be -1 for a joint decision or a seat in 0..3")
        if not _SHA256_RE.fullmatch(self.observation_sha256):
            raise ValueError("an observation content hash is required")
        if not self.candidates or not 0 <= self.action_index < len(self.candidates):
            raise ValueError("a legal selected action and non-empty candidates are required")
        if tuple(c.action.index for c in self.candidates) != tuple(range(len(self.candidates))):
            raise ValueError("candidate indices must match their original ACTIONS rows")
        if abs(math.fsum(c.probability for c in self.candidates) - 1.0) > 1e-5:
            raise ValueError("all legal candidate probabilities must sum to one")
        for name in ("logp", "value", "entropy"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.entropy < 0 or not self.policy_version or not self.skill_id:
            raise ValueError("invalid policy trace")
        if self.frame is not None:
            if observation_fingerprint(self.frame, self.volatile_var_ids) != self.observation_sha256:
                raise ValueError("the frame does not match observation_sha256")
            if frame_step_id(self.frame) != self.step_id:
                raise ValueError("the frame does not match step_id")

    @classmethod
    def from_frame(
        cls, frame: Any, *, probabilities: Sequence[float], action_index: int,
        logp: float, value: float, entropy: float, policy_version: str,
        skill_id: str = "unconditioned", include_frame: bool = True,
        volatile_var_ids: Sequence[int] = (), condition_relaxed: bool = False,
    ) -> DecisionRecord:
        from spire.schema import G

        refs = action_refs(frame)
        if len(probabilities) != len(refs):
            raise ValueError("probabilities need one entry per legal ACTIONS row")
        payload = bytes(frame.payload)
        return cls(
            int(frame.step_id), int(frame.gvals[int(G.ACTING_SEAT)]),
            observation_fingerprint(payload, volatile_var_ids),
            tuple(Candidate(ref, float(p)) for ref, p in zip(refs, probabilities)), int(action_index),
            float(logp), float(value), float(entropy), policy_version, skill_id,
            payload if include_frame else None, volatile_var_ids=volatile_var_ids,
            condition_relaxed=condition_relaxed,
        )

    @property
    def chosen(self) -> Candidate:
        return self.candidates[self.action_index]

    def seat_masks(self, n_seats: int) -> tuple[tuple[bool, ...], ...]:
        if not 1 <= n_seats <= 4:
            raise ValueError("invalid seat count")
        return tuple(tuple(c.action.seat in (seat, -1) for c in self.candidates) for seat in range(n_seats))

    def to_dict(self) -> dict[str, Any]:
        out = {
            "step_id": self.step_id, "acting_seat": self.acting_seat,
            "observation_sha256": self.observation_sha256,
            "candidates": [c.to_dict() for c in self.candidates], "action_index": self.action_index,
            "logp": self.logp, "value": self.value, "entropy": self.entropy,
            "policy_version": self.policy_version, "skill_id": self.skill_id,
        }
        if self.frame is not None:
            out["frame_b64"] = base64.b64encode(self.frame).decode("ascii")
        if self.volatile_var_ids:
            out["volatile_var_ids"] = list(self.volatile_var_ids)
        if self.condition_relaxed:
            out["condition_relaxed"] = True
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DecisionRecord:
        values = dict(data)
        values["candidates"] = tuple(Candidate.from_dict(c) for c in values["candidates"])
        if "frame_b64" in values:
            values["frame"] = base64.b64decode(values.pop("frame_b64"), validate=True)
        values["volatile_var_ids"] = tuple(values.get("volatile_var_ids", ()))
        values["condition_relaxed"] = bool(values.get("condition_relaxed", False))
        return cls(**values)


class ReplayMismatch(RuntimeError):
    pass


def verify_replay_step(expected: DecisionRecord, actual_frame: Any) -> None:
    payload = bytes(actual_frame.payload)
    actual_step = int(actual_frame.step_id)
    if actual_step != expected.step_id:
        raise ReplayMismatch(f"step {expected.step_id}: host returned step {actual_step}")
    actual_hash = observation_fingerprint(payload, expected.volatile_var_ids)
    if actual_hash != expected.observation_sha256:
        raise ReplayMismatch(f"step {expected.step_id}: observation fingerprint mismatch")
    if action_refs(actual_frame) != tuple(c.action for c in expected.candidates):
        raise ReplayMismatch(f"step {expected.step_id}: legal action references differ")
