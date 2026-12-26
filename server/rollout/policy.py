from __future__ import annotations

import hashlib
import math
import random
import struct
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch

from .conditioning import pack_skill_cards, sample_legal_mask
from .contract import DecisionRecord, display_only_var_ids


class PolicyPoint:
    def __init__(self, owner: "LocalPolicy", seat: int, sample: Any, action: int, logp: float, value: float) -> None:
        self.owner = owner
        self.seat = seat
        self.sample = sample
        self.action = action
        self.logp = logp
        self.value = value


class SkillCondition:
    def __init__(self, banned_cards: Sequence[str] = ()) -> None:
        self.banned_cards = frozenset(name.strip().upper() for name in banned_cards if name.strip())
        self.id = "unconditioned" if not self.banned_cards else "ban_" + "_".join(sorted(self.banned_cards))

    def validate(self, vocab: Any) -> None:
        unknown = [name for name in self.banned_cards if vocab.id("card", name) <= 1]
        if unknown:
            raise ValueError(f"unknown cards in skill condition: {unknown}")

    def masked(self, frame: Any, vocab: Any) -> tuple[np.ndarray, bool]:
        from spire.schema import ActionCol, CardCol, OptionCol, Table, Verb

        if not self.banned_cards:
            return np.ones(frame.n_actions, dtype=bool), False
        cards = frame.table(Table.CARDS)
        options = frame.table(Table.OPTIONS)
        banned = set(self.banned_cards)
        result = np.ones(frame.n_actions, dtype=bool)
        for index, row in enumerate(frame.actions):
            verb = int(row[int(ActionCol.VERB)])
            if verb not in (int(Verb.PLAY_CARD), int(Verb.PICK_OFFER_CARD), int(Verb.SELECT_CARD), int(Verb.CHOOSE_OPTION)):
                continue
            source_table = int(row[int(ActionCol.SRC_TABLE)])
            source_row = int(row[int(ActionCol.SRC_ROW)])
            if source_table == int(Table.CARDS) and 0 <= source_row < len(cards):
                if vocab.name("card", int(cards[source_row, int(CardCol.CARD_ID)])) in banned:
                    result[index] = False
            elif verb == int(Verb.CHOOSE_OPTION) and source_table == int(Table.OPTIONS) and 0 <= source_row < len(options):
                if int(options[source_row, int(OptionCol.REF_TABLE)]) == int(Table.CARDS):
                    card_row = int(options[source_row, int(OptionCol.REF_ROW)])
                    if 0 <= card_row < len(cards) and vocab.name("card", int(cards[card_row, int(CardCol.CARD_ID)])) in banned:
                        result[index] = False
        relaxed = not result.any()
        if relaxed:
            result[:] = True
        return result, relaxed

    def legal_mask(self, frame: Any, vocab: Any) -> np.ndarray:
        return self.masked(frame, vocab)[0]

    def pack(self, vocab: Any) -> np.ndarray | None:
        self.validate(vocab)
        return pack_skill_cards(vocab, tuple(self.banned_cards))


def strip_calc6r6(frame: Any) -> Any:
    from spire import schema as S
    from spire.proto import parse_frame

    if frame.c6r6_off is None:
        return frame
    end = frame.c6r6_off[0] * 4 - int(S.DIR_STRIDE) * 4
    payload = bytearray(frame.payload[:end])
    struct.pack_into("<i", payload, int(S.H.N_TABLES) * 4, int(S.N_TABLES_CALC6)
                     if hasattr(S, "N_TABLES_CALC6") else frame.header[int(S.H.N_TABLES)] - 2)
    struct.pack_into("<i", payload, int(S.H.FRAME_BYTES) * 4, len(payload))
    return parse_frame(bytes(payload), verify_hashes=True)


def project_for_seat(frame: Any, seat: int, vocab: Any, allowed_orig_actions: set[int] | None = None) -> Any:
    from multiseat import project_multiseat_for_infer
    from spire import schema as S
    from spire.proto import parse_frame

    if frame.n_seats <= 1:
        return project_multiseat_for_infer(frame, vocab=vocab)
    payload = bytearray(frame.payload)
    struct.pack_into("<i", payload, int(S.GLOBAL_OFFSET) + int(S.G.ACTING_SEAT) * 4, seat)
    allowed = {index for index, row in enumerate(frame.actions)
               if int(row[int(S.ActionCol.SEAT)]) in (seat, -1)}
    if allowed_orig_actions is not None:
        allowed.intersection_update(allowed_orig_actions)
    return project_multiseat_for_infer(parse_frame(bytes(payload), verify_hashes=True), vocab=vocab,
                                       allowed_orig_actions=allowed)


class LocalPolicy:
    def __init__(self, checkpoint: Path, vocab_dir: Path, *, temperature: float = 0.0,
                 condition: SkillCondition | None = None, weights: Literal["ema", "online"] = "ema") -> None:
        from infer import load_model
        from spire.proto import parse_frame

        torch.set_num_threads(1)
        self._parse = parse_frame
        self.model = load_model(checkpoint, device=torch.device("cpu"), vocab_dir=vocab_dir, weights=weights)
        self.trackers = self.model.make_trackers()
        self.temperature = float(temperature)
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        self.condition = condition or SkillCondition()
        self.condition.validate(self.model.vocab)
        self.skill_id = self.condition.id
        self.version = checkpoint.stem + "@" + hashlib.sha256(checkpoint.read_bytes()).hexdigest()[:16] + f":T{self.temperature:g}:{self.skill_id}"
        self.reset_flags = self.model.reset_flags
        self.rng = random.Random(self.version)
        self._last_frame = None
        self._last_sample = None
        self._last_action = None
        self._last_state = None

    def _prepare_frame(self, frame: Any, seat: int) -> tuple[Any, Any, Any, bool]:
        original = self._parse(bytes(frame.payload), verify_hashes=True)
        model_frame = original if getattr(self.model.tok.config, "calc6r6_inputs", False) else strip_calc6r6(original)
        allowed = None
        relaxed = False
        if self.condition.banned_cards:
            mask, relaxed = self.condition.masked(original, self.model.vocab)
            allowed = set(np.flatnonzero(mask))
        projection = project_for_seat(model_frame, seat, self.model.vocab, allowed) if model_frame.n_seats > 1 else None
        if projection is not None and projection.frame.n_actions == 0:
            projection = project_for_seat(model_frame, seat, self.model.vocab)
            relaxed = True
        local = model_frame if projection is None else projection.frame
        if local.vocab_hash not in self.model.accepted_vocab_hashes:
            raise ValueError("the frame vocabulary is not accepted by this checkpoint")
        if local.n_actions <= 0:
            raise ValueError("the seat has no legal action")
        return original, projection, local, relaxed

    def act(self, frame: Any, *, seat: int = 0, trackers: Any = None) -> DecisionRecord:
        self._last_seat = seat
        original, projection, local, relaxed = self._prepare_frame(frame, seat)
        state = self.trackers if trackers is None else trackers
        self._last_state = state
        packed = self.condition.pack(self.model.vocab)
        _, logits, _, _, samples, values = self.model.forward_batch_with_trunk(
            [local], [state], want_g=False, mutate_states=True,
            return_samples=True, return_value=True,
            ban_cards=None if packed is None else [packed],
        )
        self._last_frame = local
        self._last_sample = samples[0]
        self._last_sample.ban_cards = packed
        raw = np.asarray(logits[0], dtype=np.float64)
        finite = np.isfinite(raw)
        if projection is not None:
            from spire.schema import ActionCol

            own = np.array([
                int(original.actions[index, int(ActionCol.SEAT)]) in (seat, -1)
                for index in projection.proj_to_orig
            ], dtype=bool)
            finite &= own
        finite &= sample_legal_mask(self._last_sample, self.model.tok.layout)
        if not finite.any():
            raise ValueError("the model produced no finite legal-action logit")
        if self.temperature > 0:
            raw = raw / self.temperature
        scaled = np.where(finite, raw - raw[finite].max(), -np.inf)
        exp = np.exp(scaled)
        probabilities = exp / exp.sum()
        if self.temperature == 0:
            action = int(np.argmax(np.where(finite, raw, -np.inf)))
        else:
            action = self.rng.choices(range(len(raw)), weights=probabilities.tolist(), k=1)[0]
        self._last_action = action
        self._last_log_probs = np.log(np.maximum(probabilities, 1e-300))
        self._last_value = float(values[0])
        entropy = -float(np.sum(probabilities * np.log(np.maximum(probabilities, 1e-300))))
        original_action = action if projection is None else projection.proj_to_orig[action]
        full_probabilities = np.zeros(original.n_actions, dtype=np.float64)
        if projection is None:
            full_probabilities[:] = probabilities
        else:
            full_probabilities[list(projection.proj_to_orig)] = probabilities
        return DecisionRecord.from_frame(
            original, probabilities=full_probabilities, action_index=original_action,
            logp=float(np.log(probabilities[action])), value=float(values[0]),
            entropy=entropy, policy_version=self.version, skill_id=self.skill_id,
            volatile_var_ids=display_only_var_ids(self.model.vocab), condition_relaxed=relaxed,
        )

    def sync_weights(self, state: Mapping[str, torch.Tensor], version: int) -> None:
        if not isinstance(version, int) or isinstance(version, bool) or version < 0:
            raise ValueError("a non-negative integer learner version is required")
        self.model.net.load_state_dict(state, strict=True)
        self.model.net.eval()
        self.model.version = version
        self.version = f"ppo-u{version}:T{self.temperature:g}:{self.skill_id}"
        self.rng = random.Random(self.version)

    def training_point(self) -> PolicyPoint:
        if self._last_sample is None or self._last_action is None:
            raise RuntimeError("no policy decision has been recorded")
        return PolicyPoint(self, self._last_seat, self._last_sample, self._last_action,
                           float(self._last_log_probs[self._last_action]), self._last_value)

    def replay_point(self, frame: Any, record: DecisionRecord, *, seat: int = 0, trackers: Any = None) -> PolicyPoint:
        original, projection, local, _ = self._prepare_frame(frame, seat)
        action = record.action_index if projection is None else projection.orig_to_proj.get(record.action_index, -1)
        if not 0 <= action < local.n_actions:
            raise ValueError("the recorded action is outside the policy's projected legal actions")
        encoded = self.model.tok.encode_batch([local], sort=False)
        sample = encoded.samples()[0]
        sample.ban_cards = self.condition.pack(self.model.vocab)
        if not sample_legal_mask(sample, self.model.tok.layout)[action]:
            raise ValueError("the recorded action violates its skill condition")
        state = self.trackers if trackers is None else trackers
        if state.history is not None:
            sample.history = state.history.observe(local)
        if state.cycle is not None:
            state.cycle.observe(local, sample)
        if self.temperature > 0:
            refs = tuple(range(original.n_actions)) if projection is None else projection.proj_to_orig
            probabilities = [record.candidates[index].probability for index in refs]
            sampled = self.rng.choices(range(len(probabilities)), weights=probabilities, k=1)[0]
            if sampled != action:
                raise ValueError("the policy RNG does not reproduce the recorded action")
        self._last_frame, self._last_sample, self._last_action = local, sample, action
        self._last_seat, self._last_state = seat, state
        return PolicyPoint(self, seat, sample, action, record.logp, record.value)

    def record_action(self, record: DecisionRecord) -> None:
        if self._last_frame is None or self._last_sample is None or self._last_action is None \
                or self._last_state is None or self._last_frame.step_id != record.step_id:
            raise ValueError("the action does not belong to the last observed frame")
        if self._last_state.history is not None:
            self._last_state.history.record(self._last_frame, self._last_sample, self._last_action)
        if self._last_state.cycle is not None:
            self._last_state.cycle.record(self._last_frame, self._last_action)


class PolicyPool:
    def __init__(self, models: Mapping[str, LocalPolicy], characters: Sequence[str], *, joint_seat: int = 0) -> None:
        if not 1 <= len(characters) <= 4 or not 0 <= joint_seat < len(characters):
            raise ValueError("invalid character lineup or joint seat")
        self.models = dict(models)
        self.characters = tuple(characters)
        self.joint_seat = joint_seat
        self.reset_flags = 0
        for character in set(self.characters):
            if character not in self.models:
                raise ValueError(f"no checkpoint for {character}")
        for model in self.models.values():
            self.reset_flags |= model.reset_flags
        skills = {model.skill_id for model in self.models.values()}
        self.skill_id = skills.pop() if len(skills) == 1 else "mixed"
        self._last: LocalPolicy | None = None
        self._states = [self.models[character].model.make_trackers() for character in self.characters]

    @property
    def version(self) -> str:
        return f"multi[joint={self.joint_seat};skill={self.skill_id};" + ",".join(
            f"{c}:{self.models[c].version}" for c in self.characters) + "]"

    def _seat(self, frame: Any) -> int:
        from spire.schema import ActionCol, G

        acting = int(frame.gvals[int(G.ACTING_SEAT)])
        seat = self.joint_seat if acting < 0 else acting
        if acting < 0:
            available = set()
            for candidate in range(len(self.characters)):
                model = self.models[self.characters[candidate]]
                condition = getattr(model, "condition", None)
                legal = condition.legal_mask(frame, model.model.vocab) if condition is not None and condition.banned_cards else None
                if any(int(row[int(ActionCol.SEAT)]) in (candidate, -1) and (legal is None or legal[index])
                       for index, row in enumerate(frame.actions)):
                    available.add(candidate)
            if available and seat not in available:
                seat = min(available)
        if not 0 <= seat < len(self.characters):
            raise ValueError(f"acting seat {acting} is outside the lineup")
        return seat

    def act(self, frame: Any) -> DecisionRecord:
        seat = self._seat(frame)
        model = self.models[self.characters[seat]]
        self._last_seat = seat
        record = model.act(frame, seat=seat, trackers=self._states[seat])
        self._last = model
        return record

    def training_point(self) -> PolicyPoint:
        if self._last is None:
            raise RuntimeError("no model has acted")
        return self._last.training_point()

    def replay_point(self, frame: Any, record: DecisionRecord) -> PolicyPoint:
        seat = self._seat(frame)
        model = self.models[self.characters[seat]]
        if record.policy_version != model.version or record.skill_id != model.skill_id:
            raise ValueError("the recorded policy version or skill condition differs from the restoring character learner")
        self._last = model
        return model.replay_point(frame, record, seat=seat, trackers=self._states[seat])

    def record_action(self, record: DecisionRecord) -> None:
        if self._last is None:
            raise RuntimeError("no model has acted")
        self._last.record_action(record)
