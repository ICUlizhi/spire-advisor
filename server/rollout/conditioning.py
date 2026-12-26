from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch


def pack_skill_cards(vocab: Any, banned_cards: Sequence[str]) -> np.ndarray | None:
    from spire.tokenize import MAX_RANDOM_BAN_CARDS

    names = sorted({name.strip().upper() for name in banned_cards if name.strip()})
    if not names:
        return None
    if len(names) > MAX_RANDOM_BAN_CARDS:
        raise ValueError(f"at most {MAX_RANDOM_BAN_CARDS} conditioned cards are supported")
    ids = []
    for name in names:
        card_id = int(vocab.id("card", name))
        if card_id <= 1 or card_id > 32767:
            raise ValueError(f"unknown or unencodable conditioned card: {name}")
        ids.append(card_id)
    packed = np.zeros(MAX_RANDOM_BAN_CARDS, dtype=np.int16)
    packed[:len(ids)] = sorted(ids)
    return packed


def sample_legal_mask(sample: Any, layout: Any) -> np.ndarray:
    from spire.schema import ActionCol, CardCol, Verb
    from spire.tokenize import Ent

    mask = np.ones(int(sample.n_actions), dtype=bool)
    packed = getattr(sample, "ban_cards", None)
    if packed is None:
        return mask
    banned = {int(card_id) for card_id in np.asarray(packed).reshape(-1) if int(card_id) > 0}
    if not banned:
        return mask
    card_slot = layout.slot(Ent.CARD, CardCol.CARD_ID)
    verb_slot = layout.slot(Ent.ACTION, ActionCol.VERB)
    verbs = {int(Verb.PLAY_CARD), int(Verb.PICK_OFFER_CARD), int(Verb.SELECT_CARD), int(Verb.CHOOSE_OPTION)}
    start = sum(int(count) for count in sample.counts[:3])
    if start + len(mask) > len(sample.types):
        raise ValueError("sample action rows are outside its entity arrays")
    for action in range(len(mask)):
        row = start + action
        if int(sample.raw[row, verb_slot]) not in verbs:
            continue
        source = int(sample.rel[row, 0])
        if source < 0:
            continue
        if int(sample.types[source]) == int(Ent.CARD):
            card = source
        elif int(sample.types[source]) == int(Ent.OPTION):
            card = int(sample.rel[source, 1])
        else:
            continue
        if 0 <= card < len(sample.types) and int(sample.types[card]) == int(Ent.CARD) and \
                int(sample.raw[card, card_slot]) in banned:
            mask[action] = False
    if not mask.any():
        mask[:] = True
    return mask


def conditioned_learner_class(base: type) -> type:
    class ConditionedLearner(base):
        def _forward(self, model: Any, samples: Sequence[Any], teacher: Any = None,
                     crit: Any = None) -> dict[str, torch.Tensor]:
            samples = list(samples)
            out = super()._forward(model, samples, teacher=teacher, crit=crit)
            if not any(getattr(sample, "ban_cards", None) is not None for sample in samples):
                return out
            width = int(out["logits"].shape[1])
            mask = torch.zeros((len(samples), width), dtype=torch.bool, device=out["logits"].device)
            for index, sample in enumerate(samples):
                legal = sample_legal_mask(sample, self.tokenizer.layout)
                mask[index, :len(legal)] = torch.from_numpy(legal).to(mask.device)
            out["logits"] = out["logits"].masked_fill(~mask, float("-inf"))
            if "teacher_logits" in out:
                out["teacher_logits"] = out["teacher_logits"].masked_fill(~mask, float("-inf"))
            return out

    return ConditionedLearner
