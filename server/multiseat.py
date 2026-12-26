"""Solo-weight multiplayer projection for SpireAdvisor.

Projects a multi-seat (2-4 player co-op) OBS Frame into an exact solo-equivalent
ego-centric Frame for the local acting seat (``acting_seat -> 0``, ``n_seats = 1``,
``view_mode = 0``), allowing existing solo-trained SpireNet checkpoints (including
all 1207 character control / Wave3Ult / Calc5 / Calc6 / PubV2 modules) to advise
in multiplayer runs without out-of-distribution degradation from untrained multi-seat
conditioning, untrained seat embeddings, or teammate token pollution.

Invariants guaranteed by :func:`project_multiseat_to_solo`:
  * Single-seat frames (``n_seats <= 1``) are returned untouched (zero overhead,
    bit-exact solo parity).
  * Action row indices ``0 .. n_actions - 1`` are mapped via :class:`SoloProjection`:
    ally-only actions (e.g. ``CanThrowAtAlly`` potions thrown at teammates or
    ``TargetType.AnyAlly`` co-op cards) are excluded from the solo-projected frame
    so teammate creature tokens NEVER pollute solo-trained transformer weights, and
    :mod:`infer` expands the full ``orig_n_actions`` ranking back to C# indices.
  * All 16 base tables and all extension trailers (Tables 16..31 + optional HDRAW)
    have every cross-table row pointer (CREATURES, CARDS, POWERS, RELICS, POTIONS,
    OPTIONS, VARS, ACTIONS, STRUCT_REF, PUB_V2, CALC5, CALC6) remapped and
    CSR slices / FNV-1a hashes rebuilt so ``frame_problems(out) == []``.
  * Enemy incoming damage columns (``INTENTS`` and ``FORECAST``) shift the local
    seat's damage ``DMG_SEAT0 + acting_seat`` into ``DMG_SEAT0`` and set
    ``DMG_SEAT1..3 = -1``.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Any

import numpy as np

from spire import schema as S
from spire.proto import Frame, fnv1a32, parse_frame


@dataclass(frozen=True)
class SoloProjection:
    """Result of projecting a multi-seat OBS Frame to solo ego perspective."""

    frame: Frame
    proj_to_orig: tuple[int, ...]
    orig_to_proj: dict[int, int]
    ally_only_orig: tuple[int, ...]

    @property
    def has_dropped_actions(self) -> bool:
        return bool(self.ally_only_orig)


def _map_row(row: int, proj_to_orig: tuple[int, ...]) -> int:
    if 0 <= row < len(proj_to_orig):
        return proj_to_orig[row]
    return row


def remap_policy_dist_rows(pd: dict[str, Any], proj_to_orig: tuple[int, ...]) -> dict[str, Any]:
    """Remap action row indices in ``learning_engine.analyze_policy_dist`` output from projected to original indices."""
    out = dict(pd)
    for k in ("top1_row", "top2_row", "alt_branch_row"):
        if k in out and isinstance(out[k], int) and out[k] >= 0:
            out[k] = _map_row(out[k], proj_to_orig)
    if isinstance(out.get("distinct_branches"), list):
        out["distinct_branches"] = [
            {**b, "row": _map_row(int(b["row"]), proj_to_orig)} if isinstance(b, dict) and "row" in b else b
            for b in out["distinct_branches"]
        ]
    if isinstance(out.get("role_mass"), list):
        out["role_mass"] = [
            {**r, "top_row": _map_row(int(r["top_row"]), proj_to_orig)}
            if isinstance(r, dict) and "top_row" in r
            else r
            for r in out["role_mass"]
        ]
    if isinstance(out.get("card_family_mass"), list):
        out["card_family_mass"] = [
            {**c, "top_row": _map_row(int(c["top_row"]), proj_to_orig)}
            if isinstance(c, dict) and "top_row" in c
            else c
            for c in out["card_family_mass"]
        ]
    return out


def remap_explain_rows(ex: dict[str, Any], proj_to_orig: tuple[int, ...]) -> dict[str, Any]:
    """Remap action row indices in ``learning_engine.explain_frame`` output from projected to original indices."""
    out = dict(ex)
    for k in ("top_row", "alt_row"):
        if k in out and isinstance(out[k], int) and out[k] >= 0:
            out[k] = _map_row(out[k], proj_to_orig)
    if isinstance(out.get("counterfactuals"), list):
        out["counterfactuals"] = [
            {**cf, "row": _map_row(int(cf["row"]), proj_to_orig)}
            if isinstance(cf, dict) and isinstance(cf.get("row"), int) and int(cf["row"]) >= 0
            else cf
            for cf in out["counterfactuals"]
        ]
    return out


_MAP_VOTE_MASK = int(
    S.MapNodeFlag.VOTE_SEAT0
    | S.MapNodeFlag.VOTE_SEAT1
    | S.MapNodeFlag.VOTE_SEAT2
    | S.MapNodeFlag.VOTE_SEAT3
)
_OPT_VOTE_MASK = int(
    S.OptionFlag.VOTE_SEAT0
    | S.OptionFlag.VOTE_SEAT1
    | S.OptionFlag.VOTE_SEAT2
    | S.OptionFlag.VOTE_SEAT3
)


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _tbl(frame: Frame, tid: int) -> np.ndarray:
    t = frame.tables[tid]
    if t is None or len(t) == 0:
        return np.zeros((0, int(S.N_COLS[tid])), dtype=np.int32)
    return np.asarray(t, dtype=np.int32)


def _empty(ncols: int) -> np.ndarray:
    return np.zeros((0, ncols), dtype=np.int32)


def _stack_or_empty(rows: list[np.ndarray], ncols: int) -> np.ndarray:
    if not rows:
        return _empty(ncols)
    return np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.int32)


def _detect_mend_target_seats(
    acts: np.ndarray,
    opts: np.ndarray,
    vocab: Any | None,
    s_me: int,
    n_orig_seats: int,
) -> list[int]:
    """Return any distinct teammate seats referenced by REST MEND actions (defensive; normally empty)."""
    if vocab is None or len(acts) == 0 or len(opts) == 0:
        return []
    rest_cat = vocab.categories.get("rest_option")
    if rest_cat is None:
        return []
    mend_key = rest_cat.index.get("MEND", -1)
    if mend_key < 0:
        return []
    t_opts = int(S.Table.OPTIONS)
    rest_kind = int(S.OptionKind.REST_OPTION)
    found: list[int] = []
    seen: set[int] = set()
    for ai in range(len(acts)):
        if int(acts[ai, int(S.ActionCol.SRC_TABLE)]) != t_opts:
            continue
        orow = int(acts[ai, int(S.ActionCol.SRC_ROW)])
        if 0 <= orow < len(opts):
            if (
                int(opts[orow, int(S.OptionCol.KIND)]) == rest_kind
                and int(opts[orow, int(S.OptionCol.KEY_ID)]) == mend_key
            ):
                tgt = int(acts[ai, int(S.ActionCol.AUX)])
                if 0 <= tgt < n_orig_seats and tgt != s_me and tgt not in seen:
                    seen.add(tgt)
                    found.append(tgt)
    return found


def project_multiseat_to_solo(frame: Frame, *, vocab: Any | None = None) -> Frame:
    """Project a multi-seat OBS Frame into a solo-compatible ego Frame for ``ACTING_SEAT``.

    Returns ``frame`` unchanged when ``frame.n_seats <= 1``.
    """
    return project_multiseat_for_infer(frame, vocab=vocab).frame


def project_multiseat_for_infer(
    frame: Frame, *, vocab: Any | None = None, allowed_orig_actions: set[int] | None = None,
) -> SoloProjection:
    """Project a multi-seat OBS Frame into a pure solo-distribution Frame plus action index map.

    Teammate ally creatures are excluded from ``CREATURES`` (solo-trained SpireNet weights suffer
    severe OOD collapse when teammate player rows are present), and ally-only actions (such as
    ``CanThrowAtAlly`` potions aimed at teammates, ``TargetType.AnyAlly`` cards, or ``MEND`` rest
    options) are tracked in ``ally_only_orig`` so callers can return rankings over all original
    action rows ``0 .. n_actions - 1`` while keeping inference 100% solo-in-distribution.
    """
    n_orig_acts = int(frame.n_actions)
    if not frame.is_obs or frame.n_seats <= 1:
        ident = tuple(range(n_orig_acts))
        return SoloProjection(
            frame=frame,
            proj_to_orig=ident,
            orig_to_proj={i: i for i in ident},
            ally_only_orig=(),
        )

    orig_seats = _tbl(frame, int(S.Table.SEATS))
    n_orig_seats = len(orig_seats) if len(orig_seats) > 0 else int(frame.n_seats)
    s_me = int(frame.gvals[int(S.G.ACTING_SEAT)])
    if s_me < 0 or s_me >= n_orig_seats:
        s_me = 0

    orig_cards = _tbl(frame, int(S.Table.CARDS))
    orig_vars = _tbl(frame, int(S.Table.VARS))
    orig_cre = _tbl(frame, int(S.Table.CREATURES))
    orig_powers = _tbl(frame, int(S.Table.POWERS))
    orig_intents = _tbl(frame, int(S.Table.INTENTS))
    orig_relics = _tbl(frame, int(S.Table.RELICS))
    orig_potions = _tbl(frame, int(S.Table.POTIONS))
    orig_orbs = _tbl(frame, int(S.Table.ORBS))
    orig_arrows = _tbl(frame, int(S.Table.ARROWS))
    orig_nodes = _tbl(frame, int(S.Table.MAP_NODES))
    orig_edges = _tbl(frame, int(S.Table.MAP_EDGES))
    orig_opts = _tbl(frame, int(S.Table.OPTIONS))
    orig_refs = _tbl(frame, int(S.Table.REFS))
    orig_cells = _tbl(frame, int(S.Table.CELLS))
    orig_acts = _tbl(frame, int(S.Table.ACTIONS))

    t_cards = int(S.Table.CARDS)
    t_cre = int(S.Table.CREATURES)
    t_powers = int(S.Table.POWERS)
    t_relics = int(S.Table.RELICS)
    t_potions = int(S.Table.POTIONS)
    t_opts = int(S.Table.OPTIONS)

    # 1. Determine my creature row & collect non-creature references from ACTIONS / OPTIONS / REFS.
    my_old_cre = -1
    if s_me < len(orig_seats):
        cr = int(orig_seats[s_me, int(S.SeatCol.CREATURE_ROW)])
        if 0 <= cr < len(orig_cre):
            my_old_cre = cr
    if my_old_cre < 0 and len(orig_cre) > 0:
        for r in range(len(orig_cre)):
            if (
                int(orig_cre[r, int(S.CreatureCol.KIND)]) == int(S.CreatureKind.PLAYER)
                and int(orig_cre[r, int(S.CreatureCol.SEAT)]) == s_me
            ):
                my_old_cre = r
                break

    action_cre_refs: set[int] = set()
    action_card_refs: set[int] = set()
    action_relic_refs: set[int] = set()
    action_potion_refs: set[int] = set()
    for ai in range(len(orig_acts)):
        st = int(orig_acts[ai, int(S.ActionCol.SRC_TABLE)])
        sr = int(orig_acts[ai, int(S.ActionCol.SRC_ROW)])
        tr = int(orig_acts[ai, int(S.ActionCol.TGT_ROW)])
        if st == t_cre and 0 <= sr < len(orig_cre):
            action_cre_refs.add(sr)
        elif st == t_cards and 0 <= sr < len(orig_cards):
            action_card_refs.add(sr)
        elif st == t_relics and 0 <= sr < len(orig_relics):
            action_relic_refs.add(sr)
        elif st == t_potions and 0 <= sr < len(orig_potions):
            action_potion_refs.add(sr)
        if 0 <= tr < len(orig_cre):
            action_cre_refs.add(tr)

    # Also collect any card/relic/potion/creature rows referenced by OPTIONS or REFS.
    for oi in range(len(orig_opts)):
        rt = int(orig_opts[oi, int(S.OptionCol.REF_TABLE)])
        rr = int(orig_opts[oi, int(S.OptionCol.REF_ROW)])
        if rt == t_cards and 0 <= rr < len(orig_cards):
            action_card_refs.add(rr)
        elif rt == t_relics and 0 <= rr < len(orig_relics):
            action_relic_refs.add(rr)
        elif rt == t_potions and 0 <= rr < len(orig_potions):
            action_potion_refs.add(rr)
        elif rt == t_cre and 0 <= rr < len(orig_cre):
            action_cre_refs.add(rr)
    for ri in range(len(orig_refs)):
        et = int(orig_refs[ri, int(S.RefCol.ENT_TABLE)])
        er = int(orig_refs[ri, int(S.RefCol.ENT_ROW)])
        if et == t_cards and 0 <= er < len(orig_cards):
            action_card_refs.add(er)
        elif et == t_relics and 0 <= er < len(orig_relics):
            action_relic_refs.add(er)
        elif et == t_potions and 0 <= er < len(orig_potions):
            action_potion_refs.add(er)
        elif et == t_cre and 0 <= er < len(orig_cre):
            action_cre_refs.add(er)

    # Identify pure-solo creatures (me, my own pets like Osty, all enemies) vs teammate creatures.
    solo_cre_set: set[int] = set()
    for r in range(len(orig_cre)):
        kind = int(orig_cre[r, int(S.CreatureCol.KIND)])
        seat = int(orig_cre[r, int(S.CreatureCol.SEAT)])
        if r == my_old_cre or (kind == int(S.CreatureKind.PET) and seat == s_me) or kind == int(S.CreatureKind.ENEMY):
            solo_cre_set.add(r)

    rest_cat = vocab.categories.get("rest_option") if vocab is not None else None
    mend_key = rest_cat.index.get("MEND", -1) if rest_cat is not None else -1

    def _is_mend_action(ai: int) -> bool:
        if mend_key < 0:
            return False
        if int(orig_acts[ai, int(S.ActionCol.SRC_TABLE)]) != t_opts:
            return False
        orow = int(orig_acts[ai, int(S.ActionCol.SRC_ROW)])
        return (
            0 <= orow < len(orig_opts)
            and int(orig_opts[orow, int(S.OptionCol.KIND)]) == int(S.OptionKind.REST_OPTION)
            and int(orig_opts[orow, int(S.OptionCol.KEY_ID)]) == mend_key
        )

    # Classify each action: solo-compatible vs ally-only (targeting a dropped teammate creature or MEND).
    kept_orig_acts: list[int] = []
    ally_only_acts: list[int] = []
    for ai in range(len(orig_acts)):
        st = int(orig_acts[ai, int(S.ActionCol.SRC_TABLE)])
        sr = int(orig_acts[ai, int(S.ActionCol.SRC_ROW)])
        tr = int(orig_acts[ai, int(S.ActionCol.TGT_ROW)])
        bad_tgt = tr >= 0 and tr not in solo_cre_set
        bad_src = st == t_cre and sr >= 0 and sr not in solo_cre_set
        if bad_tgt or bad_src or _is_mend_action(ai):
            ally_only_acts.append(ai)
        else:
            kept_orig_acts.append(ai)

    # Extreme safety fallback: if ALL actions in the frame target teammates, keep referenced
    # teammate creatures/seats so we never emit a 0-action frame, while preserving exact
    # SEATS <-> CREATURES.SEAT consistency (0 <= CREATURES.SEAT < N_SEATS).
    fallback_keep_all = len(kept_orig_acts) == 0 and len(orig_acts) > 0
    if fallback_keep_all:
        kept_orig_acts = list(range(len(orig_acts)))
        ally_only_acts = []

    kept_seat_orig: list[int] = [s_me]
    if fallback_keep_all:
        seen_seats: set[int] = {s_me}
        for ts in _detect_mend_target_seats(orig_acts, orig_opts, vocab, s_me, n_orig_seats):
            if ts not in seen_seats and len(kept_seat_orig) < 4:
                seen_seats.add(ts)
                kept_seat_orig.append(ts)
        for r in range(len(orig_cre)):
            if r not in solo_cre_set and r in action_cre_refs:
                ts = int(orig_cre[r, int(S.CreatureCol.SEAT)])
                if 0 <= ts < n_orig_seats and ts not in seen_seats and len(kept_seat_orig) < 4:
                    seen_seats.add(ts)
                    kept_seat_orig.append(ts)
    if allowed_orig_actions is not None:
        kept_orig_acts = [index for index in kept_orig_acts if index in allowed_orig_actions]
    seat_map: dict[int, int] = {old_s: new_s for new_s, old_s in enumerate(kept_seat_orig)}

    # 2. CREATURES: keep acting player, acting player's pets (e.g. Osty), and all enemies.
    #    Only include teammate creatures in the extreme fallback where every action targets teammates.
    cre_map: dict[int, int] = {}
    cre_rows: list[np.ndarray] = []
    ally_pos = 0
    enemy_pos = 0
    for r in range(len(orig_cre)):
        kind = int(orig_cre[r, int(S.CreatureCol.KIND)])
        seat = int(orig_cre[r, int(S.CreatureCol.SEAT)])
        keep = False
        new_seat = seat
        if r == my_old_cre:
            keep = True
            new_seat = 0
        elif kind == int(S.CreatureKind.PET) and seat == s_me:
            keep = True
            new_seat = 0
        elif kind == int(S.CreatureKind.ENEMY):
            keep = True
            new_seat = -1
        elif fallback_keep_all and r in action_cre_refs:
            keep = True
            new_seat = seat_map.get(seat, 0)
        if not keep:
            continue
        row = orig_cre[r].copy()
        row[int(S.CreatureCol.SEAT)] = new_seat
        if kind == int(S.CreatureKind.ENEMY):
            row[int(S.CreatureCol.POS)] = enemy_pos
            enemy_pos += 1
        else:
            row[int(S.CreatureCol.POS)] = ally_pos
            ally_pos += 1
        row[int(S.CreatureCol.POWER_OFF)] = -1
        row[int(S.CreatureCol.POWER_CNT)] = 0
        row[int(S.CreatureCol.INTENT_OFF)] = -1
        row[int(S.CreatureCol.INTENT_CNT)] = 0
        cre_map[r] = len(cre_rows)
        cre_rows.append(row)
    creatures = _stack_or_empty(cre_rows, int(S.N_COLS[t_cre]))

    # 3. SEATS: keep acting seat as seat 0 (plus any kept teammate seats in extreme fallback).
    seat_rows: list[np.ndarray] = []
    for new_s, old_s in enumerate(kept_seat_orig):
        if old_s < len(orig_seats):
            row = orig_seats[old_s].copy()
        else:
            row = np.zeros(int(S.N_COLS[int(S.Table.SEATS)]), dtype=np.int32)
            row[int(S.SeatCol.CREATURE_ROW)] = -1
        old_cr = int(row[int(S.SeatCol.CREATURE_ROW)])
        row[int(S.SeatCol.SEAT)] = new_s
        row[int(S.SeatCol.CREATURE_ROW)] = cre_map.get(old_cr, -1)
        row[int(S.SeatCol.PRIVATE_VISIBLE)] = 1 if new_s == 0 else int(row[int(S.SeatCol.PRIVATE_VISIBLE)])
        seat_rows.append(row)
    seats = _stack_or_empty(seat_rows, int(S.N_COLS[int(S.Table.SEATS)]))
    n_new_seats = len(seats) if len(seats) > 0 else 1

    # 4. POWERS: keep powers owned by kept creatures, remap owner/applier & visibility mask.
    power_map: dict[int, int] = {}
    power_rows: list[np.ndarray] = []
    for r in range(len(orig_powers)):
        orow = int(orig_powers[r, int(S.PowerCol.OWNER_ROW)])
        if orow not in cre_map:
            continue
        row = orig_powers[r].copy()
        row[int(S.PowerCol.OWNER_ROW)] = cre_map[orow]
        app = int(row[int(S.PowerCol.APPLIER_ROW)])
        row[int(S.PowerCol.APPLIER_ROW)] = cre_map.get(app, -1) if app >= 0 else -1
        old_mask = int(row[int(S.PowerCol.VISIBLE_MASK)])
        row[int(S.PowerCol.VISIBLE_MASK)] = (
            (1 if (old_mask & (1 << s_me)) else 0) if 0 <= s_me < 4 else (1 if old_mask != 0 else 0)
        )
        row[int(S.PowerCol.VAR_OFF)] = -1
        row[int(S.PowerCol.VAR_CNT)] = 0
        power_map[r] = len(power_rows)
        power_rows.append(row)
    powers = _stack_or_empty(power_rows, int(S.N_COLS[t_powers]))
    if len(powers) > 0:
        # Rebuild CREATURES POWER_OFF / POWER_CNT (rows are already grouped by ascending OWNER_ROW)
        i = 0
        while i < len(powers):
            owner = int(powers[i, int(S.PowerCol.OWNER_ROW)])
            j = i + 1
            while j < len(powers) and int(powers[j, int(S.PowerCol.OWNER_ROW)]) == owner:
                j += 1
            if 0 <= owner < len(creatures):
                creatures[owner, int(S.CreatureCol.POWER_OFF)] = i
                creatures[owner, int(S.CreatureCol.POWER_CNT)] = j - i
            i = j

    # 5. INTENTS: keep for kept creatures, remap OWNER_ROW, shift DMG_SEAT[s_me] -> DMG_SEAT0!
    intent_rows: list[np.ndarray] = []
    dmg0_col = int(S.IntentCol.DMG_SEAT0)
    for r in range(len(orig_intents)):
        orow = int(orig_intents[r, int(S.IntentCol.OWNER_ROW)])
        if orow not in cre_map:
            continue
        row = orig_intents[r].copy()
        row[int(S.IntentCol.OWNER_ROW)] = cre_map[orow]
        my_dmg = int(orig_intents[r, dmg0_col + s_me]) if s_me < 4 else -1
        row[dmg0_col] = my_dmg
        row[dmg0_col + 1] = -1
        row[dmg0_col + 2] = -1
        row[dmg0_col + 3] = -1
        intent_rows.append(row)
    intents = _stack_or_empty(intent_rows, int(S.N_COLS[int(S.Table.INTENTS)]))
    if len(intents) > 0:
        i = 0
        while i < len(intents):
            owner = int(intents[i, int(S.IntentCol.OWNER_ROW)])
            j = i + 1
            while j < len(intents) and int(intents[j, int(S.IntentCol.OWNER_ROW)]) == owner:
                j += 1
            if 0 <= owner < len(creatures):
                creatures[owner, int(S.CreatureCol.INTENT_OFF)] = i
                creatures[owner, int(S.CreatureCol.INTENT_CNT)] = j - i
            i = j

    # 6. CARDS: keep acting seat's cards + shared offer/choice cards + referenced cards + LINK_ROW closure.
    keep_cards: set[int] = set()
    offer_zones = (int(S.Zone.OFFER), int(S.Zone.CHOICE))
    for r in range(len(orig_cards)):
        c_seat = int(orig_cards[r, int(S.CardCol.SEAT)])
        c_zone = int(orig_cards[r, int(S.CardCol.ZONE)])
        if c_seat == s_me or (c_seat < 0 and c_zone in offer_zones) or r in action_card_refs:
            keep_cards.add(r)
    # Transitive closure over LINK_ROW (e.g., upgrade/transform previews)
    frontier = list(keep_cards)
    while frontier:
        r = frontier.pop()
        lr = int(orig_cards[r, int(S.CardCol.LINK_ROW)])
        if 0 <= lr < len(orig_cards) and lr not in keep_cards:
            keep_cards.add(lr)
            frontier.append(lr)

    card_map: dict[int, int] = {}
    card_rows: list[np.ndarray] = []
    for r in range(len(orig_cards)):
        if r not in keep_cards:
            continue
        row = orig_cards[r].copy()
        row[int(S.CardCol.SEAT)] = 0
        row[int(S.CardCol.VAR_OFF)] = -1
        row[int(S.CardCol.VAR_CNT)] = 0
        card_map[r] = len(card_rows)
        card_rows.append(row)
    cards = _stack_or_empty(card_rows, int(S.N_COLS[t_cards]))
    if len(cards) > 0:
        for old_r, new_r in card_map.items():
            lr = int(orig_cards[old_r, int(S.CardCol.LINK_ROW)])
            cards[new_r, int(S.CardCol.LINK_ROW)] = card_map.get(lr, -1) if lr >= 0 else -1

    # 7. RELICS & POTIONS: keep acting seat's OWNED items + all OFFER/referenced items.
    owned_zone = int(S.ItemZone.OWNED)
    relic_map: dict[int, int] = {}
    relic_rows: list[np.ndarray] = []
    for r in range(len(orig_relics)):
        z = int(orig_relics[r, int(S.RelicCol.ZONE)])
        s = int(orig_relics[r, int(S.RelicCol.SEAT)])
        if (z == owned_zone and s == s_me) or z != owned_zone or r in action_relic_refs:
            row = orig_relics[r].copy()
            row[int(S.RelicCol.SEAT)] = 0
            row[int(S.RelicCol.VAR_OFF)] = -1
            row[int(S.RelicCol.VAR_CNT)] = 0
            relic_map[r] = len(relic_rows)
            relic_rows.append(row)
    relics = _stack_or_empty(relic_rows, int(S.N_COLS[t_relics]))

    potion_map: dict[int, int] = {}
    potion_rows: list[np.ndarray] = []
    for r in range(len(orig_potions)):
        z = int(orig_potions[r, int(S.PotionCol.ZONE)])
        s = int(orig_potions[r, int(S.PotionCol.SEAT)])
        if (z == owned_zone and s == s_me) or z != owned_zone or r in action_potion_refs:
            row = orig_potions[r].copy()
            row[int(S.PotionCol.SEAT)] = 0
            row[int(S.PotionCol.VAR_OFF)] = -1
            row[int(S.PotionCol.VAR_CNT)] = 0
            potion_map[r] = len(potion_rows)
            potion_rows.append(row)
    potions = _stack_or_empty(potion_rows, int(S.N_COLS[t_potions]))

    # 8. ORBS & ARROWS: acting seat only, remapped to seat 0.
    orb_rows = []
    for r in range(len(orig_orbs)):
        if int(orig_orbs[r, int(S.OrbCol.SEAT)]) == s_me:
            row = orig_orbs[r].copy()
            row[int(S.OrbCol.SEAT)] = 0
            orb_rows.append(row)
    orbs = _stack_or_empty(orb_rows, int(S.N_COLS[int(S.Table.ORBS)]))

    arrow_rows = []
    for r in range(len(orig_arrows)):
        if int(orig_arrows[r, int(S.ArrowCol.SEAT)]) == s_me:
            row = orig_arrows[r].copy()
            row[int(S.ArrowCol.SEAT)] = 0
            arrow_rows.append(row)
    arrows = _stack_or_empty(arrow_rows, int(S.N_COLS[int(S.Table.ARROWS)]))

    # 9. MAP_NODES & MAP_EDGES: preserve map, strip multi-seat vote bits on nodes.
    map_nodes = orig_nodes.copy()
    if len(map_nodes) > 0:
        map_nodes[:, int(S.MapNodeCol.FLAGS)] &= ~_MAP_VOTE_MASK
    map_edges = orig_edges.copy()

    def _remap_ent(tbl_id: int, row_id: int) -> tuple[int, int]:
        if tbl_id < 0 or row_id < 0:
            return tbl_id, row_id
        if tbl_id == t_cards:
            nr = card_map.get(row_id)
            return (t_cards, nr) if nr is not None else (-1, -1)
        if tbl_id == t_cre:
            nr = cre_map.get(row_id)
            return (t_cre, nr) if nr is not None else (-1, -1)
        if tbl_id == t_powers:
            nr = power_map.get(row_id)
            return (t_powers, nr) if nr is not None else (-1, -1)
        if tbl_id == t_relics:
            nr = relic_map.get(row_id)
            return (t_relics, nr) if nr is not None else (-1, -1)
        if tbl_id == t_potions:
            nr = potion_map.get(row_id)
            return (t_potions, nr) if nr is not None else (-1, -1)
        return tbl_id, row_id

    # 10. OPTIONS / REFS / CELLS: preserve option indices, strip vote bits, remap refs.
    options = orig_opts.copy()
    if len(options) > 0:
        options[:, int(S.OptionCol.SEAT)] = 0
        options[:, int(S.OptionCol.FLAGS)] &= ~_OPT_VOTE_MASK
        options[:, int(S.OptionCol.VAR_OFF)] = -1
        options[:, int(S.OptionCol.VAR_CNT)] = 0
        for oi in range(len(options)):
            rt, rr = _remap_ent(
                int(options[oi, int(S.OptionCol.REF_TABLE)]),
                int(options[oi, int(S.OptionCol.REF_ROW)]),
            )
            options[oi, int(S.OptionCol.REF_TABLE)] = rt
            options[oi, int(S.OptionCol.REF_ROW)] = rr

    refs = orig_refs.copy()
    for ri in range(len(refs)):
        et, er = _remap_ent(
            int(refs[ri, int(S.RefCol.ENT_TABLE)]),
            int(refs[ri, int(S.RefCol.ENT_ROW)]),
        )
        refs[ri, int(S.RefCol.ENT_TABLE)] = et
        refs[ri, int(S.RefCol.ENT_ROW)] = er

    cells = orig_cells.copy()

    # 11. VARS: filter to kept owners, remap OWNER_ROW and TARGET_ROW, rebuild CSR slices.
    opt_map = {i: i for i in range(len(options))}
    var_owner_maps: dict[int, dict[int, int]] = {
        t_cards: card_map,
        t_powers: power_map,
        t_relics: relic_map,
        t_potions: potion_map,
        t_opts: opt_map,
    }
    var_rows: list[np.ndarray] = []
    for vi in range(len(orig_vars)):
        ot = int(orig_vars[vi, int(S.VarCol.OWNER_TABLE)])
        orow = int(orig_vars[vi, int(S.VarCol.OWNER_ROW)])
        omap = var_owner_maps.get(ot)
        if omap is None or orow not in omap:
            continue
        tgt = int(orig_vars[vi, int(S.VarCol.TARGET_ROW)])
        if tgt >= 0 and tgt not in cre_map:
            continue
        row = orig_vars[vi].copy()
        row[int(S.VarCol.OWNER_ROW)] = omap[orow]
        if tgt >= 0:
            row[int(S.VarCol.TARGET_ROW)] = cre_map[tgt]
        var_rows.append(row)

    if var_rows:
        vars_arr = np.stack(var_rows, axis=0).astype(np.int32, copy=False)
        v_order = np.lexsort((
            vars_arr[:, int(S.VarCol.VAR_ID)],
            vars_arr[:, int(S.VarCol.TARGET_ROW)],
            vars_arr[:, int(S.VarCol.OWNER_ROW)],
            vars_arr[:, int(S.VarCol.OWNER_TABLE)],
        ))
        vars_arr = np.ascontiguousarray(vars_arr[v_order], dtype=np.int32)
    else:
        vars_arr = _empty(int(S.N_COLS[int(S.Table.VARS)]))

    owner_csr = {
        t_cards: (cards, int(S.CardCol.VAR_OFF), int(S.CardCol.VAR_CNT)),
        t_powers: (powers, int(S.PowerCol.VAR_OFF), int(S.PowerCol.VAR_CNT)),
        t_relics: (relics, int(S.RelicCol.VAR_OFF), int(S.RelicCol.VAR_CNT)),
        t_potions: (potions, int(S.PotionCol.VAR_OFF), int(S.PotionCol.VAR_CNT)),
        t_opts: (options, int(S.OptionCol.VAR_OFF), int(S.OptionCol.VAR_CNT)),
    }
    if len(vars_arr) > 0:
        n_v = len(vars_arr)
        i = 0
        while i < n_v:
            ot = int(vars_arr[i, int(S.VarCol.OWNER_TABLE)])
            orow = int(vars_arr[i, int(S.VarCol.OWNER_ROW)])
            j = i + 1
            while (
                j < n_v
                and int(vars_arr[j, int(S.VarCol.OWNER_TABLE)]) == ot
                and int(vars_arr[j, int(S.VarCol.OWNER_ROW)]) == orow
            ):
                j += 1
            spec = owner_csr.get(ot)
            if spec is not None:
                arr, off_c, cnt_c = spec
                if 0 <= orow < len(arr):
                    arr[orow, off_c] = i
                    arr[orow, cnt_c] = j - i
            i = j

    # 12. ACTIONS: keep solo-compatible actions in strictly ascending original order
    #     so canonical order is preserved; dropped ally-only rows are tracked in ally_only_acts.
    act_rows_out: list[np.ndarray] = []
    for orig_ai in kept_orig_acts:
        row = orig_acts[orig_ai].copy()
        row[int(S.ActionCol.SEAT)] = 0
        st, sr = _remap_ent(
            int(row[int(S.ActionCol.SRC_TABLE)]),
            int(row[int(S.ActionCol.SRC_ROW)]),
        )
        row[int(S.ActionCol.SRC_TABLE)] = st
        row[int(S.ActionCol.SRC_ROW)] = sr
        tr = int(row[int(S.ActionCol.TGT_ROW)])
        if tr >= 0:
            row[int(S.ActionCol.TGT_ROW)] = cre_map.get(tr, -1)
        if mend_key >= 0 and st == t_opts and 0 <= sr < len(options):
            if (
                int(options[sr, int(S.OptionCol.KIND)]) == int(S.OptionKind.REST_OPTION)
                and int(options[sr, int(S.OptionCol.KEY_ID)]) == mend_key
            ):
                old_tgt_seat = int(row[int(S.ActionCol.AUX)])
                row[int(S.ActionCol.AUX)] = seat_map.get(old_tgt_seat, 0)
        act_rows_out.append(row)
    actions = _stack_or_empty(act_rows_out, int(S.N_COLS[int(S.Table.ACTIONS)]))

    # 13. GLOBAL: solo-perspective metadata
    gvals = np.array(frame.gvals, dtype=np.int32, copy=True)
    gvals[int(S.G.N_SEATS)] = n_new_seats
    gvals[int(S.G.VIEW_MODE)] = 0
    gvals[int(S.G.VIEW_SEAT)] = -1
    gvals[int(S.G.ACTING_SEAT)] = 0
    gvals[int(S.G.PLAYERS_ALIVE)] = int((seats[:, int(S.SeatCol.ALIVE)] != 0).sum()) if len(seats) > 0 else 1
    for k in range(4):
        gvals[int(S.G.SEAT_SCREEN0) + k] = 0
        gvals[int(S.G.SEAT_STATUS0) + k] = 0

    tables_list: list[np.ndarray] = [
        seats,
        cards,
        vars_arr,
        creatures,
        powers,
        intents,
        relics,
        potions,
        orbs,
        arrows,
        map_nodes,
        map_edges,
        options,
        refs,
        cells,
        actions,
    ]

    # 14. Pack base 16 tables + rewrite all extension trailers (Tables 16..31 + optional HDRAW)
    n_v1 = int(S.N_TABLES)
    data_off = int(S.DATA_OFFSET)
    word = int(S.WORD)
    dir_stride = int(S.DIR_STRIDE)

    v1_bytes: list[bytes] = []
    dir_arr = np.zeros((n_v1, dir_stride), dtype=np.int32)
    cur_off = data_off
    for tid in range(n_v1):
        arr = np.ascontiguousarray(tables_list[tid], dtype="<i4")
        raw_b = arr.tobytes()
        dir_arr[tid, 0] = tid
        dir_arr[tid, 1] = arr.shape[0]
        dir_arr[tid, 2] = int(S.N_COLS[tid])
        dir_arr[tid, 3] = cur_off
        dir_arr[tid, 4] = _i32(fnv1a32(raw_b))
        v1_bytes.append(raw_b)
        cur_off += len(raw_b)

    new_x0 = cur_off
    orig_hdr = np.array(frame.header, dtype=np.int32, copy=True)
    n_tab_total = int(orig_hdr[int(S.H.N_TABLES)])
    trailer_bytes = bytearray()

    if n_tab_total > n_v1:
        old_x0 = data_off + sum(
            int(r) * int(c) * word for r, c in zip(frame.rows, S.N_COLS) if int(r) > 0
        )
        raw_payload = bytes(frame.payload)
        pos = old_x0
        dir_sz = dir_stride * word

        def _append_trailer(tid: int, arr: np.ndarray, nc: int) -> None:
            a = np.ascontiguousarray(arr, dtype="<i4") if len(arr) > 0 else np.zeros((0, nc), dtype="<i4")
            raw_t = a.tobytes()
            new_off = new_x0 + len(trailer_bytes) + dir_sz
            trailer_bytes.extend(struct.pack("<5i", tid, a.shape[0], nc, new_off, _i32(fnv1a32(raw_t))))
            trailer_bytes.extend(raw_t)

        while pos < len(raw_payload):
            tid, nr, nc, _off, _h_i32 = struct.unpack_from("<5i", raw_payload, pos)
            data_len = nr * nc * word
            src = (
                np.frombuffer(raw_payload, dtype="<i4", count=nr * nc, offset=pos + dir_sz).reshape(nr, nc)
                if nr > 0
                else np.zeros((0, nc), dtype="<i4")
            )
            pos += dir_sz + data_len

            if tid == int(S.FORECAST_TABLE) and nc == int(S.FORECAST_N_COLS):
                f_dmg0 = int(S.ForecastCol.DMG_SEAT0)
                out_rows = []
                for i in range(nr):
                    orow = int(src[i, int(S.ForecastCol.OWNER_ROW)])
                    if orow not in cre_map:
                        continue
                    row = src[i].copy()
                    row[int(S.ForecastCol.OWNER_ROW)] = cre_map[orow]
                    my_dmg = int(src[i, f_dmg0 + s_me]) if s_me < 4 else -1
                    row[f_dmg0] = my_dmg
                    row[f_dmg0 + 1] = -1
                    row[f_dmg0 + 2] = -1
                    row[f_dmg0 + 3] = -1
                    out_rows.append(row)
                _append_trailer(tid, _stack_or_empty(out_rows, nc), nc)

            elif tid == int(S.TURN_TABLE) and nc == int(S.TURN_N_COLS):
                out_rows = []
                for i in range(nr):
                    orow = int(src[i, int(S.TurnCol.OWNER_ROW)])
                    if orow == my_old_cre and orow in cre_map:
                        row = src[i].copy()
                        row[int(S.TurnCol.OWNER_ROW)] = cre_map[orow]
                        out_rows.append(row)
                _append_trailer(tid, _stack_or_empty(out_rows, nc), nc)

            elif tid == int(S.FOE_TABLE) and nc == int(S.FOE_N_COLS):
                out_rows = []
                for i in range(nr):
                    orow = int(src[i, int(S.FoeCol.OWNER_ROW)])
                    if orow in cre_map:
                        row = src[i].copy()
                        row[int(S.FoeCol.OWNER_ROW)] = cre_map[orow]
                        out_rows.append(row)
                _append_trailer(tid, _stack_or_empty(out_rows, nc), nc)

            elif tid == int(S.STRUCT_REF_TABLE) and nc == int(S.STRUCT_REF_N_COLS):
                sr_rows = []
                ot_c = int(S.StructRefCol.OWNER_TABLE)
                or_c = int(S.StructRefCol.OWNER_ROW)
                for i in range(nr):
                    ot = int(src[i, ot_c])
                    orow = int(src[i, or_c])
                    omap = var_owner_maps.get(ot)
                    if omap is not None and orow in omap:
                        row = src[i].copy()
                        row[or_c] = omap[orow]
                        sr_rows.append(row)
                if sr_rows:
                    arr = np.stack(sr_rows, axis=0).astype(np.int32, copy=False)
                    order = np.lexsort((
                        arr[:, int(S.StructRefCol.ENCHANT_ID)],
                        arr[:, int(S.StructRefCol.UPGRADE_LEVEL)],
                        arr[:, int(S.StructRefCol.VOCAB_ID)],
                        arr[:, int(S.StructRefCol.ROLE)],
                        arr[:, or_c],
                        arr[:, ot_c],
                    ))
                    arr = arr[order]
                else:
                    arr = _empty(nc)
                _append_trailer(tid, arr, nc)

            elif tid == int(S.HDRAW_TABLE) and nc == int(S.HDRAW_N_COLS):
                hd_rows = []
                for i in range(nr):
                    if int(src[i, int(S.HDrawCol.SEAT)]) != s_me:
                        continue
                    orow = int(src[i, int(S.HDrawCol.OWNER_ROW)])
                    if orow not in card_map:
                        continue
                    row = src[i].copy()
                    row[int(S.HDrawCol.SEAT)] = 0
                    row[int(S.HDrawCol.OWNER_ROW)] = card_map[orow]
                    hd_rows.append(row)
                _append_trailer(tid, _stack_or_empty(hd_rows, nc), nc)

            elif tid == int(S.PUB_CARD_META_TABLE) and nc == int(S.PUB_CARD_META_N_COLS):
                pcm_rows = []
                for i in range(nr):
                    ot = int(src[i, int(S.PubCardMetaCol.OWNER_TABLE)])
                    orow = int(src[i, int(S.PubCardMetaCol.OWNER_ROW)])
                    omap = var_owner_maps.get(ot)
                    if omap is not None and orow in omap:
                        row = src[i].copy()
                        row[int(S.PubCardMetaCol.OWNER_ROW)] = omap[orow]
                        pcm_rows.append(row)
                if pcm_rows:
                    arr = np.stack(pcm_rows, axis=0).astype(np.int32, copy=False)
                    order = np.lexsort(tuple(arr[:, c] for c in range(nc - 2, -1, -1)))
                    arr = arr[order]
                else:
                    arr = _empty(nc)
                _append_trailer(tid, arr, nc)

            elif tid == int(S.PUB_FOE_PASSIVE_TABLE) and nc == int(S.PUB_FOE_PASSIVE_N_COLS):
                out_rows = []
                for i in range(nr):
                    orow = int(src[i, int(S.PubFoePassiveCol.OWNER_ROW)])
                    if orow in cre_map:
                        row = src[i].copy()
                        row[int(S.PubFoePassiveCol.OWNER_ROW)] = cre_map[orow]
                        out_rows.append(row)
                _append_trailer(tid, _stack_or_empty(out_rows, nc), nc)

            elif tid == int(S.PUB_CARD_ROW_EXTRA_TABLE) and nc == int(S.PUB_CARD_ROW_EXTRA_N_COLS):
                out_rows = []
                for i in range(nr):
                    orow = int(src[i, int(S.PubCardRowExtraCol.OWNER_CARD_ROW)])
                    if orow in card_map:
                        row = src[i].copy()
                        row[int(S.PubCardRowExtraCol.OWNER_CARD_ROW)] = card_map[orow]
                        out_rows.append(row)
                if out_rows:
                    arr = np.stack(out_rows, axis=0).astype(np.int32, copy=False)
                    order = np.lexsort((arr[:, 3], arr[:, 2], arr[:, 0]))
                    arr = arr[order]
                else:
                    arr = _empty(nc)
                _append_trailer(tid, arr, nc)

            elif tid == int(S.POT_CALC_TABLE) and nc == int(S.POT_CALC_N_COLS):
                out_rows = []
                for i in range(nr):
                    prow = int(src[i, int(S.PotCalcCol.OWNER_POTION_ROW)])
                    if prow not in potion_map:
                        continue
                    row = src[i].copy()
                    row[int(S.PotCalcCol.OWNER_POTION_ROW)] = potion_map[prow]
                    bt = int(row[int(S.PotCalcCol.BEST_TARGET_ROW)])
                    row[int(S.PotCalcCol.BEST_TARGET_ROW)] = cre_map.get(bt, -1) if bt >= 0 else -1
                    out_rows.append(row)
                _append_trailer(tid, _stack_or_empty(out_rows, nc), nc)

            elif tid == int(S.CARD_X_CALC_TABLE) and nc == int(S.CARD_X_CALC_N_COLS):
                out_rows = []
                for i in range(nr):
                    crow = int(src[i, int(S.CardXCalcCol.OWNER_CARD_ROW)])
                    if crow not in card_map:
                        continue
                    row = src[i].copy()
                    row[int(S.CardXCalcCol.OWNER_CARD_ROW)] = card_map[crow]
                    bf = int(row[int(S.CardXCalcCol.BEST_FOE_ROW)])
                    row[int(S.CardXCalcCol.BEST_FOE_ROW)] = cre_map.get(bf, -1) if bf >= 0 else -1
                    out_rows.append(row)
                _append_trailer(tid, _stack_or_empty(out_rows, nc), nc)

            elif tid == int(S.FOE_CALC5_TABLE) and nc == int(S.FOE_CALC5_N_COLS):
                out_rows = []
                for i in range(nr):
                    orow = int(src[i, int(S.FoeCalc5Col.OWNER_ROW)])
                    if orow in cre_map:
                        row = src[i].copy()
                        row[int(S.FoeCalc5Col.OWNER_ROW)] = cre_map[orow]
                        out_rows.append(row)
                _append_trailer(tid, _stack_or_empty(out_rows, nc), nc)

            elif tid == int(S.FOE_CALC6_TABLE) and nc == int(S.FOE_CALC6_N_COLS):
                out_rows = []
                for i in range(nr):
                    orow = int(src[i, int(S.FoeCalc6Col.OWNER_ROW)])
                    if orow in cre_map:
                        row = src[i].copy()
                        row[int(S.FoeCalc6Col.OWNER_ROW)] = cre_map[orow]
                        out_rows.append(row)
                _append_trailer(tid, _stack_or_empty(out_rows, nc), nc)

            elif tid == int(S.TURN_CALC6_TABLE) and nc == int(S.TURN_CALC6_N_COLS):
                out_rows = []
                for i in range(nr):
                    orow = int(src[i, int(S.TurnCalc6Col.OWNER_ROW)])
                    if orow == my_old_cre and orow in cre_map:
                        row = src[i].copy()
                        row[int(S.TurnCalc6Col.OWNER_ROW)] = cre_map[orow]
                        out_rows.append(row)
                _append_trailer(tid, _stack_or_empty(out_rows, nc), nc)

            else:
                # ROUTE, PUB_RUN, PUB_MAP_NODE_ODDS, PUB_PARENT_MENU, or future tables: pass through cleanly
                _append_trailer(tid, src, nc)

    total_bytes = new_x0 + len(trailer_bytes)
    orig_hdr[int(S.H.FRAME_BYTES)] = total_bytes
    orig_hdr[int(S.H.FLAGS)] = (
        (int(orig_hdr[int(S.H.FLAGS)]) & ~int(S.FrameFlag.ELIDED)) | int(S.FrameFlag.TEAM_VIEW)
    )
    orig_hdr[int(S.H.N_ACTIONS)] = len(actions)

    buf = bytearray(total_bytes)
    buf[0:64] = np.ascontiguousarray(orig_hdr, dtype="<i4").tobytes()
    buf[64:320] = np.ascontiguousarray(gvals, dtype="<i4").tobytes()
    buf[320:640] = np.ascontiguousarray(dir_arr, dtype="<i4").tobytes()
    p = data_off
    for raw_b in v1_bytes:
        n_b = len(raw_b)
        buf[p : p + n_b] = raw_b
        p += n_b
    if trailer_bytes:
        buf[p:] = trailer_bytes

    proj_frame = parse_frame(bytes(buf), verify_hashes=False)
    proj_to_orig = tuple(kept_orig_acts)
    orig_to_proj = {orig_r: proj_r for proj_r, orig_r in enumerate(proj_to_orig)}
    return SoloProjection(
        frame=proj_frame,
        proj_to_orig=proj_to_orig,
        orig_to_proj=orig_to_proj,
        ally_only_orig=tuple(ally_only_acts),
    )
