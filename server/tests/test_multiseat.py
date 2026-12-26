"""Automated unit & end-to-end tests for SpireAdvisor multiplayer (2-4P co-op) solo-weight projection."""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

_SERVER_DIR = Path(__file__).resolve().parents[1]
_REPO_DIR = _SERVER_DIR.parent
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))

from infer import AdvisorEngine
import learning_engine
from multiseat import (
    _i32,
    project_multiseat_for_infer,
    project_multiseat_to_solo,
    remap_explain_rows,
    remap_policy_dist_rows,
)
from spire import schema as S
from spire.model import ModelConfig, SpireNet, model_config_dict
from spire.proto import Frame, fnv1a32, frame_problems, parse_frame
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab
from ux_guard import UXGuard, UXGuardConfig


def _pack_frame(
    *,
    vocab: Vocab,
    catalog_hash: int,
    gvals: np.ndarray,
    tables: list[np.ndarray],
    extra_trailers: list[tuple[int, np.ndarray]] | None = None,
    episode_id: int = 1,
    step_id: int = 0,
    flags: int = 0,
) -> Frame:
    n_v1 = int(S.N_TABLES)
    dir_arr = np.zeros((n_v1, int(S.DIR_STRIDE)), dtype=np.int32)
    off = int(S.DATA_OFFSET)
    blobs: list[bytes] = []
    for tid in range(n_v1):
        arr = np.ascontiguousarray(tables[tid], dtype="<i4")
        raw_t = arr.tobytes()
        dir_arr[tid] = [tid, arr.shape[0], int(S.N_COLS[tid]), off, _i32(fnv1a32(raw_t))]
        blobs.append(raw_t)
        off += len(raw_t)

    n_tables = n_v1
    trailers = bytearray()
    for tid, arr in extra_trailers or ():
        a = np.ascontiguousarray(arr, dtype="<i4")
        raw_t = a.tobytes()
        dir_off = off + len(trailers)
        data_off = dir_off + int(S.DIR_STRIDE) * int(S.WORD)
        trailers.extend(struct.pack("<5i", int(tid), a.shape[0], a.shape[1], data_off, _i32(fnv1a32(raw_t))))
        trailers.extend(raw_t)
        n_tables += 1

    total_bytes = off + len(trailers)
    hdr = np.zeros(int(S.HEADER_LEN), dtype="<i4")
    hdr[int(S.H.MAGIC)] = _i32(int(S.FRAME_MAGIC))
    hdr[int(S.H.SCHEMA_VERSION)] = int(S.SCHEMA_VERSION)
    hdr[int(S.H.N_TABLES)] = n_tables
    hdr[int(S.H.GLOBAL_LEN)] = int(S.GLOBAL_LEN)
    hdr[int(S.H.FRAME_BYTES)] = total_bytes
    hdr[int(S.H.MSG_TYPE)] = int(S.MsgType.OBS)
    hdr[int(S.H.FLAGS)] = flags
    hdr[int(S.H.RESULT)] = int(S.Result.IN_PROGRESS)
    hdr[int(S.H.N_ACTIONS)] = tables[int(S.Table.ACTIONS)].shape[0]
    hdr[int(S.H.EPISODE_ID)] = episode_id
    hdr[int(S.H.STEP_ID)] = step_id
    hdr[int(S.H.VOCAB_HASH)] = _i32(int(vocab.hash))
    hdr[int(S.H.CATALOG_HASH)] = _i32(int(catalog_hash))

    buf = bytearray(total_bytes)
    buf[0:64] = hdr.tobytes()
    buf[64:320] = np.ascontiguousarray(gvals, dtype="<i4").tobytes()
    buf[320:640] = dir_arr.tobytes()
    pos = int(S.DATA_OFFSET)
    for b in blobs:
        buf[pos : pos + len(b)] = b
        pos += len(b)
    if trailers:
        buf[pos:] = trailers
    return parse_frame(bytes(buf), verify_hashes=True)


def _build_combat_frame(
    vocab: Vocab,
    catalog_hash: int,
    *,
    n_seats: int,
    my_seat: int,
    my_char: str = "SILENT",
    with_ally_potions: bool = False,
    with_any_ally_card: bool = False,
    with_osty: bool = False,
    with_teammate_osty: bool = False,
    with_orbs: bool = False,
    with_arrows: bool = False,
    with_trailers: bool = True,
    enemy_poison: int = 0,
    enemy_hp: int = 42,
    episode_id: int = 1,
    step_id: int = 0,
) -> Frame:
    g = np.zeros(int(S.GLOBAL_LEN), dtype=np.int32)
    g[int(S.G.KIND)] = int(S.Kind.COMBAT)
    g[int(S.G.ACT_INDEX)] = 0
    g[int(S.G.ACT_FLOOR)] = 2
    g[int(S.G.TOTAL_FLOOR)] = 2
    g[int(S.G.MAP_ROWS)] = 15
    g[int(S.G.CUR_ROW)] = 1
    g[int(S.G.CUR_COL)] = 0
    g[int(S.G.ROOM_TYPE)] = 1
    g[int(S.G.N_SEATS)] = n_seats
    g[int(S.G.VIEW_MODE)] = 1 if n_seats > 1 else 0
    g[int(S.G.VIEW_SEAT)] = my_seat if n_seats > 1 else -1
    g[int(S.G.ACTING_SEAT)] = my_seat
    g[int(S.G.IN_COMBAT)] = 1
    g[int(S.G.COMBAT_ROUND)] = 1
    g[int(S.G.PLAYERS_ALIVE)] = n_seats
    if n_seats > 1:
        for k in range(n_seats):
            g[int(S.G.SEAT_SCREEN0) + k] = 1
            g[int(S.G.SEAT_STATUS0) + k] = 2

    tables = [np.zeros((0, int(S.N_COLS[t])), dtype=np.int32) for t in range(int(S.N_TABLES))]
    mn = np.zeros((1, int(S.N_COLS[int(S.Table.MAP_NODES)])), dtype=np.int32)
    mn[0, int(S.MapNodeCol.ROW)] = 1
    mn[0, int(S.MapNodeCol.COL)] = 0
    mn[0, int(S.MapNodeCol.POINT_TYPE)] = 1
    if n_seats > 1:
        mn[0, int(S.MapNodeCol.FLAGS)] = int(S.MapNodeFlag.VOTE_SEAT0 | S.MapNodeFlag.VOTE_SEAT1)
    tables[int(S.Table.MAP_NODES)] = mn

    others = [c for c in ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL") if c != my_char]
    seats = np.zeros((n_seats, int(S.N_COLS[int(S.Table.SEATS)])), dtype=np.int32)
    cre_rows: list[np.ndarray] = []
    my_cre_row = -1
    for s in range(n_seats):
        cname_s = my_char if s == my_seat else others[s % len(others)]
        cid = vocab.categories["character"].index[cname_s]
        cr = len(cre_rows)
        if s == my_seat:
            my_cre_row = cr
        seats[s, int(S.SeatCol.SEAT)] = s
        seats[s, int(S.SeatCol.CHARACTER_ID)] = cid
        seats[s, int(S.SeatCol.CREATURE_ROW)] = cr
        seats[s, int(S.SeatCol.PRIVATE_VISIBLE)] = 1 if s == my_seat else 0
        seats[s, int(S.SeatCol.ALIVE)] = 1
        seats[s, int(S.SeatCol.HP)] = 65
        seats[s, int(S.SeatCol.MAX_HP)] = 75
        seats[s, int(S.SeatCol.ENERGY)] = 3
        seats[s, int(S.SeatCol.MAX_ENERGY)] = 3
        seats[s, int(S.SeatCol.POTION_SLOTS)] = 3
        seats[s, int(S.SeatCol.ORB_CAPACITY)] = 3 if (with_orbs and s == my_seat) else 0
        seats[s, int(S.SeatCol.ARROW_SLOTS)] = 3 if (with_arrows and s == my_seat) else 0

        r = np.zeros(int(S.N_COLS[int(S.Table.CREATURES)]), dtype=np.int32)
        r[int(S.CreatureCol.KIND)] = int(S.CreatureKind.PLAYER)
        r[int(S.CreatureCol.SEAT)] = s
        r[int(S.CreatureCol.POS)] = len(cre_rows)
        r[int(S.CreatureCol.MODEL_ID)] = cid
        r[int(S.CreatureCol.HP)] = 65
        r[int(S.CreatureCol.MAX_HP)] = 75
        r[int(S.CreatureCol.HP_DISPLAY)] = 65
        r[int(S.CreatureCol.ALIVE)] = 1
        r[int(S.CreatureCol.HITTABLE)] = 1
        r[int(S.CreatureCol.SLOT_ID)] = -1
        r[int(S.CreatureCol.POWER_OFF)] = -1
        r[int(S.CreatureCol.INTENT_OFF)] = -1
        cre_rows.append(r)

        if (with_osty and s == my_seat) or (with_teammate_osty and s != my_seat):
            pr = np.zeros(int(S.N_COLS[int(S.Table.CREATURES)]), dtype=np.int32)
            pr[int(S.CreatureCol.KIND)] = int(S.CreatureKind.PET)
            pr[int(S.CreatureCol.SEAT)] = s
            pr[int(S.CreatureCol.POS)] = len(cre_rows)
            pr[int(S.CreatureCol.MODEL_ID)] = vocab.categories["monster"].index.get("OSTY", 1)
            pr[int(S.CreatureCol.HP)] = 12 if s == my_seat else 9
            pr[int(S.CreatureCol.MAX_HP)] = 12
            pr[int(S.CreatureCol.HP_DISPLAY)] = pr[int(S.CreatureCol.HP)]
            pr[int(S.CreatureCol.ALIVE)] = 1
            pr[int(S.CreatureCol.HITTABLE)] = 0
            pr[int(S.CreatureCol.SLOT_ID)] = -1
            pr[int(S.CreatureCol.POWER_OFF)] = -1
            pr[int(S.CreatureCol.INTENT_OFF)] = -1
            cre_rows.append(pr)

    erow = len(cre_rows)
    er = np.zeros(int(S.N_COLS[int(S.Table.CREATURES)]), dtype=np.int32)
    er[int(S.CreatureCol.KIND)] = int(S.CreatureKind.ENEMY)
    er[int(S.CreatureCol.SEAT)] = -1
    er[int(S.CreatureCol.POS)] = 0
    er[int(S.CreatureCol.MODEL_ID)] = vocab.categories["monster"].index.get("JAW_WORM", 1)
    er[int(S.CreatureCol.HP)] = enemy_hp
    er[int(S.CreatureCol.MAX_HP)] = max(enemy_hp, 42)
    er[int(S.CreatureCol.HP_DISPLAY)] = enemy_hp
    er[int(S.CreatureCol.ALIVE)] = 1
    er[int(S.CreatureCol.HITTABLE)] = 1
    er[int(S.CreatureCol.SLOT_ID)] = -1
    er[int(S.CreatureCol.POWER_OFF)] = -1
    er[int(S.CreatureCol.INTENT_OFF)] = 0
    er[int(S.CreatureCol.INTENT_CNT)] = 1
    er[int(S.CreatureCol.POISON_NEXT_TURN)] = enemy_poison
    cre_rows.append(er)
    cre = np.stack(cre_rows, axis=0)

    # Powers: 1 power on a teammate (dropped in MP) + optional poison on enemy + 1 power on me
    pow_rows: list[np.ndarray] = []
    if n_seats > 1:
        other_s = 0 if my_seat != 0 else 1
        p_ally = np.zeros(int(S.N_COLS[int(S.Table.POWERS)]), dtype=np.int32)
        p_ally[int(S.PowerCol.OWNER_ROW)] = int(seats[other_s, int(S.SeatCol.CREATURE_ROW)])
        p_ally[int(S.PowerCol.POWER_ID)] = vocab.categories["power"].index.get("STRENGTH_POWER", 1)
        p_ally[int(S.PowerCol.AMOUNT)] = 2
        p_ally[int(S.PowerCol.APPLIER_ROW)] = p_ally[int(S.PowerCol.OWNER_ROW)]
        p_ally[int(S.PowerCol.VISIBLE_MASK)] = (1 << n_seats) - 1
        p_ally[int(S.PowerCol.VAR_OFF)] = -1
        pow_rows.append(p_ally)
    p_me = np.zeros(int(S.N_COLS[int(S.Table.POWERS)]), dtype=np.int32)
    p_me[int(S.PowerCol.OWNER_ROW)] = my_cre_row
    p_me[int(S.PowerCol.POWER_ID)] = vocab.categories["power"].index.get("DEXTERITY_POWER", 1)
    p_me[int(S.PowerCol.AMOUNT)] = 1
    p_me[int(S.PowerCol.APPLIER_ROW)] = my_cre_row
    p_me[int(S.PowerCol.VISIBLE_MASK)] = (1 << n_seats) - 1
    p_me[int(S.PowerCol.VAR_OFF)] = -1
    pow_rows.append(p_me)
    if enemy_poison > 0:
        p_en = np.zeros(int(S.N_COLS[int(S.Table.POWERS)]), dtype=np.int32)
        p_en[int(S.PowerCol.OWNER_ROW)] = erow
        p_en[int(S.PowerCol.POWER_ID)] = vocab.categories["power"].index["POISON_POWER"]
        p_en[int(S.PowerCol.AMOUNT)] = enemy_poison
        p_en[int(S.PowerCol.APPLIER_ROW)] = my_cre_row
        p_en[int(S.PowerCol.VISIBLE_MASK)] = (1 << n_seats) - 1
        p_en[int(S.PowerCol.VAR_OFF)] = -1
        pow_rows.append(p_en)
    pow_rows.sort(key=lambda r: int(r[int(S.PowerCol.OWNER_ROW)]))
    powers = np.stack(pow_rows, axis=0)
    # Fill CREATURES POWER_OFF / POWER_CNT
    i = 0
    while i < len(powers):
        ow = int(powers[i, int(S.PowerCol.OWNER_ROW)])
        j = i + 1
        while j < len(powers) and int(powers[j, int(S.PowerCol.OWNER_ROW)]) == ow:
            j += 1
        cre[ow, int(S.CreatureCol.POWER_OFF)] = i
        cre[ow, int(S.CreatureCol.POWER_CNT)] = j - i
        i = j

    # Enemy intent with distinct damages per seat (so we verify DMG_SEAT[my_seat] -> DMG_SEAT0!)
    intents = np.zeros((1, int(S.N_COLS[int(S.Table.INTENTS)])), dtype=np.int32)
    intents[0, int(S.IntentCol.OWNER_ROW)] = erow
    intents[0, int(S.IntentCol.INTENT_TYPE)] = 1
    intents[0, int(S.IntentCol.HITS)] = 1
    intents[0, int(S.IntentCol.DMG_SEAT0) : int(S.IntentCol.DMG_SEAT0) + 4] = -1
    for s in range(n_seats):
        intents[0, int(S.IntentCol.DMG_SEAT0) + s] = 11 if s == my_seat else (7 + s)

    # Cards: decoy teammate card (in MP) + my hand cards
    card_rows: list[np.ndarray] = []
    if n_seats > 1:
        dc = np.zeros(int(S.N_COLS[int(S.Table.CARDS)]), dtype=np.int32)
        dc[int(S.CardCol.SEAT)] = 0 if my_seat != 0 else 1
        dc[int(S.CardCol.ZONE)] = int(S.Zone.HAND)
        dc[int(S.CardCol.POS)] = 0
        dc[int(S.CardCol.COUNT)] = 1
        dc[int(S.CardCol.CARD_ID)] = vocab.categories["card"].index["STRIKE_IRONCLAD"]
        dc[int(S.CardCol.ENERGY_COST)] = 1
        dc[int(S.CardCol.ENCHANT_ID)] = -1
        dc[int(S.CardCol.AFFLICTION_ID)] = -1
        dc[int(S.CardCol.LINK_ROW)] = -1
        dc[int(S.CardCol.VAR_OFF)] = -1
        card_rows.append(dc)

    my_card_start = len(card_rows)
    cnames = ["STRIKE_SILENT", "DEFEND_SILENT", "NEUTRALIZE"]
    for idx_c, cn in enumerate(cnames):
        c = np.zeros(int(S.N_COLS[int(S.Table.CARDS)]), dtype=np.int32)
        c[int(S.CardCol.SEAT)] = my_seat
        c[int(S.CardCol.ZONE)] = int(S.Zone.HAND)
        c[int(S.CardCol.POS)] = idx_c
        c[int(S.CardCol.COUNT)] = 1
        c[int(S.CardCol.CARD_ID)] = vocab.categories["card"].index[cn]
        c[int(S.CardCol.ENERGY_COST)] = 0 if cn == "NEUTRALIZE" else 1
        c[int(S.CardCol.HAND_FLAGS)] = 1
        c[int(S.CardCol.ENCHANT_ID)] = -1
        c[int(S.CardCol.AFFLICTION_ID)] = -1
        c[int(S.CardCol.LINK_ROW)] = -1
        c[int(S.CardCol.VAR_OFF)] = -1
        card_rows.append(c)
    cards = np.stack(card_rows, axis=0)
    seats[my_seat, int(S.SeatCol.HAND_COUNT)] = len(cnames)

    # Relics & potions (with teammate owned decoys in MP)
    rel_rows: list[np.ndarray] = []
    if n_seats > 1:
        dr = np.zeros(int(S.N_COLS[int(S.Table.RELICS)]), dtype=np.int32)
        dr[int(S.RelicCol.SEAT)] = 0 if my_seat != 0 else 1
        dr[int(S.RelicCol.ZONE)] = int(S.ItemZone.OWNED)
        dr[int(S.RelicCol.RELIC_ID)] = vocab.categories["relic"].index.get("BURNING_BLOOD", 1)
        dr[int(S.RelicCol.VAR_OFF)] = -1
        rel_rows.append(dr)
    mr = np.zeros(int(S.N_COLS[int(S.Table.RELICS)]), dtype=np.int32)
    mr[int(S.RelicCol.SEAT)] = my_seat
    mr[int(S.RelicCol.ZONE)] = int(S.ItemZone.OWNED)
    mr[int(S.RelicCol.RELIC_ID)] = vocab.categories["relic"].index.get("RING_OF_THE_SNAKE", 1)
    mr[int(S.RelicCol.VAR_OFF)] = -1
    rel_rows.append(mr)
    relics = np.stack(rel_rows, axis=0)

    pot_rows: list[np.ndarray] = []
    if n_seats > 1:
        dp = np.zeros(int(S.N_COLS[int(S.Table.POTIONS)]), dtype=np.int32)
        dp[int(S.PotionCol.SEAT)] = 0 if my_seat != 0 else 1
        dp[int(S.PotionCol.ZONE)] = int(S.ItemZone.OWNED)
        dp[int(S.PotionCol.SLOT)] = 0
        dp[int(S.PotionCol.POTION_ID)] = vocab.categories["potion"].index["FIRE_POTION"]
        dp[int(S.PotionCol.VAR_OFF)] = -1
        pot_rows.append(dp)
    my_pot_row = len(pot_rows)
    mp = np.zeros(int(S.N_COLS[int(S.Table.POTIONS)]), dtype=np.int32)
    mp[int(S.PotionCol.SEAT)] = my_seat
    mp[int(S.PotionCol.ZONE)] = int(S.ItemZone.OWNED)
    mp[int(S.PotionCol.SLOT)] = 0
    mp[int(S.PotionCol.POTION_ID)] = vocab.categories["potion"].index["BLOCK_POTION"]
    mp[int(S.PotionCol.FLAGS)] = 3
    mp[int(S.PotionCol.VAR_OFF)] = -1
    pot_rows.append(mp)
    potions = np.stack(pot_rows, axis=0)

    # VARS: 1 var on decoy teammate card (dropped) + 1 var on my Strike targeting enemy (kept & remapped)
    var_rows: list[np.ndarray] = []
    if n_seats > 1:
        v0 = np.zeros(int(S.N_COLS[int(S.Table.VARS)]), dtype=np.int32)
        v0[int(S.VarCol.OWNER_TABLE)] = int(S.Table.CARDS)
        v0[int(S.VarCol.OWNER_ROW)] = 0
        v0[int(S.VarCol.TARGET_ROW)] = erow
        v0[int(S.VarCol.VAR_ID)] = 0
        v0[int(S.VarCol.SHOWN)] = 6
        v0[int(S.VarCol.BASE)] = 6
        var_rows.append(v0)
    v1 = np.zeros(int(S.N_COLS[int(S.Table.VARS)]), dtype=np.int32)
    v1[int(S.VarCol.OWNER_TABLE)] = int(S.Table.CARDS)
    v1[int(S.VarCol.OWNER_ROW)] = my_card_start
    v1[int(S.VarCol.TARGET_ROW)] = erow
    v1[int(S.VarCol.VAR_ID)] = 0
    v1[int(S.VarCol.SHOWN)] = 6
    v1[int(S.VarCol.BASE)] = 6
    var_rows.append(v1)
    vars_arr = np.stack(var_rows, axis=0)
    for vi, vr in enumerate(vars_arr):
        orow = int(vr[int(S.VarCol.OWNER_ROW)])
        cards[orow, int(S.CardCol.VAR_OFF)] = vi
        cards[orow, int(S.CardCol.VAR_CNT)] = 1

    # Orbs & arrows
    if with_orbs:
        orb_rows: list[np.ndarray] = []
        if n_seats > 1:
            o0 = np.zeros(int(S.N_COLS[int(S.Table.ORBS)]), dtype=np.int32)
            o0[int(S.OrbCol.SEAT)] = 0 if my_seat != 0 else 1
            o0[int(S.OrbCol.ORB_ID)] = 1
            orb_rows.append(o0)
        o1 = np.zeros(int(S.N_COLS[int(S.Table.ORBS)]), dtype=np.int32)
        o1[int(S.OrbCol.SEAT)] = my_seat
        o1[int(S.OrbCol.ORB_ID)] = vocab.categories["orb"].index.get("LIGHTNING_ORB", 1)
        orb_rows.append(o1)
        tables[int(S.Table.ORBS)] = np.stack(orb_rows, axis=0)

    if with_arrows:
        arr_rows: list[np.ndarray] = []
        if n_seats > 1:
            a0 = np.zeros(int(S.N_COLS[int(S.Table.ARROWS)]), dtype=np.int32)
            a0[int(S.ArrowCol.SEAT)] = 0 if my_seat != 0 else 1
            arr_rows.append(a0)
        a1 = np.zeros(int(S.N_COLS[int(S.Table.ARROWS)]), dtype=np.int32)
        a1[int(S.ArrowCol.SEAT)] = my_seat
        a1[int(S.ArrowCol.SLOT)] = 0
        arr_rows.append(a1)
        tables[int(S.Table.ARROWS)] = np.stack(arr_rows, axis=0)

    # Actions
    act_rows: list[np.ndarray] = []

    def add_act(verb: S.Verb, src_t: int = -1, src_r: int = -1, tgt: int = -1) -> None:
        r = np.full(int(S.N_COLS[int(S.Table.ACTIONS)]), -1, dtype=np.int32)
        r[int(S.ActionCol.VERB)] = int(verb)
        r[int(S.ActionCol.SEAT)] = my_seat
        r[int(S.ActionCol.SRC_TABLE)] = src_t
        r[int(S.ActionCol.SRC_ROW)] = src_r
        r[int(S.ActionCol.TGT_ROW)] = tgt
        r[int(S.ActionCol.AUX)] = 0
        r[int(S.ActionCol.FLAGS)] = 0
        act_rows.append(r)

    add_act(S.Verb.PLAY_CARD, int(S.Table.CARDS), my_card_start + 0, erow)
    add_act(S.Verb.PLAY_CARD, int(S.Table.CARDS), my_card_start + 1, -1)
    add_act(S.Verb.PLAY_CARD, int(S.Table.CARDS), my_card_start + 2, erow)
    if with_any_ally_card and n_seats > 1:
        other_s = 0 if my_seat != 0 else 1
        add_act(S.Verb.PLAY_CARD, int(S.Table.CARDS), my_card_start + 1, int(seats[other_s, int(S.SeatCol.CREATURE_ROW)]))
    if with_ally_potions and n_seats > 1:
        for s in range(n_seats):
            add_act(S.Verb.USE_POTION, int(S.Table.POTIONS), my_pot_row, int(seats[s, int(S.SeatCol.CREATURE_ROW)]))
    else:
        add_act(S.Verb.USE_POTION, int(S.Table.POTIONS), my_pot_row, my_cre_row)
    add_act(S.Verb.DISCARD_POTION, int(S.Table.POTIONS), my_pot_row, -1)
    add_act(S.Verb.END_TURN)

    act_rows.sort(key=lambda r: (int(r[1]), int(r[0]), int(r[2]), int(r[3]), int(r[4]), int(r[5])))
    tables[int(S.Table.SEATS)] = seats
    tables[int(S.Table.CARDS)] = cards
    tables[int(S.Table.VARS)] = vars_arr
    tables[int(S.Table.CREATURES)] = cre
    tables[int(S.Table.POWERS)] = powers
    tables[int(S.Table.INTENTS)] = intents
    tables[int(S.Table.RELICS)] = relics
    tables[int(S.Table.POTIONS)] = potions
    tables[int(S.Table.ACTIONS)] = np.stack(act_rows, axis=0)

    extras: list[tuple[int, np.ndarray]] = []
    if with_trailers:
        fc = np.zeros((1, int(S.FORECAST_N_COLS)), dtype=np.int32)
        fc[0, int(S.ForecastCol.OWNER_ROW)] = erow
        fc[0, int(S.ForecastCol.INTENT_TYPE)] = 1
        fc[0, int(S.ForecastCol.HITS)] = 1
        fc[0, int(S.ForecastCol.DMG_SEAT0) : int(S.ForecastCol.DMG_SEAT0) + 4] = -1
        for s in range(n_seats):
            fc[0, int(S.ForecastCol.DMG_SEAT0) + s] = 11 if s == my_seat else (5 + s)
        fc[0, int(S.ForecastCol.AHEAD)] = 1
        fc[0, int(S.ForecastCol.N_CAND)] = 1
        fc[0, int(S.ForecastCol.PROB)] = 10000

        turn = np.zeros((1, int(S.TURN_N_COLS)), dtype=np.int32)
        turn[0, int(S.TurnCol.OWNER_ROW)] = my_cre_row
        turn[0, int(S.TurnCol.HP)] = 65
        turn[0, int(S.TurnCol.INCOMING)] = 11

        foe = np.zeros((1, int(S.FOE_N_COLS)), dtype=np.int32)
        foe[0, int(S.FoeCol.OWNER_ROW)] = erow
        foe[0, int(S.FoeCol.TO_KILL)] = enemy_hp
        foe[0, int(S.FoeCol.INCOMING_FROM)] = 11

        pot_calc = np.zeros((1, int(S.POT_CALC_N_COLS)), dtype=np.int32)
        pot_calc[0, int(S.PotCalcCol.OWNER_POTION_ROW)] = my_pot_row
        pot_calc[0, int(S.PotCalcCol.BEST_TARGET_ROW)] = my_cre_row

        card_x = np.zeros((1, int(S.CARD_X_CALC_N_COLS)), dtype=np.int32)
        card_x[0, int(S.CardXCalcCol.OWNER_CARD_ROW)] = my_card_start
        card_x[0, int(S.CardXCalcCol.COST_SENTINEL)] = int(S.CardXSentinel.ENERGY_X)
        card_x[0, int(S.CardXCalcCol.BEST_FOE_ROW)] = erow

        foe_c5 = np.zeros((1, int(S.FOE_CALC5_N_COLS)), dtype=np.int32)
        foe_c5[0, int(S.FoeCalc5Col.OWNER_ROW)] = erow

        foe_c6 = np.zeros((1, int(S.FOE_CALC6_N_COLS)), dtype=np.int32)
        foe_c6[0, int(S.FoeCalc6Col.OWNER_ROW)] = erow

        turn_c6 = np.zeros((1, int(S.TURN_CALC6_N_COLS)), dtype=np.int32)
        turn_c6[0, int(S.TurnCalc6Col.OWNER_ROW)] = my_cre_row

        extras = [
            (int(S.FORECAST_TABLE), fc),
            (int(S.TURN_TABLE), turn),
            (int(S.FOE_TABLE), foe),
            (int(S.ROUTE_TABLE), np.zeros((0, int(S.ROUTE_N_COLS)), dtype=np.int32)),
            (int(S.STRUCT_REF_TABLE), np.zeros((0, int(S.STRUCT_REF_N_COLS)), dtype=np.int32)),
        ]
        for tid, nc in zip(S.PUB_V2_TABLES, S.PUB_V2_N_COLS):
            extras.append((int(tid), np.zeros((0, int(nc)), dtype=np.int32)))
        extras.extend([
            (int(S.POT_CALC_TABLE), pot_calc),
            (int(S.CARD_X_CALC_TABLE), card_x),
            (int(S.FOE_CALC5_TABLE), foe_c5),
            (int(S.FOE_CALC6_TABLE), foe_c6),
            (int(S.TURN_CALC6_TABLE), turn_c6),
        ])

    return _pack_frame(
        vocab=vocab,
        catalog_hash=catalog_hash,
        gvals=g,
        tables=tables,
        extra_trailers=extras,
        episode_id=episode_id,
        step_id=step_id,
        flags=int(S.FrameFlag.TEAM_VIEW),
    )


def _save_tiny_ckpt(path: Path, vocab: Vocab, catalog: Catalog, char_name: str, seed: int) -> None:
    torch.manual_seed(seed)
    tok_cfg = TokenizerConfig(
        public_history=True,
        cycle_ban=True,
        commit_select=True,
        removal_rule=False,
        removal_ratings=False,
        rules_mode="mask",
        forecast=False,
        calc=False,
        map_tokens="frame",
        route_summary=False,
        second_boss_table=False,
        coop_features=True,
        known_draw_positions=False,
        structured_obs=False,
        public_inputs_v2=False,
        calc5_inputs=False,
        calc6_inputs=False,
    )
    tok = Tokenizer(vocab, tok_cfg)
    cfg = ModelConfig(
        d_model=32,
        n_heads=2,
        n_layers=1,
        d_ff=64,
        d_id=16,
        d_cond=16,
        d_static=32,
        value_bins=11,
        seat_symmetry=True,
    )
    net = SpireNet(tok.layout, cfg, catalog).eval()
    payload = {
        "ema": net.state_dict(),
        "counters": {"version": 1, "samples_seen": 1000},
        "extra": {
            "vocab": "vocab.json",
            "vocab_hash": int(vocab.hash),
            "catalog": "catalog.json",
            "catalog_hash": int(catalog.hash),
            "character": char_name,
            "tokenizer": {
                "public_history": tok_cfg.public_history,
                "cycle_ban": tok_cfg.cycle_ban,
                "commit_select": tok_cfg.commit_select,
                "removal_rule": tok_cfg.removal_rule,
                "removal_ratings": tok_cfg.removal_ratings,
                "rules_mode": tok_cfg.rules_mode,
                "forecast": tok_cfg.forecast,
                "calc": tok_cfg.calc,
                "map_tokens": tok_cfg.map_tokens,
                "route_summary": tok_cfg.route_summary,
                "second_boss_table": tok_cfg.second_boss_table,
                "coop_features": tok_cfg.coop_features,
                "known_draw_positions": tok_cfg.known_draw_positions,
                "structured_obs": tok_cfg.structured_obs,
                "public_inputs_v2": tok_cfg.public_inputs_v2,
                "calc5_inputs": tok_cfg.calc5_inputs,
                "calc6_inputs": tok_cfg.calc6_inputs,
            },
            "model_config": model_config_dict(cfg),
        },
        "config": {"floors_scale": 50.0},
    }
    torch.save(payload, path)


class TestMultiseatProjection(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab = Vocab.load(_REPO_DIR / "vocab" / "vocab.json")
        cls.catalog = Catalog.load(_REPO_DIR / "vocab" / "catalog.json", cls.vocab)
        cls.catalog_hash = int(cls.catalog.hash)

    def test_solo_frame_is_noop(self) -> None:
        f = _build_combat_frame(self.vocab, self.catalog_hash, n_seats=1, my_seat=0)
        proj = project_multiseat_for_infer(f, vocab=self.vocab)
        self.assertIs(proj.frame, f)
        self.assertEqual(proj.proj_to_orig, tuple(range(f.n_actions)))
        self.assertEqual(proj.ally_only_orig, ())
        self.assertFalse(proj.has_dropped_actions)
        self.assertIs(project_multiseat_to_solo(f, vocab=self.vocab), f)

    def test_4p_all_seats_clean_projection_and_damage_shift(self) -> None:
        for seat in range(4):
            with self.subTest(acting_seat=seat):
                f = _build_combat_frame(
                    self.vocab,
                    self.catalog_hash,
                    n_seats=4,
                    my_seat=seat,
                    with_osty=True,
                    with_teammate_osty=True,
                    with_orbs=True,
                    with_arrows=True,
                    with_trailers=True,
                )
                proj = project_multiseat_for_infer(f, vocab=self.vocab)
                pf = proj.frame
                self.assertEqual(frame_problems(pf), [])
                self.assertEqual(pf.n_seats, 1)
                self.assertEqual(int(pf.gvals[int(S.G.ACTING_SEAT)]), 0)
                self.assertEqual(int(pf.gvals[int(S.G.VIEW_MODE)]), 0)
                self.assertEqual(int(pf.gvals[int(S.G.VIEW_SEAT)]), -1)
                for k in range(4):
                    self.assertEqual(int(pf.gvals[int(S.G.SEAT_SCREEN0) + k]), 0)
                    self.assertEqual(int(pf.gvals[int(S.G.SEAT_STATUS0) + k]), 0)

                # Only me + my Osty + 1 enemy (teammates and teammates' Ostys dropped!)
                cre = pf.table(S.Table.CREATURES)
                self.assertEqual(len(cre), 3)
                self.assertEqual(int(cre[0, int(S.CreatureCol.KIND)]), int(S.CreatureKind.PLAYER))
                self.assertEqual(int(cre[0, int(S.CreatureCol.SEAT)]), 0)
                self.assertEqual(int(cre[1, int(S.CreatureCol.KIND)]), int(S.CreatureKind.PET))
                self.assertEqual(int(cre[1, int(S.CreatureCol.SEAT)]), 0)
                self.assertEqual(int(cre[1, int(S.CreatureCol.HP)]), 12)
                self.assertEqual(int(cre[2, int(S.CreatureCol.KIND)]), int(S.CreatureKind.ENEMY))

                # Enemy intent & forecast damage shifted from DMG_SEAT[seat] -> DMG_SEAT0
                intents = pf.table(S.Table.INTENTS)
                self.assertEqual(int(intents[0, int(S.IntentCol.DMG_SEAT0)]), 11)
                for k in range(1, 4):
                    self.assertEqual(int(intents[0, int(S.IntentCol.DMG_SEAT0) + k]), -1)

                fc = pf.forecast
                self.assertIsNotNone(fc)
                self.assertEqual(int(fc[0, int(S.ForecastCol.DMG_SEAT0)]), 11)
                for k in range(1, 4):
                    self.assertEqual(int(fc[0, int(S.ForecastCol.DMG_SEAT0) + k]), -1)

                # Decoy teammate cards / relics / potions / orbs / arrows dropped
                self.assertEqual(len(pf.table(S.Table.CARDS)), 3)
                self.assertEqual(len(pf.table(S.Table.RELICS)), 1)
                self.assertEqual(len(pf.table(S.Table.POTIONS)), 1)
                self.assertEqual(len(pf.table(S.Table.ORBS)), 1)
                self.assertEqual(len(pf.table(S.Table.ARROWS)), 1)
                self.assertEqual(int(pf.table(S.Table.MAP_NODES)[0, int(S.MapNodeCol.FLAGS)]), 0)

                # Calc5 / Calc6 trailers remapped to valid rows
                pc = pf.pot_calc
                self.assertIsNotNone(pc)
                self.assertEqual(int(pc[0, int(S.PotCalcCol.OWNER_POTION_ROW)]), 0)
                self.assertEqual(int(pc[0, int(S.PotCalcCol.BEST_TARGET_ROW)]), 0)
                cx = pf.card_x_calc
                self.assertIsNotNone(cx)
                self.assertEqual(int(cx[0, int(S.CardXCalcCol.OWNER_CARD_ROW)]), 0)
                self.assertEqual(int(cx[0, int(S.CardXCalcCol.BEST_FOE_ROW)]), 2)

    def test_ally_targeted_potions_and_cards_excluded_from_creatures(self) -> None:
        f = _build_combat_frame(
            self.vocab,
            self.catalog_hash,
            n_seats=4,
            my_seat=2,
            with_ally_potions=True,
            with_any_ally_card=True,
        )
        proj = project_multiseat_for_infer(f, vocab=self.vocab)
        self.assertEqual(frame_problems(proj.frame), [])
        # Pure solo CREATURES: only [me, enemy] (no teammate creature rows!)
        self.assertEqual(len(proj.frame.table(S.Table.CREATURES)), 2)
        # 3 ally potion targets + 1 AnyAlly card target dropped into ally_only_orig
        self.assertEqual(len(proj.ally_only_orig), 4)
        self.assertEqual(len(proj.proj_to_orig) + len(proj.ally_only_orig), f.n_actions)
        self.assertEqual(sorted(list(proj.proj_to_orig) + list(proj.ally_only_orig)), list(range(f.n_actions)))

    def test_shared_event_vote_bits_stripped(self) -> None:
        g = np.zeros(int(S.GLOBAL_LEN), dtype=np.int32)
        g[int(S.G.KIND)] = int(S.Kind.EVENT)
        g[int(S.G.N_SEATS)] = 3
        g[int(S.G.VIEW_MODE)] = 1
        g[int(S.G.VIEW_SEAT)] = 1
        g[int(S.G.ACTING_SEAT)] = 1
        g[int(S.G.PLAYERS_ALIVE)] = 3
        tables = [np.zeros((0, int(S.N_COLS[t])), dtype=np.int32) for t in range(int(S.N_TABLES))]
        seats = np.zeros((3, int(S.N_COLS[int(S.Table.SEATS)])), dtype=np.int32)
        for s in range(3):
            seats[s, int(S.SeatCol.SEAT)] = s
            seats[s, int(S.SeatCol.CHARACTER_ID)] = s
            seats[s, int(S.SeatCol.CREATURE_ROW)] = -1
            seats[s, int(S.SeatCol.ALIVE)] = 1
            seats[s, int(S.SeatCol.HP)] = 60
            seats[s, int(S.SeatCol.MAX_HP)] = 70
        opts = np.zeros((2, int(S.N_COLS[int(S.Table.OPTIONS)])), dtype=np.int32)
        for oi in range(2):
            opts[oi, int(S.OptionCol.SEAT)] = 1
            opts[oi, int(S.OptionCol.KIND)] = int(S.OptionKind.EVENT_OPTION)
            opts[oi, int(S.OptionCol.FLAGS)] = int(
                S.OptionFlag.AFFORDABLE | S.OptionFlag.VOTE_SEAT0 | S.OptionFlag.VOTE_SEAT2
            )
            opts[oi, int(S.OptionCol.REF_TABLE)] = -1
            opts[oi, int(S.OptionCol.REF_ROW)] = -1
            opts[oi, int(S.OptionCol.VAR_OFF)] = -1
            opts[oi, int(S.OptionCol.REF_OFF)] = -1
        acts = np.full((2, int(S.N_COLS[int(S.Table.ACTIONS)])), -1, dtype=np.int32)
        for oi in range(2):
            acts[oi, int(S.ActionCol.VERB)] = int(S.Verb.CHOOSE_OPTION)
            acts[oi, int(S.ActionCol.SEAT)] = 1
            acts[oi, int(S.ActionCol.SRC_TABLE)] = int(S.Table.OPTIONS)
            acts[oi, int(S.ActionCol.SRC_ROW)] = oi
            acts[oi, int(S.ActionCol.AUX)] = 0
            acts[oi, int(S.ActionCol.FLAGS)] = 0
        tables[int(S.Table.SEATS)] = seats
        tables[int(S.Table.OPTIONS)] = opts
        tables[int(S.Table.ACTIONS)] = acts
        f = _pack_frame(vocab=self.vocab, catalog_hash=self.catalog_hash, gvals=g, tables=tables)
        pf = project_multiseat_to_solo(f, vocab=self.vocab)
        self.assertEqual(frame_problems(pf), [])
        out_opts = pf.table(S.Table.OPTIONS)
        self.assertEqual(int(out_opts[0, int(S.OptionCol.FLAGS)]), int(S.OptionFlag.AFFORDABLE))
        self.assertEqual(int(out_opts[0, int(S.OptionCol.SEAT)]), 0)

    def test_ux_guard_disables_poison_lethal_in_multiplayer_only(self) -> None:
        guard = UXGuard(self.vocab, S, UXGuardConfig())
        f_solo = _build_combat_frame(
            self.vocab, self.catalog_hash, n_seats=1, my_seat=0, enemy_poison=50, enemy_hp=20, with_trailers=False
        )
        # Put highest logit on Strike (not EndTurn)
        acts = f_solo.table(S.Table.ACTIONS)
        end_row = int(np.flatnonzero(acts[:, int(S.ActionCol.VERB)] == int(S.Verb.END_TURN))[0])
        play_row = int(np.flatnonzero(acts[:, int(S.ActionCol.VERB)] == int(S.Verb.PLAY_CARD))[0])
        logits = np.full(len(acts), -2.0, dtype=np.float32)
        logits[play_row] = 4.0
        logits[end_row] = 0.0

        res_solo = guard.evaluate("g_solo", f_solo, logits, orig_action=play_row, allow_poison_lethal=True)
        self.assertEqual(res_solo.event, "poison_lethal")
        self.assertEqual(res_solo.chosen, end_row)

        res_mp = guard.evaluate("g_mp", f_solo, logits, orig_action=play_row, allow_poison_lethal=False)
        self.assertIsNone(res_mp.event)
        self.assertEqual(res_mp.chosen, play_row)

    def test_learning_engine_direct_multiseat_seat_lookup(self) -> None:
        f_mp = _build_combat_frame(
            self.vocab,
            self.catalog_hash,
            n_seats=4,
            my_seat=2,
            my_char="DEFECT",
            with_orbs=True,
            with_trailers=True,
        )
        facts = learning_engine.extract_tactical_facts(f_mp, self.vocab, self.catalog)
        combat = facts.get("combat") or {}
        # Acting seat 2 has 1 orb (teammate seat 0's decoy orb excluded) and incoming forecast dmg=11 (not 5!)
        self.assertEqual(combat.get("orb_count", 0), 1)
        fcs = combat.get("forecast_next") or []
        self.assertTrue(len(fcs) >= 1)
        self.assertEqual(fcs[0]["dmg"], 11)

    def test_advisor_engine_e2e_parity_autoswitch_explain_and_step_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)
            ic_ckpt = mdir / "IRONCLAD-test-ema.pt"
            si_ckpt = mdir / "SILENT-test-ema.pt"
            _save_tiny_ckpt(ic_ckpt, self.vocab, self.catalog, "IRONCLAD", seed=11)
            _save_tiny_ckpt(si_ckpt, self.vocab, self.catalog, "SILENT", seed=22)

            eng = AdvisorEngine(
                ic_ckpt,
                device="cpu",
                vocab_dir=_REPO_DIR / "vocab",
                models_dir=mdir,
                auto_switch_models=True,
            )

            # Solo SILENT baseline vs 4P SILENT on Seat 2 (with IRONCLAD on Seat 0!) + ally potions
            f_solo = _build_combat_frame(
                self.vocab, self.catalog_hash, n_seats=1, my_seat=0, my_char="SILENT", with_trailers=False, episode_id=10, step_id=0
            )
            f_mp4 = _build_combat_frame(
                self.vocab,
                self.catalog_hash,
                n_seats=4,
                my_seat=2,
                my_char="SILENT",
                with_ally_potions=True,
                with_any_ally_card=True,
                with_trailers=False,
                episode_id=20,
                step_id=0,
            )
            proj = project_multiseat_for_infer(f_mp4, vocab=self.vocab)

            r_solo = eng.infer(req_id=1, game="solo_g", frame_bytes=bytes(f_solo.payload))
            r_mp4 = eng.infer(req_id=2, game="mp_g", frame_bytes=bytes(f_mp4.payload))

            self.assertTrue(r_solo["ok"])
            self.assertTrue(r_mp4["ok"])
            # Must auto-switch to SILENT (Seat 2), NOT Seat 0 (IRONCLAD)!
            self.assertEqual(r_mp4["model_character"], "SILENT")
            self.assertEqual(r_mp4["frame_character"], "SILENT")
            self.assertEqual(r_mp4["n_seats"], 4)
            self.assertEqual(r_mp4["acting_seat"], 2)
            self.assertTrue(r_mp4["solo_weights_projected"])
            self.assertEqual(r_mp4["n_actions"], f_mp4.n_actions)
            self.assertEqual(len(r_mp4["actions"]), f_mp4.n_actions)

            # Bit-exact solo parity for all solo-evaluated actions + pwin + value
            self.assertAlmostEqual(r_solo["pwin"], r_mp4["pwin"], places=6)
            self.assertAlmostEqual(r_solo["value"], r_mp4["value"], places=6)
            solo_map = {a["row"]: a for a in r_solo["actions"]}
            mp_map = {proj.orig_to_proj[a["row"]]: a for a in r_mp4["actions"] if not a.get("ally_only")}
            self.assertEqual(set(solo_map), set(mp_map))
            for k in solo_map:
                self.assertAlmostEqual(solo_map[k]["prob"], mp_map[k]["prob"], places=6)
                self.assertAlmostEqual(solo_map[k]["logit"], mp_map[k]["logit"], places=5)

            # Ally-only rows present with prob == 0.0
            ally_items = [a for a in r_mp4["actions"] if a.get("ally_only")]
            self.assertEqual(len(ally_items), len(proj.ally_only_orig))
            for a in ally_items:
                self.assertEqual(a["prob"], 0.0)

            # Explain works both from cached frame and explicit frame bytes, remapping rows cleanly
            ex_cached = eng.explain(req_id=3, game="mp_g")
            self.assertTrue(ex_cached["ok"])
            self.assertEqual(ex_cached["top_row"], r_mp4["actions"][0]["row"])

            ex_bytes = eng.explain(req_id=4, game="mp_g", frame_bytes=bytes(f_mp4.payload))
            self.assertTrue(ex_bytes["ok"])
            self.assertEqual(ex_bytes["top_row"], r_mp4["actions"][0]["row"])

            # Next step when human picked an ally-only action: no crash & no unfair blunder review
            f_mp4_step1 = _build_combat_frame(
                self.vocab,
                self.catalog_hash,
                n_seats=4,
                my_seat=2,
                my_char="SILENT",
                with_ally_potions=True,
                with_trailers=False,
                episode_id=20,
                step_id=1,
            )
            r_step1 = eng.infer(
                req_id=5,
                game="mp_g",
                frame_bytes=bytes(f_mp4_step1.payload),
                prev_action=proj.ally_only_orig[0],
            )
            self.assertTrue(r_step1["ok"])
            self.assertNotIn("step_review", r_step1)

            # Next step when human picked a normal evaluated action: step_review remaps prev_action to orig row!
            chosen_orig = r_step1["actions"][0]["row"]
            f_mp4_step2 = _build_combat_frame(
                self.vocab,
                self.catalog_hash,
                n_seats=4,
                my_seat=2,
                my_char="SILENT",
                with_ally_potions=True,
                with_trailers=False,
                episode_id=20,
                step_id=2,
            )
            r_step2 = eng.infer(
                req_id=6,
                game="mp_g",
                frame_bytes=bytes(f_mp4_step2.payload),
                prev_action=chosen_orig,
            )
            self.assertTrue(r_step2["ok"])
            self.assertIn("step_review", r_step2)
            self.assertEqual(r_step2["step_review"]["prev_action"], chosen_orig)
            # Concurrent teammate turns in multiplayer make step transitions inherently stochastic.
            self.assertTrue(r_step2["step_review"]["stochastic_transition"])

    def test_power_visible_mask_per_seat_and_shared_offer_card_kept(self) -> None:
        f = _build_combat_frame(
            self.vocab,
            self.catalog_hash,
            n_seats=3,
            my_seat=1,
            my_char="SILENT",
            with_trailers=False,
        )
        # Mutate enemy/my power VISIBLE_MASK to bit 0 only (not visible to seat 1) and add a shared OFFER card (seat=-1)
        tables = [np.array(t, dtype=np.int32, copy=True) for t in f.tables]
        powers = tables[int(S.Table.POWERS)]
        for i in range(len(powers)):
            powers[i, int(S.PowerCol.VISIBLE_MASK)] = 1 << 0  # visible ONLY to seat 0, NOT seat 1!
        shared_card = np.zeros((1, int(S.N_COLS[int(S.Table.CARDS)])), dtype=np.int32)
        shared_card[0, int(S.CardCol.ZONE)] = int(S.Zone.OFFER)
        shared_card[0, int(S.CardCol.SEAT)] = -1
        shared_card[0, int(S.CardCol.COUNT)] = 1
        shared_card[0, int(S.CardCol.CARD_ID)] = self.vocab.categories["card"].index["FOOTWORK"]
        shared_card[0, int(S.CardCol.ENCHANT_ID)] = -1
        shared_card[0, int(S.CardCol.AFFLICTION_ID)] = -1
        shared_card[0, int(S.CardCol.LINK_ROW)] = -1
        shared_card[0, int(S.CardCol.VAR_OFF)] = -1
        tables[int(S.Table.CARDS)] = np.vstack([tables[int(S.Table.CARDS)], shared_card])
        f2 = _pack_frame(vocab=self.vocab, catalog_hash=self.catalog_hash, gvals=f.gvals, tables=tables)

        proj = project_multiseat_for_infer(f2, vocab=self.vocab)
        self.assertEqual(frame_problems(proj.frame), [])
        p_out = proj.frame.tables[int(S.Table.POWERS)]
        self.assertGreater(len(p_out), 0)
        self.assertTrue(all(int(p_out[i, int(S.PowerCol.VISIBLE_MASK)]) == 0 for i in range(len(p_out))))
        c_out = proj.frame.tables[int(S.Table.CARDS)]
        offer_cids = [
            int(c_out[i, int(S.CardCol.CARD_ID)])
            for i in range(len(c_out))
            if int(c_out[i, int(S.CardCol.ZONE)]) == int(S.Zone.OFFER)
        ]
        self.assertIn(self.vocab.categories["card"].index["FOOTWORK"], offer_cids)

    def test_remap_helpers(self) -> None:
        p2o = (0, 2, 5)
        pd = {
            "top1_row": 2,
            "top2_row": 1,
            "alt_branch_row": 0,
            "distinct_branches": [{"row": 2, "prob": 0.7}, {"row": 1, "prob": 0.3}],
            "role_mass": [{"role": "attack", "top_row": 2}],
            "card_family_mass": [{"name": "Strike", "top_row": 1}],
        }
        remapped = remap_policy_dist_rows(pd, p2o)
        self.assertEqual(remapped["top1_row"], 5)
        self.assertEqual(remapped["top2_row"], 2)
        self.assertEqual(remapped["alt_branch_row"], 0)
        self.assertEqual(remapped["distinct_branches"][0]["row"], 5)
        self.assertEqual(remapped["role_mass"][0]["top_row"], 5)
        self.assertEqual(remapped["card_family_mass"][0]["top_row"], 2)

        ex = {"top_row": 2, "alt_row": 1, "counterfactuals": [{"row": -1}, {"row": 2}, {"row": 0}]}
        rex = remap_explain_rows(ex, p2o)
        self.assertEqual(rex["top_row"], 5)
        self.assertEqual(rex["alt_row"], 2)
        self.assertEqual([c["row"] for c in rex["counterfactuals"]], [-1, 5, 0])

    def test_combat_ally_only_fallback_preserves_seats_and_creatures_invariant(self) -> None:
        f = _build_combat_frame(
            self.vocab,
            self.catalog_hash,
            n_seats=4,
            my_seat=2,
            my_char="SILENT",
            with_trailers=False,
        )
        # Replace all actions with ally-only actions targeting teammates on seats 0 and 3
        tables = [np.array(t, dtype=np.int32, copy=True) for t in f.tables]
        seats = tables[int(S.Table.SEATS)]
        my_pot_row = int(
            np.flatnonzero(tables[int(S.Table.POTIONS)][:, int(S.PotionCol.SEAT)] == 2)[0]
        )
        acts = np.full((2, int(S.N_COLS[int(S.Table.ACTIONS)])), -1, dtype=np.int32)
        for idx, ts in enumerate((0, 3)):
            acts[idx, int(S.ActionCol.VERB)] = int(S.Verb.USE_POTION)
            acts[idx, int(S.ActionCol.SEAT)] = 2
            acts[idx, int(S.ActionCol.SRC_TABLE)] = int(S.Table.POTIONS)
            acts[idx, int(S.ActionCol.SRC_ROW)] = my_pot_row
            acts[idx, int(S.ActionCol.TGT_ROW)] = int(seats[ts, int(S.SeatCol.CREATURE_ROW)])
            acts[idx, int(S.ActionCol.AUX)] = 0
            acts[idx, int(S.ActionCol.FLAGS)] = 0
        tables[int(S.Table.ACTIONS)] = acts
        f_ally = _pack_frame(vocab=self.vocab, catalog_hash=self.catalog_hash, gvals=f.gvals, tables=tables)

        proj = project_multiseat_for_infer(f_ally, vocab=self.vocab)
        pf = proj.frame
        self.assertEqual(frame_problems(pf), [])
        self.assertEqual(proj.ally_only_orig, ())
        self.assertEqual(pf.n_actions, 2)
        # Must keep acting seat (2 -> 0) plus the 2 referenced teammate seats (0 -> 1, 3 -> 2)
        self.assertEqual(pf.n_seats, 3)
        out_seats = pf.table(S.Table.SEATS)
        out_cre = pf.table(S.Table.CREATURES)
        for r in range(len(out_cre)):
            if int(out_cre[r, int(S.CreatureCol.KIND)]) != int(S.CreatureKind.ENEMY):
                cs = int(out_cre[r, int(S.CreatureCol.SEAT)])
                self.assertGreaterEqual(cs, 0)
                self.assertLess(cs, pf.n_seats)
                self.assertEqual(int(out_seats[cs, int(S.SeatCol.CREATURE_ROW)]), r)

    def test_legacy_rf795_20_table_4p_projection(self) -> None:
        f_full = _build_combat_frame(
            self.vocab,
            self.catalog_hash,
            n_seats=4,
            my_seat=3,
            my_char="SILENT",
            with_trailers=True,
        )
        # Re-pack with ONLY the 4 legacy rf=795 trailers (Tables 16..19)
        extras_legacy = [
            (int(S.FORECAST_TABLE), np.array(f_full.forecast, dtype=np.int32)),
            (int(S.TURN_TABLE), np.array(f_full.turn, dtype=np.int32)),
            (int(S.FOE_TABLE), np.array(f_full.foe, dtype=np.int32)),
            (int(S.ROUTE_TABLE), np.zeros((0, int(S.ROUTE_N_COLS)), dtype=np.int32)),
        ]
        f_795 = _pack_frame(
            vocab=self.vocab,
            catalog_hash=self.catalog_hash,
            gvals=f_full.gvals,
            tables=[np.array(t, dtype=np.int32) for t in f_full.tables],
            extra_trailers=extras_legacy,
        )
        self.assertEqual(int(f_795.header[int(S.H.N_TABLES)]), 20)
        proj = project_multiseat_for_infer(f_795, vocab=self.vocab)
        pf = proj.frame
        self.assertEqual(frame_problems(pf), [])
        self.assertEqual(int(pf.header[int(S.H.N_TABLES)]), 20)
        self.assertEqual(pf.n_seats, 1)
        self.assertIsNotNone(pf.forecast)
        self.assertEqual(int(pf.forecast[0, int(S.ForecastCol.DMG_SEAT0)]), 11)
        self.assertEqual(int(pf.forecast[0, int(S.ForecastCol.DMG_SEAT0) + 3]), -1)

    def test_shop_4p_potion_counterfactual_regression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)
            si_ckpt = mdir / "SILENT-test-ema.pt"
            _save_tiny_ckpt(si_ckpt, self.vocab, self.catalog, "SILENT", seed=33)
            eng = AdvisorEngine(si_ckpt, device="cpu", vocab_dir=_REPO_DIR / "vocab")

            g = np.zeros(int(S.GLOBAL_LEN), dtype=np.int32)
            g[int(S.G.KIND)] = int(S.Kind.SHOP)
            g[int(S.G.N_SEATS)] = 4
            g[int(S.G.VIEW_MODE)] = 1
            g[int(S.G.VIEW_SEAT)] = 2
            g[int(S.G.ACTING_SEAT)] = 2
            g[int(S.G.PLAYERS_ALIVE)] = 4
            tables = [np.zeros((0, int(S.N_COLS[t])), dtype=np.int32) for t in range(int(S.N_TABLES))]
            seats = np.zeros((4, int(S.N_COLS[int(S.Table.SEATS)])), dtype=np.int32)
            for s in range(4):
                seats[s, int(S.SeatCol.SEAT)] = s
                seats[s, int(S.SeatCol.CHARACTER_ID)] = self.vocab.categories["character"].index["SILENT"]
                seats[s, int(S.SeatCol.CREATURE_ROW)] = -1
                seats[s, int(S.SeatCol.PRIVATE_VISIBLE)] = 1 if s == 2 else 0
                seats[s, int(S.SeatCol.ALIVE)] = 1
                seats[s, int(S.SeatCol.HP)] = 60
                seats[s, int(S.SeatCol.MAX_HP)] = 70
                seats[s, int(S.SeatCol.GOLD)] = 250
                seats[s, int(S.SeatCol.POTION_SLOTS)] = 3
            # Owned deck card + offered shop card + offered shop potion
            cards = np.zeros((2, int(S.N_COLS[int(S.Table.CARDS)])), dtype=np.int32)
            for idx_c in range(2):
                cards[idx_c, int(S.CardCol.SEAT)] = 2
                cards[idx_c, int(S.CardCol.COUNT)] = 1
                cards[idx_c, int(S.CardCol.ENCHANT_ID)] = -1
                cards[idx_c, int(S.CardCol.AFFLICTION_ID)] = -1
                cards[idx_c, int(S.CardCol.LINK_ROW)] = -1
                cards[idx_c, int(S.CardCol.VAR_OFF)] = -1
            cards[0, int(S.CardCol.ZONE)] = int(S.Zone.DECK)
            cards[0, int(S.CardCol.CARD_ID)] = self.vocab.categories["card"].index["STRIKE_SILENT"]
            cards[1, int(S.CardCol.ZONE)] = int(S.Zone.OFFER)
            cards[1, int(S.CardCol.CARD_ID)] = self.vocab.categories["card"].index["FOOTWORK"]

            pots = np.zeros((1, int(S.N_COLS[int(S.Table.POTIONS)])), dtype=np.int32)
            pots[0, int(S.PotionCol.SEAT)] = 2
            pots[0, int(S.PotionCol.ZONE)] = int(S.ItemZone.OFFER)
            pots[0, int(S.PotionCol.SLOT)] = -1
            pots[0, int(S.PotionCol.POTION_ID)] = self.vocab.categories["potion"].index["FIRE_POTION"]
            pots[0, int(S.PotionCol.VAR_OFF)] = -1

            opts = np.zeros((2, int(S.N_COLS[int(S.Table.OPTIONS)])), dtype=np.int32)
            for oi in range(2):
                opts[oi, int(S.OptionCol.SEAT)] = 2
                opts[oi, int(S.OptionCol.KIND)] = int(S.OptionKind.SHOP_ENTRY)
                opts[oi, int(S.OptionCol.FLAGS)] = int(S.OptionFlag.AFFORDABLE)
                opts[oi, int(S.OptionCol.VAR_OFF)] = -1
                opts[oi, int(S.OptionCol.REF_OFF)] = -1
            opts[0, int(S.OptionCol.PRICE)] = 75
            opts[0, int(S.OptionCol.REF_TABLE)] = int(S.Table.CARDS)
            opts[0, int(S.OptionCol.REF_ROW)] = 1
            opts[1, int(S.OptionCol.PRICE)] = 50
            opts[1, int(S.OptionCol.REF_TABLE)] = int(S.Table.POTIONS)
            opts[1, int(S.OptionCol.REF_ROW)] = 0

            acts = np.full((3, int(S.N_COLS[int(S.Table.ACTIONS)])), -1, dtype=np.int32)
            for oi in range(2):
                acts[oi, int(S.ActionCol.VERB)] = int(S.Verb.CHOOSE_OPTION)
                acts[oi, int(S.ActionCol.SEAT)] = 2
                acts[oi, int(S.ActionCol.SRC_TABLE)] = int(S.Table.OPTIONS)
                acts[oi, int(S.ActionCol.SRC_ROW)] = oi
                acts[oi, int(S.ActionCol.AUX)] = 0
                acts[oi, int(S.ActionCol.FLAGS)] = 0
            acts[2, int(S.ActionCol.VERB)] = int(S.Verb.PROCEED)
            acts[2, int(S.ActionCol.SEAT)] = 2
            acts[2, int(S.ActionCol.AUX)] = 0
            acts[2, int(S.ActionCol.FLAGS)] = 0

            tables[int(S.Table.SEATS)] = seats
            tables[int(S.Table.CARDS)] = cards
            tables[int(S.Table.POTIONS)] = pots
            tables[int(S.Table.OPTIONS)] = opts
            tables[int(S.Table.ACTIONS)] = acts
            f_shop = _pack_frame(vocab=self.vocab, catalog_hash=self.catalog_hash, gvals=g, tables=tables)

            r_inf = eng.infer(req_id=10, game="shop_mp", frame_bytes=bytes(f_shop.payload))
            self.assertTrue(r_inf["ok"])
            r_ex = eng.explain(req_id=11, game="shop_mp")
            self.assertTrue(r_ex["ok"])
            cf_kinds = {cf.get("kind") for cf in r_ex.get("counterfactuals", [])}
            self.assertIn("shop_potion", cf_kinds)
            self.assertIn("shop_card", cf_kinds)

    def test_rest_4p_mend_filtered_and_card_select_link_closure(self) -> None:
        # 1) REST with HEAL, SMITH, and 2 MEND actions -> MEND actions dropped to ally_only_orig
        rest_cat = self.vocab.categories["rest_option"].index
        g = np.zeros(int(S.GLOBAL_LEN), dtype=np.int32)
        g[int(S.G.KIND)] = int(S.Kind.REST)
        g[int(S.G.N_SEATS)] = 3
        g[int(S.G.VIEW_MODE)] = 1
        g[int(S.G.VIEW_SEAT)] = 1
        g[int(S.G.ACTING_SEAT)] = 1
        g[int(S.G.PLAYERS_ALIVE)] = 3
        tables = [np.zeros((0, int(S.N_COLS[t])), dtype=np.int32) for t in range(int(S.N_TABLES))]
        seats = np.zeros((3, int(S.N_COLS[int(S.Table.SEATS)])), dtype=np.int32)
        for s in range(3):
            seats[s, int(S.SeatCol.SEAT)] = s
            seats[s, int(S.SeatCol.CHARACTER_ID)] = s
            seats[s, int(S.SeatCol.CREATURE_ROW)] = -1
            seats[s, int(S.SeatCol.ALIVE)] = 1
            seats[s, int(S.SeatCol.HP)] = 40
            seats[s, int(S.SeatCol.MAX_HP)] = 70
        opts = np.zeros((3, int(S.N_COLS[int(S.Table.OPTIONS)])), dtype=np.int32)
        for oi, key_nm in enumerate(("HEAL", "SMITH", "MEND")):
            opts[oi, int(S.OptionCol.SEAT)] = 1
            opts[oi, int(S.OptionCol.KIND)] = int(S.OptionKind.REST_OPTION)
            opts[oi, int(S.OptionCol.KEY_ID)] = rest_cat[key_nm]
            opts[oi, int(S.OptionCol.REF_TABLE)] = -1
            opts[oi, int(S.OptionCol.REF_ROW)] = -1
            opts[oi, int(S.OptionCol.VAR_OFF)] = -1
            opts[oi, int(S.OptionCol.REF_OFF)] = -1
        acts = np.full((4, int(S.N_COLS[int(S.Table.ACTIONS)])), -1, dtype=np.int32)
        for ai, (orow, aux) in enumerate(((0, 0), (1, 0), (2, 0), (2, 2))):
            acts[ai, int(S.ActionCol.VERB)] = int(S.Verb.CHOOSE_OPTION)
            acts[ai, int(S.ActionCol.SEAT)] = 1
            acts[ai, int(S.ActionCol.SRC_TABLE)] = int(S.Table.OPTIONS)
            acts[ai, int(S.ActionCol.SRC_ROW)] = orow
            acts[ai, int(S.ActionCol.AUX)] = aux
            acts[ai, int(S.ActionCol.FLAGS)] = 0
        tables[int(S.Table.SEATS)] = seats
        tables[int(S.Table.OPTIONS)] = opts
        tables[int(S.Table.ACTIONS)] = acts
        f_rest = _pack_frame(vocab=self.vocab, catalog_hash=self.catalog_hash, gvals=g, tables=tables)
        p_rest = project_multiseat_for_infer(f_rest, vocab=self.vocab)
        self.assertEqual(frame_problems(p_rest.frame), [])
        self.assertEqual(p_rest.proj_to_orig, (0, 1))
        self.assertEqual(p_rest.ally_only_orig, (2, 3))
        from rollout.policy import project_for_seat

        p_seat = project_for_seat(f_rest, 1, self.vocab)
        self.assertEqual(p_seat.proj_to_orig, (0, 1))
        self.assertEqual(p_seat.ally_only_orig, (2, 3))

        # 2) CARD_SELECT with LINK_ROW transitive closure
        g2 = np.zeros(int(S.GLOBAL_LEN), dtype=np.int32)
        g2[int(S.G.KIND)] = int(S.Kind.CARD_SELECT)
        g2[int(S.G.N_SEATS)] = 3
        g2[int(S.G.VIEW_MODE)] = 1
        g2[int(S.G.VIEW_SEAT)] = 2
        g2[int(S.G.ACTING_SEAT)] = 2
        g2[int(S.G.PLAYERS_ALIVE)] = 3
        t2 = [np.zeros((0, int(S.N_COLS[t])), dtype=np.int32) for t in range(int(S.N_TABLES))]
        c2 = np.zeros((3, int(S.N_COLS[int(S.Table.CARDS)])), dtype=np.int32)
        for i in range(3):
            c2[i, int(S.CardCol.COUNT)] = 1
            c2[i, int(S.CardCol.ENCHANT_ID)] = -1
            c2[i, int(S.CardCol.AFFLICTION_ID)] = -1
            c2[i, int(S.CardCol.LINK_ROW)] = -1
            c2[i, int(S.CardCol.VAR_OFF)] = -1
        # Row 0: decoy teammate card (dropped); Row 1: my choice card linked to Row 2 preview
        c2[0, int(S.CardCol.SEAT)] = 0
        c2[0, int(S.CardCol.ZONE)] = int(S.Zone.DECK)
        c2[0, int(S.CardCol.CARD_ID)] = self.vocab.categories["card"].index["STRIKE_IRONCLAD"]
        c2[1, int(S.CardCol.SEAT)] = 2
        c2[1, int(S.CardCol.ZONE)] = int(S.Zone.CHOICE)
        c2[1, int(S.CardCol.CARD_ID)] = self.vocab.categories["card"].index["NEUTRALIZE"]
        c2[1, int(S.CardCol.LINK_ROW)] = 2
        c2[2, int(S.CardCol.SEAT)] = -1
        c2[2, int(S.CardCol.ZONE)] = int(S.Zone.PREVIEW)
        c2[2, int(S.CardCol.CARD_ID)] = self.vocab.categories["card"].index["NEUTRALIZE"]
        c2[2, int(S.CardCol.UPGRADE_LEVEL)] = 1
        a2 = np.full((1, int(S.N_COLS[int(S.Table.ACTIONS)])), -1, dtype=np.int32)
        a2[0, int(S.ActionCol.VERB)] = int(S.Verb.SELECT_CARD)
        a2[0, int(S.ActionCol.SEAT)] = 2
        a2[0, int(S.ActionCol.SRC_TABLE)] = int(S.Table.CARDS)
        a2[0, int(S.ActionCol.SRC_ROW)] = 1
        a2[0, int(S.ActionCol.AUX)] = 0
        a2[0, int(S.ActionCol.FLAGS)] = 0
        t2[int(S.Table.SEATS)] = seats
        t2[int(S.Table.CARDS)] = c2
        t2[int(S.Table.ACTIONS)] = a2
        f_cs = _pack_frame(vocab=self.vocab, catalog_hash=self.catalog_hash, gvals=g2, tables=t2)
        p_cs = project_multiseat_for_infer(f_cs, vocab=self.vocab)
        self.assertEqual(frame_problems(p_cs.frame), [])
        out_c2 = p_cs.frame.table(S.Table.CARDS)
        self.assertEqual(len(out_c2), 2)
        self.assertEqual(int(out_c2[0, int(S.CardCol.LINK_ROW)]), 1)
        self.assertEqual(int(out_c2[1, int(S.CardCol.UPGRADE_LEVEL)]), 1)


class TestMultiplayerSaveSafety(unittest.TestCase):
    def test_auto_host_resumes_save_instead_of_abandoning(self):
        source = (_REPO_DIR / "mod/src/Game/AutoPlay.cs").read_text(encoding="utf-8")
        start = source.index("private async Task<bool> LaunchMultiplayerHostOnMenuAsync")
        end = source.index("private async Task<bool> LaunchSoloRunOnMenuAsync", start)
        host = source[start:end]
        self.assertIn("mpSub._loadButton!.ForceClick()", host)
        self.assertNotIn("mpSub._abandonButton!.ForceClick()", host)


if __name__ == "__main__":
    unittest.main()
