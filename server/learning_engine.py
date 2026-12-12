"""Expert Learning Mode analytics engine for SpireAdvisor.

Extracts all probability distributions and ground-truth tactical/macro signals from SpireNet
without modifying normal inference parity or speed, plus on-demand deep explanations:

1. Always-on (sub-millisecond, zero extra forward pass) on every ``op="infer"``:
   - Full HL-Gauss distributional critic statistics from ``value_logits`` (mean, std, skew,
     continuous quantiles q10/q25/q50/q75/q90, IQR, CVaR10, collapse tail P(V<0),
     strong-run mass P(V>1), bimodality detection, risk profile, and 12-bin sparkline).
   - Full policy distribution across ALL legal actions (conviction tier, effective branches,
     top-1/2 logit margin, semantic role mass, per-enemy target mass, card-family mass,
     and distinct alternative branch selection).
   - Ground-truth tactical & macro facts read directly from all 32 OBS tables (TURN, FOE,
     FORECAST, ROUTE, PUB_V2, CALC5, CALC6, PileForecastV1 hypergeometric draw math,
     deck curve / 5-card brick odds, RemovalRule ratings, and catalog upgrade deltas).
   - Cross-step human-choice review (realized ΔP(Win), ΔV, Δq10, ΔP(collapse), Δhp_pred,
     deterministic vs stochastic transition tagging, and Chess/Go-style move grading).

2. On-demand (``op="explain"``, ~15-30 ms batched on MPS/CUDA/CPU):
   - Macro counterfactual evaluation (CARD_REWARD, REST, SHOP, MAP): synthesizes in-distribution
     post-choice binary OBS frames and evaluates all candidates in ONE batched forward pass,
     yielding exact per-option counterfactual P(Win), V, q10, collapse risk, floors, and
     ΔP(Win)/100G gold efficiency.
   - Causal group occlusion + last-layer attention attribution (COMBAT, CARD_SELECT, EVENT, etc.):
     evaluates semantically occluded frame clones (masking FORECAST, DRAW_PILE, DISCARD_EXHAUST,
     POTIONS, RELICS, POWERS, ROUTE_BOSS, OTHER_HAND) in ONE batched forward pass to quantify
     exact Δmargin_logit and preference flips, plus last-layer transformer attention top entities.
   - High-level bilingual (zh/en) expert synthesis with concrete numbers and zero generic filler.

Strictly fair-play: reads strictly public screen state already present in OBS frames.
"""
from __future__ import annotations

import logging
import math
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from spire import schema as S
from spire.proto import Frame, parse_frame
from spire.tokenize import Ent

log = logging.getLogger("advisor_learning")


def _scalar_hypergeom_p0(n_total: int, k_match: int, m_draws: int) -> float:
    """Exact P(draw 0 matching cards) when drawing m_draws without replacement."""
    if n_total <= 0 or m_draws <= 0 or k_match <= 0:
        return 1.0
    m = min(m_draws, n_total)
    non_match = n_total - min(k_match, n_total)
    if non_match < m:
        return 0.0
    return math.comb(non_match, m) / math.comb(n_total, m)


def _scalar_hypergeom_p_ge1_reshuffle(
    n_draw: int, k_draw: int, n_disc: int, k_disc: int, k_next: int
) -> float:
    """Exact P(draw >= 1 matching card) across a 2-stage draw-then-reshuffle-discard."""
    m_draw = min(max(0, n_draw), max(0, k_next))
    m_disc = min(max(0, n_disc), max(0, k_next - m_draw))
    p0_draw = _scalar_hypergeom_p0(n_draw, k_draw, m_draw) if m_draw > 0 else 1.0
    p0_disc = _scalar_hypergeom_p0(n_disc, k_disc, m_disc) if m_disc > 0 else 1.0
    return max(0.0, min(1.0, 1.0 - p0_draw * p0_disc))


def _scalar_expected_next_draw(
    n_draw: int, s_draw: float, n_disc: int, s_disc: float, k_next: int
) -> float:
    """Exact E[sum of card stat] drawn across draw pile + reshuffled discard pile."""
    m_draw = min(max(0, n_draw), max(0, k_next))
    m_disc = min(max(0, n_disc), max(0, k_next - m_draw))
    e1 = (s_draw * (m_draw / n_draw)) if n_draw > 0 and m_draw > 0 else 0.0
    e2 = (s_disc * (m_disc / n_disc)) if n_disc > 0 and m_disc > 0 else 0.0
    return e1 + e2


def _finite(x: float, default: float = 0.0) -> float:
    return x if math.isfinite(x) else default


def _fnv1a32_bytes(data: bytes | bytearray | memoryview) -> int:
    h = 2166136261
    for b in bytes(data):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _vocab_name(vocab: Any, cat: str, vid: int) -> str:
    if vocab is None or vid <= 0:
        return ""
    try:
        return str(vocab.name(cat, int(vid)))
    except Exception:
        return ""


def _pretty_id(raw: str) -> str:
    if not raw:
        return ""
    s = raw
    for prefix in ("CARD.", "MONSTER.", "RELIC.", "POTION.", "POWER.", "ENCOUNTER.", "EVENT.", "CHARACTER.", "ORB."):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s.replace("_", " ").title()


def _tbl(frame: Frame, tid: int) -> np.ndarray:
    t = frame.tables[tid]
    if t is None:
        return np.zeros((0, int(S.N_COLS[tid])), dtype=np.int32)
    return np.asarray(t, dtype=np.int32)


def _card_catalog_entry(catalog: Any, card_id: int, upgrade_level: int = 0) -> dict[str, Any] | None:
    if catalog is None or card_id <= 0:
        return None
    entries = getattr(catalog, "entries", None)
    if not isinstance(entries, dict):
        return None
    card_map = entries.get("card")
    if not isinstance(card_map, dict):
        return None
    levels = card_map.get(int(card_id))
    if not levels:
        return None
    lv = max(0, min(int(upgrade_level), len(levels) - 1))
    entry = levels[lv]
    return entry if isinstance(entry, dict) else None


def _card_type_str(catalog: Any, card_id: int, upgrade_level: int = 0) -> str:
    entry = _card_catalog_entry(catalog, card_id, upgrade_level)
    return str(entry.get("type", "")) if entry else ""


def _card_gains_block(catalog: Any, card_id: int, upgrade_level: int = 0) -> bool:
    entry = _card_catalog_entry(catalog, card_id, upgrade_level)
    return bool(entry.get("gains_block", False)) if entry else False


def _card_is_draw_or_energy(catalog: Any, card_id: int, upgrade_level: int = 0) -> bool:
    entry = _card_catalog_entry(catalog, card_id, upgrade_level)
    if not entry:
        return False
    vars_dict = entry.get("vars") or {}
    if isinstance(vars_dict, dict):
        for k in vars_dict:
            kl = str(k).lower()
            if "card" in kl or "draw" in kl or "energy" in kl:
                return True
    txt = str(entry.get("text", "")).lower()
    return ("draw " in txt) or ("gain [e]" in txt) or ("energy" in txt)


# ---------------------------------------------------------------------------
# 1. HL-Gauss Distributional Value Critic Extraction (zero extra forward)
# ---------------------------------------------------------------------------


def extract_val_dist(
    value_logits: np.ndarray | None,
    val_edges: np.ndarray | None,
    val_centers: np.ndarray | None,
    scalar_value: float,
) -> dict[str, Any]:
    """Compute exact distribution statistics from SpireNet's 51-bin HL-Gauss critic logits."""
    if value_logits is None or val_edges is None or val_centers is None:
        v = _finite(scalar_value, 0.0)
        return {
            "available": False,
            "mean": v,
            "std": 0.0,
            "skew": 0.0,
            "q10": v,
            "q25": v,
            "q50": v,
            "q75": v,
            "q90": v,
            "iqr": 0.0,
            "p_collapse": 1.0 if v < 0.0 else 0.0,
            "p_low": 1.0 if v < 0.35 else 0.0,
            "p_strong": 1.0 if v > 1.0 else 0.0,
            "cvar10": v,
            "bimodal_gap": 0.0,
            "mode_low": v,
            "mode_high": v,
            "risk_profile": "steady_win" if v >= 1.15 else ("critical_danger" if v < 0.0 else "steady_grind"),
            "hist12": [],
        }

    z = np.asarray(value_logits, dtype=np.float64).reshape(-1)
    edges = np.asarray(val_edges, dtype=np.float64).reshape(-1)
    centers = np.asarray(val_centers, dtype=np.float64).reshape(-1)
    n_bins = len(centers)
    if len(z) != n_bins or len(edges) != n_bins + 1 or n_bins < 2:
        return extract_val_dist(None, None, None, scalar_value)

    z = z - np.max(z)
    ez = np.exp(z)
    s = float(ez.sum())
    if not math.isfinite(s) or s <= 0.0:
        return extract_val_dist(None, None, None, scalar_value)
    p = ez / s

    mean = float(np.sum(p * centers))
    diff = centers - mean
    var = float(np.sum(p * diff * diff))
    std = math.sqrt(max(0.0, var))
    skew = float(np.sum(p * (diff ** 3)) / (std ** 3)) if std > 1e-6 else 0.0

    # Piecewise-linear continuous quantiles over uniform bin edges
    cdf = np.concatenate(([0.0], np.cumsum(p)))
    cdf[-1] = 1.0

    def _quantile(q: float) -> float:
        idx = int(np.searchsorted(cdf, q, side="right")) - 1
        idx = max(0, min(n_bins - 1, idx))
        c0, c1 = float(cdf[idx]), float(cdf[idx + 1])
        e0, e1 = float(edges[idx]), float(edges[idx + 1])
        if c1 - c0 <= 1e-12:
            return 0.5 * (e0 + e1)
        frac = max(0.0, min(1.0, (q - c0) / (c1 - c0)))
        return e0 + frac * (e1 - e0)

    q10 = _quantile(0.10)
    q25 = _quantile(0.25)
    q50 = _quantile(0.50)
    q75 = _quantile(0.75)
    q90 = _quantile(0.90)
    iqr = q75 - q25

    def _prob_below(thresh: float) -> float:
        total = 0.0
        for i in range(n_bins):
            e0, e1 = float(edges[i]), float(edges[i + 1])
            if e1 <= thresh:
                total += float(p[i])
            elif e0 < thresh < e1:
                total += float(p[i]) * ((thresh - e0) / (e1 - e0))
                break
            else:
                break
        return max(0.0, min(1.0, total))

    p_collapse = _prob_below(0.0)
    p_low = _prob_below(0.35)
    p_strong = max(0.0, min(1.0, 1.0 - _prob_below(1.0)))

    # Exact CVaR_10 (conditional expected value of worst 10% mass)
    alpha = 0.10
    rem = alpha
    cvar_num = 0.0
    for i in range(n_bins):
        pi = float(p[i])
        if pi <= 0.0:
            continue
        e0, e1 = float(edges[i]), float(edges[i + 1])
        if pi <= rem:
            cvar_num += pi * 0.5 * (e0 + e1)
            rem -= pi
        else:
            frac = rem / pi
            sub_hi = e0 + frac * (e1 - e0)
            cvar_num += rem * 0.5 * (e0 + sub_hi)
            rem = 0.0
            break
    cvar10 = cvar_num / alpha if alpha > 0 else q10

    # Smoothed bimodality detector (3-bin kernel [0.25, 0.5, 0.25])
    ps = np.convolve(np.pad(p, 1, mode="edge"), np.array([0.25, 0.5, 0.25]), mode="valid")
    peaks: list[tuple[float, int]] = []
    for i in range(n_bins):
        left = ps[i - 1] if i > 0 else -1.0
        right = ps[i + 1] if i + 1 < n_bins else -1.0
        if ps[i] >= left and ps[i] >= right and ps[i] >= 0.015:
            peaks.append((float(ps[i]), i))
    peaks.sort(reverse=True)
    mode_high = float(centers[peaks[0][1]]) if peaks else q50
    mode_low = mode_high
    bimodal_gap = 0.0
    if len(peaks) >= 2:
        p1_val, p1_i = peaks[0]
        for p2_val, p2_i in peaks[1:]:
            if abs(p2_i - p1_i) >= 4:
                lo_i, hi_i = min(p1_i, p2_i), max(p1_i, p2_i)
                valley = float(np.min(ps[lo_i : hi_i + 1]))
                gap = max(0.0, min(p1_val, p2_val) - valley)
                if gap > bimodal_gap:
                    bimodal_gap = gap
                    mode_low = float(centers[lo_i])
                    mode_high = float(centers[hi_i])

    if p_collapse >= 0.30 or mean < 0.0:
        risk_profile = "critical_danger"
    elif bimodal_gap >= 0.012 and std >= 0.42 and (mode_high - mode_low) >= 0.50:
        risk_profile = "bimodal_gamble"
    elif p_collapse >= 0.12 or (mean - q10 >= 0.65 and skew < -0.25):
        risk_profile = "fragile_tail"
    elif (q90 - q50) >= 0.52 and skew >= 0.22 and p_collapse < 0.10:
        risk_profile = "high_upside"
    elif mean >= 1.15 and std <= 0.36 and p_collapse < 0.05:
        risk_profile = "steady_win"
    else:
        risk_profile = "steady_grind"

    # Downsample to 12 uniform visual bins over [edges[0], edges[-1]]
    hist12: list[float] = []
    n_vis = 12
    vis_edges = np.linspace(float(edges[0]), float(edges[-1]), n_vis + 1)
    for b in range(n_vis):
        mass = _prob_below(float(vis_edges[b + 1])) - _prob_below(float(vis_edges[b]))
        hist12.append(round(max(0.0, mass), 4))

    return {
        "available": True,
        "mean": round(_finite(mean), 4),
        "std": round(_finite(std), 4),
        "skew": round(_finite(skew), 3),
        "q10": round(_finite(q10), 4),
        "q25": round(_finite(q25), 4),
        "q50": round(_finite(q50), 4),
        "q75": round(_finite(q75), 4),
        "q90": round(_finite(q90), 4),
        "iqr": round(_finite(iqr), 4),
        "p_collapse": round(_finite(p_collapse), 4),
        "p_low": round(_finite(p_low), 4),
        "p_strong": round(_finite(p_strong), 4),
        "cvar10": round(_finite(cvar10), 4),
        "bimodal_gap": round(_finite(bimodal_gap), 4),
        "mode_low": round(_finite(mode_low), 3),
        "mode_high": round(_finite(mode_high), 3),
        "risk_profile": risk_profile,
        "hist12": hist12,
    }


# ---------------------------------------------------------------------------
# 2. Full Policy Distribution Decomposition (across ALL legal actions)
# ---------------------------------------------------------------------------


_ROLE_ZH = {
    "kill_attack": "斩杀/减员",
    "attack": "进攻/压血",
    "block": "防御/保血",
    "power": "能力/引擎",
    "draw_energy": "过牌/产费",
    "skill_utility": "技能/控场",
    "potion": "交药窗口",
    "discard_potion": "弃药",
    "end_turn": "结束回合",
    "take_card": "抓牌入库",
    "skip": "跳过/保牌序",
    "reroll": "重随/替代项",
    "rest_heal": "休息回血",
    "rest_smith": "火堆锻造",
    "rest_other": "火堆特殊",
    "shop_card": "买牌",
    "shop_relic": "买遗物",
    "shop_potion": "买药水",
    "shop_remove": "删牌",
    "shop_leave": "留金离开",
    "map_elite": "走精英",
    "map_monster": "走普通战",
    "map_rest": "走火堆",
    "map_shop": "走商店",
    "map_unknown": "走问号",
    "map_treasure": "走宝箱",
    "map_boss": "进Boss",
    "select_card": "选定卡牌",
    "discard_status": "弃状态/诅咒",
    "discard_attack": "弃攻击牌",
    "discard_block": "弃防御牌",
    "discard_other": "弃功能牌",
    "confirm": "确认提交",
    "event_opt": "事件选项",
    "reward_take": "领取奖励",
    "treasure_relic": "拿取遗物",
    "bundle_take": "拿取卡包",
    "open_chest": "打开宝箱",
    "crystal_big": "大范围占卜",
    "crystal_small": "精准占卜",
    "proceed": "继续前进",
    "other": "其他动作",
}

_ROLE_EN = {
    "kill_attack": "Kill Line",
    "attack": "Attack",
    "block": "Block",
    "power": "Power/Engine",
    "draw_energy": "Draw/Energy",
    "skill_utility": "Utility",
    "potion": "Potion",
    "discard_potion": "Discard Pot",
    "end_turn": "End Turn",
    "take_card": "Take Card",
    "skip": "Skip",
    "reroll": "Alt/Reroll",
    "rest_heal": "Heal",
    "rest_smith": "Smith",
    "rest_other": "Rest Special",
    "shop_card": "Buy Card",
    "shop_relic": "Buy Relic",
    "shop_potion": "Buy Potion",
    "shop_remove": "Remove Card",
    "shop_leave": "Save Gold",
    "map_elite": "Elite",
    "map_monster": "Monster",
    "map_rest": "Rest",
    "map_shop": "Shop",
    "map_unknown": "Unknown (?)",
    "map_treasure": "Treasure",
    "map_boss": "Boss",
    "select_card": "Select Card",
    "discard_status": "Discard Status/Curse",
    "discard_attack": "Discard Attack",
    "discard_block": "Discard Block",
    "discard_other": "Discard Utility",
    "confirm": "Confirm",
    "event_opt": "Event Opt",
    "reward_take": "Take Reward",
    "treasure_relic": "Take Relic",
    "bundle_take": "Take Bundle",
    "open_chest": "Open Chest",
    "crystal_big": "Big Divine",
    "crystal_small": "Small Divine",
    "proceed": "Proceed",
    "other": "Other",
}


def _classify_action_role(
    frame: Frame,
    act_row: int,
    vocab: Any,
    catalog: Any,
    killable_foes: set[int],
) -> str:
    acts = _tbl(frame, int(S.Table.ACTIONS))
    if act_row < 0 or act_row >= len(acts):
        return "other"
    a = acts[act_row]
    verb = int(a[int(S.ActionCol.VERB)])
    stbl = int(a[int(S.ActionCol.SRC_TABLE)])
    srow = int(a[int(S.ActionCol.SRC_ROW)])
    trow = int(a[int(S.ActionCol.TGT_ROW)])
    kind = int(frame.kind)

    if verb == int(S.Verb.PLAY_CARD):
        cards = _tbl(frame, int(S.Table.CARDS))
        if stbl == int(S.Table.CARDS) and 0 <= srow < len(cards):
            cid = int(cards[srow, int(S.CardCol.CARD_ID)])
            upg = int(cards[srow, int(S.CardCol.UPGRADE_LEVEL)])
            ctype = _card_type_str(catalog, cid, upg)
            if ctype == "Attack":
                if trow in killable_foes:
                    return "kill_attack"
                return "attack"
            if ctype == "Power":
                return "power"
            if _card_gains_block(catalog, cid, upg):
                return "block"
            if _card_is_draw_or_energy(catalog, cid, upg):
                return "draw_energy"
            return "skill_utility"
        return "skill_utility"
    if verb == int(S.Verb.USE_POTION):
        return "potion"
    if verb == int(S.Verb.DISCARD_POTION):
        return "discard_potion"
    if verb == int(S.Verb.END_TURN):
        return "end_turn"
    if verb == int(S.Verb.PICK_OFFER_CARD):
        return "take_card"
    if verb in (int(S.Verb.SKIP), int(S.Verb.CANCEL)):
        return "shop_leave" if kind == int(S.Kind.SHOP) else "skip"
    if verb == int(S.Verb.PROCEED):
        return "shop_leave" if kind == int(S.Kind.SHOP) else "proceed"
    if verb == int(S.Verb.SELECT_CARD):
        if int(frame.kind_sub) == int(S.CardSelectSub.HAND_DISCARD) and stbl == int(S.Table.CARDS):
            cards = _tbl(frame, int(S.Table.CARDS))
            if 0 <= srow < len(cards):
                cid = int(cards[srow, int(S.CardCol.CARD_ID)])
                upg = int(cards[srow, int(S.CardCol.UPGRADE_LEVEL)])
                ctype = _card_type_str(catalog, cid, upg)
                if ctype in ("Status", "Curse"):
                    return "discard_status"
                if ctype == "Attack":
                    return "discard_attack"
                if _card_gains_block(catalog, cid, upg):
                    return "discard_block"
                return "discard_other"
        return "select_card"
    if verb == int(S.Verb.CONFIRM_SELECTION):
        return "confirm"
    if verb == int(S.Verb.OPEN_CHEST):
        return "open_chest"
    if verb == int(S.Verb.CRYSTAL_CLICK):
        aux = int(a[int(S.ActionCol.AUX)])
        tname = _vocab_name(vocab, "enum:CrystalSphereToolType", aux).upper()
        if "BIG" in tname:
            return "crystal_big"
        if "SMALL" in tname:
            return "crystal_small"
        return "crystal_big" if aux == 0 else "crystal_small"
    if verb == int(S.Verb.TRAVEL):
        nodes = _tbl(frame, int(S.Table.MAP_NODES))
        if stbl == int(S.Table.MAP_NODES) and 0 <= srow < len(nodes):
            pt_id = int(nodes[srow, int(S.MapNodeCol.POINT_TYPE)])
            pt = _vocab_name(vocab, "enum:MapPointType", pt_id).upper()
            if "ELITE" in pt:
                return "map_elite"
            if "REST" in pt:
                return "map_rest"
            if "SHOP" in pt:
                return "map_shop"
            if "UNKNOWN" in pt:
                return "map_unknown"
            if "TREASURE" in pt:
                return "map_treasure"
            if "BOSS" in pt:
                return "map_boss"
            if "MONSTER" in pt:
                return "map_monster"
        return "other"
    if verb == int(S.Verb.CHOOSE_OPTION):
        opts = _tbl(frame, int(S.Table.OPTIONS))
        if stbl == int(S.Table.OPTIONS) and 0 <= srow < len(opts):
            okind = int(opts[srow, int(S.OptionCol.KIND)])
            key_id = int(opts[srow, int(S.OptionCol.KEY_ID)])
            ref_tbl = int(opts[srow, int(S.OptionCol.REF_TABLE)])
            if okind == int(S.OptionKind.REST_OPTION):
                kname = _vocab_name(vocab, "rest_option", key_id).upper()
                if "HEAL" in kname or "REST" in kname:
                    return "rest_heal"
                if "SMITH" in kname or "UPGRADE" in kname:
                    return "rest_smith"
                return "rest_other"
            if okind == int(S.OptionKind.SHOP_ENTRY):
                if ref_tbl == int(S.Table.CARDS):
                    return "shop_card"
                if ref_tbl == int(S.Table.RELICS):
                    return "shop_relic"
                if ref_tbl == int(S.Table.POTIONS):
                    return "shop_potion"
                kname = _vocab_name(vocab, "shop_section", key_id).upper() if key_id > 0 else ""
                if "REMOV" in kname or "PURGE" in kname or ref_tbl < 0:
                    return "shop_remove"
                return "shop_card"
            if okind == int(S.OptionKind.CARD_REWARD_ALT):
                return "reroll"
            if okind == int(S.OptionKind.EVENT_OPTION):
                return "event_opt"
            if okind == int(S.OptionKind.REWARD_ITEM):
                return "reward_take"
            if okind == int(S.OptionKind.TREASURE_RELIC):
                return "treasure_relic"
            if okind == int(S.OptionKind.BUNDLE):
                return "bundle_take"
            if okind == int(S.OptionKind.CONFIRM_CHOICE):
                return "confirm"
        return "other"
    return "other"


def _action_equiv_key(frame: Frame, act_row: int) -> tuple[Any, ...]:
    """Semantic equivalence key merging identical card/potion copies while keeping distinct targets separate."""
    acts = _tbl(frame, int(S.Table.ACTIONS))
    if act_row < 0 or act_row >= len(acts):
        return ("oob", act_row)
    a = acts[act_row]
    verb = int(a[int(S.ActionCol.VERB)])
    stbl = int(a[int(S.ActionCol.SRC_TABLE)])
    srow = int(a[int(S.ActionCol.SRC_ROW)])
    trow = int(a[int(S.ActionCol.TGT_ROW)])

    if verb == int(S.Verb.PLAY_CARD) and stbl == int(S.Table.CARDS):
        cards = _tbl(frame, int(S.Table.CARDS))
        if 0 <= srow < len(cards):
            c = cards[srow]
            return (
                "play",
                int(c[int(S.CardCol.CARD_ID)]),
                int(c[int(S.CardCol.UPGRADE_LEVEL)]),
                int(c[int(S.CardCol.ENERGY_COST)]),
                int(c[int(S.CardCol.STAR_COST)]),
                int(c[int(S.CardCol.ENCHANT_ID)]),
                int(c[int(S.CardCol.AFFLICTION_ID)]),
                int(c[int(S.CardCol.REPLAY_COUNT)]),
                trow,
            )
    if verb in (int(S.Verb.SELECT_CARD), int(S.Verb.PICK_OFFER_CARD)) and stbl == int(S.Table.CARDS):
        cards = _tbl(frame, int(S.Table.CARDS))
        if 0 <= srow < len(cards):
            c = cards[srow]
            return (
                "card_pick",
                verb,
                int(c[int(S.CardCol.CARD_ID)]),
                int(c[int(S.CardCol.UPGRADE_LEVEL)]),
                int(c[int(S.CardCol.ENERGY_COST)]),
                int(c[int(S.CardCol.ENCHANT_ID)]),
            )
    if verb in (int(S.Verb.USE_POTION), int(S.Verb.DISCARD_POTION)) and stbl == int(S.Table.POTIONS):
        pots = _tbl(frame, int(S.Table.POTIONS))
        if 0 <= srow < len(pots):
            return ("pot", verb, int(pots[srow, int(S.PotionCol.POTION_ID)]), trow)
    return ("raw", verb, stbl, srow, trow)


def _branch_logsumexp(values: list[float]) -> float:
    """Numerically stable log-sum-exp of action logits belonging to one semantic branch."""
    if not values:
        return -1e9
    m = max(values)
    if not math.isfinite(m):
        return m
    s = sum(math.exp(v - m) for v in values if math.isfinite(v))
    return m + math.log(max(s, 1e-30))


def analyze_policy_dist(
    frame: Frame,
    actions_sorted: list[dict[str, Any]],
    entropy: float,
    entropy_norm: float,
    vocab: Any,
    catalog: Any,
) -> dict[str, Any]:
    """Decompose the full action probability distribution across all legal actions.

    Deduplicates semantically identical copies (e.g. two identical Defends in hand) before
    computing conviction, top1/top2 branch log-odds margin (logsumexp), effective branches,
    and alt_branch_row so duplicate starter cards never cause false 'knife_edge (Δz 0.00)'
    readings, negative margins, or self-comparisons.
    """
    legal_items = [a for a in actions_sorted if not a.get("banned")]
    n_legal = len(legal_items)
    if n_legal == 0:
        return {
            "n_legal": 0,
            "n_distinct": 0,
            "entropy": 0.0,
            "entropy_norm": 0.0,
            "effective_branches": 1.0,
            "top1_row": -1,
            "top1_prob": 0.0,
            "top1_copies": 0,
            "top2_row": -1,
            "top2_prob": 0.0,
            "top2_copies": 0,
            "top3_mass": 0.0,
            "margin_logit": 0.0,
            "prob_ratio": 1.0,
            "conviction": "forced",
            "alt_branch_row": -1,
            "role_mass": [],
            "target_mass": [],
            "card_family_mass": [],
        }

    # Identify killable foes from FOE table
    killable_foes: set[int] = set()
    foe_tbl = getattr(frame, "foe", None)
    if foe_tbl is not None and len(foe_tbl) > 0:
        for i in range(len(foe_tbl)):
            if int(foe_tbl[i, int(S.FoeCol.FLAGS)]) & int(S.FoeFlag.KILL):
                killable_foes.add(int(foe_tbl[i, int(S.FoeCol.OWNER_ROW)]))

    # Deduplicate identical semantic branches (tracking all member rows for exact logsumexp log-odds)
    branches_map: dict[tuple[Any, ...], dict[str, Any]] = {}
    branches_order: list[dict[str, Any]] = []
    for item in legal_items:
        row = int(item["row"])
        prob = float(item["prob"])
        logit = float(item["logit"])
        ekey = _action_equiv_key(frame, row)
        br = branches_map.get(ekey)
        if br is None:
            role = _classify_action_role(frame, row, vocab, catalog, killable_foes)
            br = {
                "row": row,
                "prob": prob,
                "logit": logit,
                "logits": [logit],
                "rows": [row],
                "copies": 1,
                "role": role,
            }
            branches_map[ekey] = br
            branches_order.append(br)
        else:
            br["prob"] += prob
            br["copies"] += 1
            br["logits"].append(logit)
            br["rows"].append(row)
            if logit > br["logit"]:
                br["logit"] = logit
                br["row"] = row

    for br in branches_order:
        br["lse_logit"] = _branch_logsumexp(br["logits"])

    branches_order.sort(key=lambda b: (-b["prob"], -b["lse_logit"]))
    n_distinct = len(branches_order)

    b1 = branches_order[0]
    b2 = branches_order[1] if n_distinct > 1 else None
    top1_row = int(b1["row"])
    top1_prob = float(b1["prob"])
    top1_copies = int(b1["copies"])
    top2_row = int(b2["row"]) if b2 is not None else -1
    top2_prob = float(b2["prob"]) if b2 is not None else 0.0
    top2_copies = int(b2["copies"]) if b2 is not None else 0
    top3_mass = sum(float(b["prob"]) for b in branches_order[:3])
    # Exact semantic branch log-odds margin: logsumexp(b1) - logsumexp(b2) == ln(P(b1)/P(b2)) >= 0
    # Guard against deterministic UXGuard overrides (e.g. poison_lethal) where prob=1.0 overrides raw logits.
    if b2 is None or top2_prob <= 0.0:
        margin_logit = 99.0
    else:
        margin_logit = max(0.0, float(b1["lse_logit"]) - float(b2["lse_logit"]))
    prob_ratio = (top1_prob / max(top2_prob, 1e-6)) if b2 is not None else 999.0

    # Effective strategic branches = exp(H_merged) over deduplicated semantic branches
    h_merged = 0.0
    for b in branches_order:
        pb = float(b["prob"])
        if pb > 1e-12:
            h_merged -= pb * math.log(pb)
    eff_branches = math.exp(min(20.0, max(0.0, h_merged)))

    if n_distinct <= 1:
        conviction = "forced"
    elif margin_logit >= 2.2 or top1_prob >= 0.85:
        conviction = "locked"
    elif margin_logit >= 0.80 or top1_prob >= 0.60:
        conviction = "clear"
    elif margin_logit >= 0.30:
        conviction = "leaning"
    else:
        conviction = "knife_edge"

    # Alternative branch discovery across deduplicated branches (never a duplicate of top1_row!)
    top_role = str(b1["role"])
    alt_branch_row = top2_row
    alt_min_prob = max(0.10, top2_prob * 0.45)
    for br in branches_order[1:]:
        if str(br["role"]) != top_role and float(br["prob"]) >= alt_min_prob:
            alt_branch_row = int(br["row"])
            break

    # Role aggregation + enemy target mass + card family mass
    role_acc: dict[str, dict[str, Any]] = {}
    acts = _tbl(frame, int(S.Table.ACTIONS))
    cards = _tbl(frame, int(S.Table.CARDS))
    creatures = _tbl(frame, int(S.Table.CREATURES))

    target_prob: dict[int, float] = {}
    card_fam_acc: dict[tuple[int, int], dict[str, Any]] = {}

    for item in legal_items:
        row = int(item["row"])
        prob = float(item["prob"])
        role = _classify_action_role(frame, row, vocab, catalog, killable_foes)
        slot = role_acc.get(role)
        if slot is None:
            role_acc[role] = {
                "role": role,
                "role_zh": _ROLE_ZH.get(role, role),
                "role_en": _ROLE_EN.get(role, role),
                "prob": prob,
                "count": 1,
                "top_row": row,
            }
        else:
            slot["prob"] += prob
            slot["count"] += 1

        if 0 <= row < len(acts):
            a = acts[row]
            verb = int(a[int(S.ActionCol.VERB)])
            trow = int(a[int(S.ActionCol.TGT_ROW)])
            stbl = int(a[int(S.ActionCol.SRC_TABLE)])
            srow = int(a[int(S.ActionCol.SRC_ROW)])
            if trow >= 0 and trow < len(creatures) and int(creatures[trow, int(S.CreatureCol.KIND)]) == int(S.CreatureKind.ENEMY):
                target_prob[trow] = target_prob.get(trow, 0.0) + prob
            if verb == int(S.Verb.PLAY_CARD) and stbl == int(S.Table.CARDS) and 0 <= srow < len(cards):
                cid = int(cards[srow, int(S.CardCol.CARD_ID)])
                upg = int(cards[srow, int(S.CardCol.UPGRADE_LEVEL)])
                fk = (cid, upg)
                fslot = card_fam_acc.get(fk)
                if fslot is None:
                    cname = _pretty_id(_vocab_name(vocab, "card", cid))
                    if upg > 0:
                        cname = f"{cname}+" if upg == 1 else f"{cname}+{upg}"
                    card_fam_acc[fk] = {
                        "card_id": cid,
                        "upgrade": upg,
                        "name": cname,
                        "prob": prob,
                        "branches": 1,
                        "top_row": row,
                    }
                else:
                    fslot["prob"] += prob
                    fslot["branches"] += 1

    role_mass = sorted(role_acc.values(), key=lambda x: -x["prob"])
    for r in role_mass:
        r["prob"] = round(r["prob"], 4)

    # Target probability mass (combat multi-enemy)
    foe_inc: dict[int, int] = {}
    if foe_tbl is not None and len(foe_tbl) > 0:
        for i in range(len(foe_tbl)):
            foe_inc[int(foe_tbl[i, int(S.FoeCol.OWNER_ROW)])] = int(foe_tbl[i, int(S.FoeCol.INCOMING_FROM)])

    target_mass: list[dict[str, Any]] = []
    for crow, prob in sorted(target_prob.items(), key=lambda kv: -kv[1]):
        if prob < 0.01:
            continue
        mid = int(creatures[crow, int(S.CreatureCol.MODEL_ID)])
        target_mass.append({
            "creature_row": crow,
            "name": _pretty_id(_vocab_name(vocab, "monster", mid)),
            "hp": int(creatures[crow, int(S.CreatureCol.HP)]),
            "max_hp": int(creatures[crow, int(S.CreatureCol.MAX_HP)]),
            "block": int(creatures[crow, int(S.CreatureCol.BLOCK)]),
            "incoming": foe_inc.get(crow, 0),
            "killable": crow in killable_foes,
            "prob": round(prob, 4),
        })

    card_family_mass = [
        {**v, "prob": round(v["prob"], 4)}
        for v in sorted(card_fam_acc.values(), key=lambda x: -x["prob"])[:6]
        if v["prob"] >= 0.02
    ]

    b1_lse = float(b1["lse_logit"])
    distinct_branches: list[dict[str, Any]] = []
    for br in branches_order[:5]:
        r_key = str(br["role"])
        dl = 0.0 if br is b1 else min(0.0, float(br["lse_logit"]) - b1_lse)
        distinct_branches.append({
            "row": int(br["row"]),
            "prob": round(float(br["prob"]), 4),
            "copies": int(br["copies"]),
            "delta_logit": round(_finite(dl, 0.0), 3),
            "role": r_key,
            "role_zh": _ROLE_ZH.get(r_key, r_key),
            "role_en": _ROLE_EN.get(r_key, r_key),
        })

    return {
        "n_legal": n_legal,
        "n_distinct": n_distinct,
        "entropy": round(_finite(entropy), 4),
        "entropy_norm": round(_finite(entropy_norm), 4),
        "effective_branches": round(_finite(eff_branches, 1.0), 2),
        "top1_row": top1_row,
        "top1_prob": round(top1_prob, 4),
        "top1_copies": top1_copies,
        "top2_row": top2_row,
        "top2_prob": round(top2_prob, 4),
        "top2_copies": top2_copies,
        "top3_mass": round(top3_mass, 4),
        "margin_logit": round(_finite(margin_logit, 0.0), 3),
        "prob_ratio": round(min(999.0, _finite(prob_ratio, 1.0)), 2),
        "conviction": conviction,
        "top_role": top_role,
        "alt_branch_row": alt_branch_row,
        "distinct_branches": distinct_branches,
        "role_mass": role_mass[:6],
        "target_mass": target_mass[:5],
        "card_family_mass": card_family_mass,
    }


# ---------------------------------------------------------------------------
# 3. Ground-Truth OBS Tactical & Macro Facts (all 32 tables + PileForecastV1)
# ---------------------------------------------------------------------------


def _compute_pile_forecast_summary(frame: Frame, vocab: Any, catalog: Any) -> dict[str, Any] | None:
    if not bool(frame.gvals[int(S.G.IN_COMBAT)]):
        return None
    seats = _tbl(frame, int(S.Table.SEATS))
    if len(seats) == 0:
        return None
    cards = _tbl(frame, int(S.Table.CARDS))
    acting = int(frame.gvals[int(S.G.ACTING_SEAT)])
    if acting < 0 or acting >= len(seats):
        acting = 0

    draw_n = 0
    disc_n = 0
    d_atk = d_blk = d_pwr = d_stat = 0
    c_atk = c_blk = c_pwr = c_stat = 0
    d_dmg_sum = d_blk_sum = 0.0
    c_dmg_sum = c_blk_sum = 0.0

    for i in range(len(cards)):
        if int(cards[i, int(S.CardCol.SEAT)]) != acting:
            continue
        z = int(cards[i, int(S.CardCol.ZONE)])
        if z not in (int(S.Zone.DRAW), int(S.Zone.DISCARD)):
            continue
        cnt = max(1, int(cards[i, int(S.CardCol.COUNT)]))
        cid = int(cards[i, int(S.CardCol.CARD_ID)])
        upg = int(cards[i, int(S.CardCol.UPGRADE_LEVEL)])
        entry = _card_catalog_entry(catalog, cid, upg)
        ctype = str(entry.get("type", "")) if entry else ""
        gains_blk = bool(entry.get("gains_block", False)) if entry else False
        vars_d = (entry.get("vars") or {}) if entry else {}
        dmg_v = float((vars_d.get("Damage") or {}).get("base", 0.0)) if isinstance(vars_d, dict) else 0.0
        blk_v = float((vars_d.get("Block") or {}).get("base", 0.0)) if isinstance(vars_d, dict) else 0.0

        is_atk = ctype == "Attack"
        is_blk = gains_blk or blk_v > 0.0
        is_pwr = ctype == "Power"
        is_stat = ctype in ("Status", "Curse")

        if z == int(S.Zone.DRAW):
            draw_n += cnt
            if is_atk:
                d_atk += cnt
                d_dmg_sum += cnt * dmg_v
            if is_blk:
                d_blk += cnt
                d_blk_sum += cnt * blk_v
            if is_pwr:
                d_pwr += cnt
            if is_stat:
                d_stat += cnt
        else:
            disc_n += cnt
            if is_atk:
                c_atk += cnt
                c_dmg_sum += cnt * dmg_v
            if is_blk:
                c_blk += cnt
                c_blk_sum += cnt * blk_v
            if is_pwr:
                c_pwr += cnt
            if is_stat:
                c_stat += cnt

    k_next = 5
    p_blk = _scalar_hypergeom_p_ge1_reshuffle(draw_n, d_blk, disc_n, c_blk, k_next)
    p_atk = _scalar_hypergeom_p_ge1_reshuffle(draw_n, d_atk, disc_n, c_atk, k_next)
    p_stat = _scalar_hypergeom_p_ge1_reshuffle(draw_n, d_stat, disc_n, c_stat, k_next)
    p_pwr = _scalar_hypergeom_p_ge1_reshuffle(draw_n, d_pwr, disc_n, c_pwr, k_next)
    e_blk_val = _scalar_expected_next_draw(draw_n, d_blk_sum, disc_n, c_blk_sum, k_next)
    e_dmg_val = _scalar_expected_next_draw(draw_n, d_dmg_sum, disc_n, c_dmg_sum, k_next)

    return {
        "draw_n": draw_n,
        "discard_n": disc_n,
        "reshuffle_imminent": draw_n < k_next and (draw_n + disc_n) > 0,
        "next_draw_k": k_next,
        "p_ge1_block": round(float(p_blk), 3),
        "p_ge1_attack": round(float(p_atk), 3),
        "p_ge1_status": round(float(p_stat), 3),
        "p_ge1_power": round(float(p_pwr), 3),
        "e_block": round(float(e_blk_val), 1),
        "e_damage": round(float(e_dmg_val), 1),
        "draw_attacks": d_atk,
        "draw_blocks": d_blk,
        "draw_powers": d_pwr,
        "draw_statuses": d_stat,
    }


def _compute_deck_profile(frame: Frame, catalog: Any) -> dict[str, Any]:
    cards = _tbl(frame, int(S.Table.CARDS))
    acting = int(frame.gvals[int(S.G.ACTING_SEAT)])
    if acting < 0:
        acting = 0
    n_total = n_atk = n_blk = n_skl = n_pwr = n_cur = n_str = n_def = 0
    cost_sum = 0.0
    cost_cnt = 0
    copies: dict[int, int] = {}

    for i in range(len(cards)):
        if int(cards[i, int(S.CardCol.SEAT)]) != acting:
            continue
        if int(cards[i, int(S.CardCol.ZONE)]) != int(S.Zone.DECK):
            continue
        cnt = max(1, int(cards[i, int(S.CardCol.COUNT)]))
        cid = int(cards[i, int(S.CardCol.CARD_ID)])
        upg = int(cards[i, int(S.CardCol.UPGRADE_LEVEL)])
        copies[cid] = copies.get(cid, 0) + cnt
        n_total += cnt
        entry = _card_catalog_entry(catalog, cid, upg)
        ctype = str(entry.get("type", "")) if entry else ""
        if ctype == "Attack":
            n_atk += cnt
        elif ctype == "Skill":
            n_skl += cnt
        elif ctype == "Power":
            n_pwr += cnt
        elif ctype in ("Status", "Curse"):
            n_cur += cnt
        if entry and bool(entry.get("gains_block", False)):
            n_blk += cnt
        if entry and bool(entry.get("is_basic_strike_or_defend", False)):
            if ctype == "Attack":
                n_str += cnt
            else:
                n_def += cnt
        ec = int(cards[i, int(S.CardCol.ENERGY_COST)])
        if 0 <= ec <= 10:
            cost_sum += ec * cnt
            cost_cnt += cnt

    p_brick_no_blk = _scalar_hypergeom_p0(n_total, n_blk, 5) if n_total >= 5 else 0.0
    p_brick_no_atk = _scalar_hypergeom_p0(n_total, n_atk, 5) if n_total >= 5 else 0.0

    pub_run = getattr(frame, "pub_run", None)
    removals_used = int(pub_run[0, int(S.PubRunCol.REMOVALS_USED)]) if pub_run is not None and len(pub_run) > 0 else -1
    next_rem_price = int(pub_run[0, int(S.PubRunCol.NEXT_REMOVAL_PRICE)]) if pub_run is not None and len(pub_run) > 0 else -1
    weak_rem = int(pub_run[0, int(S.PubRunCol.ACT_WEAK_POOL_LEN)]) if pub_run is not None and len(pub_run) > 0 else -1

    return {
        "deck_size": n_total,
        "attacks": n_atk,
        "skills": n_skl,
        "powers": n_pwr,
        "blocks": n_blk,
        "curses_statuses": n_cur,
        "basic_strikes": n_str,
        "basic_defends": n_def,
        "avg_cost": round(cost_sum / max(1, cost_cnt), 2),
        "p_brick_no_block_5": round(float(p_brick_no_blk), 3),
        "p_brick_no_attack_5": round(float(p_brick_no_atk), 3),
        "removals_used": removals_used,
        "next_removal_price": next_rem_price,
        "weak_pool_remaining": weak_rem,
        "_copies": copies,
    }


def extract_tactical_facts(
    frame: Frame,
    vocab: Any,
    catalog: Any,
    removal_rule: Any = None,
) -> dict[str, Any]:
    """Extract ground-truth combat & macro facts directly from all 32 binary OBS tables."""
    g = frame.gvals
    seats = _tbl(frame, int(S.Table.SEATS))
    acting = int(g[int(S.G.ACTING_SEAT)])
    if acting < 0 or acting >= len(seats):
        acting = 0
    seat = seats[acting] if len(seats) > 0 else None

    char_name = _pretty_id(_vocab_name(vocab, "character", int(seat[int(S.SeatCol.CHARACTER_ID)]))) if seat is not None else ""
    boss_name = _pretty_id(_vocab_name(vocab, "encounter", int(g[int(S.G.BOSS_ENCOUNTER)])))
    boss2_name = _pretty_id(_vocab_name(vocab, "encounter", int(g[int(S.G.SECOND_BOSS_ENCOUNTER)])))
    dom_id = int(g[int(S.G.ACT_DOMINION)]) if len(g) > int(S.G.ACT_DOMINION) else 0
    dom_name = S.ActDominion(dom_id).name if 0 < dom_id <= int(S.ActDominion.UNKNOWN) else ""

    run_info = {
        "kind": S.Kind(int(frame.kind)).name if int(frame.kind) in S.Kind._value2member_map_ else str(int(frame.kind)),
        "character": char_name,
        "act": int(g[int(S.G.ACT_INDEX)]) + 1,
        "floor": int(g[int(S.G.TOTAL_FLOOR)]),
        "ascension": int(g[int(S.G.ASCENSION)]),
        "hp": int(seat[int(S.SeatCol.HP)]) if seat is not None else 0,
        "max_hp": int(seat[int(S.SeatCol.MAX_HP)]) if seat is not None else 0,
        "gold": int(seat[int(S.SeatCol.GOLD)]) if seat is not None else 0,
        "boss": boss_name,
        "second_boss": boss2_name,
        "dread_dominion": dom_name,
        "combats_won": int(g[int(S.G.COMBATS_WON)]),
        "elites_won": int(g[int(S.G.ELITES_WON)]),
    }

    deck_raw = _compute_deck_profile(frame, catalog)
    copies_map: dict[int, int] = deck_raw.pop("_copies", {})

    facts: dict[str, Any] = {
        "run": run_info,
        "deck": deck_raw,
    }

    # Route ahead summary (available both in and out of combat when HAS_MAP/ROUTE present)
    nodes = _tbl(frame, int(S.Table.MAP_NODES))
    route_tbl = getattr(frame, "route", None)
    route_by_node: dict[int, dict[str, int]] = {}
    if route_tbl is not None and len(route_tbl) > 0:
        for i in range(len(route_tbl)):
            nr = int(route_tbl[i, int(S.RouteCol.OWNER_ROW)])
            route_by_node[nr] = {
                "rows_to_boss": int(route_tbl[i, int(S.RouteCol.ROWS_TO_BOSS)]),
                "rest_dist": int(route_tbl[i, int(S.RouteCol.REST_DIST)]),
                "shop_dist": int(route_tbl[i, int(S.RouteCol.SHOP_DIST)]),
                "elites_to_rest": int(route_tbl[i, int(S.RouteCol.ELITES_TO_REST)]),
                "fights_to_rest": int(route_tbl[i, int(S.RouteCol.FIGHTS_TO_REST)]),
                "elites_to_boss": int(route_tbl[i, int(S.RouteCol.ELITES_TO_BOSS)]),
                "fights_to_boss": int(route_tbl[i, int(S.RouteCol.FIGHTS_TO_BOSS)]),
                "n_rest": int(route_tbl[i, int(S.RouteCol.N_REST)]),
                "n_shop": int(route_tbl[i, int(S.RouteCol.N_SHOP)]),
                "n_elite": int(route_tbl[i, int(S.RouteCol.N_ELITE)]),
                "n_unknown": int(route_tbl[i, int(S.RouteCol.N_UNKNOWN)]),
            }

    cur_node_row = -1
    for i in range(len(nodes)):
        if int(nodes[i, int(S.MapNodeCol.STATE)]) == int(S.MapNodeState.CURRENT):
            cur_node_row = i
            break
    if cur_node_row in route_by_node:
        facts["route_ahead"] = route_by_node[cur_node_row]
    elif route_by_node:
        # Fallback: first reachable node's route summary
        for i in range(len(nodes)):
            if int(nodes[i, int(S.MapNodeCol.STATE)]) == int(S.MapNodeState.REACHABLE) and i in route_by_node:
                facts["route_ahead"] = route_by_node[i]
                break

    # Combat ground-truth facts
    if bool(g[int(S.G.IN_COMBAT)]):
        turn_tbl = getattr(frame, "turn", None)
        t_row = None
        if turn_tbl is not None and len(turn_tbl) > 0:
            t_row = turn_tbl[0]
            for i in range(len(turn_tbl)):
                if int(turn_tbl[i, int(S.TurnCol.OWNER_ROW)]) == acting:
                    t_row = turn_tbl[i]
                    break

        t_flags = int(t_row[int(S.TurnCol.FLAGS)]) if t_row is not None else 0
        combat_info: dict[str, Any] = {
            "round": int(g[int(S.G.COMBAT_ROUND)]),
            "energy": int(seat[int(S.SeatCol.ENERGY)]) if seat is not None else 0,
            "max_energy": int(seat[int(S.SeatCol.MAX_ENERGY)]) if seat is not None else 0,
            "block": int(seat[int(S.SeatCol.BLOCK)]) if seat is not None else 0,
            "stars": int(seat[int(S.SeatCol.STARS)]) if seat is not None else 0,
            "hand_n": int(seat[int(S.SeatCol.HAND_COUNT)]) if seat is not None else 0,
            "draw_n": int(seat[int(S.SeatCol.DRAW_COUNT)]) if seat is not None else 0,
            "discard_n": int(seat[int(S.SeatCol.DISCARD_COUNT)]) if seat is not None else 0,
            "exhaust_n": int(seat[int(S.SeatCol.EXHAUST_COUNT)]) if seat is not None else 0,
            "incoming": int(t_row[int(S.TurnCol.INCOMING)]) if t_row is not None else 0,
            "hp_loss_now": int(t_row[int(S.TurnCol.HP_LOSS_NOW)]) if t_row is not None else 0,
            "block_reachable": int(t_row[int(S.TurnCol.BLOCK_REACHABLE)]) if t_row is not None else 0,
            "hp_loss_min": int(t_row[int(S.TurnCol.HP_LOSS_MIN)]) if t_row is not None else 0,
            "lethal_now": bool(t_flags & int(S.TurnFlag.LETHAL_NOW)),
            "lethal_unavoidable": bool(t_flags & int(S.TurnFlag.LETHAL_UNAVOIDABLE)),
        }
        if seat is not None:
            stars = int(seat[int(S.SeatCol.STARS)])
            if stars > 0:
                combat_info["stars"] = stars
            arrow_slots = int(seat[int(S.SeatCol.ARROW_SLOTS)])
            arrows_avail = int(seat[int(S.SeatCol.ARROWS_AVAILABLE)])
            if arrow_slots > 0 or arrows_avail > 0:
                combat_info["arrows_avail"] = arrows_avail
                combat_info["arrow_slots"] = arrow_slots
            melody_bits = int(seat[int(S.SeatCol.MELODY_BITS)])
            if melody_bits > 0:
                combat_info["melody_bits"] = melody_bits
            orb_cap = int(seat[int(S.SeatCol.ORB_CAPACITY)])
            if orb_cap > 0:
                combat_info["orb_capacity"] = orb_cap
                orbs_tbl = _tbl(frame, int(S.Table.ORBS))
                combat_info["orb_count"] = (
                    int((orbs_tbl[:, int(S.OrbCol.SEAT)] == acting).sum()) if len(orbs_tbl) > 0 else 0
                )

        # Foe table + FoeCalc6
        creatures = _tbl(frame, int(S.Table.CREATURES))
        foe_tbl = getattr(frame, "foe", None)
        foe_map: dict[int, np.ndarray] = {}
        if foe_tbl is not None and len(foe_tbl) > 0:
            for i in range(len(foe_tbl)):
                foe_map[int(foe_tbl[i, int(S.FoeCol.OWNER_ROW)])] = foe_tbl[i]

        fc6_tbl = getattr(frame, "foe_calc6", None)
        fc6_map: dict[int, np.ndarray] = {}
        if fc6_tbl is not None and len(fc6_tbl) > 0:
            for i in range(len(fc6_tbl)):
                fc6_map[int(fc6_tbl[i, int(S.FoeCalc6Col.OWNER_ROW)])] = fc6_tbl[i]

        foes: list[dict[str, Any]] = []
        foe_names: dict[int, str] = {}
        for i in range(len(creatures)):
            if int(creatures[i, int(S.CreatureCol.KIND)]) != int(S.CreatureKind.ENEMY):
                continue
            if int(creatures[i, int(S.CreatureCol.ALIVE)]) == 0:
                continue
            mid = int(creatures[i, int(S.CreatureCol.MODEL_ID)])
            fname = _pretty_id(_vocab_name(vocab, "monster", mid)) or f"Enemy#{i}"
            foe_names[i] = fname
            f_entry: dict[str, Any] = {
                "row": i,
                "name": fname,
                "hp": int(creatures[i, int(S.CreatureCol.HP)]),
                "max_hp": int(creatures[i, int(S.CreatureCol.MAX_HP)]),
                "block": int(creatures[i, int(S.CreatureCol.BLOCK)]),
                "poison_next": int(creatures[i, int(S.CreatureCol.POISON_NEXT_TURN)]),
            }
            fr = foe_map.get(i)
            if fr is not None:
                ff = int(fr[int(S.FoeCol.FLAGS)])
                f_entry["to_kill"] = int(fr[int(S.FoeCol.TO_KILL)])
                f_entry["dmg_reachable"] = int(fr[int(S.FoeCol.DMG_REACHABLE)])
                f_entry["incoming_from"] = int(fr[int(S.FoeCol.INCOMING_FROM)])
                f_entry["killable"] = bool(ff & int(S.FoeFlag.KILL))
                f_entry["guarded"] = bool(ff & int(S.FoeFlag.GUARDED))
            c6 = fc6_map.get(i)
            if c6 is not None:
                c6f = int(c6[int(S.FoeCalc6Col.FLAGS)])
                if c6f & int(S.FoeCalc6Flag.CAN_KNOCKOUT_PHASE):
                    f_entry["can_knockout_phase"] = True
                if int(c6[int(S.FoeCalc6Col.ARTIFACT_AMT)]) > 0:
                    f_entry["artifact"] = int(c6[int(S.FoeCalc6Col.ARTIFACT_AMT)])
                if c6f & int(S.FoeCalc6Flag.DOOM_LETHAL_WITH_HAND):
                    f_entry["doom_lethal"] = True
                if c6f & int(S.FoeCalc6Flag.NEMESIS_NEXT_TURN_INTANGIBLE):
                    f_entry["next_turn_intangible"] = True
                if c6f & int(S.FoeCalc6Flag.CAN_TRIGGER_STUN_THIS_TURN):
                    f_entry["can_stun"] = True
            foes.append(f_entry)
        combat_info["foes"] = foes

        # Next-turn forecast (FORECAST table, AHEAD == 1 or 2)
        fc_tbl = getattr(frame, "forecast", None)
        forecasts: list[dict[str, Any]] = []
        if fc_tbl is not None and len(fc_tbl) > 0:
            for i in range(len(fc_tbl)):
                ahead = int(fc_tbl[i, int(S.ForecastCol.AHEAD)])
                if ahead <= 0 or ahead > 2:
                    continue
                orow = int(fc_tbl[i, int(S.ForecastCol.OWNER_ROW)])
                if orow not in foe_names:
                    continue
                dmg_col = int(S.ForecastCol.DMG_SEAT0) + (acting if 0 <= acting < 4 else 0)
                dmg = int(fc_tbl[i, dmg_col])
                hits = max(1, int(fc_tbl[i, int(S.ForecastCol.HITS)]))
                total_dmg = dmg * hits if dmg > 0 else 0
                prob_raw = int(fc_tbl[i, int(S.ForecastCol.PROB)])
                prob = min(1.0, max(0.0, prob_raw / 10000.0)) if prob_raw > 100 else (prob_raw / 100.0 if prob_raw > 0 else 1.0)
                itype = _vocab_name(vocab, "enum:IntentType", int(fc_tbl[i, int(S.ForecastCol.INTENT_TYPE)]))
                if total_dmg > 0 or prob >= 0.25:
                    forecasts.append({
                        "ahead": ahead,
                        "foe": foe_names[orow],
                        "intent": itype or "Action",
                        "dmg": total_dmg,
                        "hits": hits if total_dmg > 0 else 0,
                        "prob": round(prob, 2),
                    })
            forecasts.sort(key=lambda x: (x["ahead"], -x["dmg"] * x["prob"], -x["prob"]))
        combat_info["forecast_next"] = forecasts[:6]

        # Potion Calc5 truth
        pot_tbl = _tbl(frame, int(S.Table.POTIONS))
        pc_tbl = getattr(frame, "pot_calc", None)
        pc_map: dict[int, np.ndarray] = {}
        if pc_tbl is not None and len(pc_tbl) > 0:
            for i in range(len(pc_tbl)):
                pc_map[int(pc_tbl[i, int(S.PotCalcCol.OWNER_POTION_ROW)])] = pc_tbl[i]
        potions_info: list[dict[str, Any]] = []
        for i in range(len(pot_tbl)):
            if int(pot_tbl[i, int(S.PotionCol.ZONE)]) != int(S.ItemZone.OWNED):
                continue
            pid = int(pot_tbl[i, int(S.PotionCol.POTION_ID)])
            pname = _pretty_id(_vocab_name(vocab, "potion", pid))
            pinfo: dict[str, Any] = {
                "row": i,
                "name": pname,
                "usable": bool(int(pot_tbl[i, int(S.PotionCol.FLAGS)]) & int(S.PotionFlag.USABLE)),
            }
            pr = pc_map.get(i)
            if pr is not None:
                pf = int(pr[int(S.PotCalcCol.FLAGS)])
                pinfo["saves_lethal"] = bool(pf & int(S.PotCalcFlag.SAVES_LETHAL))
                pinfo["kills_attacker"] = bool(pf & int(S.PotCalcFlag.KILLS_ATTACKER))
                pinfo["kills_all_foes"] = bool(pf & int(S.PotCalcFlag.KILLS_ALL_FOES))
                pinfo["hp_loss_min_with_pot"] = int(pr[int(S.PotCalcCol.HP_LOSS_MIN_WITH_POT)])
                pinfo["block_gain"] = int(pr[int(S.PotCalcCol.BLOCK_GAIN)])
                pinfo["dmg_single"] = int(pr[int(S.PotCalcCol.DMG_SINGLE)])
                pinfo["heal_gain"] = int(pr[int(S.PotCalcCol.HEAL_GAIN)])
            potions_info.append(pinfo)
        combat_info["potions"] = potions_info

        # Calc6 Turn highlights (Orbs, Osty, Surrounded, Chains of Binding)
        tc6 = getattr(frame, "turn_calc6", None)
        c6_notes: list[str] = []
        if tc6 is not None and len(tc6) > 0:
            tc6_f = int(tc6[0, int(S.TurnCalc6Col.FLAGS)])
            if tc6_f & int(S.TurnCalc6Flag.ORB_DARK_LETHAL_NOW):
                c6_notes.append("orb_dark_lethal")
            if tc6_f & int(S.TurnCalc6Flag.ORB_FROST_SAVES_LETHAL):
                c6_notes.append("orb_frost_saves_lethal")
            if tc6_f & int(S.TurnCalc6Flag.ORB_EVOKE_KILLS_ANY_FOE):
                c6_notes.append("orb_evoke_kills_foe")
            if tc6_f & int(S.TurnCalc6Flag.SUMMON_SAVES_LETHAL):
                c6_notes.append("osty_saves_lethal")
            if tc6_f & int(S.TurnCalc6Flag.UNPOWERED_BYPASSES_OSTY):
                c6_notes.append("unpowered_bypasses_osty")
            if tc6_f & int(S.TurnCalc6Flag.FACE_FLIP_REDUCES_DAMAGE):
                c6_notes.append("face_flip_reduces_dmg")
            if tc6_f & int(S.TurnCalc6Flag.HAS_CHAINS_OF_BINDING):
                c6_notes.append("chains_of_binding")
        combat_info["calc6_flags"] = c6_notes

        pf_sum = _compute_pile_forecast_summary(frame, vocab, catalog)
        if pf_sum is not None:
            combat_info["pile_forecast"] = pf_sum

        facts["combat"] = combat_info

    # Screen-specific macro facts
    kind = int(frame.kind)
    acts = _tbl(frame, int(S.Table.ACTIONS))
    cards = _tbl(frame, int(S.Table.CARDS))
    opts = _tbl(frame, int(S.Table.OPTIONS))

    if kind == int(S.Kind.MAP):
        pmo = getattr(frame, "pub_map_node_odds", None)
        odds_by_node: dict[int, dict[str, int]] = {}
        if pmo is not None and len(pmo) > 0:
            for i in range(len(pmo)):
                nr = int(pmo[i, int(S.PubMapNodeOddsCol.OWNER_MAP_NODE_ROW)])
                odds_by_node[nr] = {
                    "monster": int(pmo[i, int(S.PubMapNodeOddsCol.PROB_MONSTER)]),
                    "elite": int(pmo[i, int(S.PubMapNodeOddsCol.PROB_ELITE)]),
                    "shop": int(pmo[i, int(S.PubMapNodeOddsCol.PROB_SHOP)]),
                    "event": int(pmo[i, int(S.PubMapNodeOddsCol.PROB_EVENT)]),
                }
        map_cands: list[dict[str, Any]] = []
        for ai in range(len(acts)):
            if int(acts[ai, int(S.ActionCol.VERB)]) != int(S.Verb.TRAVEL):
                continue
            nrow = int(acts[ai, int(S.ActionCol.SRC_ROW)])
            if 0 <= nrow < len(nodes):
                pt = _vocab_name(vocab, "enum:MapPointType", int(nodes[nrow, int(S.MapNodeCol.POINT_TYPE)]))
                cand: dict[str, Any] = {
                    "action_row": ai,
                    "node_row": nrow,
                    "point_type": pt,
                    "row": int(nodes[nrow, int(S.MapNodeCol.ROW)]),
                    "col": int(nodes[nrow, int(S.MapNodeCol.COL)]),
                }
                if nrow in route_by_node:
                    cand["route"] = route_by_node[nrow]
                if nrow in odds_by_node:
                    cand["unknown_odds"] = odds_by_node[nrow]
                map_cands.append(cand)
        facts["map_candidates"] = map_cands

    elif kind in (int(S.Kind.CARD_REWARD), int(S.Kind.SHOP), int(S.Kind.CARD_SELECT)):
        offers: list[dict[str, Any]] = []
        rating_map = getattr(removal_rule, "ratings", None) if removal_rule is not None else None
        for ai in range(len(acts)):
            v = int(acts[ai, int(S.ActionCol.VERB)])
            stbl = int(acts[ai, int(S.ActionCol.SRC_TABLE)])
            srow = int(acts[ai, int(S.ActionCol.SRC_ROW)])
            crow = -1
            price = 0
            if v in (int(S.Verb.PICK_OFFER_CARD), int(S.Verb.SELECT_CARD)) and stbl == int(S.Table.CARDS):
                crow = srow
            elif v == int(S.Verb.CHOOSE_OPTION) and stbl == int(S.Table.OPTIONS) and 0 <= srow < len(opts):
                price = int(opts[srow, int(S.OptionCol.PRICE)])
                if int(opts[srow, int(S.OptionCol.REF_TABLE)]) == int(S.Table.CARDS):
                    crow = int(opts[srow, int(S.OptionCol.REF_ROW)])
            if 0 <= crow < len(cards):
                cid = int(cards[crow, int(S.CardCol.CARD_ID)])
                upg = int(cards[crow, int(S.CardCol.UPGRADE_LEVEL)])
                e0 = _card_catalog_entry(catalog, cid, upg)
                e1 = _card_catalog_entry(catalog, cid, upg + 1)
                rem_r = float(rating_map[cid]) if isinstance(rating_map, dict) and cid in rating_map else None
                item: dict[str, Any] = {
                    "action_row": ai,
                    "card_row": crow,
                    "card_id": cid,
                    "name": _pretty_id(_vocab_name(vocab, "card", cid)),
                    "type": str(e0.get("type", "")) if e0 else "",
                    "rarity": str(e0.get("rarity", "")) if e0 else "",
                    "cost": int(cards[crow, int(S.CardCol.ENERGY_COST)]),
                    "upgraded": upg,
                    "copies_owned": copies_map.get(cid, 0),
                }
                if price > 0:
                    item["price"] = price
                if rem_r is not None:
                    item["removal_rating"] = round(rem_r, 3)
                if e0 and e1 and upg == 0:
                    c0 = int(e0.get("energy_cost", 0))
                    c1 = int(e1.get("energy_cost", 0))
                    if c1 < c0:
                        item["upgrade_cost_drop"] = c0 - c1
                offers.append(item)
        facts["offers"] = offers[:12]

    elif kind == int(S.Kind.REST):
        hp = run_info["hp"]
        max_hp = max(1, run_info["max_hp"])
        heal_amt = int(round(max_hp * 0.30))
        for i in range(len(opts)):
            if int(opts[i, int(S.OptionCol.KIND)]) == int(S.OptionKind.REST_OPTION):
                kname = _vocab_name(vocab, "rest_option", int(opts[i, int(S.OptionCol.KEY_ID)])).upper()
                amt = int(opts[i, int(S.OptionCol.AMOUNT)])
                if ("HEAL" in kname or "REST" in kname) and amt > 0:
                    heal_amt = amt
                    break
        eff_heal = min(heal_amt, max(0, max_hp - hp))
        facts["rest"] = {
            "heal_amount": heal_amt,
            "effective_heal": eff_heal,
            "overheal": max(0, heal_amt - eff_heal),
            "post_heal_hp": hp + eff_heal,
            "post_heal_pct": round((hp + eff_heal) / max_hp, 3),
        }

    elif kind == int(S.Kind.EVENT):
        lethal_rows: list[int] = []
        for ai in range(len(acts)):
            if int(acts[ai, int(S.ActionCol.VERB)]) != int(S.Verb.CHOOSE_OPTION):
                continue
            srow = int(acts[ai, int(S.ActionCol.SRC_ROW)])
            if 0 <= srow < len(opts) and (int(opts[srow, int(S.OptionCol.FLAGS)]) & int(S.OptionFlag.LETHAL)):
                lethal_rows.append(ai)
        if lethal_rows:
            facts["event_lethal_rows"] = lethal_rows

    return facts


# ---------------------------------------------------------------------------
# 4. Cross-Step Human-Choice Review (Realized ΔP(Win), ΔV, Δq10, Move Grade)
# ---------------------------------------------------------------------------


@dataclass
class PrevEvalSnapshot:
    episode_id: int
    step_id: int
    kind: int
    floor: int
    turn: int
    in_combat: bool
    pwin: float
    value: float
    q10: float
    p_collapse: float
    hp_pred: float | None
    floors_pred: float
    top_row: int
    top_prob: float
    top_logit: float
    top_equiv_key: tuple[Any, ...] = ()
    action_probs: dict[int, float] = field(default_factory=dict)
    action_logits: dict[int, float] = field(default_factory=dict)
    action_ranks: dict[int, int] = field(default_factory=dict)
    action_equiv_keys: dict[int, tuple[Any, ...]] = field(default_factory=dict)
    action_verbs: dict[int, int] = field(default_factory=dict)
    action_is_draw: dict[int, bool] = field(default_factory=dict)


def build_prev_eval_snapshot(
    frame: Frame,
    resp: Mapping[str, Any],
    catalog: Any,
) -> PrevEvalSnapshot:
    acts = _tbl(frame, int(S.Table.ACTIONS))
    cards = _tbl(frame, int(S.Table.CARDS))
    vd = resp.get("val_dist") or {}
    actions = resp.get("actions") or []
    legal_sorted = [a for a in actions if not a.get("banned")]

    # Merge semantically equivalent copies (e.g. two identical Defends in hand) so choosing
    # Copy #2 grades cleanly as 'top' with merged probability & exact branch log-odds.
    branches: dict[tuple[Any, ...], dict[str, Any]] = {}
    branch_list: list[dict[str, Any]] = []
    equiv_map: dict[int, tuple[Any, ...]] = {}
    for item in legal_sorted:
        r = int(item["row"])
        pr = float(item["prob"])
        lg = float(item["logit"])
        ek = _action_equiv_key(frame, r)
        equiv_map[r] = ek
        br = branches.get(ek)
        if br is None:
            br = {"ek": ek, "row": r, "prob": pr, "best_logit": lg, "logits": [lg], "rows": [r]}
            branches[ek] = br
            branch_list.append(br)
        else:
            br["prob"] += pr
            br["logits"].append(lg)
            br["rows"].append(r)
            if lg > br["best_logit"]:
                br["best_logit"] = lg
                br["row"] = r

    for br in branch_list:
        br["lse_logit"] = _branch_logsumexp(br["logits"])
    branch_list.sort(key=lambda b: (-b["prob"], -b["lse_logit"]))

    probs_map: dict[int, float] = {}
    logits_map: dict[int, float] = {}
    ranks_map: dict[int, int] = {}
    for rank_i, br in enumerate(branch_list, start=1):
        for r in br["rows"]:
            probs_map[r] = float(br["prob"])
            logits_map[r] = float(br["lse_logit"])
            ranks_map[r] = rank_i

    top_br = branch_list[0] if branch_list else {"row": -1, "prob": 0.0, "lse_logit": 0.0, "ek": ()}

    verbs_map: dict[int, int] = {}
    draw_map: dict[int, bool] = {}

    for r in range(len(acts)):
        verb = int(acts[r, int(S.ActionCol.VERB)])
        verbs_map[r] = verb
        is_draw = False
        if verb == int(S.Verb.PLAY_CARD):
            stbl = int(acts[r, int(S.ActionCol.SRC_TABLE)])
            srow = int(acts[r, int(S.ActionCol.SRC_ROW)])
            if stbl == int(S.Table.CARDS) and 0 <= srow < len(cards):
                cid = int(cards[srow, int(S.CardCol.CARD_ID)])
                upg = int(cards[srow, int(S.CardCol.UPGRADE_LEVEL)])
                is_draw = _card_is_draw_or_energy(catalog, cid, upg)
        draw_map[r] = is_draw

    return PrevEvalSnapshot(
        episode_id=int(frame.episode_id),
        step_id=int(frame.step_id),
        kind=int(frame.kind),
        floor=int(frame.gvals[int(S.G.TOTAL_FLOOR)]),
        turn=int(frame.gvals[int(S.G.COMBAT_ROUND)]) if bool(frame.gvals[int(S.G.IN_COMBAT)]) else 0,
        in_combat=bool(frame.gvals[int(S.G.IN_COMBAT)]),
        pwin=float(resp.get("pwin", 0.5)),
        value=float(resp.get("value", 0.0)),
        q10=float(vd.get("q10", resp.get("value", 0.0))),
        p_collapse=float(vd.get("p_collapse", 0.0)),
        hp_pred=resp.get("hp_pred"),
        floors_pred=float(resp.get("floors_pred", 0.0)),
        top_row=int(top_br["row"]),
        top_prob=float(top_br["prob"]),
        top_logit=float(top_br["lse_logit"]),
        top_equiv_key=tuple(top_br["ek"]),
        action_probs=probs_map,
        action_logits=logits_map,
        action_ranks=ranks_map,
        action_equiv_keys=equiv_map,
        action_verbs=verbs_map,
        action_is_draw=draw_map,
    )


def compute_step_review(
    prev: PrevEvalSnapshot | None,
    cur_frame: Frame,
    cur_resp: Mapping[str, Any],
    prev_action: int,
    *,
    force_stochastic: bool = False,
) -> dict[str, Any] | None:
    """Grade the human player's previous move against SpireNet's distribution and realized EV shift."""
    if prev is None or prev_action < 0 or prev.top_row < 0:
        return None
    if int(cur_frame.episode_id) != prev.episode_id:
        return None
    if int(cur_frame.gvals[int(S.G.TOTAL_FLOOR)]) < prev.floor:
        return None
    if prev_action not in prev.action_probs:
        return None

    cur_pwin = float(cur_resp.get("pwin", prev.pwin))
    cur_value = float(cur_resp.get("value", prev.value))
    cur_vd = cur_resp.get("val_dist") or {}
    cur_q10 = float(cur_vd.get("q10", cur_value))
    cur_pcol = float(cur_vd.get("p_collapse", 0.0))
    cur_hp = cur_resp.get("hp_pred")
    cur_in_combat = bool(cur_frame.gvals[int(S.G.IN_COMBAT)])

    h_ek = prev.action_equiv_keys.get(prev_action)
    agreed = (prev_action == prev.top_row) or (bool(prev.top_equiv_key) and h_ek == prev.top_equiv_key)
    h_prob = float(prev.action_probs.get(prev_action, 0.0))
    h_logit = float(prev.action_logits.get(prev_action, prev.top_logit))
    h_delta_logit = 0.0 if agreed else (h_logit - prev.top_logit)
    h_rank = 1 if agreed else int(prev.action_ranks.get(prev_action, 99))

    d_pwin = cur_pwin - prev.pwin
    d_val = cur_value - prev.value
    d_q10 = cur_q10 - prev.q10
    d_pcol = cur_pcol - prev.p_collapse
    same_combat = prev.in_combat and cur_in_combat and int(cur_frame.gvals[int(S.G.TOTAL_FLOOR)]) == prev.floor
    d_hp = (
        round(float(cur_hp) - float(prev.hp_pred), 4)
        if same_combat and prev.hp_pred is not None and cur_hp is not None
        else None
    )

    verb = prev.action_verbs.get(prev_action, 0)
    cur_kind = int(cur_frame.kind)
    cur_turn = int(cur_frame.gvals[int(S.G.COMBAT_ROUND)]) if cur_in_combat else 0
    _rng_reveal_kinds = (
        int(S.Kind.CARD_REWARD),
        int(S.Kind.REWARD),
        int(S.Kind.EVENT),
        int(S.Kind.SHOP),
        int(S.Kind.TREASURE),
        int(S.Kind.BUNDLE),
        int(S.Kind.CRYSTAL),
    )
    stochastic = (
        force_stochastic
        or verb in (int(S.Verb.END_TURN), int(S.Verb.CRYSTAL_CLICK), int(S.Verb.USE_POTION))
        or (verb == int(S.Verb.PLAY_CARD) and prev.action_is_draw.get(prev_action, False))
        or (prev.in_combat != cur_in_combat)
        or (same_combat and cur_turn > prev.turn)
        or (verb == int(S.Verb.TRAVEL) and (cur_in_combat or cur_kind in _rng_reveal_kinds))
        or (cur_kind != prev.kind and cur_kind in _rng_reveal_kinds)
        or (prev.kind == int(S.Kind.EVENT))
    )

    if agreed:
        grade = "top"
    elif h_delta_logit >= -0.35 and (stochastic or d_pwin >= -0.012):
        grade = "book"
    elif h_delta_logit <= -2.2 or (not stochastic and d_pwin <= -0.045):
        grade = "blunder"
    elif h_delta_logit <= -1.1 or (not stochastic and d_pwin <= -0.022):
        grade = "mistake"
    else:
        grade = "inaccuracy"

    is_key_div = (not agreed) and (
        grade in ("mistake", "blunder") or h_delta_logit <= -0.90 or (not stochastic and d_pwin <= -0.02)
    )

    return {
        "prev_kind": S.Kind(prev.kind).name if prev.kind in S.Kind._value2member_map_ else str(prev.kind),
        "prev_floor": prev.floor,
        "prev_turn": prev.turn,
        "prev_action": prev_action,
        "prev_top_row": prev.top_row,
        "agreed": agreed,
        "human_rank": h_rank,
        "human_prob": round(h_prob, 4),
        "human_delta_logit": round(h_delta_logit, 3),
        "top_prob": round(prev.top_prob, 4),
        "prev_pwin": round(prev.pwin, 4),
        "cur_pwin": round(cur_pwin, 4),
        "delta_pwin": round(d_pwin, 4),
        "prev_value": round(prev.value, 4),
        "cur_value": round(cur_value, 4),
        "delta_value": round(d_val, 4),
        "delta_q10": round(d_q10, 4),
        "delta_p_collapse": round(d_pcol, 4),
        "delta_hp_pred": d_hp,
        "stochastic_transition": stochastic,
        "grade": grade,
        "is_key_divergence": is_key_div,
    }


# ---------------------------------------------------------------------------
# 5. Binary OBS Frame Repacker (for Counterfactuals & Causal Occlusion)
# ---------------------------------------------------------------------------


def _rebuild_vars_csr(tables: list[np.ndarray]) -> None:
    """Sort VARS canonically and rebuild VAR_OFF/VAR_CNT CSR pointers on all owner tables."""
    t_cards = int(S.Table.CARDS)
    t_powers = int(S.Table.POWERS)
    t_relics = int(S.Table.RELICS)
    t_potions = int(S.Table.POTIONS)
    t_options = int(S.Table.OPTIONS)
    vars_arr = tables[int(S.Table.VARS)]

    owner_specs = (
        (t_cards, tables[t_cards], int(S.CardCol.VAR_OFF), int(S.CardCol.VAR_CNT)),
        (t_powers, tables[t_powers], int(S.PowerCol.VAR_OFF), int(S.PowerCol.VAR_CNT)),
        (t_relics, tables[t_relics], int(S.RelicCol.VAR_OFF), int(S.RelicCol.VAR_CNT)),
        (t_potions, tables[t_potions], int(S.PotionCol.VAR_OFF), int(S.PotionCol.VAR_CNT)),
        (t_options, tables[t_options], int(S.OptionCol.VAR_OFF), int(S.OptionCol.VAR_CNT)),
    )
    owner_lookup = {tid: (arr, off_c, cnt_c) for tid, arr, off_c, cnt_c in owner_specs}
    for _, arr, off_c, cnt_c in owner_specs:
        if len(arr) > 0:
            arr[:, off_c] = -1
            arr[:, cnt_c] = 0

    if len(vars_arr) == 0:
        return

    # Filter out orphan vars whose owner row no longer exists
    keep_mask = np.zeros(len(vars_arr), dtype=bool)
    for i in range(len(vars_arr)):
        ot = int(vars_arr[i, int(S.VarCol.OWNER_TABLE)])
        orow = int(vars_arr[i, int(S.VarCol.OWNER_ROW)])
        spec = owner_lookup.get(ot)
        if spec is not None and 0 <= orow < len(spec[0]):
            keep_mask[i] = True
    vars_arr = vars_arr[keep_mask]
    if len(vars_arr) > 0:
        order = np.lexsort((
            vars_arr[:, int(S.VarCol.VAR_ID)],
            vars_arr[:, int(S.VarCol.TARGET_ROW)],
            vars_arr[:, int(S.VarCol.OWNER_ROW)],
            vars_arr[:, int(S.VarCol.OWNER_TABLE)],
        ))
        vars_arr = np.ascontiguousarray(vars_arr[order], dtype=np.int32)
    else:
        vars_arr = np.zeros((0, int(S.N_COLS[int(S.Table.VARS)])), dtype=np.int32)
    tables[int(S.Table.VARS)] = vars_arr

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
        spec = owner_lookup.get(ot)
        if spec is not None:
            arr, off_c, cnt_c = spec
            if 0 <= orow < len(arr):
                arr[orow, off_c] = i
                arr[orow, cnt_c] = j - i
        i = j


def _rebuild_creature_csr(tables: list[np.ndarray]) -> None:
    """Rebuild POWER_OFF/CNT and INTENT_OFF/CNT on CREATURES after modifying POWERS/INTENTS."""
    creatures = tables[int(S.Table.CREATURES)]
    if len(creatures) == 0:
        return
    creatures[:, int(S.CreatureCol.POWER_OFF)] = -1
    creatures[:, int(S.CreatureCol.POWER_CNT)] = 0
    powers = tables[int(S.Table.POWERS)]
    if len(powers) > 0:
        i = 0
        while i < len(powers):
            orow = int(powers[i, int(S.PowerCol.OWNER_ROW)])
            j = i + 1
            while j < len(powers) and int(powers[j, int(S.PowerCol.OWNER_ROW)]) == orow:
                j += 1
            if 0 <= orow < len(creatures):
                creatures[orow, int(S.CreatureCol.POWER_OFF)] = i
                creatures[orow, int(S.CreatureCol.POWER_CNT)] = j - i
            i = j

    creatures[:, int(S.CreatureCol.INTENT_OFF)] = -1
    creatures[:, int(S.CreatureCol.INTENT_CNT)] = 0
    intents = tables[int(S.Table.INTENTS)]
    if len(intents) > 0:
        i = 0
        while i < len(intents):
            orow = int(intents[i, int(S.IntentCol.OWNER_ROW)])
            j = i + 1
            while j < len(intents) and int(intents[j, int(S.IntentCol.OWNER_ROW)]) == orow:
                j += 1
            if 0 <= orow < len(creatures):
                creatures[orow, int(S.CreatureCol.INTENT_OFF)] = i
                creatures[orow, int(S.CreatureCol.INTENT_CNT)] = j - i
            i = j


def repack_frame(
    base_frame: Frame,
    *,
    gvals: np.ndarray | None = None,
    tables: list[np.ndarray] | None = None,
    drop_ext_tids: set[int] | frozenset[int] = frozenset(),
    replace_ext: Mapping[int, np.ndarray] | None = None,
    card_row_map: dict[int, int] | None = None,
    relic_row_map: dict[int, int] | None = None,
    potion_row_map: dict[int, int] | None = None,
) -> Frame:
    """Pack a schema-valid binary OBS Frame from cloned/mutated v1 tables & extension trailers."""
    g_out = np.array(base_frame.gvals if gvals is None else gvals, dtype="<i4", copy=True)
    if tables is None:
        t_out = [_tbl(base_frame, tid).copy() for tid in range(int(S.N_TABLES))]
    else:
        t_out = [np.ascontiguousarray(t, dtype="<i4") for t in tables]

    # Remap VARS.OWNER_ROW centrally whenever CARDS/RELICS/POTIONS rows were compacted
    if card_row_map is not None or relic_row_map is not None or potion_row_map is not None:
        vars_arr = t_out[int(S.Table.VARS)]
        if len(vars_arr) > 0:
            t_c = int(S.Table.CARDS)
            t_r = int(S.Table.RELICS)
            t_p = int(S.Table.POTIONS)
            kept_v = []
            for vi in range(len(vars_arr)):
                ot = int(vars_arr[vi, int(S.VarCol.OWNER_TABLE)])
                orow = int(vars_arr[vi, int(S.VarCol.OWNER_ROW)])
                if ot == t_c and card_row_map is not None:
                    if orow in card_row_map:
                        vr = vars_arr[vi].copy()
                        vr[int(S.VarCol.OWNER_ROW)] = card_row_map[orow]
                        kept_v.append(vr)
                elif ot == t_r and relic_row_map is not None:
                    if orow in relic_row_map:
                        vr = vars_arr[vi].copy()
                        vr[int(S.VarCol.OWNER_ROW)] = relic_row_map[orow]
                        kept_v.append(vr)
                elif ot == t_p and potion_row_map is not None:
                    if orow in potion_row_map:
                        vr = vars_arr[vi].copy()
                        vr[int(S.VarCol.OWNER_ROW)] = potion_row_map[orow]
                        kept_v.append(vr)
                else:
                    kept_v.append(vars_arr[vi].copy())
            t_out[int(S.Table.VARS)] = (
                np.stack(kept_v, axis=0).astype("<i4", copy=False)
                if kept_v
                else np.zeros((0, int(S.N_COLS[int(S.Table.VARS)])), dtype="<i4")
            )

    _rebuild_vars_csr(t_out)
    _rebuild_creature_csr(t_out)

    n_v1 = int(S.N_TABLES)
    data_off = int(S.DATA_OFFSET)
    word = int(S.WORD)
    dir_stride = int(S.DIR_STRIDE)

    v1_bytes: list[bytes] = []
    dir_arr = np.zeros((n_v1, dir_stride), dtype="<i4")
    cur_off = data_off
    for tid in range(n_v1):
        arr = np.ascontiguousarray(t_out[tid], dtype="<i4")
        raw_b = arr.tobytes()
        h32 = _fnv1a32_bytes(raw_b)
        dir_arr[tid, 0] = tid
        dir_arr[tid, 1] = arr.shape[0]
        dir_arr[tid, 2] = int(S.N_COLS[tid])
        dir_arr[tid, 3] = cur_off
        dir_arr[tid, 4] = _i32(h32)
        v1_bytes.append(raw_b)
        cur_off += len(raw_b)

    new_x0 = cur_off
    orig_hdr = np.array(base_frame.header, dtype="<i4", copy=True)
    n_tab_total = int(orig_hdr[int(S.H.N_TABLES)])
    trailer_bytes = bytearray()

    if n_tab_total > n_v1 and hasattr(base_frame, "payload"):
        old_x0 = data_off + sum(
            int(r) * int(c) * word for r, c in zip(base_frame.rows, S.N_COLS) if int(r) > 0
        )
        raw_payload = bytes(base_frame.payload)
        pos = old_x0
        dir_sz = dir_stride * word

        sr_tid = int(S.STRUCT_REF_TABLE)
        pcm_tid = int(S.PUB_CARD_META_TABLE)
        pcre_tid = int(S.PUB_CARD_ROW_EXTRA_TABLE)
        potc_tid = int(S.POT_CALC_TABLE)
        cxc_tid = int(S.CARD_X_CALC_TABLE)

        t_cards = int(S.Table.CARDS)
        t_relics = int(S.Table.RELICS)
        t_potions = int(S.Table.POTIONS)
        n_cards_new = len(t_out[t_cards])
        n_relics_new = len(t_out[t_relics])
        n_potions_new = len(t_out[t_potions])

        while pos + dir_sz <= len(raw_payload):
            tid, nr, nc, off, h_i32 = struct.unpack_from("<5i", raw_payload, pos)
            data_len = max(0, nr) * max(0, nc) * word
            new_off = new_x0 + len(trailer_bytes) + dir_sz

            if replace_ext is not None and tid in replace_ext:
                rep_arr = np.ascontiguousarray(replace_ext[tid], dtype="<i4")
                if rep_arr.ndim == 2 and rep_arr.shape[1] == nc:
                    rb = rep_arr.tobytes()
                    nh = _i32(_fnv1a32_bytes(rb))
                    trailer_bytes.extend(struct.pack("<5i", tid, len(rep_arr), nc, new_off, nh))
                    trailer_bytes.extend(rb)
                    pos = off + data_len
                    continue

            if tid in drop_ext_tids:
                # Keep table entry in trailer directory with 0 rows so header N_TABLES & tokenizer stay valid!
                empty_h = _i32(S.FNV_OFFSET_BASIS)
                trailer_bytes.extend(struct.pack("<5i", tid, 0, nc, new_off, empty_h))
                pos = off + data_len
                continue

            if nr > 0 and nc > 0 and (card_row_map is not None or relic_row_map is not None or potion_row_map is not None):
                arr = np.frombuffer(raw_payload, dtype="<i4", count=nr * nc, offset=off).reshape(nr, nc).copy()
                modified = False
                if tid == sr_tid and nc == int(S.STRUCT_REF_N_COLS):
                    keep_rows = []
                    for i in range(nr):
                        ot = int(arr[i, int(S.StructRefCol.OWNER_TABLE)])
                        orow = int(arr[i, int(S.StructRefCol.OWNER_ROW)])
                        if ot == t_cards and card_row_map is not None:
                            if orow in card_row_map:
                                arr[i, int(S.StructRefCol.OWNER_ROW)] = card_row_map[orow]
                                keep_rows.append(i)
                        elif ot == t_relics and relic_row_map is not None:
                            if orow in relic_row_map:
                                arr[i, int(S.StructRefCol.OWNER_ROW)] = relic_row_map[orow]
                                keep_rows.append(i)
                        elif ot == t_potions and potion_row_map is not None:
                            if orow in potion_row_map:
                                arr[i, int(S.StructRefCol.OWNER_ROW)] = potion_row_map[orow]
                                keep_rows.append(i)
                        else:
                            keep_rows.append(i)
                    arr = arr[keep_rows] if keep_rows else np.zeros((0, nc), dtype="<i4")
                    modified = True
                elif tid == pcm_tid and nc == int(S.PUB_CARD_META_N_COLS) and (relic_row_map is not None or card_row_map is not None):
                    keep_rows = []
                    for i in range(nr):
                        ot = int(arr[i, int(S.PubCardMetaCol.OWNER_TABLE)])
                        orow = int(arr[i, int(S.PubCardMetaCol.OWNER_ROW)])
                        if ot == t_relics and relic_row_map is not None:
                            if orow in relic_row_map:
                                arr[i, int(S.PubCardMetaCol.OWNER_ROW)] = relic_row_map[orow]
                                keep_rows.append(i)
                        elif ot == t_cards and card_row_map is not None:
                            if orow in card_row_map:
                                arr[i, int(S.PubCardMetaCol.OWNER_ROW)] = card_row_map[orow]
                                keep_rows.append(i)
                        else:
                            keep_rows.append(i)
                    arr = arr[keep_rows] if keep_rows else np.zeros((0, nc), dtype="<i4")
                    modified = True
                elif tid == pcre_tid and nc == int(S.PUB_CARD_ROW_EXTRA_N_COLS) and card_row_map is not None:
                    keep_rows = []
                    for i in range(nr):
                        orow = int(arr[i, int(S.PubCardRowExtraCol.OWNER_CARD_ROW)])
                        if orow in card_row_map:
                            arr[i, int(S.PubCardRowExtraCol.OWNER_CARD_ROW)] = card_row_map[orow]
                            keep_rows.append(i)
                    arr = arr[keep_rows] if keep_rows else np.zeros((0, nc), dtype="<i4")
                    modified = True
                elif tid == cxc_tid and nc == int(S.CARD_X_CALC_N_COLS) and card_row_map is not None:
                    keep_rows = []
                    for i in range(nr):
                        orow = int(arr[i, int(S.CardXCalcCol.OWNER_CARD_ROW)])
                        if orow in card_row_map:
                            arr[i, int(S.CardXCalcCol.OWNER_CARD_ROW)] = card_row_map[orow]
                            keep_rows.append(i)
                    arr = arr[keep_rows] if keep_rows else np.zeros((0, nc), dtype="<i4")
                    modified = True
                elif tid == potc_tid and nc == int(S.POT_CALC_N_COLS) and potion_row_map is not None:
                    keep_rows = []
                    for i in range(nr):
                        orow = int(arr[i, int(S.PotCalcCol.OWNER_POTION_ROW)])
                        if orow in potion_row_map:
                            arr[i, int(S.PotCalcCol.OWNER_POTION_ROW)] = potion_row_map[orow]
                            keep_rows.append(i)
                    arr = arr[keep_rows] if keep_rows else np.zeros((0, nc), dtype="<i4")
                    modified = True

                if modified:
                    rb = np.ascontiguousarray(arr, dtype="<i4").tobytes()
                    nh = _i32(_fnv1a32_bytes(rb))
                    trailer_bytes.extend(struct.pack("<5i", tid, len(arr), nc, new_off, nh))
                    trailer_bytes.extend(rb)
                    pos = off + data_len
                    continue

            # Clamp any out-of-range owner indices defensively when tables shrunk without explicit map
            if tid == pcre_tid and nr > 0 and n_cards_new == 0:
                trailer_bytes.extend(struct.pack("<5i", tid, 0, nc, new_off, _i32(S.FNV_OFFSET_BASIS)))
            elif tid == cxc_tid and nr > 0 and n_cards_new == 0:
                trailer_bytes.extend(struct.pack("<5i", tid, 0, nc, new_off, _i32(S.FNV_OFFSET_BASIS)))
            elif tid == potc_tid and nr > 0 and n_potions_new == 0:
                trailer_bytes.extend(struct.pack("<5i", tid, 0, nc, new_off, _i32(S.FNV_OFFSET_BASIS)))
            else:
                trailer_bytes.extend(struct.pack("<5i", tid, nr, nc, new_off, h_i32))
                if data_len > 0:
                    trailer_bytes.extend(raw_payload[off : off + data_len])
            pos = off + data_len

    total_bytes = new_x0 + len(trailer_bytes)
    orig_hdr[int(S.H.FRAME_BYTES)] = total_bytes
    orig_hdr[int(S.H.N_ACTIONS)] = len(t_out[int(S.Table.ACTIONS)])

    payload = (
        orig_hdr.tobytes()
        + g_out.tobytes()
        + dir_arr.tobytes()
        + b"".join(v1_bytes)
        + bytes(trailer_bytes)
    )
    return parse_frame(payload, verify_hashes=False)


def _batch_forward_eval(
    model: Any,
    frames: list[Frame],
    bf16_enabled: bool,
    batch_to_fn: Callable[[dict[str, Any], torch.device], dict[str, Any]],
    capture_last_attn_row0: bool = False,
) -> tuple[dict[str, np.ndarray], np.ndarray | None, Any]:
    """Run ONE batched forward pass over ``frames`` (sort=False) and return numpy outputs."""
    enc = model.tok.encode_batch(frames, sort=False)
    batch = model.tok.collate_encoded(enc, 0, len(frames))

    attn_box: list[torch.Tensor | None] = [None]
    hook_handle = None
    if capture_last_attn_row0 and hasattr(model.net, "blocks") and len(model.net.blocks) > 0:
        last_blk = model.net.blocks[-1]

        def _qkv_hook(_mod: Any, _inp: Any, out_t: torch.Tensor) -> None:
            try:
                qkv = out_t[:1].detach().float()
                _, T, three_d = qkv.shape
                d = three_d // 3
                nh = last_blk.h
                hd = d // nh
                q, k, _ = qkv.view(1, T, 3, nh, hd).permute(2, 0, 3, 1, 4)
                scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
                tm = batch["tok_mask"][:1].to(scores.device)
                scores = scores.masked_fill(~tm[:, None, None, :], float("-inf"))
                weights = F.softmax(scores, dim=-1).mean(dim=1)[0]  # (T, T)
                attn_box[0] = weights.cpu()
            except Exception:
                attn_box[0] = None

        hook_handle = last_blk.qkv.register_forward_hook(_qkv_hook)

    prev_raw = model.raw_score_box[0] if hasattr(model, "raw_score_box") else None
    try:
        with torch.inference_mode(), torch.autocast(
            model.device.type, dtype=torch.bfloat16, enabled=bf16_enabled
        ):
            dev_batch = batch_to_fn(batch, model.device)
            out = model.net(dev_batch)
    finally:
        if hook_handle is not None:
            hook_handle.remove()
        if hasattr(model, "raw_score_box"):
            model.raw_score_box[0] = prev_raw

    res: dict[str, np.ndarray] = {
        "logits": out["logits"].float().cpu().numpy(),
        "pwin": torch.sigmoid(out["pwin_logit"]).float().cpu().numpy(),
        "value": out["value"].float().cpu().numpy(),
        "floors": (out["floors_pred"].float().cpu().numpy() * float(model.floors_scale)),
        "hp_pred": out["hp_pred"].float().cpu().numpy(),
    }
    if "value_logits" in out:
        res["value_logits"] = out["value_logits"].float().cpu().numpy()

    attn_np = attn_box[0].numpy() if attn_box[0] is not None else None
    return res, attn_np, enc


# ---------------------------------------------------------------------------
# 6. Batched Macro Counterfactual Engine (CardReward / Rest / Shop / Map)
# ---------------------------------------------------------------------------


def _make_proceed_action_row(acting: int) -> np.ndarray:
    row = np.zeros((1, int(S.N_COLS[int(S.Table.ACTIONS)])), dtype=np.int32)
    row[0, int(S.ActionCol.VERB)] = int(S.Verb.PROCEED)
    row[0, int(S.ActionCol.SEAT)] = acting
    row[0, int(S.ActionCol.SRC_TABLE)] = -1
    row[0, int(S.ActionCol.SRC_ROW)] = -1
    row[0, int(S.ActionCol.TGT_ROW)] = -1
    return row


def _eval_val_dist_row(model: Any, out: dict[str, np.ndarray], idx: int) -> dict[str, Any]:
    vl = out["value_logits"][idx] if "value_logits" in out else None
    ve = model.net.val_edges.detach().cpu().numpy() if getattr(model.net, "val_dist", None) is not None else None
    vc = model.net.val_centers.detach().cpu().numpy() if getattr(model.net, "val_dist", None) is not None else None
    return extract_val_dist(vl, ve, vc, float(out["value"][idx]))


def _deck_add_card_multiset(
    c_arr: np.ndarray,
    card_row: np.ndarray,
    orig_row: int,
    cur_cmap: dict[int, int],
) -> tuple[np.ndarray, dict[int, int]]:
    """Add one copy of ``card_row`` to DECK following ObsEncoder.EncodeMultiset semantics (POS=-1, merged COUNT)."""
    nc = card_row.copy()
    nc[int(S.CardCol.ZONE)] = int(S.Zone.DECK)
    nc[int(S.CardCol.POS)] = -1
    nc[int(S.CardCol.COUNT)] = 1
    nc[int(S.CardCol.LINK_ROW)] = -1
    nc[int(S.CardCol.AUX)] = -1
    nc[int(S.CardCol.SEL_COUNT)] = 0
    cid = int(nc[int(S.CardCol.CARD_ID)])
    upg = int(nc[int(S.CardCol.UPGRADE_LEVEL)])
    enc = int(nc[int(S.CardCol.ENCHANT_ID)])
    aff = int(nc[int(S.CardCol.AFFLICTION_ID)])
    for i in range(len(c_arr)):
        if (
            int(c_arr[i, int(S.CardCol.ZONE)]) == int(S.Zone.DECK)
            and int(c_arr[i, int(S.CardCol.CARD_ID)]) == cid
            and int(c_arr[i, int(S.CardCol.UPGRADE_LEVEL)]) == upg
            and int(c_arr[i, int(S.CardCol.ENCHANT_ID)]) == enc
            and int(c_arr[i, int(S.CardCol.AFFLICTION_ID)]) == aff
        ):
            c_arr[i, int(S.CardCol.COUNT)] = max(1, int(c_arr[i, int(S.CardCol.COUNT)])) + 1
            return c_arr, cur_cmap
    new_idx = len(c_arr)
    cur_cmap[orig_row] = new_idx
    out = np.vstack([c_arr, nc[None, :]]) if len(c_arr) > 0 else nc[None, :]
    return out, cur_cmap


def _deck_upgrade_one_multiset(
    c_arr: np.ndarray,
    deck_idx: int,
    catalog: Any,
    cur_cmap: dict[int, int] | None = None,
) -> tuple[np.ndarray, dict[int, int] | None]:
    """Upgrade exactly ONE copy of ``c_arr[deck_idx]`` (properly splitting multiset COUNT > 1 rows)."""
    if not (0 <= deck_idx < len(c_arr)):
        return c_arr, cur_cmap
    cid = int(c_arr[deck_idx, int(S.CardCol.CARD_ID)])
    old_upg = int(c_arr[deck_idx, int(S.CardCol.UPGRADE_LEVEL)])
    new_upg = old_upg + 1
    enc = int(c_arr[deck_idx, int(S.CardCol.ENCHANT_ID)])
    aff = int(c_arr[deck_idx, int(S.CardCol.AFFLICTION_ID)])
    cnt = max(1, int(c_arr[deck_idx, int(S.CardCol.COUNT)]))

    # Check if an upgraded copy already exists in DECK multiset
    existing_upg = -1
    for i in range(len(c_arr)):
        if (
            i != deck_idx
            and int(c_arr[i, int(S.CardCol.ZONE)]) == int(S.Zone.DECK)
            and int(c_arr[i, int(S.CardCol.CARD_ID)]) == cid
            and int(c_arr[i, int(S.CardCol.UPGRADE_LEVEL)]) == new_upg
            and int(c_arr[i, int(S.CardCol.ENCHANT_ID)]) == enc
            and int(c_arr[i, int(S.CardCol.AFFLICTION_ID)]) == aff
        ):
            existing_upg = i
            break

    e1 = _card_catalog_entry(catalog, cid, new_upg)
    new_cost = int(e1["energy_cost"]) if (e1 and "energy_cost" in e1 and int(e1["energy_cost"]) >= 0) else None

    if cnt > 1:
        # Split 1 copy off the un-upgraded multiset row
        c_arr[deck_idx, int(S.CardCol.COUNT)] = cnt - 1
        if existing_upg >= 0:
            c_arr[existing_upg, int(S.CardCol.COUNT)] = max(1, int(c_arr[existing_upg, int(S.CardCol.COUNT)])) + 1
            return c_arr, cur_cmap
        up_row = c_arr[deck_idx].copy()
        up_row[int(S.CardCol.COUNT)] = 1
        up_row[int(S.CardCol.POS)] = -1
        up_row[int(S.CardCol.AUX)] = -1
        up_row[int(S.CardCol.LINK_ROW)] = -1
        up_row[int(S.CardCol.UPGRADE_LEVEL)] = new_upg
        if new_cost is not None:
            up_row[int(S.CardCol.ENERGY_COST)] = new_cost
        return np.vstack([c_arr, up_row[None, :]]), cur_cmap

    # cnt == 1
    if existing_upg >= 0:
        c_arr[existing_upg, int(S.CardCol.COUNT)] = max(1, int(c_arr[existing_upg, int(S.CardCol.COUNT)])) + 1
        keep = [i for i in range(len(c_arr)) if i != deck_idx]
        idx_remap = {old_i: new_i for new_i, old_i in enumerate(keep)}
        new_cmap = {k: idx_remap[v] for k, v in cur_cmap.items() if v in idx_remap} if cur_cmap is not None else None
        return c_arr[keep].copy(), new_cmap

    c_arr[deck_idx, int(S.CardCol.UPGRADE_LEVEL)] = new_upg
    if new_cost is not None:
        c_arr[deck_idx, int(S.CardCol.ENERGY_COST)] = new_cost
    return c_arr, cur_cmap


def _deck_remove_one_multiset(
    c_arr: np.ndarray,
    deck_idx: int,
    cur_cmap: dict[int, int] | None = None,
) -> tuple[np.ndarray, dict[int, int] | None]:
    """Remove exactly ONE copy of ``c_arr[deck_idx]`` (decrementing COUNT > 1 instead of wiping all copies)."""
    if not (0 <= deck_idx < len(c_arr)):
        return c_arr, cur_cmap
    cnt = max(1, int(c_arr[deck_idx, int(S.CardCol.COUNT)]))
    if cnt > 1:
        c_arr[deck_idx, int(S.CardCol.COUNT)] = cnt - 1
        return c_arr, cur_cmap
    keep = [i for i in range(len(c_arr)) if i != deck_idx]
    idx_remap = {old_i: new_i for new_i, old_i in enumerate(keep)}
    new_cmap = {k: idx_remap[v] for k, v in cur_cmap.items() if v in idx_remap} if cur_cmap is not None else None
    out = c_arr[keep].copy() if keep else np.zeros((0, c_arr.shape[1]), dtype=np.int32)
    return out, new_cmap


def _finalize_post_macro_screen(
    frame: Frame,
    g: np.ndarray,
    t_list: list[np.ndarray],
    acting: int,
) -> None:
    """Configure post-choice macro screen: prefer in-distribution MAP with TRAVEL when reachable nodes exist."""
    nodes = t_list[int(S.Table.MAP_NODES)]
    reach_rows = [
        i for i in range(len(nodes))
        if int(nodes[i, int(S.MapNodeCol.STATE)]) == int(S.MapNodeState.REACHABLE)
    ]
    g[int(S.G.KIND_SUB)] = 0
    g[int(S.G.CARD_REWARD_FLAGS)] = 0
    g[int(S.G.REWARD_FLAGS)] = 0
    g[int(S.G.REST_FLAGS)] = 0
    g[int(S.G.SHOP_FLAGS)] = 0
    g[int(S.G.EVENT_FLAGS)] = 0
    g[int(S.G.TREASURE_PHASE)] = 0
    g[int(S.G.BUNDLE_FLAGS)] = 0
    t_list[int(S.Table.OPTIONS)] = np.zeros((0, int(S.N_COLS[int(S.Table.OPTIONS)])), dtype=np.int32)
    t_list[int(S.Table.REFS)] = np.zeros((0, int(S.N_COLS[int(S.Table.REFS)])), dtype=np.int32)
    if reach_rows:
        g[int(S.G.KIND)] = int(S.Kind.MAP)
        a_arr = np.zeros((len(reach_rows), int(S.N_COLS[int(S.Table.ACTIONS)])), dtype=np.int32)
        for k, nr in enumerate(reach_rows):
            a_arr[k, int(S.ActionCol.VERB)] = int(S.Verb.TRAVEL)
            a_arr[k, int(S.ActionCol.SEAT)] = acting
            a_arr[k, int(S.ActionCol.SRC_TABLE)] = int(S.Table.MAP_NODES)
            a_arr[k, int(S.ActionCol.SRC_ROW)] = nr
            a_arr[k, int(S.ActionCol.TGT_ROW)] = -1
        t_list[int(S.Table.ACTIONS)] = a_arr
    else:
        g[int(S.G.KIND)] = int(S.Kind.REWARD)
        t_list[int(S.Table.ACTIONS)] = _make_proceed_action_row(acting)


def _build_macro_counterfactual_frames(
    frame: Frame,
    actions_sorted: list[dict[str, Any]],
    vocab: Any,
    catalog: Any,
    removal_rule: Any = None,
) -> tuple[list[Frame], list[dict[str, Any]], int, int]:
    """Build real post-choice counterfactual frames (without running the network yet).

    Returns ``(cf_frames, cf_meta, base_idx, top_row)``.
    Deliberately excludes Kind.MAP because jumping past a room skips that room's combat cost,
    gold spend, rest heal, or relic reward — MAP decisions are explained instead via exact
    ROUTE_TABLE branches + hp_budget/gold_budget/deck_core causal probes.
    """
    kind = int(frame.kind)
    kind_sub = int(frame.kind_sub)
    if kind not in (
        int(S.Kind.CARD_REWARD),
        int(S.Kind.REST),
        int(S.Kind.SHOP),
        int(S.Kind.TREASURE),
        int(S.Kind.BUNDLE),
        int(S.Kind.CARD_SELECT),
    ):
        return [], [], 0, -1
    if kind == int(S.Kind.CARD_SELECT) and kind_sub not in (
        int(S.CardSelectSub.DECK_UPGRADE),
        int(S.CardSelectSub.DECK_REMOVAL),
    ):
        return [], [], 0, -1

    prob_by_row = {int(a["row"]): float(a["prob"]) for a in actions_sorted if not a.get("banned")}
    top_row = int(actions_sorted[0]["row"]) if actions_sorted else -1
    acts = _tbl(frame, int(S.Table.ACTIONS))
    acting = max(0, int(frame.gvals[int(S.G.ACTING_SEAT)]))

    cf_frames: list[Frame] = []
    cf_meta: list[dict[str, Any]] = []
    base_idx = 0

    if kind == int(S.Kind.CARD_REWARD):
        # Baseline = Skip (transition cleanly to post-reward MAP / REWARD screen)
        cards = _tbl(frame, int(S.Table.CARDS))
        offer_zone = int(S.Zone.OFFER)
        keep_idx = [i for i in range(len(cards)) if int(cards[i, int(S.CardCol.ZONE)]) != offer_zone]
        cmap = {old: new for new, old in enumerate(keep_idx)}
        base_cards = cards[keep_idx].copy() if keep_idx else np.zeros((0, cards.shape[1]), dtype=np.int32)

        def _make_cr_post(add_offer_row: int | None) -> Frame:
            g = np.array(frame.gvals, dtype=np.int32, copy=True)
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            c_arr = base_cards.copy()
            cur_cmap = dict(cmap)
            if add_offer_row is not None and 0 <= add_offer_row < len(cards):
                c_arr, cur_cmap = _deck_add_card_multiset(c_arr, cards[add_offer_row], add_offer_row, cur_cmap)
                if len(t_list[int(S.Table.SEATS)]) > acting:
                    t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.DECK_COUNT)] += 1
            t_list[int(S.Table.CARDS)] = c_arr
            _finalize_post_macro_screen(frame, g, t_list, acting)
            return repack_frame(frame, gvals=g, tables=t_list, card_row_map=cur_cmap)

        skip_row = -1
        for ai in range(len(acts)):
            if int(acts[ai, int(S.ActionCol.VERB)]) in (int(S.Verb.SKIP), int(S.Verb.CANCEL)):
                skip_row = ai
                break
        cf_frames.append(_make_cr_post(None))
        cf_meta.append({
            "row": skip_row,
            "kind": "skip",
            "name": "Skip",
            "policy_prob": round(prob_by_row.get(skip_row, 0.0), 4),
            "is_baseline": True,
        })
        for ai in range(len(acts)):
            if int(acts[ai, int(S.ActionCol.VERB)]) != int(S.Verb.PICK_OFFER_CARD):
                continue
            srow = int(acts[ai, int(S.ActionCol.SRC_ROW)])
            if 0 <= srow < len(cards):
                cid = int(cards[srow, int(S.CardCol.CARD_ID)])
                upg = int(cards[srow, int(S.CardCol.UPGRADE_LEVEL)])
                nm = _pretty_id(_vocab_name(vocab, "card", cid)) + ("+" if upg > 0 else "")
                cf_frames.append(_make_cr_post(srow))
                cf_meta.append({
                    "row": ai,
                    "kind": "pick_card",
                    "name": nm,
                    "policy_prob": round(prob_by_row.get(ai, 0.0), 4),
                    "is_baseline": False,
                })

    elif kind == int(S.Kind.REST):
        opts = _tbl(frame, int(S.Table.OPTIONS))
        cards = _tbl(frame, int(S.Table.CARDS))
        seats = _tbl(frame, int(S.Table.SEATS))
        hp = int(seats[acting, int(S.SeatCol.HP)]) if len(seats) > acting else 0
        max_hp = max(1, int(seats[acting, int(S.SeatCol.MAX_HP)])) if len(seats) > acting else 1

        def _make_rest_post(new_hp: int, upgrade_card_row: int | None) -> Frame:
            g = np.array(frame.gvals, dtype=np.int32, copy=True)
            g[int(S.G.REST_FLAGS)] = int(S.RestFlag.CHOSEN)
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            if len(t_list[int(S.Table.SEATS)]) > acting:
                clamped_hp = min(max_hp, max(1, new_hp))
                t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.HP)] = clamped_hp
                crow = int(t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.CREATURE_ROW)])
                if 0 <= crow < len(t_list[int(S.Table.CREATURES)]):
                    t_list[int(S.Table.CREATURES)][crow, int(S.CreatureCol.HP)] = clamped_hp
            cmap_r = {i: i for i in range(len(t_list[int(S.Table.CARDS)]))}
            if upgrade_card_row is not None and 0 <= upgrade_card_row < len(t_list[int(S.Table.CARDS)]):
                t_list[int(S.Table.CARDS)], cmap_r = _deck_upgrade_one_multiset(
                    t_list[int(S.Table.CARDS)], upgrade_card_row, catalog, cmap_r
                )
            _finalize_post_macro_screen(frame, g, t_list, acting)
            return repack_frame(frame, gvals=g, tables=t_list, card_row_map=cmap_r)

        # Baseline = no-op post-rest
        cf_frames.append(_make_rest_post(hp, None))
        cf_meta.append({"row": -1, "kind": "baseline", "name": "No-op", "policy_prob": 0.0, "is_baseline": True})

        heal_row = -1
        smith_row = -1
        heal_amt = int(round(max_hp * 0.30))
        for ai in range(len(acts)):
            if int(acts[ai, int(S.ActionCol.VERB)]) != int(S.Verb.CHOOSE_OPTION):
                continue
            srow = int(acts[ai, int(S.ActionCol.SRC_ROW)])
            if 0 <= srow < len(opts):
                kname = _vocab_name(vocab, "rest_option", int(opts[srow, int(S.OptionCol.KEY_ID)])).upper()
                amt = int(opts[srow, int(S.OptionCol.AMOUNT)])
                if "HEAL" in kname or "REST" in kname:
                    heal_row = ai
                    if amt > 0:
                        heal_amt = amt
                elif "SMITH" in kname or "UPGRADE" in kname:
                    smith_row = ai

        if heal_row >= 0:
            cf_frames.append(_make_rest_post(min(max_hp, hp + heal_amt), None))
            cf_meta.append({
                "row": heal_row,
                "kind": "rest_heal",
                "name": f"Heal (+{min(heal_amt, max(0, max_hp - hp))} HP)",
                "policy_prob": round(prob_by_row.get(heal_row, 0.0), 4),
                "is_baseline": False,
            })

        if smith_row >= 0:
            # Evaluate top up-to-4 upgradeable non-basic deck cards (preferring powers/rare/cost-drop)
            upg_cands: list[tuple[int, int, str]] = []
            seen_cids: set[int] = set()
            for ci in range(len(cards)):
                if int(cards[ci, int(S.CardCol.ZONE)]) != int(S.Zone.DECK):
                    continue
                if int(cards[ci, int(S.CardCol.UPGRADE_LEVEL)]) > 0:
                    continue
                cid = int(cards[ci, int(S.CardCol.CARD_ID)])
                if cid in seen_cids:
                    continue
                e0 = _card_catalog_entry(catalog, cid, 0)
                e1 = _card_catalog_entry(catalog, cid, 1)
                if not e0 or not e1 or int(e0.get("max_upgrade_level", 1)) <= 0:
                    continue
                seen_cids.add(cid)
                score = 0
                if not bool(e0.get("is_basic_strike_or_defend", False)):
                    score += 10
                if str(e0.get("type", "")) == "Power":
                    score += 8
                if int(e1.get("energy_cost", 9)) < int(e0.get("energy_cost", 9)):
                    score += 12
                if str(e0.get("rarity", "")) in ("Rare", "Uncommon"):
                    score += 4
                upg_cands.append((score, ci, _pretty_id(_vocab_name(vocab, "card", cid))))
            upg_cands.sort(key=lambda x: -x[0])
            for _, ci, cname in upg_cands[:4]:
                cf_frames.append(_make_rest_post(hp, ci))
                cf_meta.append({
                    "row": smith_row,
                    "kind": "rest_smith",
                    "name": f"Smith {cname}+",
                    "policy_prob": round(prob_by_row.get(smith_row, 0.0), 4),
                    "is_baseline": False,
                })

    elif kind == int(S.Kind.SHOP):
        opts = _tbl(frame, int(S.Table.OPTIONS))
        cards = _tbl(frame, int(S.Table.CARDS))
        relics = _tbl(frame, int(S.Table.RELICS))
        potions = _tbl(frame, int(S.Table.POTIONS))
        seats = _tbl(frame, int(S.Table.SEATS))
        gold = int(seats[acting, int(S.SeatCol.GOLD)]) if len(seats) > acting else 0
        rating_map = getattr(removal_rule, "ratings", None) if removal_rule is not None else None

        leave_row = -1
        for ai in range(len(acts)):
            if int(acts[ai, int(S.ActionCol.VERB)]) in (int(S.Verb.PROCEED), int(S.Verb.SKIP), int(S.Verb.CANCEL)):
                leave_row = ai
                break

        # Same-screen baseline = Leave shop (KIND=SHOP with all offers cleared & only PROCEED legal)
        # Keeping KIND=SHOP across Leave and all Buy options preserves remaining shop opportunities
        # for multi-buy budgets and eliminates cross-screen value offsets.
        def _make_shop_leave() -> Frame:
            g = np.array(frame.gvals, dtype=np.int32, copy=True)
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            c = t_list[int(S.Table.CARDS)]
            c_keep = [i for i in range(len(c)) if int(c[i, int(S.CardCol.ZONE)]) != int(S.Zone.OFFER)]
            cmap = {old: new for new, old in enumerate(c_keep)}
            t_list[int(S.Table.CARDS)] = c[c_keep].copy() if c_keep else np.zeros((0, c.shape[1]), dtype=np.int32)
            r = t_list[int(S.Table.RELICS)]
            r_keep = [i for i in range(len(r)) if int(r[i, int(S.RelicCol.ZONE)]) == int(S.ItemZone.OWNED)]
            rmap = {old: new for new, old in enumerate(r_keep)}
            t_list[int(S.Table.RELICS)] = r[r_keep].copy() if r_keep else np.zeros((0, r.shape[1]), dtype=np.int32)
            p = t_list[int(S.Table.POTIONS)]
            p_keep = [i for i in range(len(p)) if int(p[i, int(S.PotionCol.ZONE)]) == int(S.ItemZone.OWNED)]
            pmap = {old: new for new, old in enumerate(p_keep)}
            t_list[int(S.Table.POTIONS)] = p[p_keep].copy() if p_keep else np.zeros((0, p.shape[1]), dtype=np.int32)
            o = t_list[int(S.Table.OPTIONS)]
            if len(o) > 0:
                o[:, int(S.OptionCol.FLAGS)] &= ~(int(S.OptionFlag.STOCKED) | int(S.OptionFlag.AFFORDABLE))
                o[:, int(S.OptionCol.PRICE)] = -1
                o[:, int(S.OptionCol.REF_TABLE)] = -1
                o[:, int(S.OptionCol.REF_ROW)] = -1
            t_list[int(S.Table.ACTIONS)] = _make_proceed_action_row(acting)
            return repack_frame(frame, gvals=g, tables=t_list, card_row_map=cmap, relic_row_map=rmap, potion_row_map=pmap)

        cf_frames.append(_make_shop_leave())
        cf_meta.append({
            "row": leave_row,
            "kind": "shop_leave",
            "name": f"Leave (keep {gold}G)",
            "gold_cost": 0,
            "policy_prob": round(prob_by_row.get(leave_row, 0.0), 4),
            "is_baseline": True,
        })

        # Evaluate top affordable shop actions (up to 6 by policy probability) in true stay-in-shop transition
        shop_acts = [
            int(a["row"])
            for a in actions_sorted
            if not a.get("banned")
            and 0 <= int(a["row"]) < len(acts)
            and int(acts[int(a["row"]), int(S.ActionCol.VERB)]) == int(S.Verb.CHOOSE_OPTION)
        ][:6]

        for ai in shop_acts:
            srow = int(acts[ai, int(S.ActionCol.SRC_ROW)])
            if not (0 <= srow < len(opts)):
                continue
            price = max(0, int(opts[srow, int(S.OptionCol.PRICE)]))
            if price > gold:
                continue
            new_gold = max(0, gold - price)
            rtbl = int(opts[srow, int(S.OptionCol.REF_TABLE)])
            rrow = int(opts[srow, int(S.OptionCol.REF_ROW)])

            g = np.array(frame.gvals, dtype=np.int32, copy=True)
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            if len(t_list[int(S.Table.SEATS)]) > acting:
                t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.GOLD)] = new_gold

            c = t_list[int(S.Table.CARDS)]
            r = t_list[int(S.Table.RELICS)]
            p = t_list[int(S.Table.POTIONS)]
            o = t_list[int(S.Table.OPTIONS)]
            cmap: dict[int, int] | None = {i: i for i in range(len(c))}
            rmap: dict[int, int] | None = {i: i for i in range(len(r))}
            pmap: dict[int, int] | None = {i: i for i in range(len(p))}
            new_c = c
            new_r = r
            new_p = p

            item_name = "Shop Item"
            item_kind = "shop_other"
            if rtbl == int(S.Table.CARDS) and 0 <= rrow < len(c):
                bought_card = c[rrow].copy()
                cid = int(bought_card[int(S.CardCol.CARD_ID)])
                upg = int(bought_card[int(S.CardCol.UPGRADE_LEVEL)])
                item_name = _pretty_id(_vocab_name(vocab, "card", cid)) + ("+" if upg > 0 else "")
                item_kind = "shop_card"
                keep_c = [i for i in range(len(c)) if i != rrow]
                cmap = {old: new for new, old in enumerate(keep_c)}
                new_c = c[keep_c].copy() if keep_c else np.zeros((0, c.shape[1]), dtype=np.int32)
                new_c, cmap = _deck_add_card_multiset(new_c, bought_card, rrow, cmap)
                if len(t_list[int(S.Table.SEATS)]) > acting:
                    t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.DECK_COUNT)] += 1
            elif rtbl == int(S.Table.RELICS) and 0 <= rrow < len(r):
                n_owned_r = sum(1 for i in range(len(r)) if int(r[i, int(S.RelicCol.ZONE)]) == int(S.ItemZone.OWNED))
                new_r[rrow, int(S.RelicCol.ZONE)] = int(S.ItemZone.OWNED)
                new_r[rrow, int(S.RelicCol.POS)] = n_owned_r
                new_r[rrow, int(S.RelicCol.COUNTER)] = -1
                rid = int(new_r[rrow, int(S.RelicCol.RELIC_ID)])
                item_name = _pretty_id(_vocab_name(vocab, "relic", rid))
                item_kind = "shop_relic"
            elif rtbl == int(S.Table.POTIONS) and 0 <= rrow < len(p):
                n_owned_p = sum(1 for i in range(len(p)) if int(p[i, int(S.PotionCol.ZONE)]) == int(S.ItemZone.OWNED))
                new_p[rrow, int(S.PotionCol.ZONE)] = int(S.ItemZone.OWNED)
                new_p[rrow, int(S.PotionCol.SLOT)] = n_owned_p
                pid = int(new_p[rrow, int(S.PotionCol.POTION_ID)])
                item_name = _pretty_id(_vocab_name(vocab, "potion", pid))
                item_kind = "shop_potion"
            else:
                # Card removal: pick highest-priority removal target (Curse -> lowest removal_rule rating -> basic Strike/Defend)
                # and decrement ONLY ONE COPY from multiset DECK!
                best_rem_idx = -1
                best_rem_score = (99, 999.0)
                for di in range(len(new_c)):
                    if int(new_c[di, int(S.CardCol.ZONE)]) != int(S.Zone.DECK):
                        continue
                    cid = int(new_c[di, int(S.CardCol.CARD_ID)])
                    upg = int(new_c[di, int(S.CardCol.UPGRADE_LEVEL)])
                    e0 = _card_catalog_entry(catalog, cid, upg)
                    ctype = str(e0.get("type", "")) if e0 else ""
                    is_basic = bool(e0.get("is_basic_strike_or_defend", False)) if e0 else False
                    if ctype == "Curse":
                        sc = (0, -10.0)
                    elif isinstance(rating_map, dict) and cid in rating_map:
                        sc = (1, float(rating_map[cid]) + (0.5 if upg > 0 else 0.0))
                    elif is_basic and ctype == "Attack":
                        sc = (2, 0.0 + (0.5 if upg > 0 else 0.0))
                    elif is_basic:
                        sc = (3, 1.0 + (0.5 if upg > 0 else 0.0))
                    else:
                        continue
                    if sc < best_rem_score:
                        best_rem_score = sc
                        best_rem_idx = di
                if best_rem_idx >= 0:
                    rem_cid = int(new_c[best_rem_idx, int(S.CardCol.CARD_ID)])
                    rem_nm = _pretty_id(_vocab_name(vocab, "card", rem_cid))
                    new_c, cmap = _deck_remove_one_multiset(new_c, best_rem_idx, cmap)
                    if len(t_list[int(S.Table.SEATS)]) > acting:
                        t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.DECK_COUNT)] = max(
                            0, int(t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.DECK_COUNT)]) - 1
                        )
                    item_name = f"Remove {rem_nm}" if rem_nm else "Card Removal"
                else:
                    item_name = "Card Removal"
                item_kind = "shop_remove"

            # Remap remaining OPTIONS card refs if CARDS table shrank
            if cmap is not None:
                for oi in range(len(o)):
                    if oi != srow and int(o[oi, int(S.OptionCol.REF_TABLE)]) == int(S.Table.CARDS):
                        old_ref = int(o[oi, int(S.OptionCol.REF_ROW)])
                        o[oi, int(S.OptionCol.REF_ROW)] = cmap.get(old_ref, -1)

            # Mark bought option sold out and refresh remaining options' AFFORDABLE flag & legal actions
            o[srow, int(S.OptionCol.FLAGS)] &= ~(int(S.OptionFlag.STOCKED) | int(S.OptionFlag.AFFORDABLE))
            o[srow, int(S.OptionCol.PRICE)] = -1
            o[srow, int(S.OptionCol.REF_TABLE)] = -1
            o[srow, int(S.OptionCol.REF_ROW)] = -1
            rem_opt_rows: list[int] = []
            for oi in range(len(o)):
                fl = int(o[oi, int(S.OptionCol.FLAGS)])
                pr = int(o[oi, int(S.OptionCol.PRICE)])
                if fl & int(S.OptionFlag.STOCKED):
                    if pr >= 0 and pr <= new_gold:
                        o[oi, int(S.OptionCol.FLAGS)] = fl | int(S.OptionFlag.AFFORDABLE)
                        if not (fl & int(S.OptionFlag.LOCKED)):
                            rem_opt_rows.append(oi)
                    else:
                        o[oi, int(S.OptionCol.FLAGS)] = fl & ~int(S.OptionFlag.AFFORDABLE)

            a_arr = np.zeros((len(rem_opt_rows) + 1, int(S.N_COLS[int(S.Table.ACTIONS)])), dtype=np.int32)
            for k_o, oi in enumerate(rem_opt_rows):
                a_arr[k_o, int(S.ActionCol.VERB)] = int(S.Verb.CHOOSE_OPTION)
                a_arr[k_o, int(S.ActionCol.SEAT)] = acting
                a_arr[k_o, int(S.ActionCol.SRC_TABLE)] = int(S.Table.OPTIONS)
                a_arr[k_o, int(S.ActionCol.SRC_ROW)] = oi
                a_arr[k_o, int(S.ActionCol.TGT_ROW)] = -1
            a_arr[-1, int(S.ActionCol.VERB)] = int(S.Verb.PROCEED)
            a_arr[-1, int(S.ActionCol.SEAT)] = acting
            a_arr[-1, int(S.ActionCol.SRC_TABLE)] = -1
            a_arr[-1, int(S.ActionCol.SRC_ROW)] = -1
            a_arr[-1, int(S.ActionCol.TGT_ROW)] = -1

            t_list[int(S.Table.CARDS)] = new_c
            t_list[int(S.Table.RELICS)] = new_r
            t_list[int(S.Table.POTIONS)] = new_p
            t_list[int(S.Table.ACTIONS)] = a_arr
            cf_frames.append(repack_frame(frame, gvals=g, tables=t_list, card_row_map=cmap, relic_row_map=rmap, potion_row_map=pmap))
            cf_meta.append({
                "row": ai,
                "kind": item_kind,
                "name": item_name,
                "gold_cost": price,
                "policy_prob": round(prob_by_row.get(ai, 0.0), 4),
                "is_baseline": False,
            })

    elif kind == int(S.Kind.CARD_SELECT):
        cards = _tbl(frame, int(S.Table.CARDS))
        # Deduplicate equivalent candidate cards in CARD_SELECT and sum merged probability across copies
        ekey_probs: dict[tuple[Any, ...], float] = {}
        seen_sel_keys: set[tuple[Any, ...]] = set()
        sel_acts: list[tuple[int, tuple[Any, ...]]] = []
        for a in actions_sorted:
            if a.get("banned"):
                continue
            r_i = int(a["row"])
            if not (0 <= r_i < len(acts)):
                continue
            if int(acts[r_i, int(S.ActionCol.VERB)]) != int(S.Verb.SELECT_CARD):
                continue
            if int(acts[r_i, int(S.ActionCol.SRC_TABLE)]) != int(S.Table.CARDS):
                continue
            ek = _action_equiv_key(frame, r_i)
            ekey_probs[ek] = ekey_probs.get(ek, 0.0) + float(a["prob"])
            if ek not in seen_sel_keys:
                seen_sel_keys.add(ek)
                sel_acts.append((r_i, ek))
        sel_acts.sort(key=lambda pair: -ekey_probs.get(pair[1], 0.0))
        sel_acts = sel_acts[:5]

        if len(sel_acts) >= 2:
            def _make_cs_post(mut_row: int | None) -> Frame:
                g = np.array(frame.gvals, dtype=np.int32, copy=True)
                t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
                c = t_list[int(S.Table.CARDS)]
                deck_keep = [i for i in range(len(c)) if int(c[i, int(S.CardCol.ZONE)]) == int(S.Zone.DECK)]
                cmap_cs: dict[int, int] | None = {old: new for new, old in enumerate(deck_keep)}
                new_c = c[deck_keep].copy() if deck_keep else np.zeros((0, c.shape[1]), dtype=np.int32)
                if mut_row is not None and 0 <= mut_row < len(c):
                    target_cid = int(c[mut_row, int(S.CardCol.CARD_ID)])
                    target_upg = int(c[mut_row, int(S.CardCol.UPGRADE_LEVEL)])
                    # Match either direct mapped DECK row or equivalent (card_id, upgrade) in DECK
                    deck_match = cmap_cs.get(mut_row, -1)
                    if deck_match < 0:
                        deck_match = next(
                            (
                                di for di in range(len(new_c))
                                if int(new_c[di, int(S.CardCol.CARD_ID)]) == target_cid
                                and int(new_c[di, int(S.CardCol.UPGRADE_LEVEL)]) == target_upg
                            ),
                            -1,
                        )
                    if deck_match >= 0:
                        if kind_sub == int(S.CardSelectSub.DECK_UPGRADE):
                            new_c, cmap_cs = _deck_upgrade_one_multiset(new_c, deck_match, catalog, cmap_cs)
                        elif kind_sub == int(S.CardSelectSub.DECK_REMOVAL):
                            new_c, cmap_cs = _deck_remove_one_multiset(new_c, deck_match, cmap_cs)
                            if len(t_list[int(S.Table.SEATS)]) > acting:
                                t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.DECK_COUNT)] = max(
                                    0, int(t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.DECK_COUNT)]) - 1
                                )
                t_list[int(S.Table.CARDS)] = new_c
                _finalize_post_macro_screen(frame, g, t_list, acting)
                return repack_frame(frame, gvals=g, tables=t_list, card_row_map=cmap_cs)

            cf_frames.append(_make_cs_post(None))
            cf_meta.append({
                "row": -1,
                "kind": "baseline",
                "name": "No-op",
                "policy_prob": 0.0,
                "is_baseline": True,
            })
            verb_tag = "Upgrade" if kind_sub == int(S.CardSelectSub.DECK_UPGRADE) else "Remove"
            ckind = "deck_upgrade" if kind_sub == int(S.CardSelectSub.DECK_UPGRADE) else "deck_removal"
            for ai, ek in sel_acts:
                srow = int(acts[ai, int(S.ActionCol.SRC_ROW)])
                if 0 <= srow < len(cards):
                    cid = int(cards[srow, int(S.CardCol.CARD_ID)])
                    nm = _pretty_id(_vocab_name(vocab, "card", cid))
                    cf_frames.append(_make_cs_post(srow))
                    cf_meta.append({
                        "row": ai,
                        "kind": ckind,
                        "name": f"{verb_tag} {nm}",
                        "policy_prob": round(ekey_probs.get(ek, prob_by_row.get(ai, 0.0)), 4),
                        "is_baseline": False,
                    })

    elif kind == int(S.Kind.TREASURE):
        # Boss Relic / Treasure Relic selection: compare each offered relic against Skip baseline
        opts = _tbl(frame, int(S.Table.OPTIONS))
        relics = _tbl(frame, int(S.Table.RELICS))
        owned_r_idx = [i for i in range(len(relics)) if int(relics[i, int(S.RelicCol.ZONE)]) == int(S.ItemZone.OWNED)]

        def _make_treasure_post(take_relic_row: int | None) -> Frame:
            g = np.array(frame.gvals, dtype=np.int32, copy=True)
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            r_keep = list(owned_r_idx)
            if take_relic_row is not None and 0 <= take_relic_row < len(relics) and take_relic_row not in r_keep:
                r_keep.append(take_relic_row)
            rmap = {old: new for new, old in enumerate(r_keep)}
            new_r = relics[r_keep].copy() if r_keep else np.zeros((0, relics.shape[1]), dtype=np.int32)
            if take_relic_row is not None and len(new_r) > len(owned_r_idx):
                new_r[-1, int(S.RelicCol.ZONE)] = int(S.ItemZone.OWNED)
                new_r[-1, int(S.RelicCol.POS)] = len(owned_r_idx)
                new_r[-1, int(S.RelicCol.COUNTER)] = -1
            t_list[int(S.Table.RELICS)] = new_r
            _finalize_post_macro_screen(frame, g, t_list, acting)
            return repack_frame(frame, gvals=g, tables=t_list, relic_row_map=rmap)

        skip_row = -1
        for ai in range(len(acts)):
            if int(acts[ai, int(S.ActionCol.VERB)]) in (int(S.Verb.SKIP), int(S.Verb.CANCEL), int(S.Verb.PROCEED)):
                skip_row = ai
                break

        relic_acts: list[tuple[int, int]] = []
        for ai in range(len(acts)):
            if int(acts[ai, int(S.ActionCol.VERB)]) != int(S.Verb.CHOOSE_OPTION):
                continue
            srow = int(acts[ai, int(S.ActionCol.SRC_ROW)])
            if 0 <= srow < len(opts) and int(opts[srow, int(S.OptionCol.REF_TABLE)]) == int(S.Table.RELICS):
                rrow = int(opts[srow, int(S.OptionCol.REF_ROW)])
                if 0 <= rrow < len(relics):
                    relic_acts.append((ai, rrow))

        if relic_acts:
            cf_frames.append(_make_treasure_post(None))
            cf_meta.append({
                "row": skip_row,
                "kind": "skip",
                "name": "Skip",
                "policy_prob": round(prob_by_row.get(skip_row, 0.0), 4),
                "is_baseline": True,
            })
            for ai, rrow in relic_acts[:6]:
                rid = int(relics[rrow, int(S.RelicCol.RELIC_ID)])
                rname = _pretty_id(_vocab_name(vocab, "relic", rid)) or f"Relic#{rrow}"
                cf_frames.append(_make_treasure_post(rrow))
                cf_meta.append({
                    "row": ai,
                    "kind": "treasure_relic",
                    "name": rname,
                    "policy_prob": round(prob_by_row.get(ai, 0.0), 4),
                    "is_baseline": False,
                })

    elif kind == int(S.Kind.BUNDLE):
        # Card Bundle selection: add all cards in each offered bundle to multiset DECK vs Skip
        opts = _tbl(frame, int(S.Table.OPTIONS))
        cards = _tbl(frame, int(S.Table.CARDS))
        refs = _tbl(frame, int(S.Table.REFS))
        keep_c_idx = [i for i in range(len(cards)) if int(cards[i, int(S.CardCol.ZONE)]) != int(S.Zone.OFFER)]
        base_cmap = {old: new for new, old in enumerate(keep_c_idx)}
        base_cards = cards[keep_c_idx].copy() if keep_c_idx else np.zeros((0, cards.shape[1]), dtype=np.int32)

        def _bundle_card_rows(opt_row: int) -> list[int]:
            rows_found: list[int] = []
            if len(refs) > 0:
                for ri in range(len(refs)):
                    if (
                        int(refs[ri, int(S.RefCol.OWNER_TABLE)]) == int(S.Table.OPTIONS)
                        and int(refs[ri, int(S.RefCol.OWNER_ROW)]) == opt_row
                        and int(refs[ri, int(S.RefCol.ENT_TABLE)]) == int(S.Table.CARDS)
                    ):
                        er = int(refs[ri, int(S.RefCol.ENT_ROW)])
                        if 0 <= er < len(cards):
                            rows_found.append(er)
            if not rows_found and 0 <= opt_row < len(opts):
                grp = int(opts[opt_row, int(S.OptionCol.GROUP)])
                for ci in range(len(cards)):
                    if int(cards[ci, int(S.CardCol.ZONE)]) == int(S.Zone.OFFER) and int(cards[ci, int(S.CardCol.AUX)]) == grp:
                        rows_found.append(ci)
            return rows_found

        def _make_bundle_post(add_rows: list[int]) -> Frame:
            g = np.array(frame.gvals, dtype=np.int32, copy=True)
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            c_arr = base_cards.copy()
            cur_cmap = dict(base_cmap)
            for cr in add_rows:
                if 0 <= cr < len(cards):
                    c_arr, cur_cmap = _deck_add_card_multiset(c_arr, cards[cr], cr, cur_cmap)
            if add_rows and len(t_list[int(S.Table.SEATS)]) > acting:
                t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.DECK_COUNT)] += len(add_rows)
            t_list[int(S.Table.CARDS)] = c_arr
            _finalize_post_macro_screen(frame, g, t_list, acting)
            return repack_frame(frame, gvals=g, tables=t_list, card_row_map=cur_cmap)

        skip_row = -1
        for ai in range(len(acts)):
            if int(acts[ai, int(S.ActionCol.VERB)]) in (int(S.Verb.SKIP), int(S.Verb.CANCEL), int(S.Verb.PROCEED)):
                skip_row = ai
                break

        bundle_acts: list[tuple[int, int, list[int]]] = []
        for ai in range(len(acts)):
            if int(acts[ai, int(S.ActionCol.VERB)]) != int(S.Verb.CHOOSE_OPTION):
                continue
            srow = int(acts[ai, int(S.ActionCol.SRC_ROW)])
            if 0 <= srow < len(opts):
                b_cards = _bundle_card_rows(srow)
                if b_cards:
                    bundle_acts.append((ai, srow, b_cards))

        if bundle_acts:
            cf_frames.append(_make_bundle_post([]))
            cf_meta.append({
                "row": skip_row,
                "kind": "skip",
                "name": "Skip",
                "policy_prob": round(prob_by_row.get(skip_row, 0.0), 4),
                "is_baseline": True,
            })
            for idx_b, (ai, _, b_cards) in enumerate(bundle_acts[:5], start=1):
                c_names = [
                    _pretty_id(_vocab_name(vocab, "card", int(cards[cr, int(S.CardCol.CARD_ID)])))
                    for cr in b_cards[:3]
                ]
                bname = ", ".join(c_names) + ("..." if len(b_cards) > 3 else "")
                cf_frames.append(_make_bundle_post(b_cards))
                cf_meta.append({
                    "row": ai,
                    "kind": "bundle_take",
                    "name": bname or f"Bundle#{idx_b}",
                    "policy_prob": round(prob_by_row.get(ai, 0.0), 4),
                    "is_baseline": False,
                })

    if len(cf_frames) < 2:
        return [], [], 0, top_row
    return cf_frames, cf_meta, base_idx, top_row


def _score_macro_counterfactuals(
    model: Any,
    out: Mapping[str, Any],
    cf_offset: int,
    cf_meta: list[dict[str, Any]],
    base_idx: int,
    top_row: int,
) -> list[dict[str, Any]]:
    """Convert batched forward outputs at slice ``[cf_offset : cf_offset + len(cf_meta)]`` into CF entries."""
    if len(cf_meta) < 2:
        return []
    b_abs = cf_offset + base_idx
    base_pwin = float(out["pwin"][b_abs])
    base_val = float(out["value"][b_abs])
    base_vd = _eval_val_dist_row(model, out, b_abs)
    base_q10 = float(base_vd["q10"])
    base_floors = float(out["floors"][b_abs])

    results: list[dict[str, Any]] = []
    for i, meta in enumerate(cf_meta):
        idx = cf_offset + i
        pw = _finite(float(out["pwin"][idx]), 0.5)
        val = _finite(float(out["value"][idx]), 0.0)
        fl = _finite(float(out["floors"][idx]), 0.0)
        vd = _eval_val_dist_row(model, out, idx)
        q10 = float(vd["q10"])
        pcol = float(vd["p_collapse"])
        dpw = pw - base_pwin
        dval = val - base_val
        dq10 = q10 - base_q10
        entry: dict[str, Any] = {
            **meta,
            "cf_pwin": round(pw, 4),
            "cf_value": round(val, 4),
            "cf_q10": round(q10, 4),
            "cf_p_collapse": round(pcol, 4),
            "cf_floors": round(fl, 2),
            "delta_pwin_vs_base": round(dpw, 4),
            "delta_value_vs_base": round(dval, 4),
            "delta_q10_vs_base": round(dq10, 4),
            "delta_floors_vs_base": round(fl - base_floors, 2),
        }
        gcost = int(meta.get("gold_cost", 0))
        if gcost > 0:
            entry["pwin_per_100g"] = round((dpw * 100.0) / (gcost / 100.0), 2)
        results.append(entry)

    top_cf = next((r for r in results if r["row"] == top_row), None)
    if top_cf is not None:
        for r in results:
            r["delta_pwin_vs_top"] = round(r["cf_pwin"] - top_cf["cf_pwin"], 4)
            r["delta_value_vs_top"] = round(r["cf_value"] - top_cf["cf_value"], 4)
            r["delta_q10_vs_top"] = round(r["cf_q10"] - top_cf["cf_q10"], 4)

    results.sort(key=lambda r: (-r["cf_value"], -r["policy_prob"]))
    return results


def evaluate_macro_counterfactuals(
    model: Any,
    frame: Frame,
    actions_sorted: list[dict[str, Any]],
    vocab: Any,
    catalog: Any,
    bf16_enabled: bool,
    batch_to_fn: Callable[[dict[str, Any], torch.device], dict[str, Any]],
    removal_rule: Any = None,
) -> list[dict[str, Any]]:
    """Evaluate real post-choice counterfactual frames in ONE batched forward pass."""
    cf_frames, cf_meta, base_idx, top_row = _build_macro_counterfactual_frames(
        frame, actions_sorted, vocab, catalog, removal_rule=removal_rule
    )
    if len(cf_frames) < 2:
        return []
    out, _, _ = _batch_forward_eval(model, cf_frames, bf16_enabled, batch_to_fn, capture_last_attn_row0=False)
    return _score_macro_counterfactuals(model, out, 0, cf_meta, base_idx, top_row)


# ---------------------------------------------------------------------------
# 7. Batched Causal Group Occlusion + Last-Layer Attention Attribution
# ---------------------------------------------------------------------------


_CAUSAL_GROUPS = (
    ("block_pressure", "本回合承伤缺口压力", "This-Turn Damage Deficit"),
    ("energy_bottleneck", "本回合费用瓶颈(+1费测试)", "Energy Bottleneck (+1E Probe)"),
    ("current_intents", "敌方本回合公开意图", "Current Enemy Intents"),
    ("forecast", "未来1-2回合敌人意图预报", "Upcoming Enemy Forecast"),
    ("hp_budget", "当前血线生存压力", "Current HP Survival Pressure"),
    ("gold_budget", "当前金币预算约束", "Gold Budget Constraint"),
    ("deck_core", "现有牌组核心组件协同", "Deck Core Synergy"),
    ("draw_pile", "抽牌堆结构与防攻比例", "Draw Pile Forecast"),
    ("discard_exhaust", "弃牌/消耗堆与洗牌周期", "Discard/Exhaust Cycle"),
    ("other_hand", "其余手牌连招配合", "Other Hand Follow-Ups"),
    ("potions", "药水库存预算", "Potion Budget"),
    ("orbs", "充能球队列与激发收益", "Active Orb Queue"),
    ("relics", "遗物联动与计数器", "Relic Synergies"),
    ("powers", "敌我Buff/Debuff能力", "Active Powers/Debuffs"),
    ("route_boss", "后续路线/火堆/Boss压力", "Map Route & Boss Ahead"),
)


_SRC_TBL_TO_ENT = {
    int(S.Table.CARDS): int(Ent.CARD),
    int(S.Table.CREATURES): int(Ent.CREATURE),
    int(S.Table.RELICS): int(Ent.RELIC),
    int(S.Table.POTIONS): int(Ent.POTION),
    int(S.Table.ORBS): int(Ent.ORB),
    int(S.Table.MAP_NODES): int(Ent.MAP_NODE),
    int(S.Table.OPTIONS): int(Ent.OPTION),
    int(S.Table.CELLS): int(Ent.CELL),
}


def _extract_attention_entities(
    frame: Frame,
    enc_sample: Any,
    attn_matrix: np.ndarray | None,
    top_row: int,
    alt_row: int,
    vocab: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Map last-layer transformer attention to concrete entities:
    1) global_items: what GLOBAL+DECISION attends to (drives board valuation V/PWin)
    2) action_items: what Top-1's source token specifically (or contrastively vs Alt) attends to
    """
    if attn_matrix is None or attn_matrix.ndim != 2:
        return [], []
    n_tok = int(enc_sample.counts[0])
    if n_tok <= 2 or attn_matrix.shape[0] < n_tok:
        return [], []

    types = enc_sample.types[:n_tok]
    w_glob = 0.7 * attn_matrix[0, :n_tok] + 0.3 * attn_matrix[1, :n_tok]

    acts = _tbl(frame, int(S.Table.ACTIONS))
    cards = _tbl(frame, int(S.Table.CARDS))
    creatures = _tbl(frame, int(S.Table.CREATURES))
    relics = _tbl(frame, int(S.Table.RELICS))
    potions = _tbl(frame, int(S.Table.POTIONS))
    nodes = _tbl(frame, int(S.Table.MAP_NODES))
    opts = _tbl(frame, int(S.Table.OPTIONS))
    orbs = _tbl(frame, int(S.Table.ORBS))
    cells = _tbl(frame, int(S.Table.CELLS))

    ent_counters: dict[int, int] = {}
    tok_lookup: dict[tuple[int, int], int] = {}
    tok_meta: dict[int, tuple[str, str]] = {}
    zone_zh = {
        int(S.Zone.HAND): "手牌",
        int(S.Zone.DRAW): "抽牌堆",
        int(S.Zone.DISCARD): "弃牌堆",
        int(S.Zone.EXHAUST): "消耗堆",
        int(S.Zone.DECK): "牌组",
        int(S.Zone.OFFER): "候选",
        int(S.Zone.CHOICE): "备选",
    }

    for ti in range(2, n_tok):
        et = int(types[ti])
        row_idx = ent_counters.get(et, 0)
        ent_counters[et] = row_idx + 1
        tok_lookup[(et, row_idx)] = ti

        kind_str = ""
        name = ""
        if et == int(Ent.CARD) and row_idx < len(cards):
            cid = int(cards[row_idx, int(S.CardCol.CARD_ID)])
            upg = int(cards[row_idx, int(S.CardCol.UPGRADE_LEVEL)])
            zn = zone_zh.get(int(cards[row_idx, int(S.CardCol.ZONE)]), "牌")
            cname = _pretty_id(_vocab_name(vocab, "card", cid)) + ("+" if upg > 0 else "")
            kind_str = zn
            name = cname
        elif et == int(Ent.CREATURE) and row_idx < len(creatures):
            if int(creatures[row_idx, int(S.CreatureCol.KIND)]) == int(S.CreatureKind.ENEMY):
                mid = int(creatures[row_idx, int(S.CreatureCol.MODEL_ID)])
                kind_str = "敌人"
                name = f"{_pretty_id(_vocab_name(vocab, 'monster', mid))} ({int(creatures[row_idx, int(S.CreatureCol.HP)])} HP)"
        elif et == int(Ent.RELIC) and row_idx < len(relics):
            rid = int(relics[row_idx, int(S.RelicCol.RELIC_ID)])
            kind_str = "遗物"
            name = _pretty_id(_vocab_name(vocab, "relic", rid))
        elif et == int(Ent.POTION) and row_idx < len(potions):
            pid = int(potions[row_idx, int(S.PotionCol.POTION_ID)])
            kind_str = "药水"
            name = _pretty_id(_vocab_name(vocab, "potion", pid))
        elif et == int(Ent.ORB) and row_idx < len(orbs):
            oid = int(orbs[row_idx, int(S.OrbCol.ORB_ID)])
            kind_str = "充能球"
            name = _pretty_id(_vocab_name(vocab, "orb", oid))
        elif et == int(Ent.MAP_NODE) and row_idx < len(nodes):
            st = int(nodes[row_idx, int(S.MapNodeCol.STATE)])
            if st in (int(S.MapNodeState.REACHABLE), int(S.MapNodeState.NORMAL)):
                pt = _vocab_name(vocab, "enum:MapPointType", int(nodes[row_idx, int(S.MapNodeCol.POINT_TYPE)]))
                kind_str = "路线"
                name = f"{pt}(r{int(nodes[row_idx, int(S.MapNodeCol.ROW)])})"
        elif et == int(Ent.OPTION) and row_idx < len(opts):
            kind_str = "选项"
            okind = int(opts[row_idx, int(S.OptionCol.KIND)])
            key_id = int(opts[row_idx, int(S.OptionCol.KEY_ID)])
            rtbl = int(opts[row_idx, int(S.OptionCol.REF_TABLE)])
            rrow = int(opts[row_idx, int(S.OptionCol.REF_ROW)])
            if rtbl == int(S.Table.CARDS) and 0 <= rrow < len(cards):
                name = _pretty_id(_vocab_name(vocab, "card", int(cards[rrow, int(S.CardCol.CARD_ID)])))
            elif rtbl == int(S.Table.RELICS) and 0 <= rrow < len(relics):
                name = _pretty_id(_vocab_name(vocab, "relic", int(relics[rrow, int(S.RelicCol.RELIC_ID)])))
            elif rtbl == int(S.Table.POTIONS) and 0 <= rrow < len(potions):
                name = _pretty_id(_vocab_name(vocab, "potion", int(potions[rrow, int(S.PotionCol.POTION_ID)])))
            elif okind == int(S.OptionKind.REST_OPTION):
                name = _pretty_id(_vocab_name(vocab, "rest_option", key_id)) or f"Rest#{row_idx}"
            elif okind == int(S.OptionKind.EVENT_OPTION):
                name = _pretty_id(_vocab_name(vocab, "event_option_key", key_id)) or f"Event#{row_idx}"
            elif okind == int(S.OptionKind.BUNDLE):
                name = f"Bundle#{row_idx + 1}"
            else:
                name = _pretty_id(_vocab_name(vocab, "shop_section", key_id)) or f"Option#{row_idx}"
        elif et == int(Ent.CELL) and row_idx < len(cells):
            cx = int(cells[row_idx, int(S.CellCol.X)]) + 1
            cy = int(cells[row_idx, int(S.CellCol.Y)]) + 1
            hid = bool(cells[row_idx, int(S.CellCol.HIDDEN)])
            kind_str = "占卜格"
            name = f"({cy}行{cx}列{'?' if hid else '显'})"

        if name:
            tok_meta[ti] = (kind_str, name)

    global_acc: dict[tuple[str, str], float] = {}
    for ti, (kind_str, name) in tok_meta.items():
        score = float(w_glob[ti])
        if score >= 0.008:
            k = (kind_str, name)
            global_acc[k] = global_acc.get(k, 0.0) + score
    global_items: list[dict[str, Any]] = [
        {"kind": k[0], "name": k[1], "weight": round(w, 4)}
        for k, w in global_acc.items()
        if w >= 0.01
    ]
    global_items.sort(key=lambda x: -x["weight"])

    # Action-specific / contrastive attention from Top-1's source token
    def _act_src_tok(arow: int) -> int:
        if not (0 <= arow < len(acts)):
            return -1
        stbl = int(acts[arow, int(S.ActionCol.SRC_TABLE)])
        srow = int(acts[arow, int(S.ActionCol.SRC_ROW)])
        ent = _SRC_TBL_TO_ENT.get(stbl, -1)
        if ent < 0 or srow < 0:
            return -1
        return tok_lookup.get((ent, srow), -1)

    ti_top = _act_src_tok(top_row)
    ti_alt = _act_src_tok(alt_row)
    action_items: list[dict[str, Any]] = []
    if 2 <= ti_top < n_tok:
        w_top = attn_matrix[ti_top, :n_tok]
        if 2 <= ti_alt < n_tok and ti_alt != ti_top:
            w_alt = attn_matrix[ti_alt, :n_tok]
            c_acc: dict[tuple[str, str], list[float]] = {}
            for ti, (kind_str, name) in tok_meta.items():
                if ti in (ti_top, ti_alt):
                    continue
                wt = float(w_top[ti])
                diff = wt - float(w_alt[ti])
                if wt >= 0.015 and diff >= 0.008:
                    k = (kind_str, name)
                    prev = c_acc.get(k)
                    if prev is None:
                        c_acc[k] = [wt, diff]
                    else:
                        prev[0] += wt
                        prev[1] += diff
            action_items = [
                {
                    "kind": k[0],
                    "name": k[1],
                    "weight": round(v[0], 4),
                    "delta": round(v[1], 4),
                    "mode": "contrastive",
                }
                for k, v in c_acc.items()
            ]
            action_items.sort(key=lambda x: -x["delta"])
        if not action_items:
            s_acc: dict[tuple[str, str], float] = {}
            for ti, (kind_str, name) in tok_meta.items():
                if ti == ti_top:
                    continue
                wt = float(w_top[ti])
                if wt >= 0.015:
                    k = (kind_str, name)
                    s_acc[k] = s_acc.get(k, 0.0) + wt
            action_items = [
                {"kind": k[0], "name": k[1], "weight": round(w, 4), "mode": "source"}
                for k, w in s_acc.items()
                if w >= 0.02
            ]
            action_items.sort(key=lambda x: -x["weight"])

    return global_items[:6], action_items[:4]


def _build_causal_occlusion_frames(
    frame: Frame,
    top_row: int,
    alt_row: int,
    catalog: Any,
) -> tuple[list[Frame], list[tuple[str, str, str, str]], list[int], list[int]]:
    """Build semantic-group causal occlusion/probe frames (excluding the baseline frame[0]).

    Returns ``(occ_frames_only, occ_specs, top_rows, alt_rows)``.
    """
    if top_row < 0 or alt_row < 0 or top_row == alt_row or frame.n_actions < 2:
        return [], [], [], []

    acts = _tbl(frame, int(S.Table.ACTIONS))
    cards = _tbl(frame, int(S.Table.CARDS))
    relics = _tbl(frame, int(S.Table.RELICS))
    potions = _tbl(frame, int(S.Table.POTIONS))
    orbs = _tbl(frame, int(S.Table.ORBS))
    powers = _tbl(frame, int(S.Table.POWERS))
    intents = _tbl(frame, int(S.Table.INTENTS))
    nodes = _tbl(frame, int(S.Table.MAP_NODES))
    seats = _tbl(frame, int(S.Table.SEATS))
    acting = max(0, int(frame.gvals[int(S.G.ACTING_SEAT)]))

    top_ek = _action_equiv_key(frame, top_row)
    alt_ek = _action_equiv_key(frame, alt_row)
    top_rows = [r for r in range(len(acts)) if _action_equiv_key(frame, r) == top_ek] or [top_row]
    alt_rows = [r for r in range(len(acts)) if _action_equiv_key(frame, r) == alt_ek] or [alt_row]
    protected_act_rows = set(top_rows) | set(alt_rows)

    # Never drop a table directly referenced as SRC_TABLE (or via OPTIONS.REF_TABLE) by top_rows or alt_rows!
    opts = _tbl(frame, int(S.Table.OPTIONS))
    protected_tables: set[int] = set()
    protected_card_rows: set[int] = set()
    for r in protected_act_rows:
        if 0 <= r < len(acts):
            st = int(acts[r, int(S.ActionCol.SRC_TABLE)])
            sr = int(acts[r, int(S.ActionCol.SRC_ROW)])
            if st >= 0:
                protected_tables.add(st)
            if st == int(S.Table.CARDS) and sr >= 0:
                protected_card_rows.add(sr)
            elif st == int(S.Table.OPTIONS) and 0 <= sr < len(opts):
                rt = int(opts[sr, int(S.OptionCol.REF_TABLE)])
                rr = int(opts[sr, int(S.OptionCol.REF_ROW)])
                if rt >= 0:
                    protected_tables.add(rt)
                if rt == int(S.Table.CARDS) and rr >= 0:
                    protected_card_rows.add(rr)

    occ_frames: list[Frame] = []
    occ_specs: list[tuple[str, str, str, str]] = []  # (gid, l_zh, l_en, probe_mode)

    def _remap_actions_for_cards(t_list: list[np.ndarray], cmap: dict[int, int]) -> bool:
        a = t_list[int(S.Table.ACTIONS)]
        t_c = int(S.Table.CARDS)
        for i in range(len(a)):
            if int(a[i, int(S.ActionCol.SRC_TABLE)]) == t_c:
                old_r = int(a[i, int(S.ActionCol.SRC_ROW)])
                if old_r in cmap:
                    a[i, int(S.ActionCol.SRC_ROW)] = cmap[old_r]
                elif i in protected_act_rows:
                    return False
                else:
                    # Point non-target action safely to invalid
                    a[i, int(S.ActionCol.SRC_TABLE)] = -1
                    a[i, int(S.ActionCol.SRC_ROW)] = -1
        return True

    for gid, l_zh, l_en in _CAUSAL_GROUPS:
        if gid == "block_pressure":
            if not bool(frame.gvals[int(S.G.IN_COMBAT)]) or len(seats) <= acting:
                continue
            turn_tbl = getattr(frame, "turn", None)
            if turn_tbl is None or len(turn_tbl) == 0:
                continue
            t_idx = 0
            for ti_r in range(len(turn_tbl)):
                if int(turn_tbl[ti_r, int(S.TurnCol.OWNER_ROW)]) == acting:
                    t_idx = ti_r
                    break
            inc_dmg = int(turn_tbl[t_idx, int(S.TurnCol.INCOMING)])
            hp_loss_now = int(turn_tbl[t_idx, int(S.TurnCol.HP_LOSS_NOW)])
            if inc_dmg <= 0 or hp_loss_now <= 0:
                continue
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            cur_blk = int(t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.BLOCK)])
            new_blk = max(cur_blk, inc_dmg)
            t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.BLOCK)] = new_blk
            cre = t_list[int(S.Table.CREATURES)]
            crow = int(seats[acting, int(S.SeatCol.CREATURE_ROW)])
            if 0 <= crow < len(cre):
                cre[crow, int(S.CreatureCol.BLOCK)] = new_blk
            t_rep = np.asarray(turn_tbl, dtype=np.int32).copy()
            t_rep[t_idx, int(S.TurnCol.BLOCK)] = new_blk
            t_rep[t_idx, int(S.TurnCol.END_BLOCK)] = max(new_blk, int(t_rep[t_idx, int(S.TurnCol.END_BLOCK)]))
            t_rep[t_idx, int(S.TurnCol.END_LOSS)] = 0
            t_rep[t_idx, int(S.TurnCol.HP_LOSS_NOW)] = 0
            t_rep[t_idx, int(S.TurnCol.HP_LOSS_MIN)] = 0
            t_rep[t_idx, int(S.TurnCol.BLOCK_REACHABLE)] = max(new_blk, int(t_rep[t_idx, int(S.TurnCol.BLOCK_REACHABLE)]))
            t_rep[t_idx, int(S.TurnCol.FLAGS)] &= ~(int(S.TurnFlag.LETHAL_NOW) | int(S.TurnFlag.LETHAL_UNAVOIDABLE))
            occ_frames.append(repack_frame(frame, tables=t_list, replace_ext={int(S.TURN_TABLE): t_rep}))
            occ_specs.append((gid, l_zh, l_en, "full_block"))

        elif gid == "energy_bottleneck":
            if not bool(frame.gvals[int(S.G.IN_COMBAT)]) or len(seats) <= acting:
                continue
            cur_e = int(seats[acting, int(S.SeatCol.ENERGY)])
            max_e = int(seats[acting, int(S.SeatCol.MAX_ENERGY)])
            if max_e <= 0 or cur_e < 0:
                continue
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.ENERGY)] = cur_e + 1
            occ_frames.append(repack_frame(frame, tables=t_list))
            occ_specs.append((gid, l_zh, l_en, "plus_energy"))

        elif gid == "current_intents":
            if not bool(frame.gvals[int(S.G.IN_COMBAT)]) or len(intents) == 0:
                continue
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            t_list[int(S.Table.INTENTS)] = np.zeros((0, intents.shape[1]), dtype=np.int32)
            occ_frames.append(repack_frame(frame, tables=t_list, drop_ext_tids={int(S.TURN_TABLE)}))
            occ_specs.append((gid, l_zh, l_en, "occlude"))

        elif gid == "hp_budget":
            if len(seats) <= acting:
                continue
            cur_hp = int(seats[acting, int(S.SeatCol.HP)])
            max_hp = int(seats[acting, int(S.SeatCol.MAX_HP)])
            # Only probe HP survival pressure when meaningfully injured (< 85% HP)
            if max_hp <= 0 or cur_hp >= int(max_hp * 0.85):
                continue
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.HP)] = max_hp
            cre = t_list[int(S.Table.CREATURES)]
            crow = int(seats[acting, int(S.SeatCol.CREATURE_ROW)])
            if 0 <= crow < len(cre):
                cre[crow, int(S.CreatureCol.HP)] = max_hp
            occ_frames.append(repack_frame(frame, tables=t_list))
            occ_specs.append((gid, l_zh, l_en, "full_hp"))

        elif gid == "gold_budget":
            if len(seats) <= acting:
                continue
            cur_gold = int(seats[acting, int(S.SeatCol.GOLD)])
            kind_i = int(frame.kind)
            if kind_i == int(S.Kind.MAP) and cur_gold >= 75:
                t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
                t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.GOLD)] = 0
                occ_frames.append(repack_frame(frame, tables=t_list))
                occ_specs.append((gid, "当前金币储量(清零测试)", "Current Gold Pile (0G Probe)", "gold_zero"))
            elif kind_i in (int(S.Kind.SHOP), int(S.Kind.EVENT)):
                t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
                t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.GOLD)] = cur_gold + 300
                occ_frames.append(repack_frame(frame, tables=t_list))
                occ_specs.append((gid, "当前金币预算(+300G测试)", "Gold Budget (+300G Probe)", "gold_rich"))

        elif gid == "deck_core":
            if bool(frame.gvals[int(S.G.IN_COMBAT)]):
                continue
            drop_core = []
            for i in range(len(cards)):
                if int(cards[i, int(S.CardCol.ZONE)]) != int(S.Zone.DECK) or i in protected_card_rows:
                    continue
                e0 = _card_catalog_entry(catalog, int(cards[i, int(S.CardCol.CARD_ID)]), int(cards[i, int(S.CardCol.UPGRADE_LEVEL)]))
                if e0 is not None and not bool(e0.get("is_basic_strike_or_defend", False)):
                    drop_core.append(i)
            if not drop_core:
                continue
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            keep = [i for i in range(len(cards)) if i not in drop_core]
            cmap = {old: new for new, old in enumerate(keep)}
            if not _remap_actions_for_cards(t_list, cmap):
                continue
            # Also remap OPTIONS.REF_ROW if any SHOP option points to a card!
            opts_t = t_list[int(S.Table.OPTIONS)]
            for oi in range(len(opts_t)):
                if int(opts_t[oi, int(S.OptionCol.REF_TABLE)]) == int(S.Table.CARDS):
                    old_r = int(opts_t[oi, int(S.OptionCol.REF_ROW)])
                    opts_t[oi, int(S.OptionCol.REF_ROW)] = cmap.get(old_r, -1)
            t_list[int(S.Table.CARDS)] = cards[keep].copy() if keep else np.zeros((0, cards.shape[1]), dtype=np.int32)
            occ_frames.append(repack_frame(frame, tables=t_list, card_row_map=cmap))
            occ_specs.append((gid, l_zh, l_en, "occlude"))

        elif gid == "forecast":
            fc = getattr(frame, "forecast", None)
            if fc is None or len(fc) == 0:
                continue
            occ_frames.append(repack_frame(frame, drop_ext_tids={int(S.FORECAST_TABLE)}))
            occ_specs.append((gid, l_zh, l_en, "occlude"))

        elif gid == "draw_pile":
            draw_rows = [i for i in range(len(cards)) if int(cards[i, int(S.CardCol.ZONE)]) == int(S.Zone.DRAW)]
            if not draw_rows or any(r in protected_card_rows for r in draw_rows):
                continue
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            keep = [i for i in range(len(cards)) if int(cards[i, int(S.CardCol.ZONE)]) != int(S.Zone.DRAW)]
            cmap = {old: new for new, old in enumerate(keep)}
            if not _remap_actions_for_cards(t_list, cmap):
                continue
            t_list[int(S.Table.CARDS)] = cards[keep].copy() if keep else np.zeros((0, cards.shape[1]), dtype=np.int32)
            if len(t_list[int(S.Table.SEATS)]) > acting:
                t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.DRAW_COUNT)] = 0
            occ_frames.append(repack_frame(frame, tables=t_list, card_row_map=cmap))
            occ_specs.append((gid, l_zh, l_en, "occlude"))

        elif gid == "discard_exhaust":
            de_rows = [
                i for i in range(len(cards))
                if int(cards[i, int(S.CardCol.ZONE)]) in (int(S.Zone.DISCARD), int(S.Zone.EXHAUST))
            ]
            if not de_rows or any(r in protected_card_rows for r in de_rows):
                continue
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            keep = [
                i for i in range(len(cards))
                if int(cards[i, int(S.CardCol.ZONE)]) not in (int(S.Zone.DISCARD), int(S.Zone.EXHAUST))
            ]
            cmap = {old: new for new, old in enumerate(keep)}
            if not _remap_actions_for_cards(t_list, cmap):
                continue
            t_list[int(S.Table.CARDS)] = cards[keep].copy() if keep else np.zeros((0, cards.shape[1]), dtype=np.int32)
            if len(t_list[int(S.Table.SEATS)]) > acting:
                t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.DISCARD_COUNT)] = 0
                t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.EXHAUST_COUNT)] = 0
            occ_frames.append(repack_frame(frame, tables=t_list, card_row_map=cmap))
            occ_specs.append((gid, l_zh, l_en, "occlude"))

        elif gid == "potions":
            if int(S.Table.POTIONS) in protected_tables or len(potions) == 0:
                continue
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            t_list[int(S.Table.POTIONS)] = np.zeros((0, potions.shape[1]), dtype=np.int32)
            # Clear potion refs on non-target actions and options
            a = t_list[int(S.Table.ACTIONS)]
            for i in range(len(a)):
                if int(a[i, int(S.ActionCol.SRC_TABLE)]) == int(S.Table.POTIONS):
                    a[i, int(S.ActionCol.SRC_TABLE)] = -1
                    a[i, int(S.ActionCol.SRC_ROW)] = -1
            o = t_list[int(S.Table.OPTIONS)]
            for i in range(len(o)):
                if int(o[i, int(S.OptionCol.REF_TABLE)]) == int(S.Table.POTIONS):
                    o[i, int(S.OptionCol.REF_TABLE)] = -1
                    o[i, int(S.OptionCol.REF_ROW)] = -1
            occ_frames.append(
                repack_frame(frame, tables=t_list, drop_ext_tids={int(S.POT_CALC_TABLE)}, potion_row_map={})
            )
            occ_specs.append((gid, l_zh, l_en, "occlude"))

        elif gid == "orbs":
            if not bool(frame.gvals[int(S.G.IN_COMBAT)]) or int(S.Table.ORBS) in protected_tables or len(orbs) == 0:
                continue
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            t_list[int(S.Table.ORBS)] = np.zeros((0, orbs.shape[1]), dtype=np.int32)
            occ_frames.append(
                repack_frame(frame, tables=t_list, drop_ext_tids={int(S.TURN_CALC6_TABLE)})
            )
            occ_specs.append((gid, l_zh, l_en, "occlude"))

        elif gid == "relics":
            if int(S.Table.RELICS) in protected_tables or len(relics) == 0:
                continue
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            t_list[int(S.Table.RELICS)] = np.zeros((0, relics.shape[1]), dtype=np.int32)
            o = t_list[int(S.Table.OPTIONS)]
            for i in range(len(o)):
                if int(o[i, int(S.OptionCol.REF_TABLE)]) == int(S.Table.RELICS):
                    o[i, int(S.OptionCol.REF_TABLE)] = -1
                    o[i, int(S.OptionCol.REF_ROW)] = -1
            occ_frames.append(repack_frame(frame, tables=t_list, relic_row_map={}))
            occ_specs.append((gid, l_zh, l_en, "occlude"))

        elif gid == "powers":
            if len(powers) == 0:
                continue
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            t_list[int(S.Table.POWERS)] = np.zeros((0, powers.shape[1]), dtype=np.int32)
            occ_frames.append(repack_frame(frame, tables=t_list))
            occ_specs.append((gid, l_zh, l_en, "occlude"))

        elif gid == "route_boss":
            if int(frame.kind) == int(S.Kind.MAP) or int(S.Table.MAP_NODES) in protected_tables:
                continue
            if len(nodes) == 0 and getattr(frame, "route", None) is None:
                continue
            g_occ = np.array(frame.gvals, dtype=np.int32, copy=True)
            g_occ[int(S.G.BOSS_ENCOUNTER)] = 0
            g_occ[int(S.G.SECOND_BOSS_ENCOUNTER)] = 0
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            # Keep a single minimal CURRENT node when IN_COMBAT=1 to satisfy tokenizer.route_summary contract
            if bool(g_occ[int(S.G.IN_COMBAT)]) and len(nodes) > 0:
                cur_rows = [
                    i for i in range(len(nodes))
                    if int(nodes[i, int(S.MapNodeCol.STATE)]) == int(S.MapNodeState.CURRENT)
                ]
                keep_n = cur_rows[:1] if cur_rows else [0]
                t_list[int(S.Table.MAP_NODES)] = nodes[keep_n].copy()
            else:
                t_list[int(S.Table.MAP_NODES)] = np.zeros((0, nodes.shape[1]), dtype=np.int32)
            t_list[int(S.Table.MAP_EDGES)] = np.zeros((0, int(S.N_COLS[int(S.Table.MAP_EDGES)])), dtype=np.int32)
            occ_frames.append(
                repack_frame(
                    frame,
                    gvals=g_occ,
                    tables=t_list,
                    drop_ext_tids={int(S.ROUTE_TABLE), int(S.PUB_MAP_NODE_ODDS_TABLE)},
                )
            )
            occ_specs.append((gid, l_zh, l_en, "occlude"))

        elif gid == "other_hand":
            if int(frame.kind) != int(S.Kind.COMBAT):
                continue
            drop_hand = [
                i for i in range(len(cards))
                if int(cards[i, int(S.CardCol.ZONE)]) == int(S.Zone.HAND) and i not in protected_card_rows
            ]
            if not drop_hand:
                continue
            t_list = [_tbl(frame, tid).copy() for tid in range(int(S.N_TABLES))]
            keep = [i for i in range(len(cards)) if i not in drop_hand]
            cmap = {old: new for new, old in enumerate(keep)}
            if not _remap_actions_for_cards(t_list, cmap):
                continue
            t_list[int(S.Table.CARDS)] = cards[keep].copy() if keep else np.zeros((0, cards.shape[1]), dtype=np.int32)
            if len(t_list[int(S.Table.SEATS)]) > acting:
                t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.HAND_COUNT)] = max(
                    0, int(t_list[int(S.Table.SEATS)][acting, int(S.SeatCol.HAND_COUNT)]) - len(drop_hand)
                )
            occ_frames.append(repack_frame(frame, tables=t_list, card_row_map=cmap))
            occ_specs.append((gid, l_zh, l_en, "occlude"))

    return occ_frames, occ_specs, top_rows, alt_rows


def _score_causal_attribution(
    frame: Frame,
    out: Mapping[str, Any],
    attn_np: np.ndarray | None,
    enc: Any,
    occ_specs: list[tuple[str, str, str, str]],
    top_row: int,
    alt_row: int,
    top_rows: list[int],
    alt_rows: list[int],
    vocab: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract causal drivers & attention from batched outputs where row 0 is baseline and rows 1..len(occ_specs) are probes."""
    def _branch_score(logits_arr: np.ndarray, rows: list[int]) -> float | None:
        vals = [float(logits_arr[r]) for r in rows if 0 <= r < len(logits_arr) and math.isfinite(float(logits_arr[r]))]
        return _branch_logsumexp(vals) if vals else None

    base_logits = out["logits"][0]
    bt = _branch_score(base_logits, top_rows)
    ba = _branch_score(base_logits, alt_rows)
    if bt is None or ba is None:
        attn_top, action_attn = _extract_attention_entities(frame, enc.sample(0), attn_np, top_row, alt_row, vocab)
        return [], attn_top, action_attn
    base_margin = bt - ba
    base_pwin = float(out["pwin"][0])
    base_val = float(out["value"][0])

    drivers: list[dict[str, Any]] = []
    for k, (gid, l_zh, l_en, pmode) in enumerate(occ_specs, start=1):
        occ_logits = out["logits"][k]
        z_t = _branch_score(occ_logits, top_rows)
        z_a = _branch_score(occ_logits, alt_rows)
        if z_t is None or z_a is None:
            continue
        occ_margin = z_t - z_a
        d_margin = base_margin - occ_margin
        flipped = bool(base_margin > 0.0 and occ_margin < 0.0)
        d_pwin = base_pwin - float(out["pwin"][k])
        d_val = base_val - float(out["value"][k])
        direction = "supports_top" if d_margin > 0.08 else ("favors_alt" if d_margin < -0.08 else "neutral")
        drivers.append({
            "group": gid,
            "probe_mode": pmode,
            "label_zh": l_zh,
            "label_en": l_en,
            "delta_margin": round(_finite(d_margin), 3),
            "flipped": flipped,
            "delta_pwin": round(_finite(d_pwin), 4),
            "delta_value": round(_finite(d_val), 4),
            "direction": direction,
        })

    drivers.sort(key=lambda d: (not d["flipped"], -abs(d["delta_margin"])))
    attn_top, action_attn = _extract_attention_entities(frame, enc.sample(0), attn_np, top_row, alt_row, vocab)
    return drivers, attn_top, action_attn


def evaluate_causal_attribution(
    model: Any,
    frame: Frame,
    top_row: int,
    alt_row: int,
    vocab: Any,
    catalog: Any,
    bf16_enabled: bool,
    batch_to_fn: Callable[[dict[str, Any], torch.device], dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run batched semantic-group causal occlusion + last-layer attention extraction."""
    occ_frames, occ_specs, top_rows, alt_rows = _build_causal_occlusion_frames(frame, top_row, alt_row, catalog)
    if not top_rows or not alt_rows:
        return [], [], []
    out, attn_np, enc = _batch_forward_eval(
        model, [frame] + occ_frames, bf16_enabled, batch_to_fn, capture_last_attn_row0=True
    )
    return _score_causal_attribution(frame, out, attn_np, enc, occ_specs, top_row, alt_row, top_rows, alt_rows, vocab)


# ---------------------------------------------------------------------------
# 8. Deterministic Veteran-Grade High-Level Synthesis
# ---------------------------------------------------------------------------


_RISK_ZH = {
    "steady_win": "稳健优势",
    "steady_grind": "均衡拉锯",
    "high_upside": "上限爆发型",
    "fragile_tail": "存在崩盘长尾",
    "bimodal_gamble": "双峰豪赌局面",
    "critical_danger": "濒危高压",
}

_RISK_EN = {
    "steady_win": "Steady Edge",
    "steady_grind": "Balanced Grind",
    "high_upside": "High Upside",
    "fragile_tail": "Fragile Tail",
    "bimodal_gamble": "Bimodal Gamble",
    "critical_danger": "Critical Risk",
}

_CONV_ZH = {
    "forced": "唯一合法",
    "locked": "铁必选",
    "clear": "明确偏好",
    "leaning": "温和倾向",
    "knife_edge": "五五开分歧",
}

_CONV_EN = {
    "forced": "Forced",
    "locked": "Locked",
    "clear": "Clear Edge",
    "leaning": "Leaning",
    "knife_edge": "Knife-Edge",
}


def synthesize_expert_brief(
    val_dist: Mapping[str, Any],
    policy_dist: Mapping[str, Any],
    facts: Mapping[str, Any],
    counterfactuals: list[dict[str, Any]],
    causal_drivers: list[dict[str, Any]],
    attention_top: list[dict[str, Any]],
    step_review: Mapping[str, Any] | None = None,
    is_custom_alt: bool = False,
) -> dict[str, Any]:
    """Produce concise, mathematically grounded zh/en expert takeaways (zero generic filler)."""
    conv = str(policy_dist.get("conviction", "clear"))
    margin = float(policy_dist.get("margin_logit", 0.0))
    risk = str(val_dist.get("risk_profile", "steady_grind"))
    q10 = float(val_dist.get("q10", 0.0))
    q50 = float(val_dist.get("q50", 0.0))
    q90 = float(val_dist.get("q90", 0.0))
    std = float(val_dist.get("std", 0.0))
    pcol = float(val_dist.get("p_collapse", 0.0))

    lines_zh: list[str] = []
    lines_en: list[str] = []

    # 1. Distribution Risk Shape
    lines_zh.append(
        f"估值分布【{_RISK_ZH.get(risk, risk)}】：中位 {q50:+.2f}（q10 {q10:+.2f} ~ q90 {q90:+.2f}，σ={std:.2f}），"
        f"崩盘尾概率 P(V<0)={pcol*100:.1f}%。"
    )
    lines_en.append(
        f"Value Dist [{_RISK_EN.get(risk, risk)}]: median {q50:+.2f} (q10 {q10:+.2f}..q90 {q90:+.2f}, σ={std:.2f}), "
        f"collapse P(V<0)={pcol*100:.1f}%."
    )

    # 2. Sharpest Causal Driver or Counterfactual Gap
    headline_tag_zh = f"{_CONV_ZH.get(conv, conv)}(Δz {margin:+.2f})"
    headline_tag_en = f"{_CONV_EN.get(conv, conv)} (Δz {margin:+.2f})"
    driver_short_zh = ""
    driver_short_en = ""

    if counterfactuals:
        best_all = counterfactuals[0]
        non_base = [c for c in counterfactuals if not c.get("is_baseline")]
        base = next((c for c in counterfactuals if c.get("is_baseline")), None)
        if best_all.get("is_baseline") and non_base:
            best_non = non_base[0]
            dpw_n = float(best_non.get("delta_pwin_vs_base", 0.0)) * 100.0
            bname = str(best_all.get("name", "Skip"))
            driver_short_zh = f"反事实最优【{bname}】(最强候选 {best_non['name']} 仅 {dpw_n:+.1f}%)"
            driver_short_en = f"CF best [{bname}] (best alt {best_non['name']} {dpw_n:+.1f}%)"
        elif non_base:
            best_cf = non_base[0]
            dpw = float(best_cf.get("delta_pwin_vs_base", 0.0)) * 100.0
            dq10 = float(best_cf.get("delta_q10_vs_base", 0.0))
            bname = str(best_cf.get("name", "?"))
            driver_short_zh = f"反事实最优【{bname}】胜率 {dpw:+.1f}% / 下限q10 {dq10:+.2f}"
            driver_short_en = f"CF best [{bname}] {dpw:+.1f}% PWin / q10 {dq10:+.2f}"
        parts_zh = []
        parts_en = []
        for c in counterfactuals[:4]:
            c_dpw = float(c.get("delta_pwin_vs_base", 0.0)) * 100.0
            c_dq10 = float(c.get("delta_q10_vs_base", 0.0))
            g_eff = c.get("pwin_per_100g")
            g_str = f" ({g_eff:+.1f}%/100G)" if g_eff is not None else ""
            tag = "基准" if c.get("is_baseline") else f"{c_dpw:+.1f}%胜率, q10{c_dq10:+.2f}{g_str}"
            tag_en = "base" if c.get("is_baseline") else f"{c_dpw:+.1f}% PWin, q10 {c_dq10:+.2f}{g_str}"
            parts_zh.append(f"• {c['name']}（策略{c['policy_prob']*100:.0f}%）→ 胜率{c['cf_pwin']*100:.1f}% [{tag}]")
            parts_en.append(f"• {c['name']} ({c['policy_prob']*100:.0f}%) -> {c['cf_pwin']*100:.1f}% [{tag_en}]")
        lines_zh.append("反事实净值对比：\n" + "\n".join(parts_zh))
        lines_en.append("Counterfactual EV:\n" + "\n".join(parts_en))
        if base is not None and len(non_base) >= 2:
            gap_12 = (non_base[0]["cf_pwin"] - non_base[1]["cf_pwin"]) * 100.0
            if abs(gap_12) < 0.8:
                lines_zh.append(f"前两名反事实胜率仅差 {gap_12:.1f}%，可结合下限 q10 与个人手感灵活取舍。")
                lines_en.append(f"Top-2 counterfactual P(Win) gap is only {gap_12:.1f}% — stylistic tradeoff.")

    if causal_drivers:
        sig = [d for d in causal_drivers if abs(d["delta_margin"]) >= 0.12 or d["flipped"]][:3]
        if sig:
            alt_zh = "对比分支" if is_custom_alt else "次选"
            alt_en = "COMPARED" if is_custom_alt else "ALT"

            def _fmt_driver_zh(d: Mapping[str, Any]) -> str:
                dm = float(d["delta_margin"])
                grp = str(d.get("group", ""))
                pm = str(d.get("probe_mode", ""))
                if d["flipped"]:
                    if grp == "block_pressure":
                        return f"{d['label_zh']}【满盾无伤即翻转选{alt_zh}】(Δz {dm:+.2f})"
                    if grp == "energy_bottleneck":
                        return f"{d['label_zh']}【多1费即翻转选{alt_zh}】(Δz {dm:+.2f})"
                    if grp == "hp_budget":
                        return f"{d['label_zh']}【满血即翻转选{alt_zh}】(Δz {dm:+.2f})"
                    if grp == "gold_budget":
                        tag = f"【清零金币即翻转选{alt_zh}】" if pm == "gold_zero" else f"【金币充裕(+300G)即翻转选{alt_zh}】"
                        return f"{d['label_zh']}{tag}(Δz {dm:+.2f})"
                    if grp == "orbs":
                        return f"{d['label_zh']}【清空充能球即翻转选{alt_zh}】(Δz {dm:+.2f})"
                    return f"{d['label_zh']}【屏蔽即翻转选{alt_zh}】(Δz {dm:+.2f})"
                if dm > 0:
                    return f"{d['label_zh']}→支撑首选(Δz +{dm:.2f})"
                return f"{d['label_zh']}→拉向{alt_zh}(但被首选压过, Δz {dm:+.2f})"

            def _fmt_driver_en(d: Mapping[str, Any]) -> str:
                dm = float(d["delta_margin"])
                grp = str(d.get("group", ""))
                pm = str(d.get("probe_mode", ""))
                if d["flipped"]:
                    if grp == "block_pressure":
                        return f"{d['label_en']} [FULL BLOCK FLIPS TO {alt_en}] (Δz {dm:+.2f})"
                    if grp == "energy_bottleneck":
                        return f"{d['label_en']} [+1 ENERGY FLIPS TO {alt_en}] (Δz {dm:+.2f})"
                    if grp == "hp_budget":
                        return f"{d['label_en']} [FULL HP FLIPS TO {alt_en}] (Δz {dm:+.2f})"
                    if grp == "gold_budget":
                        tag = f"[AT 0G FLIPS TO {alt_en}]" if pm == "gold_zero" else f"[WITH +300G FLIPS TO {alt_en}]"
                        return f"{d['label_en']} {tag} (Δz {dm:+.2f})"
                    if grp == "orbs":
                        return f"{d['label_en']} [WITHOUT ORBS FLIPS TO {alt_en}] (Δz {dm:+.2f})"
                    return f"{d['label_en']} [FLIPS TO {alt_en}] (Δz {dm:+.2f})"
                if dm > 0:
                    return f"{d['label_en']} supports Top1 (Δz +{dm:.2f})"
                return f"{d['label_en']} pulls toward {alt_en.title()} (overcome, Δz {dm:+.2f})"

            d0 = sig[0]
            if not driver_short_zh:
                driver_short_zh = f"主因:{_fmt_driver_zh(d0)}"
                driver_short_en = f"Driver: {_fmt_driver_en(d0)}"
            d_zh = "；".join(_fmt_driver_zh(d) for d in sig)
            d_en = "; ".join(_fmt_driver_en(d) for d in sig)
            lines_zh.append(f"因果归因（对比首选与{alt_zh}）：{d_zh}。")
            lines_en.append(f"Causal drivers (Top1 vs {alt_en.title()}): {d_en}.")

    # 3. Ground-Truth Combat / Route / Pile Facts
    combat = facts.get("combat")
    if isinstance(combat, dict):
        inc = int(combat.get("incoming", 0))
        hp_now = int(combat.get("hp_loss_now", 0))
        hp_min = int(combat.get("hp_loss_min", 0))
        blk_max = int(combat.get("block_reachable", 0))
        lethal_parts = []
        if combat.get("lethal_unavoidable"):
            lethal_parts.append("仅靠手牌无法防死(需交药/斩杀)")
        elif combat.get("lethal_now"):
            lethal_parts.append("当前不防即死")
        kill_foes = [f["name"] for f in combat.get("foes", []) if f.get("killable")]
        if kill_foes:
            lethal_parts.append("本轮可斩杀:" + "/".join(kill_foes))
        pot_saves = [p["name"] for p in combat.get("potions", []) if p.get("saves_lethal") or p.get("kills_all_foes")]
        if pot_saves:
            lethal_parts.append("关键药水:" + "/".join(pot_saves))
        extra = ("｜" + "，".join(lethal_parts)) if lethal_parts else ""
        lines_zh.append(f"本轮精算：来伤 {inc}，当前掉血 {hp_now}，最大可达格挡 {blk_max}（最低掉血 {hp_min}）{extra}。")
        lines_en.append(f"Turn math: incoming {inc}, loss now {hp_now}, max reachable block {blk_max} (min loss {hp_min}).")

        fc_next = combat.get("forecast_next") or []
        if fc_next:
            f0 = fc_next[0]
            lines_zh.append(
                f"下{f0['ahead']}回合意图预报：{f0['foe']} {int(f0['prob']*100)}% {f0['intent']}"
                + (f"（{f0['dmg']}伤）" if f0["dmg"] > 0 else "") + "。"
            )
            lines_en.append(
                f"t+{f0['ahead']} forecast: {f0['foe']} {int(f0['prob']*100)}% {f0['intent']}"
                + (f" ({f0['dmg']} dmg)" if f0["dmg"] > 0 else "") + "."
            )

        pf = combat.get("pile_forecast")
        if isinstance(pf, dict) and (pf.get("draw_n", 0) + pf.get("discard_n", 0)) > 0:
            shuf = "（下轮洗牌）" if pf.get("reshuffle_imminent") else ""
            lines_zh.append(
                f"下轮抽牌超几何{shuf}：抽≥1防 {pf['p_ge1_block']*100:.0f}%，≥1攻 {pf['p_ge1_attack']*100:.0f}%，"
                f"≥1状态/诅咒 {pf['p_ge1_status']*100:.0f}%（均防 {pf['e_block']:.1f} / 均伤 {pf['e_damage']:.1f}）。"
            )
            lines_en.append(
                f"Next-hand hypergeom: P(≥1 blk) {pf['p_ge1_block']*100:.0f}%, P(≥1 atk) {pf['p_ge1_attack']*100:.0f}%, "
                f"P(status) {pf['p_ge1_status']*100:.0f}%."
            )

    route = facts.get("route_ahead")
    if isinstance(route, dict):
        lines_zh.append(
            f"前路压力：距Boss {route['rows_to_boss']} 层，距火堆 {route['rest_dist']} 步（含 {route['elites_to_rest']} 精英/{route['fights_to_rest']} 战），"
            f"距商店 {route['shop_dist']} 步。"
        )
        lines_en.append(
            f"Route ahead: {route['rows_to_boss']} rows to boss, rest in {route['rest_dist']} "
            f"({route['elites_to_rest']} elites/{route['fights_to_rest']} fights), shop in {route['shop_dist']}."
        )

    if attention_top:
        at_str = " / ".join(f"{a['kind']}:{a['name']}({a['weight']*100:.0f}%)" for a in attention_top[:4])
        lines_zh.append(f"模型末层注意力焦点：{at_str}。")
        lines_en.append(f"Last-layer attention: {at_str}.")

    headline_zh = f"{headline_tag_zh}｜{_RISK_ZH.get(risk, risk)}" + (f"｜{driver_short_zh}" if driver_short_zh else "")
    headline_en = f"{headline_tag_en} | {_RISK_EN.get(risk, risk)}" + (f" | {driver_short_en}" if driver_short_en else "")

    # Build diagnostics lines
    deck = facts.get("deck") or {}
    run = facts.get("run") or {}
    build_zh = [
        f"牌组 {deck.get('deck_size', 0)} 张（攻{deck.get('attacks', 0)}/技{deck.get('skills', 0)}/能{deck.get('powers', 0)}/状态诅咒{deck.get('curses_statuses', 0)}），"
        f"基础打防 {deck.get('basic_strikes', 0)}/{deck.get('basic_defends', 0)}，均费 {deck.get('avg_cost', 0):.2f}。",
        f"起手5张卡手率：0防 {deck.get('p_brick_no_block_5', 0)*100:.1f}%｜0攻 {deck.get('p_brick_no_attack_5', 0)*100:.1f}%"
        + (f"｜下次删牌 {deck['next_removal_price']}G" if deck.get("next_removal_price", -1) > 0 else "")
        + (f"｜本幕Boss:{run['boss']}" if run.get("boss") else "") + "。",
    ]
    build_en = [
        f"Deck {deck.get('deck_size', 0)} ({deck.get('attacks', 0)}A/{deck.get('skills', 0)}S/{deck.get('powers', 0)}P), "
        f"basics {deck.get('basic_strikes', 0)}/{deck.get('basic_defends', 0)}, avg cost {deck.get('avg_cost', 0):.2f}.",
        f"5-card brick odds: 0-block {deck.get('p_brick_no_block_5', 0)*100:.1f}% | 0-attack {deck.get('p_brick_no_attack_5', 0)*100:.1f}%.",
    ]

    return {
        "headline_zh": headline_zh,
        "headline_en": headline_en,
        "intent_lines_zh": lines_zh,
        "intent_lines_en": lines_en,
        "build_lines_zh": build_zh,
        "build_lines_en": build_en,
    }


def explain_frame(
    model: Any,
    frame: Frame,
    last_resp: Mapping[str, Any],
    vocab: Any,
    catalog: Any,
    bf16_enabled: bool,
    batch_to_fn: Callable[[dict[str, Any], torch.device], dict[str, Any]],
    *,
    compare_row: int = -1,
    removal_rule: Any = None,
) -> dict[str, Any]:
    """Full on-demand deep explanation for ``op='explain'`` (~15-30 ms on MPS)."""
    t0 = time.perf_counter_ns()
    actions_sorted = list(last_resp.get("actions") or [])
    policy_dist = last_resp.get("policy_dist") or {}
    val_dist = last_resp.get("val_dist") or {}
    facts = last_resp.get("tactical_facts") or extract_tactical_facts(frame, vocab, catalog, removal_rule)

    top_row = int(policy_dist.get("top1_row", actions_sorted[0]["row"] if actions_sorted else -1))
    banned_rows = {int(a["row"]) for a in actions_sorted if a.get("banned")}
    valid_compare = (
        0 <= compare_row < frame.n_actions
        and compare_row != top_row
        and compare_row not in banned_rows
        and (top_row < 0 or _action_equiv_key(frame, compare_row) != _action_equiv_key(frame, top_row))
    )
    alt_row = compare_row if valid_compare else int(
        policy_dist.get("alt_branch_row", policy_dist.get("top2_row", -1))
    )
    if (
        alt_row in banned_rows
        or alt_row == top_row
        or (top_row >= 0 and alt_row >= 0 and _action_equiv_key(frame, alt_row) == _action_equiv_key(frame, top_row))
    ):
        alt_row = -1
        for a in actions_sorted:
            r = int(a["row"])
            if (
                not a.get("banned")
                and r != top_row
                and (top_row < 0 or _action_equiv_key(frame, r) != _action_equiv_key(frame, top_row))
            ):
                alt_row = r
                break

    # Build macro counterfactual frames + causal probe frames and evaluate EVERYTHING in ONE
    # combined batched GPU/MPS forward pass (~2x faster than separate CF & causal batches!).
    cf_frames: list[Frame] = []
    cf_meta: list[dict[str, Any]] = []
    cf_base_idx = 0
    cf_top_row = top_row
    try:
        cf_frames, cf_meta, cf_base_idx, cf_top_row = _build_macro_counterfactual_frames(
            frame, actions_sorted, vocab, catalog, removal_rule=removal_rule
        )
    except Exception as e:
        log.warning("macro counterfactual frame build failed (%s: %s)", type(e).__name__, e)
        cf_frames, cf_meta = [], []

    occ_frames: list[Frame] = []
    occ_specs: list[tuple[str, str, str, str]] = []
    top_rows: list[int] = []
    alt_rows: list[int] = []
    try:
        occ_frames, occ_specs, top_rows, alt_rows = _build_causal_occlusion_frames(
            frame, top_row, alt_row, catalog
        )
    except Exception as e:
        log.warning("causal occlusion frame build failed (%s: %s)", type(e).__name__, e)
        occ_frames, occ_specs, top_rows, alt_rows = [], [], [], []

    counterfactuals: list[dict[str, Any]] = []
    causal_drivers: list[dict[str, Any]] = []
    attention_top: list[dict[str, Any]] = []
    action_attention: list[dict[str, Any]] = []

    has_causal = bool(top_rows and alt_rows)
    has_cf = len(cf_frames) >= 2
    if has_causal or has_cf:
        try:
            combined_frames = [frame] + occ_frames + cf_frames
            out, attn_np, enc = _batch_forward_eval(
                model, combined_frames, bf16_enabled, batch_to_fn, capture_last_attn_row0=True
            )
            if has_causal:
                causal_drivers, attention_top, action_attention = _score_causal_attribution(
                    frame, out, attn_np, enc, occ_specs, top_row, alt_row, top_rows, alt_rows, vocab
                )
            else:
                attention_top, action_attention = _extract_attention_entities(
                    frame, enc.sample(0), attn_np, top_row, alt_row, vocab
                )
            if has_cf:
                cf_offset = 1 + len(occ_frames)
                counterfactuals = _score_macro_counterfactuals(
                    model, out, cf_offset, cf_meta, cf_base_idx, cf_top_row
                )
        except Exception as e:
            log.warning("combined explain forward failed (%s: %s); falling back independently", type(e).__name__, e)
            if has_cf:
                try:
                    counterfactuals = evaluate_macro_counterfactuals(
                        model, frame, actions_sorted, vocab, catalog, bf16_enabled, batch_to_fn,
                        removal_rule=removal_rule,
                    )
                except Exception as e2:
                    log.warning("fallback macro counterfactual failed (%s: %s)", type(e2).__name__, e2)
            if has_causal:
                try:
                    causal_drivers, attention_top, action_attention = evaluate_causal_attribution(
                        model, frame, top_row, alt_row, vocab, catalog, bf16_enabled, batch_to_fn
                    )
                except Exception as e3:
                    log.warning("fallback causal attribution failed (%s: %s)", type(e3).__name__, e3)

    synthesis = synthesize_expert_brief(
        val_dist=val_dist,
        policy_dist=policy_dist,
        facts=facts,
        counterfactuals=counterfactuals,
        causal_drivers=causal_drivers,
        attention_top=attention_top,
        step_review=last_resp.get("step_review"),
        is_custom_alt=(alt_row >= 0 and alt_row != int(policy_dist.get("top2_row", -1))),
    )

    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    return {
        "ok": True,
        "kind": S.Kind(int(frame.kind)).name if int(frame.kind) in S.Kind._value2member_map_ else str(int(frame.kind)),
        "top_row": top_row,
        "alt_row": alt_row,
        "counterfactuals": counterfactuals,
        "causal_drivers": causal_drivers,
        "attention_top": attention_top,
        "action_attention": action_attention,
        "synthesis": synthesis,
        "explain_ms": round(elapsed_ms, 2),
    }
