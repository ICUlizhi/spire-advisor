from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Callable, Iterable, Mapping, Sequence

from .contract import DecisionRecord, Outcome


def wilson_interval(wins: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total < 0 or not 0 <= wins <= total or z <= 0:
        raise ValueError("invalid binomial counts")
    if total == 0:
        return (0.0, 0.0)
    p = wins / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - radius), min(1.0, centre + radius))


def entropy(probabilities: Iterable[float]) -> float:
    probs = tuple(float(p) for p in probabilities)
    if any(not math.isfinite(p) or p < 0 for p in probs):
        raise ValueError("invalid probabilities")
    total = math.fsum(probs)
    if abs(total - 1.0) > 1e-6:
        raise ValueError("probabilities must sum to one")
    return -math.fsum(p * math.log(p) for p in probs if p > 0)


def jensen_shannon(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    keys = set(left) | set(right)
    p = {key: float(left.get(key, 0.0)) for key in keys}
    q = {key: float(right.get(key, 0.0)) for key in keys}
    if any(not math.isfinite(v) or v < 0 for v in (*p.values(), *q.values())):
        raise ValueError("invalid distribution")
    if abs(math.fsum(p.values()) - 1) > 1e-6 or abs(math.fsum(q.values()) - 1) > 1e-6:
        raise ValueError("distributions must sum to one")
    mid = {key: (p[key] + q[key]) / 2 for key in keys}
    return entropy(mid.values()) - (entropy(p.values()) + entropy(q.values())) / 2


def conditional_action_jsd(
    records: Sequence[DecisionRecord], condition: Callable[[DecisionRecord], str] | None = None,
) -> float:
    """Between-condition action divergence on shared observations and legal action sets."""
    if condition is None:
        condition = lambda r: r.skill_id
    by_context: dict[tuple[str, tuple[str, ...]], dict[str, list[dict[str, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in records:
        signature = tuple(c.action.key for c in record.candidates)
        dist = {c.action.key: c.probability for c in record.candidates}
        by_context[(record.observation_sha256, signature)][condition(record)].append(dist)
    shared = [groups for groups in by_context.values() if len(groups) > 1]
    if not shared:
        raise ValueError("no observation is shared by different policy conditions")
    names = sorted({name for groups in shared for name in groups})
    pooled = 0.0
    for groups in shared:
        dists = []
        for name in names:
            if name not in groups:
                raise ValueError("conditions must all cover each shared observation")
            samples = groups[name]
            dists.append({key: math.fsum(sample[key] for sample in samples) / len(samples)
                          for key in samples[0]})
        average = {key: math.fsum(d[key] for d in dists) / len(dists) for key in dists[0]}
        pooled += entropy(average.values()) - math.fsum(entropy(d.values()) for d in dists) / len(dists)
    return pooled / len(shared)


def skill_condition_report(
    records: Sequence[DecisionRecord], vocab: Any, conditions: Mapping[str, Any],
) -> dict[str, Any]:
    from spire.proto import parse_frame

    by_condition: dict[str, dict[str, int]] = {}
    contexts: dict[str, set[str]] = defaultdict(set)
    for record in records:
        if record.frame is None:
            raise ValueError("skill-condition evaluation needs the original frame, not just its hash")
        if record.skill_id not in conditions:
            raise ValueError(f"no condition definition for {record.skill_id}")
        mask, relaxed = conditions[record.skill_id].masked(parse_frame(record.frame), vocab)
        relaxed = relaxed or record.condition_relaxed
        if not relaxed and not mask[record.action_index]:
            raise ValueError("a recorded action violates its skill condition")
        stats = by_condition.setdefault(record.skill_id, {"decisions": 0, "affected_decisions": 0,
                                                           "masked_candidates": 0, "relaxed_decisions": 0})
        stats["decisions"] += 1
        stats["relaxed_decisions"] += int(relaxed)
        stats["affected_decisions"] += int(not mask.all() and not relaxed)
        stats["masked_candidates"] += int((~mask).sum() if not relaxed else 0)
        contexts[record.observation_sha256].add(record.skill_id)
    shared = sum(len(names) > 1 for names in contexts.values())
    return {"conditions": by_condition, "shared_contexts": shared,
            "jsd": conditional_action_jsd(records) if shared else None}


def decision_diagnostics(records: Sequence[DecisionRecord]) -> dict[str, Any]:
    from spire.schema import G, Kind, Verb

    verbs = Counter(Verb(record.chosen.action.verb).name for record in records)
    frames = [record.frame for record in records if record.frame is not None]
    rounds = []
    floors = []
    kinds = Counter()
    for payload in frames:
        from spire.proto import parse_frame

        frame = parse_frame(payload, verify_hashes=True)
        if frame.gvals[int(G.IN_COMBAT)]:
            rounds.append(int(frame.gvals[int(G.COMBAT_ROUND)]))
        floors.append(int(frame.gvals[int(G.TOTAL_FLOOR)]))
        kind = int(frame.gvals[int(G.KIND)])
        kinds[Kind(kind).name if kind in iter(Kind) else str(kind)] += 1
    result: dict[str, Any] = {
        "decisions": len(records), "unique_observations": len({record.observation_sha256 for record in records}),
        "repeated_observation_decisions": len(records) - len({record.observation_sha256 for record in records}),
        "verb_counts": dict(sorted(verbs.items())), "frames_included": bool(frames),
    }
    if records:
        result["last_decision"] = {"step_id": records[-1].step_id, "verb": Verb(records[-1].chosen.action.verb).name,
                                   "seat": records[-1].chosen.action.seat}
    if frames:
        result["max_combat_round"] = max(rounds) if rounds else None
        result["last_floor"] = floors[-1]
        result["kind_counts"] = dict(sorted(kinds.items()))
    return result


def card_usage(records: Sequence[DecisionRecord], vocab: Any) -> dict[str, Any]:
    from spire.proto import parse_frame
    from spire.schema import CardCol, OptionCol, OptionKind, Table, Verb

    played: Counter[str] = Counter()
    picked: Counter[str] = Counter()
    seats: dict[int, dict[str, Counter[str]]] = defaultdict(lambda: {"played_card_actions": Counter(),
                                                                       "picked_cards": Counter()})
    for record in records:
        if record.frame is None:
            raise ValueError("card usage needs the original public frames")
        frame = parse_frame(record.frame, verify_hashes=True)
        action = record.chosen.action
        card_row = -1
        category = None
        if action.source_table == int(Table.CARDS) and action.verb in (int(Verb.PLAY_CARD), int(Verb.PICK_OFFER_CARD)):
            card_row = action.source_row
            category = "played_card_actions" if action.verb == int(Verb.PLAY_CARD) else "picked_cards"
        elif action.verb == int(Verb.CHOOSE_OPTION) and action.source_table == int(Table.OPTIONS):
            options = frame.table(Table.OPTIONS)
            if 0 <= action.source_row < len(options):
                option = options[action.source_row]
                if int(option[int(OptionCol.KIND)]) == int(OptionKind.SHOP_ENTRY) and \
                        int(option[int(OptionCol.REF_TABLE)]) == int(Table.CARDS):
                    card_row = int(option[int(OptionCol.REF_ROW)])
                    category = "picked_cards"
        if category is None:
            continue
        cards = frame.table(Table.CARDS)
        if not 0 <= card_row < len(cards):
            raise ValueError("a recorded card action has an invalid source row")
        name = vocab.name("card", int(cards[card_row, int(CardCol.CARD_ID)]))
        target = played if category == "played_card_actions" else picked
        target[name] += 1
        seats[action.seat][category][name] += 1
    return {
        "play_actions": sum(played.values()), "card_picks": sum(picked.values()),
        "unique_played_cards": len(played), "unique_picked_cards": len(picked),
        "played_card_actions": dict(sorted(played.items())), "picked_cards": dict(sorted(picked.items())),
        "by_seat": {str(seat): {kind: dict(sorted(counts.items())) for kind, counts in groups.items()}
                    for seat, groups in sorted(seats.items())},
    }


def merge_card_usage(usages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    played: Counter[str] = Counter()
    picked: Counter[str] = Counter()
    seats: dict[int, dict[str, Counter[str]]] = defaultdict(lambda: {"played_card_actions": Counter(),
                                                                       "picked_cards": Counter()})
    for usage in usages:
        played.update(usage["played_card_actions"])
        picked.update(usage["picked_cards"])
        for seat, groups in usage["by_seat"].items():
            for category in ("played_card_actions", "picked_cards"):
                seats[int(seat)][category].update(groups[category])
    return {
        "play_actions": sum(played.values()), "card_picks": sum(picked.values()),
        "unique_played_cards": len(played), "unique_picked_cards": len(picked),
        "played_card_actions": dict(sorted(played.items())), "picked_cards": dict(sorted(picked.items())),
        "by_seat": {str(seat): {kind: dict(sorted(counts.items())) for kind, counts in groups.items()}
                    for seat, groups in sorted(seats.items())},
    }


def _outcome(item: Any) -> Outcome:
    value = item.get("outcome") if isinstance(item, Mapping) else getattr(item, "outcome")
    return value if isinstance(value, Outcome) else Outcome[str(value).upper()]


def _seed(item: Any) -> str:
    if isinstance(item, Mapping):
        if "seed" in item:
            return str(item["seed"])
        return str(item["spec"]["seed"])
    return str(item.seed)


def summarize(items: Iterable[Any]) -> dict[str, Any]:
    counts = {outcome.name.lower(): 0 for outcome in Outcome}
    floors: list[int] = []
    for item in items:
        outcome = _outcome(item)
        counts[outcome.name.lower()] += 1
        if isinstance(item, Mapping):
            floors.append(int(item.get("total_floor", item.get("result", {}).get("total_floor", 0))))
        else:
            floors.append(int(item.total_floor))
    evaluated = counts["win"] + counts["loss"] + counts["truncated"]
    lo, hi = wilson_interval(counts["win"], evaluated)
    return {**counts, "evaluated": evaluated, "win_rate": counts["win"] / evaluated if evaluated else None,
            "wilson95": [lo, hi], "mean_floor": math.fsum(floors) / len(floors) if floors else None}


def mcnemar_exact(b: int, c: int) -> float:
    if b < 0 or c < 0:
        raise ValueError("discordant counts cannot be negative")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_tail = math.log(math.fsum(math.comb(n, i) for i in range(k + 1))) - n * math.log(2)
    return min(1.0, 2.0 * math.exp(log_tail))


def paired_mcnemar(before: Iterable[Any], after: Iterable[Any], *, natural_only: bool = False) -> dict[str, Any]:
    def index(items: Iterable[Any]) -> dict[str, Outcome]:
        out: dict[str, Outcome] = {}
        for item in items:
            seed = _seed(item)
            if seed in out:
                raise ValueError(f"duplicate paired seed {seed}; preserve its cluster instead")
            out[seed] = _outcome(item)
        return out

    left, right = index(before), index(after)
    paired_seeds = sorted(set(left) & set(right))
    b = c = missing = 0
    for seed in paired_seeds:
        if not left[seed].counts_in_evaluation or not right[seed].counts_in_evaluation or (
                natural_only and (left[seed] not in (Outcome.WIN, Outcome.LOSS)
                                  or right[seed] not in (Outcome.WIN, Outcome.LOSS))):
            missing += 1
            continue
        old = left[seed] is Outcome.WIN
        new = right[seed] is Outcome.WIN
        b += old and not new
        c += new and not old
    return {"pairs": len(paired_seeds), "before_only": len(set(left) - set(right)),
            "after_only": len(set(right) - set(left)), "excluded_incomplete": missing,
            "natural_only": natural_only, "win_to_nonwin": b, "nonwin_to_win": c,
            "mcnemar_exact_p": mcnemar_exact(b, c)}
