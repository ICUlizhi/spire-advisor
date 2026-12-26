from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from .contract import ActionRef, DecisionRecord


@dataclass(frozen=True)
class CandidateComparison:
    top: ActionRef
    alternative: ActionRef
    top_probability: float
    alternative_probability: float
    probability_gap: float
    log_odds_gap: float | None
    entropy: float
    value_gap: float | None
    evidence: str
    causal: bool = False


def compare_candidates(
    record: DecisionRecord, candidate_values: Mapping[int, float] | None = None,
) -> CandidateComparison:
    if len(record.candidates) < 2:
        raise ValueError("a comparison needs at least two legal candidates")
    ranked = sorted(record.candidates, key=lambda c: (-c.probability, c.action.index))
    top, alternative = ranked[:2]
    p, q = top.probability, alternative.probability
    value_gap = None
    if candidate_values is not None:
        indices = (top.action.index, alternative.action.index)
        if all(i in candidate_values and math.isfinite(candidate_values[i]) for i in indices):
            value_gap = candidate_values[indices[0]] - candidate_values[indices[1]]
    log_odds_gap = math.log(p / q) if p > 0 and q > 0 else None
    return CandidateComparison(
        top.action, alternative.action, p, q, p - q, log_odds_gap, record.entropy,
        value_gap, "model_revaluation" if value_gap is not None else "policy_distribution",
    )


def entity_references(action: ActionRef) -> tuple[tuple[int, int], ...]:
    from spire.schema import Table

    refs = [(action.source_table, action.source_row)] if action.source_table >= 0 and action.source_row >= 0 else []
    if action.target_row >= 0:
        refs.append((int(Table.CREATURES), action.target_row))
    return tuple(refs)
