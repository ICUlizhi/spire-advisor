from __future__ import annotations

from typing import Any

from .contract import EpisodeResult, EpisodeSpec, Outcome


def validate_initial_frame(frame: Any, spec: EpisodeSpec, vocab: Any) -> None:
    from spire.schema import G

    if not frame.is_obs:
        raise ValueError("a new rollout must start with an OBS frame")
    if frame.n_seats != len(spec.characters):
        raise ValueError(f"expected {len(spec.characters)} seats, got {frame.n_seats}")
    mode_id = int(frame.gvals[int(G.GAME_MODE)])
    names = {value: key.lower() for key, value in vocab.categories["enum:GameMode"].index.items()}
    actual_mode = names.get(mode_id)
    if actual_mode != spec.mode:
        raise ValueError(f"requested {spec.mode}, host returned {actual_mode!r}; ordinary A10 is not Dread")
    ascension = int(frame.gvals[int(G.ASCENSION)])
    if spec.mode == "dread" and ascension != 10:
        raise ValueError(f"Dread must be A10, host returned A{ascension}")


def result_from_terminal(frame: Any) -> EpisodeResult:
    from spire.schema import G, Result, SeatCol, Table, TerminalReason

    if not frame.is_terminal:
        raise ValueError("expected a TERMINAL frame")
    g = frame.gvals
    reason = int(g[int(G.TERMINAL_REASON)])
    if frame.result == int(Result.WIN):
        outcome = Outcome.WIN
    elif frame.result == int(Result.ABORTED):
        outcome = Outcome.ABORTED
    elif reason in (int(TerminalReason.DECISION_CAP), int(TerminalReason.COMBAT_TURN_CAP),
                    int(TerminalReason.OTHER_TRUNCATION)):
        outcome = Outcome.TRUNCATED
    else:
        outcome = Outcome.LOSS
    seats = frame.table(Table.SEATS)
    return EpisodeResult(
        outcome=outcome,
        total_floor=int(g[int(G.TOTAL_FLOOR)]),
        truncated_by=TerminalReason(reason).name.lower() if outcome is Outcome.TRUNCATED else None,
        failure=f"host_abort_reason_{int(g[int(G.ABORT_REASON)])}" if outcome is Outcome.ABORTED else None,
        final_hps=tuple(int(row[int(SeatCol.HP)]) for row in seats),
    )
