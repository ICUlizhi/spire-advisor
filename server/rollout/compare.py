"""Compare completed evaluation panels without relaxing baseline identity checks."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

from .contract import Outcome, canonicalize_display_record, display_only_var_ids
from .evaluation import _validate_baseline_reuse
from .metrics import paired_mcnemar, summarize
from .runner import sha256
from .storage import StorageError, TrajectoryArchive, atomic_write


def _baseline_trace(root: Path, episode_id: str, display_ids: Sequence[int] = ()) -> tuple[Any, list[Any], Any]:
    spec, records, result = TrajectoryArchive(root / "trajectories").read(episode_id)
    return spec, [canonicalize_display_record(record, display_ids) for record in records], result


def compare_evaluations(paths: Sequence[Path]) -> dict[str, Any]:
    if len(paths) < 2:
        raise ValueError("at least two completed evaluation reports are required")
    paths = [Path(path).resolve() for path in paths]
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if any(report.get("format") != 1 or not report.get("complete") for report in reports):
        raise ValueError("all evaluation panels must be complete before comparing them")
    first = reports[0]
    for report in reports[1:]:
        _validate_baseline_reuse(first, report)
        if report["config"]["seeds"] != first["config"]["seeds"]:
            raise ValueError("all panels must use the same ordered seed panel")
    seeds = first["config"]["seeds"]
    by_version = []
    for path, report in zip(paths, reports):
        pairs = {pair["seed"]: pair for pair in report["pairs"]}
        if any(pairs.get(seed) is None or pairs[seed]["baseline"] is None or pairs[seed]["candidate"] is None
               for seed in seeds):
            raise ValueError("a panel is missing a baseline or candidate outcome")
        by_version.append(pairs)
    display_ids = ()
    vocab_path = Path(first["config"].get("vocab", "")) / "vocab.json"
    if first["config"].get("vocab") and vocab_path.is_file():
        from spire.vocab import Vocab

        display_ids = display_only_var_ids(Vocab.load(vocab_path))
    byte_identical = 0
    for seed in seeds:
        reference = by_version[0][seed]["baseline"]
        reference_path = paths[0].parent / "trajectories" / f"{reference['episode_id']}.jsonl.gz"
        expected_hash = sha256(reference_path)
        try:
            expected = _baseline_trace(paths[0].parent, reference["episode_id"], display_ids)
        except (OSError, ValueError, StorageError) as exc:
            raise ValueError(f"cannot validate baseline decision trace for {seed}") from exc
        same_bytes = True
        for path, pairs in zip(paths[1:], by_version[1:]):
            current = pairs[seed]["baseline"]
            if current["episode_id"] != reference["episode_id"] or current["outcome"] != reference["outcome"]:
                raise ValueError(f"baseline outcome or identity differs for {seed}")
            actual_hash = sha256(path.parent / "trajectories" / f"{current['episode_id']}.jsonl.gz")
            same_bytes &= actual_hash == expected_hash
            try:
                actual = _baseline_trace(path.parent, current["episode_id"], display_ids)
            except (OSError, ValueError, StorageError) as exc:
                raise ValueError(f"cannot validate baseline decision trace for {seed}") from exc
            if actual != expected:
                raise ValueError(f"baseline decision trace differs for {seed}")
        byte_identical += same_bytes

    def natural(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [item for item in items if Outcome[str(item["outcome"]).upper()] in (Outcome.WIN, Outcome.LOSS)]

    versions = []
    for path, report, pairs in zip(paths, reports, by_version):
        baseline = [pairs[seed]["baseline"] for seed in seeds]
        candidate = [pairs[seed]["candidate"] for seed in seeds]
        versions.append({
            "report": str(path), "model_versions": report.get("model_versions"),
            "checkpoint_sha256": report["config"]["models"]["candidate"]["checkpoints"],
            "baseline_natural": summarize(natural(baseline)), "candidate_natural": summarize(natural(candidate)),
            "paired_with_baseline": paired_mcnemar(baseline, candidate, natural_only=True),
        })
    successive = []
    for index in range(1, len(paths)):
        before_path, after_path = paths[index - 1], paths[index]
        before = [by_version[index - 1][seed]["candidate"] for seed in seeds]
        after = [by_version[index][seed]["candidate"] for seed in seeds]
        successive.append({
            "from": str(before_path), "to": str(after_path),
            **paired_mcnemar(before, after, natural_only=True),
            "mean_floor_delta": math.fsum(item["total_floor"] for item in after) / len(after)
                                - math.fsum(item["total_floor"] for item in before) / len(before),
            "floor_deltas": {seed: by_version[index][seed]["candidate"]["total_floor"]
                             - by_version[index - 1][seed]["candidate"]["total_floor"] for seed in seeds},
        })
    return {
        "format": 1, "seeds": seeds, "baseline_trajectories_verified": len(seeds),
        "baseline_byte_identical": byte_identical,
        "versions": versions, "successive_candidates": successive,
        "per_seed": [{"seed": seed, "baseline": by_version[0][seed]["baseline"],
                      "candidates": [pairs[seed]["candidate"] for pairs in by_version]} for seed in seeds],
        "interpretation": "Natural outcomes with identical baseline specs and decision traces; transport timing is "
                          "not semantic state. Small panels show paired changes, not established improvements.",

    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare_evaluations(args.reports)
    if args.output:
        atomic_write(args.output, (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode())
    print(json.dumps({"baseline_trajectories_verified": result["baseline_trajectories_verified"],
                      "baseline_byte_identical": result["baseline_byte_identical"], "versions": result["versions"], "successive_candidates": result["successive_candidates"],
                      "output": str(args.output) if args.output else None}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
