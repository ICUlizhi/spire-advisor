from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

from .contract import DecisionRecord, EpisodeResult, EpisodeSpec, Outcome

_FORMAT_VERSION = 1
_HIDDEN_FLAG = 1 << 10


class StorageError(RuntimeError):
    pass


def _line(kind: str, data: Any) -> bytes:
    return (json.dumps({"record": kind, "data": data}, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False) + "\n").encode("utf-8")


def _sync_directory(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        # Windows does not allow fsync on a directory handle.
        pass


def atomic_write(path: Path, data: bytes) -> None:
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        _sync_directory(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _decode_event(line: bytes) -> dict[str, Any]:
    try:
        event = json.loads(line)
    except (ValueError, UnicodeDecodeError) as exc:
        raise StorageError("a complete trajectory line is malformed") from exc
    if not isinstance(event, dict) or event.get("record") not in ("header", "decision", "result"):
        raise StorageError("unknown trajectory event")
    return event


class TrajectoryArchive:
    """One actor's durable archive; use a separate root for every actor process."""

    def __init__(self, root: str | Path, *, include_frames: bool = True, private: bool = False) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.include_frames = include_frames
        self.private = private
        self.manifest_path = self.root / "manifest.json"
        self._lock = threading.RLock()
        self._manifest = self._read_manifest()
        self._recover_orphans()

    def _read_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {"version": _FORMAT_VERSION, "episodes": {}}
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise StorageError(f"cannot read {self.manifest_path}") from exc
        if data.get("version") != _FORMAT_VERSION or not isinstance(data.get("episodes"), dict):
            raise StorageError("unsupported trajectory manifest")
        return data

    def _save_manifest(self) -> None:
        with self._lock:
            atomic_write(self.manifest_path, json.dumps(self._manifest, sort_keys=True, indent=2,
                                                       ensure_ascii=False).encode("utf-8") + b"\n")

    def _read_stream(self, stream: BinaryIO, *, partial: bool) -> tuple[EpisodeSpec, list[DecisionRecord],
                                                                       EpisodeResult | None, int]:
        spec = None
        records: list[DecisionRecord] = []
        result = None
        complete_bytes = 0
        for raw in stream:
            if partial and not raw.endswith(b"\n"):
                break
            complete_bytes += len(raw)
            event = _decode_event(raw)
            kind, data = event["record"], event["data"]
            if spec is None:
                if kind != "header":
                    raise StorageError("the first trajectory event must be its header")
                spec = EpisodeSpec.from_dict(data["spec"])
                continue
            if result is not None:
                raise StorageError("trajectory has events after its result")
            if kind == "decision":
                record = DecisionRecord.from_dict(data)
                if record.step_id != len(records):
                    raise StorageError("non-contiguous decision step ids")
                records.append(record)
            elif kind == "result":
                result = EpisodeResult.from_dict(data)
            else:
                raise StorageError("duplicate trajectory header")
        if spec is None:
            raise StorageError("empty trajectory has no header")
        return spec, records, result, complete_bytes

    def _read_partial(self, path: Path) -> tuple[EpisodeSpec, list[DecisionRecord], EpisodeResult | None]:
        with path.open("rb") as stream:
            spec, records, result, complete = self._read_stream(stream, partial=True)
        if complete != path.stat().st_size:
            with path.open("r+b") as stream:
                stream.truncate(complete)
                stream.flush()
                os.fsync(stream.fileno())
        return spec, records, result

    def _read_final(self, path: Path) -> tuple[EpisodeSpec, list[DecisionRecord], EpisodeResult]:
        try:
            with gzip.open(path, "rb") as stream:
                spec, records, result, _ = self._read_stream(stream, partial=False)
        except (OSError, ValueError) as exc:
            raise StorageError(f"cannot read completed trajectory {path}") from exc
        if result is None:
            raise StorageError("completed trajectory has no outcome")
        if path.stem != spec.episode_id + ".jsonl":
            raise StorageError("trajectory filename does not match its environment and episode spec")
        return spec, records, result

    def _entry(self, spec: EpisodeSpec, records: int, result: EpisodeResult, path: Path) -> dict[str, Any]:
        return {
            "episode_id": spec.episode_id, "file": path.name, "sha256": _digest(path),
            "bytes": path.stat().st_size, "decisions": records, "spec": spec.to_dict(),
            "result": result.to_dict(), "training_eligible": result.training_eligible,
            "visibility": "private" if self.private else "public",
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }

    def _recover_orphans(self) -> None:
        changed = False
        for path in self.root.glob("*.jsonl.gz"):
            spec, records, result = self._read_final(path)
            entry = self._manifest["episodes"].get(spec.episode_id)
            if entry is None:
                entry = self._entry(spec, len(records), result, path)
                self._manifest["episodes"][spec.episode_id] = entry
                changed = True
            else:
                if entry["spec"] != spec.to_dict() or EpisodeResult.from_dict(entry["result"]) != result:
                    raise StorageError(f"manifest and trajectory disagree for {spec.episode_id}")
                if entry["file"] != path.name or entry["sha256"] != _digest(path):
                    raise StorageError(f"trajectory content hash mismatch for {spec.episode_id}")
        if changed:
            self._save_manifest()

    def begin(self, spec: EpisodeSpec, *, resume: bool = True) -> EpisodeWriter | None:
        if spec.environment.reset_flags & _HIDDEN_FLAG and not self.private:
            raise ValueError("hidden critic observations require a private archive")
        with self._lock:
            previous = self._manifest["episodes"].get(spec.episode_id)
            if previous is not None:
                if previous["spec"] != spec.to_dict():
                    raise StorageError("episode id collision")
                return None
            partial = self.root / f"{spec.episode_id}.partial"
            records: list[DecisionRecord] = []
            result = None
            if partial.exists():
                if not resume:
                    raise FileExistsError(f"unfinished episode already exists: {partial}")
                old_spec, records, result = self._read_partial(partial)
                if old_spec != spec:
                    raise StorageError("partial trajectory belongs to a different episode")
                stream = partial.open("ab")
            else:
                header = _line("header", {"version": _FORMAT_VERSION, "spec": spec.to_dict()})
                atomic_write(partial, header)
                stream = partial.open("ab")
            return EpisodeWriter(self, spec, partial, stream, records, result)

    def _publish(self, writer: EpisodeWriter, result: EpisodeResult) -> dict[str, Any]:
        with self._lock:
            previous = self._manifest["episodes"].get(writer.spec.episode_id)
            if previous is not None:
                if previous["spec"] != writer.spec.to_dict():
                    raise StorageError("episode id collision")
                return previous
            final = self.root / f"{writer.spec.episode_id}.jsonl.gz"
            if final.exists():
                raise StorageError(f"refusing to overwrite {final}")
            temp = self.root / f".{final.name}.{uuid.uuid4().hex}.tmp"
            try:
                with temp.open("xb") as raw:
                    with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as packed:
                        with writer.partial.open("rb") as source:
                            shutil.copyfileobj(source, packed)
                    raw.flush()
                    os.fsync(raw.fileno())
                os.replace(temp, final)
                _sync_directory(self.root)
                entry = self._entry(writer.spec, len(writer.records), result, final)
                self._manifest["episodes"][writer.spec.episode_id] = entry
                self._save_manifest()
                writer.partial.unlink()
                return entry
            finally:
                temp.unlink(missing_ok=True)

    def recover_incomplete(self, reason: str = "process_interrupted") -> list[dict[str, Any]]:
        if not reason:
            raise ValueError("an interrupted episode needs an explicit failure reason")
        recovered = []
        for path in sorted(self.root.glob("*.partial")):
            spec, _, result = self._read_partial(path)
            writer = self.begin(spec)
            if writer is None:
                continue
            entry = writer.finish(result) if result is not None else writer.abort(reason)
            recovered.append(entry)
        return recovered

    def read(self, episode_id: str, *, verify: bool = True) -> tuple[EpisodeSpec, list[DecisionRecord], EpisodeResult]:
        entry = self._manifest["episodes"].get(episode_id)
        if entry is None:
            raise KeyError(episode_id)
        path = self.root / entry["file"]
        if verify and (entry["sha256"] != _digest(path) or entry["bytes"] != path.stat().st_size):
            raise StorageError(f"trajectory content hash mismatch for {episode_id}")
        with gzip.open(path, "rb") as stream:
            spec, records, result, _ = self._read_stream(stream, partial=False)
        if result is None:
            raise StorageError("missing result")
        return spec, records, result


class EpisodeWriter:
    def __init__(self, archive: TrajectoryArchive, spec: EpisodeSpec, partial: Path, stream: BinaryIO | None,
                 records: list[DecisionRecord], result: EpisodeResult | None) -> None:
        self.archive = archive
        self.spec = spec
        self.partial = partial
        self.records = records
        self.result = result
        self._stream = stream
        self._entry: dict[str, Any] | None = None

    @property
    def resume_from(self) -> int:
        return len(self.records)

    def append(self, record: DecisionRecord) -> None:
        if self.result is not None or self._stream is None:
            raise RuntimeError("cannot append to a closed episode")
        if record.step_id != len(self.records):
            raise ValueError(f"expected step {len(self.records)}, got {record.step_id}")
        if record.frame is not None and not self.archive.include_frames:
            record = DecisionRecord.from_dict({k: v for k, v in record.to_dict().items() if k != "frame_b64"})
        self._stream.write(_line("decision", record.to_dict()))
        self._stream.flush()
        os.fsync(self._stream.fileno())
        self.records.append(record)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def finish(self, result: EpisodeResult) -> dict[str, Any]:
        if self._entry is not None:
            return self._entry
        try:
            if self.result is None:
                self.result = result
                if self._stream is None:
                    raise RuntimeError("a recovered completed trajectory has no writable stream")
                self._stream.write(_line("result", result.to_dict()))
                self._stream.flush()
                os.fsync(self._stream.fileno())
        finally:
            if self._stream is not None:
                self._stream.close()
                self._stream = None
        self._entry = self.archive._publish(self, self.result)
        return self._entry

    def truncate(self, reason: str, *, floor: int = 0) -> dict[str, Any]:
        return self.finish(EpisodeResult(Outcome.TRUNCATED, total_floor=floor, truncated_by=reason))

    def abort(self, reason: str) -> dict[str, Any]:
        return self.finish(EpisodeResult(Outcome.ABORTED, failure=reason))

    def __enter__(self) -> EpisodeWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self.result is not None and self._stream is None and self._entry is None:
            self.finish(self.result)
        elif self.result is None:
            if exc is None:
                self.truncate("writer_closed")
            else:
                self.abort(f"{type(exc).__name__}: {exc}")
