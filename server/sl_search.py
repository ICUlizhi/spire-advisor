from __future__ import annotations

import json
import logging
import os
import queue
import struct
import subprocess
import threading
from pathlib import Path
from typing import Any

log = logging.getLogger("advisor_server.sl")
_REPO = Path(__file__).resolve().parents[1]
_HOST_LAUNCH = _REPO / "sl-search-host.json"


def _resolve(path: str) -> Path:
    result = Path(path)
    return result if result.is_absolute() else (_REPO / result).resolve()


def _read_exact(stream, count: int) -> bytes:
    data = bytearray()
    while len(data) < count:
        chunk = stream.read(count - len(data))
        if not chunk:
            raise EOFError(f"shadow host closed after {len(data)}/{count} bytes")
        data.extend(chunk)
    return bytes(data)


class ShadowHost:
    def __init__(self) -> None:
        launch_path = _HOST_LAUNCH if _HOST_LAUNCH.is_file() else Path.home() / ".spireadvisor" / "sl-search-host.json"
        if not launch_path.is_file():
            raise FileNotFoundError("legacy external SL host is not configured; native Combat Solver bridge is preferred")
        launch = json.loads(launch_path.read_text(encoding="utf-8"))
        bundled = _REPO / "shadow-host"
        self.env = dict(os.environ)
        if (bundled / "host" / "SpireHost.exe").is_file():
            dist = bundled / "host"
            self.env["SPIREHOST_GAME_DIR"] = str(bundled / "game")
        else:
            dist = _resolve(launch["dist"])
            self.env["SPIREHOST_GAME_DIR"] = str(_resolve(launch["game_dir"]))
        if not dist.is_dir():
            raise FileNotFoundError(f"sl-exact host dist not found: {dist}")
        self.command = [str(dist / "SpireHost.exe"), "--shadow-serve"]
        dotnet_root = _resolve(launch["dotnet_root"])
        if dotnet_root.is_dir():
            self.env["DOTNET_ROOT"] = str(dotnet_root)
            self.env["DOTNET_ROOT_X64"] = str(dotnet_root)
        log_dir = Path.home() / ".spireadvisor" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = (log_dir / "sl_shadow.log").open("ab")
        self.proc: subprocess.Popen[bytes] | None = None
        self.replies: queue.Queue[tuple[int, bytes | str]] = queue.Queue()
        self.reader: threading.Thread | None = None

    def __enter__(self) -> ShadowHost:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def start(self) -> None:
        if self.proc is not None:
            return
        self.log_file.write((f"\n--- {self.command} ---\n").encode("utf-8"))
        self.log_file.flush()
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log_file,
            env=self.env,
            creationflags=creationflags,
        )
        self.reader = threading.Thread(target=self._read_loop, name="sl-shadow-reader", daemon=True)
        self.reader.start()

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait(timeout=1)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=1)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            try:
                proc.wait(timeout=1)
            except Exception:
                pass
        if self.reader is not None:
            self.reader.join(timeout=1)
            self.reader = None
        self.log_file.close()

    def _read_loop(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        try:
            stream = self.proc.stdout
            while True:
                head = _read_exact(stream, 4)
                (length,) = struct.unpack_from("<I", head)
                if length <= 0 or length > 16 * 1024 * 1024:
                    raise ValueError(f"invalid shadow packet length {length}")
                payload = _read_exact(stream, length)
                tag = payload[0]
                if tag in (1, 2):
                    self.replies.put((tag, payload[1:]))
                else:
                    self.replies.put((0, payload))
        except Exception as exc:
            self.replies.put((-1, str(exc)))

    def send(self, request: dict[str, Any]) -> None:
        self.start()
        assert self.proc is not None and self.proc.stdin is not None
        payload = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.proc.stdin.write(struct.pack("<I", len(payload)) + payload)
        self.proc.stdin.flush()

    def run(self, request: dict[str, Any], infer) -> tuple[dict[str, Any], bytes]:
        self.send(request)
        last_obs = b""
        while True:
            tag, payload = self.replies.get(timeout=90)
            if tag == -1:
                raise RuntimeError(f"shadow host failed: {payload}")
            if tag == 0:
                continue
            if tag == 1:
                last_obs = payload  # type: ignore[assignment]
                response = infer(last_obs)
                actions = response.get("actions") or []
                if not actions:
                    raise RuntimeError("model returned no legal action during rollout")
                row = int(actions[0]["row"])
                assert self.proc is not None and self.proc.stdin is not None
                self.proc.stdin.write(struct.pack("<i", row))
                self.proc.stdin.flush()
                continue
            if tag != 2:
                continue
            (json_len,) = struct.unpack_from("<I", payload, 0)
            summary = json.loads(payload[4 : 4 + json_len].decode("utf-8"))
            trailing = payload[4 + json_len :]
            return summary, trailing or last_obs


def _as_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, str):
        return int(value, 0)
    return int(value)


def _score(engine, header: dict[str, Any], summary: dict[str, Any], trailing: bytes, index: int, row: int) -> dict[str, Any]:
    status = str(summary.get("status", ""))
    if not summary.get("hash_match") or not trailing:
        return {
            "row": row,
            "status": status or "error",
            "detail": summary.get("detail", "missing OBS frame"),
            "hash_match": False,
        }
    response = engine.infer(
        req_id=_as_int(header.get("id"), 1) * 1000 + index,
        game=f"{header.get('game', 'sl')}:branch:{index}",
        frame_bytes=trailing,
        prev_action=-1,
        prev_step_id=None,
        reset_flags=_as_int(header.get("reset_flags"), 0) or None,
        peek=True,
        game_mode=header.get("game_mode"),
    )
    pwin = response.get("pwin")
    value = response.get("value")
    return {
        "row": row,
        "status": status,
        "detail": summary.get("detail", ""),
        "hash_match": bool(summary.get("hash_match", False)),
        "died": status == "wiped",
        "combat_ended": status in ("won", "run_won"),
        "pwin": float(pwin) if isinstance(pwin, (int, float)) else None,
        "value": float(value) if isinstance(value, (int, float)) else None,
        "hp_after": _as_int(summary.get("hp_after"), 0),
        "max_hp_after": _as_int(summary.get("max_hp"), 0),
        "potions_after": _as_int(summary.get("potions_after"), 0),
        "floor_after": _as_int(summary.get("floor_after"), 0),
        "act_after": _as_int(summary.get("act_after"), 0),
        "steps": _as_int(summary.get("steps"), 0),
        "turns": _as_int(summary.get("turns"), 0),
        "total_ms": summary.get("total_ms", 0),
    }


def _better(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a["died"] != b["died"]:
        return not a["died"]
    ap, bp = a["pwin"], b["pwin"]
    if ap is not None and bp is not None and ap != bp:
        return ap > bp
    if a["combat_ended"] != b["combat_ended"]:
        return a["combat_ended"]
    if (ap is None) != (bp is None):
        return ap is not None
    av, bv = a["value"], b["value"]
    if av is not None and bv is not None and av != bv:
        return av > bv
    if a["hp_after"] != b["hp_after"]:
        return a["hp_after"] > b["hp_after"]
    if a["potions_after"] != b["potions_after"]:
        return a["potions_after"] > b["potions_after"]
    return a["steps"] < b["steps"]


def search(engine, header: dict[str, Any], frame_bytes: bytes) -> dict[str, Any]:
    request_id = _as_int(header.get("id"), 1)
    expected_hash = str(header.get("expected_obs_hash", "0"))
    save_json = header.get("save_json")
    if not isinstance(save_json, str) or not save_json.strip():
        raise ValueError("sl_search requires save_json")
    replay = [_as_int(row, -1) for row in header.get("replay_actions", [])]
    if any(row < 0 for row in replay):
        raise ValueError("replay_actions contains an unresolved action")
    candidates = [_as_int(row, -1) for row in header.get("candidate_rows", [])]
    candidates = list(dict.fromkeys(candidates))
    if not candidates or any(row < 0 for row in candidates):
        raise ValueError("candidate_rows must contain valid action rows")
    max_steps = max(1, min(32, _as_int(header.get("max_steps"), 8)))
    log.info("sl search start: id=%d replay=%s candidates=%s", request_id, replay, candidates)
    reset_flags = _as_int(header.get("reset_flags"), 0)
    results: list[dict[str, Any]] = []
    for index, row in enumerate(candidates):
        request = {
            "op": "shadow_run",
            "snapshot_id": request_id,
            "save_json": save_json,
            "replay_actions": replay,
            "expected_obs_hash": expected_hash,
            "expected_kind": _as_int(header.get("expected_kind"), 2),
            "expected_n_actions": _as_int(header.get("expected_n_actions"), 0),
            "resample_seed": 1,
            "forced_action": row,
            "mode": "fight_exact",
            "max_steps": max_steps,
            "reset_flags": reset_flags,
            "allow_hash_mismatch": False,
        }
        try:
            with ShadowHost() as host:
                summary, trailing = host.run(request, lambda obs: engine.infer(
                    req_id=request_id * 1000 + index,
                    game=f"{header.get('game', 'sl')}:branch:{index}",
                    frame_bytes=obs,
                    prev_action=-1,
                    prev_step_id=None,
                    reset_flags=reset_flags or None,
                    peek=True,
                    game_mode=header.get("game_mode"),
                ))
            result = _score(engine, header, summary, trailing, index, row)
            if not result["hash_match"]:
                log.warning("sl branch %d hash mismatch: %s", row, result["detail"])
            results.append(result)
        except Exception as exc:
            log.warning("sl branch %d failed: %s", row, exc)
            results.append({"row": row, "status": "error", "detail": str(exc), "hash_match": False})
    valid = [result for result in results if result.get("hash_match") and result.get("status") not in (None, "", "error") and not result.get("died")]
    best = None
    for result in valid:
        if best is None or _better(result, best):
            best = result
    response: dict[str, Any] = {
        "op": "sl_search",
        "id": header.get("id"),
        "origin_hash": expected_hash,
        "engine": "shadow-serve/fight_exact",
        "candidates": results,
    }
    if best is None:
        response.update({"ok": False, "error": "no SL branch completed"})
    else:
        response.update({"ok": True, "best_row": best["row"], "best": best})
    log.info("sl search completed: %s", json.dumps(response, ensure_ascii=False, separators=(",", ":")))
    return response
