from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import sl_search as sl  # noqa: E402


class _Engine:
    def infer(self, **kwargs):
        branch = int(str(kwargs["game"]).rsplit(":", 1)[1])
        return {"actions": [{"row": 0}], "pwin": 0.4 + branch * 0.2, "value": 0.8 + branch * 0.1}


class _Host:
    mismatched_rows: set[int] = set()
    requests: list[dict] = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def run(self, request, infer):
        self.requests.append(request)
        row = request["forced_action"]
        matched = row not in self.mismatched_rows
        return {
            "status": "truncated" if matched else "hash_mismatch",
            "hash_match": matched,
            "hp_after": 50,
            "max_hp": 70,
            "steps": 2,
        }, b"observation"


def _header(rows=(0, 1)):
    return {
        "id": 1,
        "game": "test",
        "save_json": "{}",
        "expected_obs_hash": "123",
        "candidate_rows": list(rows),
        "replay_actions": [2, 0],
        "max_steps": 4,
    }


def test_bundled_shadow_host_uses_only_packaged_paths(tmp_path, monkeypatch) -> None:
    exe = tmp_path / "shadow-host" / "host" / "SpireHost.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    (tmp_path / "shadow-host" / "game").mkdir()
    launch = tmp_path / "sl-search-host.json"
    launch.write_text(json.dumps({"dist": "unused", "game_dir": "unused", "dotnet_root": "."}), encoding="utf-8")
    monkeypatch.setattr(sl, "_REPO", tmp_path)
    monkeypatch.setattr(sl, "_HOST_LAUNCH", launch)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("DOTNET_ROOT", raising=False)

    host = sl.ShadowHost()
    try:
        assert host.command == [str(exe), "--shadow-serve"]
        assert host.env["SPIREHOST_GAME_DIR"] == str(tmp_path / "shadow-host" / "game")
        assert host.env["DOTNET_ROOT"] == str(tmp_path)
    finally:
        host.close()


def test_sl_search_rejects_every_hash_mismatch(monkeypatch) -> None:
    _Host.requests = []
    _Host.mismatched_rows = {0, 1}
    monkeypatch.setattr(sl, "ShadowHost", _Host)

    result = sl.search(_Engine(), _header(), b"live")

    assert not result["ok"]
    assert "best_row" not in result
    assert all(request["allow_hash_mismatch"] is False for request in _Host.requests)
    assert all(request["mode"] == "fight_exact" for request in _Host.requests)


def test_sl_search_scores_only_verified_branches(monkeypatch) -> None:
    _Host.requests = []
    _Host.mismatched_rows = {0}
    monkeypatch.setattr(sl, "ShadowHost", _Host)

    result = sl.search(_Engine(), _header(), b"live")

    assert result["ok"]
    assert result["best_row"] == 1
    assert result["best"]["max_hp_after"] == 70
    assert result["origin_hash"] == "123"
    assert "pwin" not in result["candidates"][0]


def test_sl_search_rejects_unresolved_replay() -> None:
    header = _header()
    header["replay_actions"] = [-1]
    with pytest.raises(ValueError, match="unresolved action"):
        sl.search(_Engine(), header, b"live")


def test_missing_legacy_host_returns_clean_fallback(monkeypatch) -> None:
    class MissingHost:
        def __init__(self):
            raise FileNotFoundError("no legacy host")

    monkeypatch.setattr(sl, "ShadowHost", MissingHost)
    result = sl.search(_Engine(), _header(), b"live")

    assert not result["ok"]
    assert "best_row" not in result
    assert all(candidate["status"] == "error" for candidate in result["candidates"])
