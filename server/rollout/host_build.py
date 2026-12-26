"""Prepare and build an isolated SpireNet host for the supported local game.

From the repository root, with PYTHONPATH=server:

    python -m rollout.host_build prepare --upstream .rollout/spirenet-main \
        --dest .rollout/spirenet-v01150 --game-dir "C:/Program Files/w/steam/steamapps/common/Slay the Spire 2"
    python -m rollout.host_build build --source .rollout/spirenet-v01150 \
        --game-dir "C:/Program Files/w/steam/steamapps/common/Slay the Spire 2"

Only the ignored .rollout directory is written. The game and Advisor are not modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
UPSTREAM_COMMIT = "192d5c650e8156481db515c67fc5fa182e6c7a13"
UPSTREAM_GAME_SHA = "ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d"
UPSTREAM_BUNDLE_SHA = "930ad636b677c4088f68aa3490191884b474cc43877fa27d872951e9524fd6eb"
UPSTREAM_BUNDLE_NO_LF_SHA = "dae3f5c34f045ef580fe2ae7731383d3eae8831fa8363829cca35f47e63373b2"
GAME_VERSION = "v0.115.0"
GAME_COMMIT = "5b7e59a8"
GAME_SHA = "395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0"
BUNDLE_SHA = "8032728c0cbe221caa4208aabb7773d76cced0a9ad1981beb87661beae56cf3f"
BUNDLE_NO_LF_SHA = "4ce873e0237b31ed719c4c24c8eeac08b2a85faac501748b6f11d2566b19a4bb"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def game_info(game_dir: Path) -> dict[str, str]:
    data = game_dir / "data_sts2_windows_x86_64"
    info = json.loads((game_dir / "release_info.json").read_text(encoding="utf-8"))
    actual_sha = sha256(data / "sts2.dll")
    if (info.get("version"), info.get("commit"), actual_sha) != (GAME_VERSION, GAME_COMMIT, GAME_SHA):
        raise ValueError(f"unsupported game build: {info.get('version')!r}, {info.get('commit')!r}, {actual_sha}; "
                         "audit the game API before changing the supported-build pin")
    return {"version": GAME_VERSION, "commit": GAME_COMMIT, "sts2_sha256": GAME_SHA}


def replace(path: Path, old: str, new: str, count: int = 1) -> None:
    text = path.read_text(encoding="utf-8")
    actual = text.count(old)
    if actual != count:
        raise ValueError(f"{path}: expected {count} occurrences of {old[:120]!r}, found {actual}")
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def copy_overlay(source: Path, dest: Path) -> list[dict[str, str]]:
    copied = []
    for path in sorted(source.rglob("*.cs")):
        relative = path.relative_to(source)
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        copied.append({"path": relative.as_posix(), "sha256": sha256(path)})
    return copied


def patch_veteran_profile(host: Path) -> None:
    profile = host / "SpireHost.Core/Boot/VeteranProfile.cs"
    replace(profile, "            cs.TotalWins = 1;\n            cs.TotalLosses = 1;", """            CharacterModeStats[] modeStats =
            {
                cs.StandardStats ??= new CharacterModeStats(),
                cs.StandardStatsMultiplayer ??= new CharacterModeStats(),
                cs.BlitzStats ??= new CharacterModeStats(),
                cs.BlitzStatsMultiplayer ??= new CharacterModeStats(),
                cs.DreadStats ??= new CharacterModeStats(),
                cs.DreadStatsMultiplayer ??= new CharacterModeStats(),
            };
            foreach (CharacterModeStats stats in modeStats)
            {
                stats.TotalWins = 1;
                stats.TotalLosses = 1;
            }""")
    replace(profile, "p.NumberOfRuns", "p.GetTotalNumberOfRuns()", 2)
    replace(profile, "cs.TotalWins + cs.TotalLosses > 0",
            "cs.StandardStats.TotalWins + cs.StandardStats.TotalLosses > 0")


def patch_public_inputs_test(host: Path) -> None:
    test = host / "SpireHost.Obs/Tests/PublicInputsV2Tests.cs"
    replace(test, ".OfType<ConductorsBaton>().First()._triggeredThisTurn = true;",
            ".OfType<ConductorsBaton>().First()._triggeredCompletions.Add(default!);")


def patch_python_protocol(source: Path) -> dict[str, str]:
    copied = {}
    for name in ("schema.py", "proto.py"):
        original = REPO / "server/spire" / name
        shutil.copyfile(original, source / "py/spire" / name)
        copied[name] = sha256(original)
    return copied


def validate_vocab(base_path: Path, exported_path: Path) -> list[dict[str, object]]:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    exported = json.loads(exported_path.read_text(encoding="utf-8"))
    additions = []
    for category, old in base["categories"].items():
        old_index = {name: i for i, name in enumerate(old["entries"])}
        new_index = {name: i for i, name in enumerate(exported["categories"][category]["entries"])}
        if any(new_index.get(name) != i for name, i in old_index.items()):
            raise ValueError(f"{category}: an existing vocabulary id changed; checkpoint migration is not append-only")
        for name, i in new_index.items():
            if name not in old_index:
                if i < len(old_index):
                    raise ValueError(f"{category}:{name}: a new name was inserted before existing ids")
                additions.append({"category": category, "name": name, "id": i})
    return additions


def patch_fidelity(host: Path) -> None:
    ledger = host / "FIDELITY.md"
    replace(ledger, "(v0.114.0, a7b9a9c0)", f"({GAME_VERSION}, {GAME_COMMIT})")
    replace(ledger, "46 tables, 7768 entries, sha256 930ad636b677...",
            "46 tables, 7770 entries, sha256 8032728c0cbe...")


def patch_protocol_flags(host: Path) -> None:
    protocol = host / "SpireHost.Obs/Protocol/ProtocolServer.cs"
    replace(protocol, "        // Bit 24: Calc4Truth (SandpitPower lethal, EOT AoE deduction, PublicV2 truth, STRUCT_REF EventLoseRelic/EventGainRelic).",
            "        // Bits 24-27: the Calc4/Calc5/Calc6/Calc6r6 extensions implemented by this encoder.")
    replace(protocol, "            | ResetFlag.Calc4Truth;",
            "            | ResetFlag.Calc4Truth | ResetFlag.Calc5Truth | ResetFlag.Calc6Truth | ResetFlag.Calc6r6Truth;")


def patch_audit_precedence(host: Path) -> None:
    audit = host / "SpireHost.Obs/Tests/EncoderAudit.cs"
    replace(audit, "                if (allowed != null && Array.Exists(allowed, a => owner.Contains(a, StringComparison.Ordinal)))\n                {\n                    continue;\n                }",
            "                if (allowed != null && Array.Exists(allowed, a => owner.Contains(a, StringComparison.Ordinal)))\n                {\n                    return;\n                }")


def patch_training_rewards(py: Path) -> None:
    rewards = py / "spire/rewards.py"
    replace(rewards, "import struct\n", "import math\nimport struct\n")
    replace(rewards, "    caps_as_failure: bool = True  # policy-caused caps: death reward, zero terminal potential, no bootstrap\n",
            "    caps_as_failure: bool = True  # policy-caused caps: death reward, zero terminal potential, no bootstrap\n"
            "    step: float = -0.0001  # one team penalty per policy decision, independent of truncation; 0 = ablation\n")
    replace(rewards, '        if self.kills not in ("counters", "rooms"):\n',
            '        if not math.isfinite(self.step) or self.step > 0:\n'
            '            raise ValueError("step must be finite and non-positive; use 0 for its ablation")\n'
            '        if self.kills not in ("counters", "rooms"):\n')
    replace(rewards, 'REWARD_COMPONENTS = ("floor", "elite", "boss", "terminal", "hp")',
            'REWARD_COMPONENTS = ("floor", "elite", "boss", "terminal", "hp", "step")')
    replace(rewards, '        "hp": cfg.gamma * phi[1:] - phi[:-1],\n',
            '        "hp": cfg.gamma * phi[1:] - phi[:-1],\n'
            '        "step": np.full(n - 1, cfg.step, dtype=np.float64),\n')
    rollout = py / "spire/rollout.py"
    replace(rollout, 'R_WIN = terminal if WIN, R_PROG = floor + elite + boss, R_SURV = hp + (terminal if LOSS)',
            'R_WIN = terminal if WIN, R_PROG = floor + elite + boss + step, R_SURV = hp + (terminal if LOSS)')
    replace(rollout, 'return np.stack([win, c["floor"] + c["elite"] + c["boss"], surv], 1)',
            'return np.stack([win, c["floor"] + c["elite"] + c["boss"] + c.get("step", zero), surv], 1)')
    test = py / "tests/test_rewards.py"
    replace(test, "CFG = RewardConfig(gamma=0.99)", "CFG = RewardConfig(gamma=0.99, step=0.0)")
    replace(test, 'b = episode_targets(facts, rooms, RewardConfig(gamma=0.99, kills="rooms"))',
            'b = episode_targets(facts, rooms, RewardConfig(gamma=0.99, kills="rooms", step=CFG.step))')
    replace(test, "t = episode_targets([start] * decisions + [terminal], rooms, RewardConfig(gamma=1.0))",
            "t = episode_targets([start] * decisions + [terminal], rooms, RewardConfig(gamma=1.0, step=0.0))")
    rollout_test = py / "tests/test_rollout.py"
    replace(rollout_test, "    store = RolloutStore(out.append, rooms, config=RolloutConfig(segment_len=3),\n"
            "                         rewards=RewardConfig(gamma=1.0, caps_as_failure=caps_as_failure))",
            "    reward_cfg = RewardConfig(gamma=1.0, caps_as_failure=caps_as_failure)\n"
            "    store = RolloutStore(out.append, rooms, config=RolloutConfig(segment_len=3),\n"
            "                         rewards=reward_cfg)")
    replace(rollout_test, "assert gae(out, GAEConfig(gamma=1.0, lam=0.99))[1][-1] == pytest.approx(-0.15)",
            "assert gae(out, GAEConfig(gamma=1.0, lam=0.99))[1][-1] == pytest.approx(-0.15 + reward_cfg.step)")
    replace(rollout_test, "assert gae(out, GAEConfig(gamma=1.0, lam=0.99))[1][-1] == pytest.approx(7.0)",
            "assert gae(out, GAEConfig(gamma=1.0, lam=0.99))[1][-1] == pytest.approx(7.0 + reward_cfg.step)")
    test.write_text(test.read_text(encoding="utf-8") + '''


def test_step_penalty_once_per_policy_decision_and_critic_group(R: dict[str, int], rooms: RoomIds) -> None:
    frames = [obs_frame(Kind.MAP, 0, R["Map"], False, [80]),
              obs_frame(Kind.COMBAT, 1, R["Monster"], True, [70]),
              terminal_frame(Result.WIN, 1, R["Monster"], [0], steps=2)]
    targets = episode_targets([frame_facts(f) for f in frames], rooms, RewardConfig(step=-0.001))
    np.testing.assert_allclose(targets.components["step"], [-0.001, -0.001])
    np.testing.assert_allclose(targets.rewards, sum(targets.components.values()), atol=1e-7)
    from spire.rollout import reward_groups
    np.testing.assert_allclose(reward_groups(targets).sum(axis=1), sum(targets.components64.values()))
    zero = episode_targets([frame_facts(f) for f in frames], rooms, RewardConfig(step=0.0))
    np.testing.assert_allclose(zero.rewards, targets.rewards + 0.001, atol=1e-7)
    with pytest.raises(ValueError):
        RewardConfig(step=0.001)
''', encoding="utf-8", newline="\n")


def patch_obs_tests(host: Path) -> None:
    tests = host / "SpireHost.Obs/Tests"
    names = ("FoolCalcTests", "CalcTruth4Tests", "InsatiableCalcTests", "CalcTruth3Tests", "CalcTruth2Tests",
             "PublicInputsV2Tests", "ShivCalcTests", "StructuredObsTests")
    for name in names:
        path = tests / f"{name}.cs"
        replace(path, "-2099757099", "-730061003")
        replace(path, "-1799481386", "435026937")
        replace(path, "0x82D83FD5", "0xD47C2735")
        replace(path, "0x94BE17D6", "0x19EDFBF9")
    for name in ("CalcTruth4Tests", "CalcTruth3Tests", "CalcTruth2Tests", "PublicInputsV2Tests", "StructuredObsTests"):
        replace(tests / f"{name}.cs", "(1 << 25)", "(1 << 28)")
    audit = tests / "EncoderAudit.cs"
    replace(audit, '        ("PlayerOdds", null),', '''        // These getters return the next-roll probability/offset, not an RNG or its outcome.
        // Only this encoder may read them; unopened card rewards are masked and covered by the leak suite.
        ("Player::get_PlayerOdds", new[] { "EncodeCalc6r6Run" }),
        ("PlayerOddsSet::get_CardRarity", new[] { "EncodeCalc6r6Run" }),
        ("PlayerOddsSet::get_PotionReward", new[] { "EncodeCalc6r6Run" }),
        ("AbstractOdds::get_CurrentValue", new[] { "EncodeCalc6r6Run" }),
        ("PlayerOdds", null),''')
    replace(audit, '"DrawPileKnowledge", "PlayerDrawKnowledge", "KnownDrawSlot",',
            '"DrawPileKnowledge", "PlayerDrawKnowledge", "KnownDrawSlot", "Sts2Compat",')
    patch_twinshot_v115(host)


def patch_twinshot_v115(host: Path) -> None:
    fool = host / "SpireHost.Obs/Tests/FoolCalcTests.cs"
    for old, new, *count in (
        ("base 7 + FOOL starter Aim 6 = 13 per hit -> 13x2 = 26", "base 8 + FOOL starter Aim 6 = 14 per hit -> 14x2 = 28"),
        ('vars[0] == "Damage=13"', 'vars[0] == "Damage=14"'),
        ("[Damage=13]", "[Damage=14]"),
        ("SetCurrentHpInternal(26)", "SetCurrentHpInternal(28)"),
        ("SetMaxHpInternal(26)", "SetMaxHpInternal(28)"),
        ("dmg0 == 26", "dmg0 == 28"),
        ("TWIN_SHOT (13x2) vs 26 HP", "TWIN_SHOT (14x2) vs 28 HP"),
        ("TWIN_SHOT (13x2)", "TWIN_SHOT (14x2)"),
        ("TWIN_SHOT (14x2): expected FOE.DMG_REACHABLE=26", "TWIN_SHOT (14x2): expected FOE.DMG_REACHABLE=28"),
        ("base 10 + Aim 6 = 16 per hit -> 16x2 = 32", "base 11 + Aim 6 = 17 per hit -> 17x2 = 34"),
        ("dmg0 == 32", "dmg0 == 34"),
        ("TWIN_SHOT+ (16x2)", "TWIN_SHOT+ (17x2)"),
        ("Strength +3 -> Damage 19, DMG_REACHABLE 38", "Strength +3 -> Damage 20, DMG_REACHABLE 40"),
        ("dmg0 == 38", "dmg0 == 40"),
        ("with Damage=19", "with Damage=20"),
        ("13 * 2 * 2 = 52", "14 * 2 * 2 = 56"),
        ("dmg0 == 52", "dmg0 == 56"),
        ("ReplayCount=1 (13*2*2)", "ReplayCount=1 (14*2*2)"),
        ("13 * 3 = 39", "14 * 3 = 42"),
        ("dmg0 == 39", "dmg0 == 42"),
        ("Thumbscrew (13*3)", "Thumbscrew (14*3)"),
        ("twinshot-dmg19", "twinshot-dmg20"),
        ("twinshot_dmg19", "twinshot_dmg20"),
    ):
        text = fool.read_text(encoding="utf-8")
        if old not in text and new in text:
            continue
        replace(fool, old, new, *count)


def prepare(upstream: Path, dest: Path, game_dir: Path) -> Path:
    if dest.exists() or dest.with_name(dest.name + ".building").exists():
        raise FileExistsError(f"refusing to overwrite {dest} or its preparation directory")
    partial = dest.with_name(dest.name + ".building")
    try:
        _prepare(upstream, partial, game_dir)
        os.replace(partial, dest)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    print(dest)
    return dest


def _prepare(upstream: Path, dest: Path, game_dir: Path) -> Path:
    game = game_info(game_dir)
    boot = upstream / "host/SpireHost.Core/Boot/GameAssemblies.cs"
    if UPSTREAM_GAME_SHA not in boot.read_text(encoding="utf-8"):
        raise ValueError("the upstream source is not the reviewed v0.114.0 SpireNet host")
    if "MIT License" not in (upstream / "LICENSE").read_text(encoding="utf-8"):
        raise ValueError("upstream MIT license is missing")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty {dest}")
    shutil.copytree(upstream, dest, dirs_exist_ok=True)
    shutil.copyfile(upstream / "host/vocab/vocab.json", dest / "rollout-vocab-base.json")
    host = dest / "host"
    overlays = {}
    for module in ("SpireHost.Obs", "SpireHost.Driver"):
        overlays[module] = copy_overlay(REPO / "mod/HostSrc" / module, host / module)
    shim_source = REPO / "mod/Shim/Sts2Compat.cs"
    shim = host / "SpireHost.Driver/Sts2Compat.cs"
    shutil.copyfile(shim_source, shim)
    replace(shim, "internal static class Sts2Compat", "public static class Sts2Compat")
    replace(shim, "return static (_, _, _, _, _, _, _) => new List<DamageResult>();",
            'throw new MissingMethodException("CreatureCmd.GetDamageResultsPreview is required for the pinned game");', 2)
    replace(shim, "return static (_, _) => false;",
            'throw new MissingMethodException("The pinned game does not expose the required melody query");')
    replace(shim, "return static _ => false;",
            'throw new MissingMethodException("The pinned game does not expose the required compatibility API");', 2)
    replace(shim, "between STS2 v0.114.0 and v0.115.0", "for the pinned STS2 v0.115.0 build")

    replace(boot := host / "SpireHost.Core/Boot/GameAssemblies.cs", UPSTREAM_GAME_SHA, GAME_SHA)
    replace(boot, "v0.114.0", GAME_VERSION, 2)
    replace(boot, "a7b9a9c0", GAME_COMMIT, 2)
    bootstrap = host / "SpireHost.Core/Boot/Bootstraps.cs"
    replace(bootstrap, UPSTREAM_BUNDLE_SHA, BUNDLE_SHA)
    replace(bootstrap, UPSTREAM_BUNDLE_NO_LF_SHA, BUNDLE_NO_LF_SHA)
    replace(bootstrap, "v0.114.0", GAME_VERSION, 4)
    prepare_game = host / "tools/prepare_game_dir.py"
    replace(prepare_game, "v0.114.0", GAME_VERSION, 4)
    replace(prepare_game, UPSTREAM_GAME_SHA, GAME_SHA)
    replace(prepare_game, UPSTREAM_BUNDLE_SHA, BUNDLE_SHA)
    patch_veteran_profile(host)
    patch_public_inputs_test(host)
    patch_protocol_flags(host)
    patch_obs_tests(host)
    patch_audit_precedence(host)
    replace(host / "make-publicized.ps1", UPSTREAM_GAME_SHA, GAME_SHA)
    patches = host / "SpireHost.Core/Patches/HeadlessPatches.cs"
    replace(patches, "(v0.114.0, a7b9a9c0)", f"({GAME_VERSION}, {GAME_COMMIT})")
    patch_fidelity(host)
    patch_training_rewards(dest / "py")
    dist_script = host / "make-dist.ps1"
    replace(dist_script, '(Join-Path $hostDir "README.md") -Destination $dist',
            '(Join-Path $hostDir "README.md"), (Join-Path $hostDir "..\\rollout-compat.json") -Destination $dist')
    record = {
        "format": 1, "upstream": "https://github.com/YuuLuo/spirenet", "upstream_commit": UPSTREAM_COMMIT,
        "step_penalty": -0.0001,
        "game": game, "bundle_sha256": BUNDLE_SHA, "bundle_no_lf_sha256": BUNDLE_NO_LF_SHA,
        "overlays": overlays, "compat_shim_sha256": sha256(shim_source),
        "python_overlays": patch_python_protocol(dest), "base_vocab_sha256": sha256(dest / "rollout-vocab-base.json"),
        "notes": "Existing Advisor Calc6r4/Calc6r6 observation sources with the v0.115 compatibility shim. "
                 "The shim is public across SpireHost assemblies and fails closed on missing game APIs.",
    }
    (dest / "rollout-compat.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                                              encoding="utf-8", newline="\n")
    return dest


def run(command: list[str], *, cwd: Path, env: dict[str, str], timeout: int = 300) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True, timeout=timeout)


def build(source: Path, game_dir: Path, label: str, dotnet: str) -> None:
    record = json.loads((source / "rollout-compat.json").read_text(encoding="utf-8"))
    if record["game"] != game_info(game_dir):
        raise ValueError("the game no longer matches this adapted source")
    if not label.replace("-", "").replace("_", "").replace(".", "").isalnum():
        raise ValueError("invalid dist label")
    env = dict(os.environ)
    env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
    dotnet_path = Path(dotnet)
    if dotnet_path.is_file():
        env["PATH"] = str(dotnet_path.parent) + os.pathsep + env.get("PATH", "")
        env["DOTNET_ROOT"] = str(dotnet_path.parent)
        env["DOTNET_ROOT_X64"] = str(dotnet_path.parent)
    host = source / "host"
    prepared = host / "game"
    if not (prepared / "sts2.dll").is_file() or sha256(prepared / "sts2.dll") != GAME_SHA \
            or sha256(prepared / "fair-localization-eng.json") != BUNDLE_SHA:
        run([sys.executable, str(host / "tools/prepare_game_dir.py"), str(game_dir)], cwd=source, env=env)
    run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(host / "make-publicized.ps1")],
        cwd=source, env=env)
    compile_cmd = [dotnet, "build", str(host / "SpireHost/SpireHost.csproj"), "-c", "Release",
                   "-nodeReuse:false", "-p:UseSharedCompilation=false", "-nologo"]
    run(compile_cmd, cwd=source, env=env)
    exe = host / "out/bin/SpireHost/release/SpireHost.exe"
    run([str(exe), "--export-vocab", str(host / "out/vocab-export"), "--merge", str(host / "vocab/vocab.json")],
        cwd=source, env=env)
    additions = validate_vocab(source / "rollout-vocab-base.json", host / "out/vocab-export/vocab.json")
    shutil.copyfile(host / "out/vocab-export/vocab.json", host / "vocab/vocab.json")
    shutil.copyfile(host / "out/vocab-export/catalog.json", host / "vocab/catalog.json")
    record["vocabulary"] = {
        "base_vocab_sha256": record["base_vocab_sha256"],
        "vocab_sha256": sha256(host / "vocab/vocab.json"),
        "catalog_sha256": sha256(host / "vocab/catalog.json"),
        "existing_ids_preserved": True, "additions": additions,
    }
    (source / "rollout-compat.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                                              encoding="utf-8", newline="\n")
    print(f"vocabulary: {len(additions)} appended names; all existing ids preserved")
    run([*compile_cmd[:2], "-t:Rebuild", *compile_cmd[2:]], cwd=source, env=env)
    for name in ("vocab.json", "catalog.json"):
        if sha256(host / "vocab" / name) != sha256(host / "out/bin/SpireHost/release/vocab" / name):
            raise RuntimeError(f"build output has a stale {name}; refusing to create a dist")
    run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(host / "make-dist.ps1"),
         "-Label", label, "-NoBuild"], cwd=source, env=env)
    write_launch(source, label, env.get("DOTNET_ROOT"))


def write_launch(source: Path, label: str, dotnet_root: str | None = None) -> None:
    source = source.resolve()
    record = json.loads((source / "rollout-compat.json").read_text(encoding="utf-8"))
    host = source / "host"
    dist = max((host / "dist").glob(f"*-{label}"), key=lambda path: path.name)
    manifest = dist / "dist.json"
    if not manifest.is_file():
        raise RuntimeError("make-dist returned without a verified manifest")
    launch = {
        "format": 1, "command": [str(dist / "SpireHost.exe"), "--serve"],
        "vocab": str(dist / "vocab/vocab.json"), "catalog": str(dist / "vocab/catalog.json"),
        "env": {"SPIREHOST_GAME_DIR": str(host / "game"),
                **({"DOTNET_ROOT": dotnet_root, "DOTNET_ROOT_X64": dotnet_root} if dotnet_root else {})},
        "dist": str(dist), "dist_manifest_sha256": sha256(manifest),
        "vocab_sha256": sha256(dist / "vocab/vocab.json"),
        "catalog_sha256": sha256(dist / "vocab/catalog.json"),
        "game": record["game"], "upstream_commit": record["upstream_commit"],
        "step_penalty": record.get("step_penalty", -0.0001),
    }
    text = json.dumps(launch, indent=2, sort_keys=True) + "\n"
    (source / f"rollout-host-{label}.json").write_text(text, encoding="utf-8", newline="\n")
    (source / "rollout-host.json").write_text(text, encoding="utf-8", newline="\n")
    print(source / f"rollout-host-{label}.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--upstream", type=Path, required=True)
    prep.add_argument("--dest", type=Path, required=True)
    prep.add_argument("--game-dir", type=Path, required=True)
    build_cmd = commands.add_parser("build")
    build_cmd.add_argument("--source", type=Path, required=True)
    build_cmd.add_argument("--game-dir", type=Path, required=True)
    build_cmd.add_argument("--label", default="v01150-rollout")
    build_cmd.add_argument("--dotnet", default=str(Path.home() / ".dotnet/dotnet.exe"))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.upstream.resolve(), args.dest.resolve(), args.game_dir.resolve())
    else:
        build(args.source.resolve(), args.game_dir.resolve(), args.label, args.dotnet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
