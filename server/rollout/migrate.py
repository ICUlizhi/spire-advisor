"""Migrate a released EMA checkpoint to an append-only game vocabulary.

This preserves the local Calc5/Calc6 tokenizer configuration. Unlike the older
upstream migration, it does not construct the older upstream model just to prove
that unchanged tensors fit. It verifies layout equivalence, exact tensors and
the actual Advisor checkpoint loader. Full training checkpoints are refused.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from spire.model import ModelConfig, model_config_dict
from spire.tokenize import STATIC_CATEGORIES, Tokenizer, TokenizerConfig
from spire.vocab import DEFAULT_FEATURES, Catalog, Vocab


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return isinstance(left, np.ndarray) and isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        return (isinstance(left, Mapping) and isinstance(right, Mapping)
                and left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left))
    if isinstance(left, (tuple, list)) or isinstance(right, (tuple, list)):
        return (type(left) is type(right) and len(left) == len(right)
                and all(_same(a, b) for a, b in zip(left, right)))
    return bool(left == right)


def check_layout(old: Vocab, new: Vocab, config: TokenizerConfig) -> dict[str, list[str]]:
    if old.categories.keys() != new.categories.keys():
        raise ValueError("vocabulary categories differ")
    added = {}
    for name, before in old.categories.items():
        after = new[name]
        if before.entries != after.entries[:len(before.entries)]:
            raise ValueError(f"{name}: an existing id changed")
        if before.embedding_rows != after.embedding_rows:
            raise ValueError(f"{name}: crossed an embedding padding boundary")
        if len(after.entries) > len(before.entries):
            added[name] = list(after.entries[len(before.entries):])
    for cat in STATIC_CATEGORIES:
        for spec in DEFAULT_FEATURES.get(cat, ()):
            if spec.kind in ("id", "multi") and spec.cat is not None and old.size(spec.cat) != new.size(spec.cat):
                raise ValueError(f"static feature width changed for {cat}.{spec.name}")
    before = Tokenizer(old, config, native=False).layout
    after = Tokenizer(new, config, native=False).layout
    if before.__dict__.keys() != after.__dict__.keys():
        raise ValueError("TokenLayout fields differ")
    for key, value in before.__dict__.items():
        if key != "vocab_hash" and not _same(value, after.__dict__[key]):
            raise ValueError(f"TokenLayout changed: {key}")
    return added


def migrate(src: Path, dst: Path, old_vocab_path: Path, new_vocab_path: Path,
            old_catalog_path: Path, new_catalog_path: Path, ratings_path: Path | None = None,
            localization_path: Path | None = None) -> dict[str, Any]:
    if dst.exists():
        raise FileExistsError(f"refusing to overwrite {dst}")
    ck = torch.load(src, map_location="cpu", weights_only=True)
    if ck.get("format") != 1 or "model" in ck or "optimizer" in ck or not isinstance(ck.get("ema"), Mapping):
        raise ValueError("only released EMA-only SpireNet checkpoints are supported by this migration")
    extra = dict(ck["extra"])
    old_vocab = Vocab.load(old_vocab_path)
    new_vocab = Vocab.load(new_vocab_path)
    if old_vocab.hash != extra["vocab_hash"]:
        raise ValueError("old vocabulary does not match the checkpoint")
    old_catalog = Catalog.load(old_catalog_path, old_vocab)
    if old_catalog.hash != extra["catalog_hash"]:
        raise ValueError("old catalog does not match the checkpoint")
    new_catalog = Catalog.load(new_catalog_path, new_vocab)
    tokenizer = dict(extra["tokenizer"])
    config = TokenizerConfig(**tokenizer)
    added = check_layout(old_vocab, new_vocab, config)
    model_config = ModelConfig(**extra["model_config"])

    dst.parent.mkdir(parents=True, exist_ok=True)
    vocab_out = dst.parent / "vocab"
    vocab_out.mkdir(exist_ok=True)
    for source, name in ((new_vocab_path, "vocab.json"), (new_catalog_path, "catalog.json")):
        target = vocab_out / name
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise FileExistsError(f"refusing to replace different {target}")
        shutil.copyfile(source, target)
    if config.removal_rule:
        if ratings_path is None:
            raise ValueError("this checkpoint needs its removal-ratings table")
        from spire.removal import load_rule

        ratings = json.loads(ratings_path.read_text(encoding="utf-8"))
        if int(ratings.get("vocab_hash", 0)) != old_vocab.hash:
            raise ValueError("removal ratings do not match the old checkpoint vocabulary")
        ratings["vocab_hash"] = new_vocab.hash
        if "game_version" in ratings:
            ratings["game_version"] = new_vocab.game_version
        target = vocab_out / "removal-ratings.json"
        target.write_text(json.dumps(ratings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        load_rule(new_vocab, target)
        tokenizer["removal_ratings"] = target.name
    if localization_path is not None:
        shutil.copyfile(localization_path, vocab_out / "fair-localization-eng.json")

    extra.update({
        "vocab": "vocab.json", "catalog": "catalog.json",
        "vocab_hash": int(new_vocab.hash), "catalog_hash": int(new_catalog.hash),
        "vocab_version": int(new_vocab.vocab_version), "game_version": new_vocab.game_version,
        "vocab_migration_from": {
            "from_vocab_hash": int(old_vocab.hash), "from_catalog_hash": int(old_catalog.hash),
            "from_vocab_version": int(old_vocab.vocab_version), "from_game_version": old_vocab.game_version,
            "to_vocab_hash": int(new_vocab.hash), "to_catalog_hash": int(new_catalog.hash),
            "to_vocab_version": int(new_vocab.vocab_version), "to_game_version": new_vocab.game_version,
            "added": added,
        },
        "tokenizer": tokenizer, "model_config": model_config_dict(model_config),
    })
    output = {**ck, "extra": extra}
    temp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("xb") as stream:
            torch.save(output, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if dst.exists():
            raise FileExistsError(f"refusing to overwrite {dst}")
        os.replace(temp, dst)
    finally:
        temp.unlink(missing_ok=True)
    written = torch.load(dst, map_location="cpu", weights_only=True)
    if ck["ema"].keys() != written["ema"].keys() or not all(
            torch.equal(value, written["ema"][key]) for key, value in ck["ema"].items()):
        raise RuntimeError("migrated tensors differ from the source checkpoint")
    from infer import load_model

    loaded = load_model(dst, device=torch.device("cpu"), vocab_dir=vocab_out)
    if loaded.vocab.hash != new_vocab.hash:
        raise RuntimeError("the loader selected the wrong vocabulary")
    return {
        "out": str(dst), "vocab_dir": str(vocab_out), "added": added,
        "vocab_hash": f"0x{new_vocab.hash & 0xffffffff:08X}",
        "catalog_hash": f"0x{new_catalog.hash & 0xffffffff:08X}",
        "weights_untouched": True, "verified_loader": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in", dest="src", type=Path, required=True)
    parser.add_argument("--out", dest="dst", type=Path, required=True)
    parser.add_argument("--old-vocab", type=Path, required=True)
    parser.add_argument("--new-vocab", type=Path, required=True)
    parser.add_argument("--old-catalog", type=Path, required=True)
    parser.add_argument("--new-catalog", type=Path, required=True)
    parser.add_argument("--ratings", type=Path)
    parser.add_argument("--localization", type=Path)
    args = parser.parse_args()
    print(json.dumps(migrate(args.src, args.dst, args.old_vocab, args.new_vocab,
                             args.old_catalog, args.new_catalog, args.ratings, args.localization), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
