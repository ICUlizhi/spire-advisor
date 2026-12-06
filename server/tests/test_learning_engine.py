"""Comprehensive automated test suite for SpireAdvisor Learning Mode analytics & op='explain'.

Covers:
  - HL-Gauss distributional critic statistics (quantiles, CVaR10, collapse tail, bimodality, sparkline)
  - Full policy distribution decomposition (conviction tiers, role mass, target mass, card families)
  - Ground-truth OBS tactical & macro fact extraction (hypergeometric pile forecast, deck brick odds, route)
  - Cross-step human-choice review grading (deterministic vs stochastic transitions, blunder detection)
  - Binary frame repacking integrity + batched macro counterfactuals (CardReward, Rest, Shop, Map)
  - Batched causal group occlusion (current_intents, forecast, hp_budget, deck_core, draw_pile, etc.)
  - Last-layer transformer attention entity extraction
  - Live TCP protocol round-trip for hello -> infer -> step_review -> explain
"""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

_SERVER_DIR = Path(__file__).resolve().parents[1]
_REPO_DIR = _SERVER_DIR.parent
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))

import infer as infer_mod
import learning_engine as le
from advisor_server import AdvisorTCPServer
from infer import AdvisorEngine
from protocol import AdvisorClient
from spire import schema as S
from spire.model import ModelConfig, SpireNet, model_config_dict
from spire.proto import parse_frame
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab
from tests.test_server import _pack_obs_frame


def _make_hl_gauss_logits(edges: np.ndarray, centers: np.ndarray, weights_mu_sigma: list[tuple[float, float, float]]) -> np.ndarray:
    probs = np.zeros_like(centers, dtype=np.float64)
    for w, mu, sig in weights_mu_sigma:
        g = np.exp(-0.5 * ((centers - mu) / max(sig, 1e-4)) ** 2)
        g /= g.sum()
        probs += w * g
    probs = np.clip(probs, 1e-9, None)
    probs /= probs.sum()
    return np.log(probs).astype(np.float32)


def _save_temp_dist_ckpt(tmpdir: Path, vocab: Vocab, catalog: Catalog) -> Path:
    tc = TokenizerConfig(
        forecast=True,
        calc=True,
        pool_children=True,
        map_tokens="no_combat",
        route_summary=True,
        structured_obs=True,
        public_inputs_v2=True,
        calc5_inputs=True,
        calc6_inputs=True,
        rules_mode="free",
        cycle_ban=True,
        removal_rule=True,
        removal_ratings="removal-ratings.json",
        public_history=False,
    )
    tok = Tokenizer(vocab, tc, native=False)
    mc = ModelConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        d_id=16,
        d_cond=32,
        value_bins=51,
        value_vmin=-0.5,
        value_vmax=2.5,
        value_sigma=0.05,
    )
    torch.manual_seed(42)
    net = SpireNet(tok.layout, mc, catalog=catalog).eval()
    ckpt_path = tmpdir / "SILENT-test-dist-v1-ema.pt"
    torch.save(
        {
            "format": 1,
            "counters": {"version": 1234, "samples_seen": 1234000},
            "config": {"floors_scale": 50.0},
            "extra": {
                "vocab": "vocab.json",
                "vocab_hash": int(vocab.hash),
                "catalog": "catalog.json",
                "catalog_hash": int(catalog.hash),
                "character": "SILENT",
                "tokenizer": {
                    "forecast": True,
                    "calc": True,
                    "pool_children": True,
                    "map_tokens": "no_combat",
                    "route_summary": True,
                    "structured_obs": True,
                    "public_inputs_v2": True,
                    "calc5_inputs": True,
                    "calc6_inputs": True,
                    "rules_mode": "free",
                    "cycle_ban": True,
                    "removal_rule": True,
                    "removal_ratings": "removal-ratings.json",
                    "public_history": False,
                },
                "model_config": model_config_dict(mc),
            },
            "ema": net.state_dict(),
        },
        ckpt_path,
    )
    return ckpt_path


class TestValDistAndMath(unittest.TestCase):
    def setUp(self) -> None:
        self.edges = np.linspace(-0.5, 2.5, 52)
        self.centers = 0.5 * (self.edges[:-1] + self.edges[1:])

    def test_steady_win_quantiles_and_cvar(self) -> None:
        logits = _make_hl_gauss_logits(self.edges, self.centers, [(1.0, 1.55, 0.18)])
        vd = le.extract_val_dist(logits, self.edges, self.centers, 1.55)
        self.assertTrue(vd["available"])
        self.assertEqual(vd["risk_profile"], "steady_win")
        self.assertAlmostEqual(vd["mean"], 1.55, delta=0.04)
        self.assertLess(vd["q10"], vd["q25"])
        self.assertLess(vd["q25"], vd["q50"])
        self.assertLess(vd["q50"], vd["q75"])
        self.assertLess(vd["q75"], vd["q90"])
        self.assertLessEqual(vd["cvar10"], vd["q10"] + 1e-4)
        self.assertLess(vd["p_collapse"], 0.01)
        self.assertGreater(vd["p_strong"], 0.95)
        self.assertEqual(len(vd["hist12"]), 12)
        self.assertAlmostEqual(sum(vd["hist12"]), 1.0, delta=0.02)

    def test_bimodal_gamble_detection(self) -> None:
        logits = _make_hl_gauss_logits(self.edges, self.centers, [(0.42, 0.15, 0.12), (0.58, 1.75, 0.14)])
        vd = le.extract_val_dist(logits, self.edges, self.centers, 1.08)
        self.assertEqual(vd["risk_profile"], "bimodal_gamble")
        self.assertGreater(vd["bimodal_gap"], 0.02)
        self.assertGreater(vd["mode_high"] - vd["mode_low"], 1.0)
        self.assertGreater(vd["std"], 0.65)

    def test_critical_danger_and_legacy_fallback(self) -> None:
        logits = _make_hl_gauss_logits(self.edges, self.centers, [(1.0, -0.18, 0.12)])
        vd = le.extract_val_dist(logits, self.edges, self.centers, -0.18)
        self.assertEqual(vd["risk_profile"], "critical_danger")
        self.assertGreater(vd["p_collapse"], 0.85)

        legacy = le.extract_val_dist(None, None, None, 0.72)
        self.assertFalse(legacy["available"])
        self.assertAlmostEqual(legacy["mean"], 0.72, places=4)
        self.assertEqual(legacy["hist12"], [])

    def test_scalar_hypergeom_exact(self) -> None:
        # 10 cards, 3 block, draw 5 -> P(0 block) = C(7,5)/C(10,5) = 21/252 = 1/12
        self.assertAlmostEqual(le._scalar_hypergeom_p0(10, 3, 5), 21.0 / 252.0, places=9)
        # 2-stage reshuffle: draw pile 2 (0 block), discard 6 (3 block), draw 5 -> draws 2 from draw + 3 from discard
        # P(0 block) = 1 * C(3,3)/C(6,3) = 1/20 -> P(>=1 block) = 19/20 = 0.95
        self.assertAlmostEqual(le._scalar_hypergeom_p_ge1_reshuffle(2, 0, 6, 3, 5), 0.95, places=9)
        # Expected value across reshuffle: 2/2 * 10 + 3/6 * 30 = 25.0
        self.assertAlmostEqual(le._scalar_expected_next_draw(2, 10.0, 6, 30.0, 5), 25.0, places=9)


class TestEndToEndLearningEngineAndTCP(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)
        self.vocab = Vocab.load(_REPO_DIR / "vocab" / "vocab.json")
        self.catalog = Catalog.load(_REPO_DIR / "vocab" / "catalog.json", self.vocab)
        self.ckpt = _save_temp_dist_ckpt(self.tmpdir, self.vocab, self.catalog)
        self.eng = AdvisorEngine(self.ckpt, device="cpu", vocab_dir=_REPO_DIR / "vocab")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _id(self, cat: str, name: str) -> int:
        entries = self.vocab.categories[cat].entries
        for i, nm in enumerate(entries):
            if nm.upper() == name.upper():
                return i
        raise KeyError(f"{cat}:{name} not found")

    def _enrich(self, fb: bytes, *, hp: int = 40, max_hp: int = 70, gold: int = 200, card_src_rows: dict[int, int] | None = None, opt_src_rows: dict[int, int] | None = None) -> bytes:
        f = parse_frame(fb, verify_hashes=False)
        g = np.array(f.gvals, dtype=np.int32, copy=True)
        g[int(S.G.ASCENSION)] = 10
        g[int(S.G.PLAYERS_ALIVE)] = 1
        t = [le._tbl(f, i).copy() for i in range(int(S.N_TABLES))]
        s = t[int(S.Table.SEATS)]
        s[0, int(S.SeatCol.ALIVE)] = 1
        s[0, int(S.SeatCol.PRIVATE_VISIBLE)] = 1
        s[0, int(S.SeatCol.HP)] = hp
        s[0, int(S.SeatCol.MAX_HP)] = max_hp
        s[0, int(S.SeatCol.GOLD)] = gold
        s[0, int(S.SeatCol.ENERGY)] = 3
        s[0, int(S.SeatCol.MAX_ENERGY)] = 3
        s[0, int(S.SeatCol.POTION_SLOTS)] = 3
        cards = t[int(S.Table.CARDS)]
        s[0, int(S.SeatCol.DECK_COUNT)] = sum(int(r[int(S.CardCol.COUNT)]) for r in cards if int(r[int(S.CardCol.ZONE)]) == int(S.Zone.DECK))
        cre = t[int(S.Table.CREATURES)]
        if len(cre) > 0:
            cre[0, int(S.CreatureCol.HP)] = hp
            cre[0, int(S.CreatureCol.MAX_HP)] = max_hp
            cre[0, int(S.CreatureCol.ALIVE)] = 1
        for i in range(len(cards)):
            e0 = le._card_catalog_entry(self.catalog, int(cards[i, int(S.CardCol.CARD_ID)]), int(cards[i, int(S.CardCol.UPGRADE_LEVEL)]))
            if e0:
                cards[i, int(S.CardCol.ENERGY_COST)] = max(0, int(e0.get("energy_cost", 1)))
        acts = t[int(S.Table.ACTIONS)]
        if card_src_rows:
            for ai, crow in card_src_rows.items():
                acts[ai, int(S.ActionCol.SRC_TABLE)] = int(S.Table.CARDS)
                acts[ai, int(S.ActionCol.SRC_ROW)] = crow
        if opt_src_rows:
            for ai, orow in opt_src_rows.items():
                acts[ai, int(S.ActionCol.SRC_TABLE)] = int(S.Table.OPTIONS)
                acts[ai, int(S.ActionCol.SRC_ROW)] = orow
        return bytes(le.repack_frame(f, gvals=g, tables=t).payload)

    def test_combat_cardreward_rest_and_tcp_explain(self) -> None:
        vh, ch = int(self.vocab.hash), int(self.catalog.hash)
        silent = self._id("character", "SILENT")
        strike = self._id("card", "STRIKE_SILENT")
        defend = self._id("card", "DEFEND_SILENT")
        blade = self._id("card", "BLADE_DANCE")
        acc = self._id("card", "ACCURACY")
        backflip = self._id("card", "BACKFLIP")
        relic_ring = self._id("relic", "RING_OF_THE_SNAKE")
        pot_fire = self._id("potion", "FIRE_POTION")

        # 1. Combat frame
        fb_combat = self._enrich(
            _pack_obs_frame(
                vocab_hash=vh, catalog_hash=ch, episode_id=101, step_id=1,
                kind=int(S.Kind.COMBAT), in_combat=True, floor=6,
                seats=[(0, silent, 4)], creatures=[(0, 1, 40, 0), (-1, 1, 35, 0)],
                cards=[
                    (int(S.Zone.HAND), 0, 1, strike, 0),
                    (int(S.Zone.HAND), 1, 1, defend, 0),
                    (int(S.Zone.HAND), 2, 1, blade, 0),
                    (int(S.Zone.DRAW), 0, 2, strike, 0),
                    (int(S.Zone.DRAW), 1, 2, defend, 0),
                    (int(S.Zone.DISCARD), 0, 1, defend, 0),
                    (int(S.Zone.DECK), 0, 4, strike, 0),
                    (int(S.Zone.DECK), 1, 4, defend, 0),
                    (int(S.Zone.DECK), 2, 1, blade, 0),
                ],
                relics=[(int(S.ItemZone.OWNED), 0, relic_ring, 0)],
                potions=[(int(S.ItemZone.OWNED), 0, pot_fire)],
                map_nodes=3,
                actions=[(int(S.Verb.PLAY_CARD), 0, 1), (int(S.Verb.PLAY_CARD), 1, -1), (int(S.Verb.PLAY_CARD), 2, -1), (int(S.Verb.END_TURN), -1, -1)],
                include_forecast=True, include_calc=True, include_struct_ref=True,
                include_public_v2=True, include_calc5=True, include_calc6=True,
            ),
            hp=40, max_hp=70, card_src_rows={0: 0, 1: 1, 2: 2},
        )

        # 2. CardReward frame (step 2 -> triggers step_review!)
        fb_cr = self._enrich(
            _pack_obs_frame(
                vocab_hash=vh, catalog_hash=ch, episode_id=101, step_id=2,
                kind=int(S.Kind.CARD_REWARD), in_combat=False, floor=6,
                seats=[(0, silent, 0)], creatures=[(0, 1, 40, 0)],
                cards=[
                    (int(S.Zone.DECK), 0, 4, strike, 0),
                    (int(S.Zone.DECK), 1, 4, defend, 0),
                    (int(S.Zone.DECK), 2, 2, blade, 0),
                    (int(S.Zone.OFFER), 0, 1, acc, 0),
                    (int(S.Zone.OFFER), 1, 1, backflip, 0),
                ],
                relics=[(int(S.ItemZone.OWNED), 0, relic_ring, 0)],
                map_nodes=3,
                actions=[(int(S.Verb.PICK_OFFER_CARD), 3, -1), (int(S.Verb.PICK_OFFER_CARD), 4, -1), (int(S.Verb.SKIP), -1, -1)],
                include_forecast=True, include_calc=True, include_struct_ref=True,
                include_public_v2=True, include_calc5=True, include_calc6=True,
            ),
            hp=40, max_hp=70, card_src_rows={0: 3, 1: 4},
        )

        # 3. Rest frame (Heal vs Smith)
        heal_key = self._id("rest_option", "HEAL")
        smith_key = self._id("rest_option", "SMITH")
        fb_rest = self._enrich(
            _pack_obs_frame(
                vocab_hash=vh, catalog_hash=ch, episode_id=101, step_id=3,
                kind=int(S.Kind.REST), in_combat=False, floor=7,
                seats=[(0, silent, 0)], creatures=[(0, 1, 40, 0)],
                cards=[
                    (int(S.Zone.DECK), 0, 4, strike, 0),
                    (int(S.Zone.DECK), 1, 4, defend, 0),
                    (int(S.Zone.DECK), 2, 1, blade, 0),
                ],
                options=[
                    (int(S.OptionKind.REST_OPTION), 0, heal_key, 0, 21, -1),
                    (int(S.OptionKind.REST_OPTION), 1, smith_key, 0, 0, -1),
                ],
                map_nodes=3,
                actions=[(int(S.Verb.CHOOSE_OPTION), 0, -1), (int(S.Verb.CHOOSE_OPTION), 1, -1)],
                include_forecast=True, include_calc=True, include_struct_ref=True,
                include_public_v2=True, include_calc5=True, include_calc6=True,
            ),
            hp=40, max_hp=70, opt_src_rows={0: 0, 1: 1},
        )

        srv = AdvisorTCPServer(("127.0.0.1", 0), self.eng)
        port = srv.server_address[1]
        t = __import__("threading").Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with AdvisorClient("127.0.0.1", port, timeout=15.0) as cli:
                h = cli.hello()
                self.assertTrue(h["ok"])
                self.assertTrue(h["supports_val_dist"])
                self.assertTrue(h["supports_explain"])

                # Combat infer + explain
                rc = cli.call({"op": "infer", "id": 1, "game": "tcp1"}, fb_combat)
                self.assertTrue(rc["ok"])
                self.assertTrue(rc["val_dist"]["available"])
                self.assertIn("policy_dist", rc)
                self.assertIn("tactical_facts", rc)
                self.assertIn("pile_forecast", rc["tactical_facts"]["combat"])

                ec = cli.explain(req_id=2, game="tcp1")
                self.assertTrue(ec["ok"])
                self.assertGreater(len(ec["causal_drivers"]), 0)
                self.assertGreater(len(ec["attention_top"]), 0)
                self.assertIn("headline_zh", ec["synthesis"])

                # CardReward infer (with prev_action=0 -> step_review!) + explain (counterfactuals!)
                rcr = cli.call({"op": "infer", "id": 3, "game": "tcp1", "prev_action": 0}, fb_cr)
                self.assertTrue(rcr["ok"])
                self.assertIn("step_review", rcr)
                self.assertEqual(rcr["step_review"]["prev_action"], 0)
                self.assertIn(rcr["step_review"]["grade"], ("top", "book", "inaccuracy", "mistake", "blunder"))

                ecr = cli.explain(req_id=4, game="tcp1")
                self.assertTrue(ecr["ok"])
                self.assertEqual(len(ecr["counterfactuals"]), 3)  # Skip + Accuracy + Backflip
                self.assertTrue(any(c["kind"] == "skip" for c in ecr["counterfactuals"]))
                self.assertTrue(any(d["group"] == "deck_core" for d in ecr["causal_drivers"]))
                self.assertTrue(any(d["group"] == "hp_budget" for d in ecr["causal_drivers"]))

                # Rest infer + explain (Baseline + Heal + Smith candidates!)
                rr = cli.call({"op": "infer", "id": 5, "game": "tcp1", "prev_action": 0}, fb_rest)
                self.assertTrue(rr["ok"])
                self.assertIn("rest", rr["tactical_facts"])
                er = cli.explain(req_id=6, game="tcp1")
                self.assertTrue(er["ok"])
                self.assertTrue(any(c["kind"] == "rest_heal" for c in er["counterfactuals"]))
                self.assertTrue(any(c["kind"] == "rest_smith" for c in er["counterfactuals"]))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_step_review_grading_tiers(self) -> None:
        vh, ch = int(self.vocab.hash), int(self.catalog.hash)
        silent = self._id("character", "SILENT")
        fb = self._enrich(
            _pack_obs_frame(
                vocab_hash=vh, catalog_hash=ch, episode_id=77, step_id=5,
                kind=int(S.Kind.CARD_REWARD), in_combat=False, floor=10,
                seats=[(0, silent, 0)], creatures=[(0, 1, 50, 0)],
                map_nodes=3,
                actions=[(int(S.Verb.SKIP), -1, -1)],
                include_forecast=True, include_calc=True, include_struct_ref=True,
                include_public_v2=True, include_calc5=True, include_calc6=True,
            ),
        )
        cur_f = parse_frame(fb, verify_hashes=False)
        prev = le.PrevEvalSnapshot(
            episode_id=77, step_id=4, kind=int(S.Kind.CARD_REWARD), floor=10, turn=0, in_combat=False,
            pwin=0.80, value=1.40, q10=0.85, p_collapse=0.02, hp_pred=None, floors_pred=20.0,
            top_row=0, top_prob=0.78, top_logit=3.0,
            action_probs={0: 0.78, 1: 0.20, 2: 0.02},
            action_logits={0: 3.0, 1: 1.64, 2: -0.66},
            action_ranks={0: 1, 1: 2, 2: 3},
            action_verbs={0: int(S.Verb.PICK_OFFER_CARD), 1: int(S.Verb.PICK_OFFER_CARD), 2: int(S.Verb.SKIP)},
            action_is_draw={0: False, 1: False, 2: False},
        )
        rev_top = le.compute_step_review(prev, cur_f, {"pwin": 0.805, "value": 1.41, "val_dist": {"q10": 0.86, "p_collapse": 0.02}}, 0)
        self.assertEqual(rev_top["grade"], "top")
        self.assertFalse(rev_top["is_key_divergence"])

        rev_blunder = le.compute_step_review(prev, cur_f, {"pwin": 0.73, "value": 1.15, "val_dist": {"q10": 0.55, "p_collapse": 0.08}}, 2)
        self.assertEqual(rev_blunder["grade"], "blunder")
        self.assertTrue(rev_blunder["is_key_divergence"])
        self.assertAlmostEqual(rev_blunder["delta_pwin"], -0.07, places=4)
        self.assertAlmostEqual(rev_blunder["delta_q10"], -0.30, places=4)

        rev_mistake = le.compute_step_review(prev, cur_f, {"pwin": 0.77, "value": 1.32, "val_dist": {"q10": 0.78, "p_collapse": 0.03}}, 1)
        self.assertEqual(rev_mistake["grade"], "mistake")
        self.assertTrue(rev_mistake["is_key_divergence"])

    def test_card_select_upgrade_and_removal_counterfactuals(self) -> None:
        vh, ch = int(self.vocab.hash), int(self.catalog.hash)
        silent = self._id("character", "SILENT")
        strike = self._id("card", "STRIKE_SILENT")
        defend = self._id("card", "DEFEND_SILENT")
        blade = self._id("card", "BLADE_DANCE")

        for sub_kind, expected_kind in [
            (int(S.CardSelectSub.DECK_UPGRADE), "deck_upgrade"),
            (int(S.CardSelectSub.DECK_REMOVAL), "deck_removal"),
        ]:
            fb = self._enrich(
                _pack_obs_frame(
                    vocab_hash=vh, catalog_hash=ch, episode_id=88, step_id=sub_kind,
                    kind=int(S.Kind.CARD_SELECT), kind_sub=sub_kind, in_combat=False, floor=9,
                    seats=[(0, silent, 0)], creatures=[(0, 1, 55, 0)],
                    cards=[
                        (int(S.Zone.DECK), 0, 4, strike, 0),
                        (int(S.Zone.DECK), 1, 4, defend, 0),
                        (int(S.Zone.DECK), 2, 1, blade, 0),
                        (int(S.Zone.CHOICE), 0, 1, strike, 0),
                        (int(S.Zone.CHOICE), 1, 1, blade, 0),
                    ],
                    map_nodes=3,
                    sel_count=0, sel_max=1,
                    actions=[(int(S.Verb.SELECT_CARD), 3, -1), (int(S.Verb.SELECT_CARD), 4, -1)],
                    include_forecast=True, include_calc=True, include_struct_ref=True,
                    include_public_v2=True, include_calc5=True, include_calc6=True,
                ),
                hp=55, max_hp=70, card_src_rows={0: 3, 1: 4},
            )
            r = self.eng.infer(req_id=sub_kind, game="cs_test", frame_bytes=fb)
            self.assertTrue(r["ok"])
            ex = self.eng.explain(req_id=sub_kind + 100, game="cs_test")
            self.assertTrue(ex["ok"])
            self.assertEqual(len(ex["counterfactuals"]), 3)  # No-op + 2 choices
            self.assertTrue(any(c["kind"] == expected_kind for c in ex["counterfactuals"]))


if __name__ == "__main__":
    unittest.main()
