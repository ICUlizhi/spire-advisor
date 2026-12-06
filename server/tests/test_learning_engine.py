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
        structured_obs=True,
        public_inputs_v2=True,
        calc5_inputs=True,
        calc6_inputs=True,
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

    def test_duplicate_cards_dedup_in_policy_dist(self) -> None:
        vh, ch = int(self.vocab.hash), int(self.catalog.hash)
        silent = self._id("character", "SILENT")
        strike = self._id("card", "STRIKE_SILENT")
        defend = self._id("card", "DEFEND_SILENT")

        # Two identical Defend copies in hand + Strike targeting E1 vs E2
        fb = self._enrich(
            _pack_obs_frame(
                vocab_hash=vh, catalog_hash=ch, episode_id=91, step_id=1,
                kind=int(S.Kind.COMBAT), in_combat=True, floor=3,
                seats=[(0, silent, 4)], creatures=[(0, 1, 50, 0), (-1, 1, 20, 0), (-1, 1, 15, 0)],
                cards=[
                    (int(S.Zone.HAND), 0, 1, defend, 0),
                    (int(S.Zone.HAND), 1, 1, defend, 0),
                    (int(S.Zone.HAND), 2, 1, strike, 0),
                ],
                map_nodes=3,
                actions=[
                    (int(S.Verb.PLAY_CARD), 0, -1),  # Defend copy #1
                    (int(S.Verb.PLAY_CARD), 1, -1),  # Defend copy #2
                    (int(S.Verb.PLAY_CARD), 2, 1),   # Strike -> E1
                    (int(S.Verb.PLAY_CARD), 2, 2),   # Strike -> E2
                ],
                include_forecast=True, include_calc=True, include_struct_ref=True,
                include_public_v2=True, include_calc5=True, include_calc6=True,
            ),
            hp=50, max_hp=70, card_src_rows={0: 0, 1: 1, 2: 2, 3: 2},
        )
        fr = parse_frame(fb, verify_hashes=False)
        # Ensure TGT_ROW is set distinctly on rows 2 and 3
        t = [le._tbl(fr, i).copy() for i in range(int(S.N_TABLES))]
        t[int(S.Table.ACTIONS)][2, int(S.ActionCol.TGT_ROW)] = 1
        t[int(S.Table.ACTIONS)][3, int(S.ActionCol.TGT_ROW)] = 2
        fr = le.repack_frame(fr, tables=t)

        # Case A: Defend copy #1 and #2 tie at 48% each -> MUST merge to 96% locked, NOT knife_edge!
        acts_a = [
            {"row": 0, "prob": 0.48, "logit": 5.0, "banned": False},
            {"row": 1, "prob": 0.48, "logit": 5.0, "banned": False},
            {"row": 2, "prob": 0.03, "logit": 2.2, "banned": False},
            {"row": 3, "prob": 0.01, "logit": 1.1, "banned": False},
        ]
        pd_a = le.analyze_policy_dist(fr, acts_a, entropy=0.88, entropy_norm=0.63, vocab=self.vocab, catalog=self.catalog)
        self.assertEqual(pd_a["top1_row"], 0)
        self.assertEqual(pd_a["top1_copies"], 2)
        self.assertAlmostEqual(pd_a["top1_prob"], 0.96, places=4)
        self.assertEqual(pd_a["top2_row"], 2)
        self.assertEqual(pd_a["alt_branch_row"], 2)
        self.assertAlmostEqual(pd_a["margin_logit"], 2.8 + math.log(2.0), places=3)
        self.assertEqual(pd_a["conviction"], "locked")
        self.assertEqual(pd_a["n_distinct"], 3)

        # Case B: Same Strike targeting E1 vs E2 -> MUST stay distinct!
        acts_b = [
            {"row": 2, "prob": 0.55, "logit": 4.0, "banned": False},
            {"row": 3, "prob": 0.40, "logit": 3.68, "banned": False},
            {"row": 0, "prob": 0.025, "logit": 0.9, "banned": False},
            {"row": 1, "prob": 0.025, "logit": 0.9, "banned": False},
        ]
        pd_b = le.analyze_policy_dist(fr, acts_b, entropy=0.90, entropy_norm=0.65, vocab=self.vocab, catalog=self.catalog)
        self.assertEqual(pd_b["top1_row"], 2)
        self.assertEqual(pd_b["top1_copies"], 1)
        self.assertEqual(pd_b["top2_row"], 3)
        self.assertAlmostEqual(pd_b["margin_logit"], 0.32, places=3)

        # Case C: Split-majority duplicates (Defend#1 30% + Defend#2 29% = 59% > Strike 41%)
        # Exact logsumexp branch margin MUST stay positive (ln(0.59/0.41) ≈ +0.36), never negative!
        acts_c = [
            {"row": 2, "prob": 0.41, "logit": 0.31, "banned": False},
            {"row": 0, "prob": 0.30, "logit": 0.00, "banned": False},
            {"row": 1, "prob": 0.29, "logit": -0.03, "banned": False},
        ]
        pd_c = le.analyze_policy_dist(fr, acts_c, entropy=1.08, entropy_norm=0.98, vocab=self.vocab, catalog=self.catalog)
        self.assertEqual(pd_c["top1_row"], 0)
        self.assertEqual(pd_c["top1_copies"], 2)
        self.assertAlmostEqual(pd_c["top1_prob"], 0.59, places=4)
        self.assertEqual(pd_c["top2_row"], 2)
        self.assertGreater(pd_c["margin_logit"], 0.30)

        # Case D: step_review MUST grade playing Defend copy #2 (row=1) as agreed='top' when top_row=0!
        fake_resp = {
            "actions": acts_a,
            "pwin": 0.65,
            "value": 0.80,
            "val_dist": {"q10": 0.20, "p_collapse": 0.05},
            "hp_pred": 0.72,
            "floors_pred": 20.0,
        }
        snap = le.build_prev_eval_snapshot(fr, fake_resp, self.catalog)
        self.assertEqual(snap.top_row, 0)
        self.assertAlmostEqual(snap.top_prob, 0.96, places=4)
        rev = le.compute_step_review(snap, fr, fake_resp, prev_action=1)
        self.assertIsNotNone(rev)
        self.assertTrue(rev["agreed"])
        self.assertEqual(rev["grade"], "top")
        self.assertEqual(rev["human_rank"], 1)
        self.assertAlmostEqual(rev["human_prob"], 0.96, places=4)
        self.assertAlmostEqual(rev["human_delta_logit"], 0.0, places=4)

    def test_multiset_deck_mutations_and_combat_probes(self) -> None:
        vh, ch = int(self.vocab.hash), int(self.catalog.hash)
        silent = self._id("character", "SILENT")
        strike = self._id("card", "STRIKE_SILENT")
        defend = self._id("card", "DEFEND_SILENT")
        blade = self._id("card", "BLADE_DANCE")

        # 1. Multiset helpers must split/decrement COUNT>1 rows instead of mutating all copies at once
        ncols = int(S.N_COLS[int(S.Table.CARDS)])
        c_arr = np.zeros((2, ncols), dtype=np.int32)
        c_arr[0, [int(S.CardCol.ZONE), int(S.CardCol.POS), int(S.CardCol.COUNT), int(S.CardCol.CARD_ID)]] = [int(S.Zone.DECK), -1, 5, strike]
        c_arr[1, [int(S.CardCol.ZONE), int(S.CardCol.POS), int(S.CardCol.COUNT), int(S.CardCol.CARD_ID)]] = [int(S.Zone.DECK), -1, 5, defend]

        # Add duplicate Strike -> merges to COUNT=6
        offer_s = c_arr[0].copy()
        offer_s[int(S.CardCol.ZONE)] = int(S.Zone.OFFER)
        offer_s[int(S.CardCol.POS)] = 0
        offer_s[int(S.CardCol.COUNT)] = 1
        c_added, _ = le._deck_add_card_multiset(c_arr.copy(), offer_s, 99, {0: 0, 1: 1})
        self.assertEqual(len(c_added), 2)
        self.assertEqual(int(c_added[0, int(S.CardCol.COUNT)]), 6)

        # Upgrade 1 Strike out of 5 -> Strike(COUNT=4) + Strike+(COUNT=1)
        c_upg, _ = le._deck_upgrade_one_multiset(c_arr.copy(), 0, self.catalog, {0: 0, 1: 1})
        self.assertEqual(len(c_upg), 3)
        self.assertEqual(int(c_upg[0, int(S.CardCol.COUNT)]), 4)
        self.assertEqual(int(c_upg[2, int(S.CardCol.UPGRADE_LEVEL)]), 1)
        self.assertEqual(int(c_upg[2, int(S.CardCol.COUNT)]), 1)

        # Remove 1 Strike out of 5 -> Strike(COUNT=4), NOT deleted!
        c_rem, _ = le._deck_remove_one_multiset(c_arr.copy(), 0, {0: 0, 1: 1})
        self.assertEqual(len(c_rem), 2)
        self.assertEqual(int(c_rem[0, int(S.CardCol.COUNT)]), 4)

        # 2. Combat explain produces block_pressure, energy_bottleneck & action_attention when TURN has incoming dmg
        fb = self._enrich(
            _pack_obs_frame(
                vocab_hash=vh, catalog_hash=ch, episode_id=92, step_id=1,
                kind=int(S.Kind.COMBAT), in_combat=True, floor=5,
                seats=[(0, silent, 4)], creatures=[(0, 1, 40, 0), (-1, 1, 30, 0)],
                cards=[
                    (int(S.Zone.HAND), 0, 1, strike, 0),
                    (int(S.Zone.HAND), 1, 1, defend, 0),
                    (int(S.Zone.HAND), 2, 1, blade, 0),
                    (int(S.Zone.DRAW), -1, 3, strike, 0),
                ],
                map_nodes=3,
                actions=[
                    (int(S.Verb.PLAY_CARD), 0, 1),
                    (int(S.Verb.PLAY_CARD), 1, -1),
                    (int(S.Verb.PLAY_CARD), 2, -1),
                    (int(S.Verb.END_TURN), -1, -1),
                ],
                include_forecast=True, include_calc=True, include_struct_ref=True,
                include_public_v2=True, include_calc5=True, include_calc6=True,
            ),
            hp=40, max_hp=70, card_src_rows={0: 0, 1: 1, 2: 2},
        )
        fr0 = parse_frame(fb, verify_hashes=False)
        turn_rep = np.array([[0, 40, 0, 18, 0, 18, 18, 18, 5, 13, 0]], dtype=np.int32)
        fb_turn = bytes(le.repack_frame(fr0, replace_ext={int(S.TURN_TABLE): turn_rep}).payload)
        r = self.eng.infer(req_id=50, game="probe_test", frame_bytes=fb_turn)
        self.assertTrue(r["ok"])
        ex = self.eng.explain(req_id=51, game="probe_test")
        self.assertTrue(ex["ok"])
        groups = {d["group"] for d in ex["causal_drivers"]}
        self.assertIn("block_pressure", groups)
        self.assertIn("energy_bottleneck", groups)
        self.assertIn("action_attention", ex)

    def test_map_gold_zero_probe_and_stay_in_shop_counterfactuals(self) -> None:
        vh, ch = int(self.vocab.hash), int(self.catalog.hash)
        silent = self._id("character", "SILENT")
        strike = self._id("card", "STRIKE_SILENT")
        defend = self._id("card", "DEFEND_SILENT")
        blade = self._id("card", "BLADE_DANCE")

        # 1. MAP screen: MUST skip biased teleport counterfactuals AND emit gold_budget (gold_zero)
        fb_map = _pack_obs_frame(
            vocab_hash=vh, catalog_hash=ch, episode_id=93, step_id=1,
            kind=int(S.Kind.MAP), in_combat=False, floor=4,
            seats=[(0, silent, 3)],
            cards=[
                (int(S.Zone.DECK), -1, 5, strike, 0),
                (int(S.Zone.DECK), -1, 4, defend, 0),
            ],
            map_nodes=4,
            actions=[
                (int(S.Verb.TRAVEL), 1, -1),
                (int(S.Verb.TRAVEL), 2, -1),
            ],
            include_forecast=True, include_calc=True, include_struct_ref=True,
            include_public_v2=True, include_calc5=True, include_calc6=True,
        )
        fr_map = parse_frame(fb_map, verify_hashes=False)
        t_m = [le._tbl(fr_map, i).copy() for i in range(int(S.N_TABLES))]
        t_m[int(S.Table.SEATS)][0, int(S.SeatCol.GOLD)] = 220
        t_m[int(S.Table.SEATS)][0, int(S.SeatCol.HP)] = 45
        t_m[int(S.Table.SEATS)][0, int(S.SeatCol.MAX_HP)] = 70
        t_m[int(S.Table.ACTIONS)][0, int(S.ActionCol.SRC_TABLE)] = int(S.Table.MAP_NODES)
        t_m[int(S.Table.ACTIONS)][0, int(S.ActionCol.SRC_ROW)] = 1
        t_m[int(S.Table.ACTIONS)][1, int(S.ActionCol.SRC_TABLE)] = int(S.Table.MAP_NODES)
        t_m[int(S.Table.ACTIONS)][1, int(S.ActionCol.SRC_ROW)] = 2
        fb_map2 = bytes(le.repack_frame(fr_map, tables=t_m).payload)
        rm = self.eng.infer(req_id=60, game="map_gold_test", frame_bytes=fb_map2)
        self.assertTrue(rm["ok"])
        exm = self.eng.explain(req_id=61, game="map_gold_test")
        self.assertTrue(exm["ok"])
        self.assertEqual(exm["counterfactuals"], [])
        gold_drvs = [d for d in exm["causal_drivers"] if d["group"] == "gold_budget"]
        self.assertEqual(len(gold_drvs), 1)
        self.assertEqual(gold_drvs[0]["probe_mode"], "gold_zero")

        # 2. SHOP screen: stay-in-shop counterfactuals + gold_budget (gold_rich)
        fb_shop = _pack_obs_frame(
            vocab_hash=vh, catalog_hash=ch, episode_id=94, step_id=1,
            kind=int(S.Kind.SHOP), in_combat=False, floor=5,
            seats=[(0, silent, 3)],
            cards=[
                (int(S.Zone.DECK), -1, 5, strike, 0),
                (int(S.Zone.DECK), -1, 4, defend, 0),
                (int(S.Zone.OFFER), 0, 1, blade, 0),
            ],
            map_nodes=3,
            actions=[
                (int(S.Verb.CHOOSE_OPTION), 0, -1),
                (int(S.Verb.CHOOSE_OPTION), 1, -1),
                (int(S.Verb.PROCEED), -1, -1),
            ],
            include_forecast=True, include_calc=True, include_struct_ref=True,
            include_public_v2=True, include_calc5=True, include_calc6=True,
        )
        fr_shop = parse_frame(fb_shop, verify_hashes=False)
        t_s = [le._tbl(fr_shop, i).copy() for i in range(int(S.N_TABLES))]
        t_s[int(S.Table.SEATS)][0, int(S.SeatCol.GOLD)] = 180
        t_s[int(S.Table.SEATS)][0, int(S.SeatCol.HP)] = 55
        t_s[int(S.Table.SEATS)][0, int(S.SeatCol.MAX_HP)] = 70
        opts = np.zeros((2, int(S.N_COLS[int(S.Table.OPTIONS)])), dtype=np.int32)
        opts[:, int(S.OptionCol.VAR_OFF)] = -1
        opts[:, int(S.OptionCol.REF_OFF)] = -1
        f_ok = int(S.OptionFlag.STOCKED) | int(S.OptionFlag.AFFORDABLE)
        opts[0, int(S.OptionCol.KIND)] = int(S.OptionKind.SHOP_ENTRY)
        opts[0, int(S.OptionCol.FLAGS)] = f_ok
        opts[0, int(S.OptionCol.PRICE)] = 75
        opts[0, int(S.OptionCol.REF_TABLE)] = int(S.Table.CARDS)
        opts[0, int(S.OptionCol.REF_ROW)] = 2
        opts[1, int(S.OptionCol.KIND)] = int(S.OptionKind.SHOP_ENTRY)
        opts[1, int(S.OptionCol.FLAGS)] = f_ok
        opts[1, int(S.OptionCol.PRICE)] = 75
        opts[1, int(S.OptionCol.REF_TABLE)] = -1
        opts[1, int(S.OptionCol.REF_ROW)] = -1
        t_s[int(S.Table.OPTIONS)] = opts
        t_s[int(S.Table.ACTIONS)][0, int(S.ActionCol.SRC_TABLE)] = int(S.Table.OPTIONS)
        t_s[int(S.Table.ACTIONS)][0, int(S.ActionCol.SRC_ROW)] = 0
        t_s[int(S.Table.ACTIONS)][1, int(S.ActionCol.SRC_TABLE)] = int(S.Table.OPTIONS)
        t_s[int(S.Table.ACTIONS)][1, int(S.ActionCol.SRC_ROW)] = 1
        fb_shop2 = bytes(le.repack_frame(fr_shop, tables=t_s).payload)
        rs = self.eng.infer(req_id=62, game="shop_stay_test", frame_bytes=fb_shop2)
        self.assertTrue(rs["ok"])
        exs = self.eng.explain(req_id=63, game="shop_stay_test")
        self.assertTrue(exs["ok"])
        cf_kinds = {c["kind"] for c in exs["counterfactuals"]}
        self.assertIn("shop_leave", cf_kinds)
        self.assertIn("shop_card", cf_kinds)
        self.assertIn("shop_remove", cf_kinds)
        shop_gold = [d for d in exs["causal_drivers"] if d["group"] == "gold_budget"]
        self.assertEqual(len(shop_gold), 1)
        self.assertEqual(shop_gold[0]["probe_mode"], "gold_rich")

    def test_treasure_bundle_counterfactuals_and_uxguard_margin(self) -> None:
        vh, ch = int(self.vocab.hash), int(self.catalog.hash)
        silent = self._id("character", "SILENT")
        strike = self._id("card", "STRIKE_SILENT")
        defend = self._id("card", "DEFEND_SILENT")
        blade = self._id("card", "BLADE_DANCE")
        footwork = self._id("card", "FOOTWORK")

        # 1. TREASURE (Boss/Chest Relic choice): counterfactuals compare each offered relic vs Skip
        fb_tr = _pack_obs_frame(
            vocab_hash=vh, catalog_hash=ch, episode_id=95, step_id=1,
            kind=int(S.Kind.TREASURE), in_combat=False, floor=17,
            seats=[(0, silent, 3)],
            cards=[
                (int(S.Zone.DECK), -1, 5, strike, 0),
                (int(S.Zone.DECK), -1, 5, defend, 0),
            ],
            relics=[
                (0, int(S.ItemZone.OWNED), 1, -1),
                (0, int(S.ItemZone.OFFER), 2, -1),
                (0, int(S.ItemZone.OFFER), 3, -1),
            ],
            map_nodes=3,
            actions=[
                (int(S.Verb.CHOOSE_OPTION), 0, -1),
                (int(S.Verb.CHOOSE_OPTION), 1, -1),
                (int(S.Verb.SKIP), -1, -1),
            ],
            include_forecast=True, include_calc=True, include_struct_ref=True,
            include_public_v2=True, include_calc5=True, include_calc6=True,
        )
        fr_tr = parse_frame(fb_tr, verify_hashes=False)
        t_tr = [le._tbl(fr_tr, i).copy() for i in range(int(S.N_TABLES))]
        opts = np.zeros((2, int(S.N_COLS[int(S.Table.OPTIONS)])), dtype=np.int32)
        opts[:, int(S.OptionCol.VAR_OFF)] = -1
        opts[:, int(S.OptionCol.REF_OFF)] = -1
        for k_i in range(2):
            opts[k_i, int(S.OptionCol.KIND)] = int(S.OptionKind.TREASURE_RELIC)
            opts[k_i, int(S.OptionCol.POS)] = k_i
            opts[k_i, int(S.OptionCol.REF_TABLE)] = int(S.Table.RELICS)
            opts[k_i, int(S.OptionCol.REF_ROW)] = 1 + k_i
            t_tr[int(S.Table.ACTIONS)][k_i, int(S.ActionCol.SRC_TABLE)] = int(S.Table.OPTIONS)
            t_tr[int(S.Table.ACTIONS)][k_i, int(S.ActionCol.SRC_ROW)] = k_i
        t_tr[int(S.Table.OPTIONS)] = opts
        fb_tr2 = bytes(le.repack_frame(fr_tr, tables=t_tr).payload)
        rt = self.eng.infer(req_id=70, game="treasure_test", frame_bytes=fb_tr2)
        self.assertTrue(rt["ok"])
        role_keys = {r["role"] for r in rt["policy_dist"]["role_mass"]}
        self.assertIn("treasure_relic", role_keys)
        ext = self.eng.explain(req_id=71, game="treasure_test")
        self.assertTrue(ext["ok"])
        cf_kinds = [c["kind"] for c in ext["counterfactuals"]]
        self.assertEqual(cf_kinds.count("treasure_relic"), 2)
        self.assertIn("skip", cf_kinds)

        # 2. BUNDLE (Card Bundle choice): counterfactuals add each bundle's cards to multiset DECK vs Skip
        fb_bu = _pack_obs_frame(
            vocab_hash=vh, catalog_hash=ch, episode_id=96, step_id=1,
            kind=int(S.Kind.BUNDLE), in_combat=False, floor=10,
            seats=[(0, silent, 3)],
            cards=[
                (int(S.Zone.DECK), -1, 5, strike, 0),
                (int(S.Zone.OFFER), 0, 1, blade, 0),
                (int(S.Zone.OFFER), 1, 1, footwork, 0),
                (int(S.Zone.OFFER), 0, 1, defend, 0),
            ],
            map_nodes=3,
            actions=[
                (int(S.Verb.CHOOSE_OPTION), 0, -1),
                (int(S.Verb.CHOOSE_OPTION), 1, -1),
                (int(S.Verb.SKIP), -1, -1),
            ],
            include_forecast=True, include_calc=True, include_struct_ref=True,
            include_public_v2=True, include_calc5=True, include_calc6=True,
        )
        fr_bu = parse_frame(fb_bu, verify_hashes=False)
        t_bu = [le._tbl(fr_bu, i).copy() for i in range(int(S.N_TABLES))]
        t_bu[int(S.Table.CARDS)][1, int(S.CardCol.AUX)] = 0
        t_bu[int(S.Table.CARDS)][2, int(S.CardCol.AUX)] = 0
        t_bu[int(S.Table.CARDS)][3, int(S.CardCol.AUX)] = 1
        opts_b = np.zeros((2, int(S.N_COLS[int(S.Table.OPTIONS)])), dtype=np.int32)
        opts_b[:, int(S.OptionCol.VAR_OFF)] = -1
        opts_b[:, int(S.OptionCol.REF_OFF)] = -1
        for k_i in range(2):
            opts_b[k_i, int(S.OptionCol.KIND)] = int(S.OptionKind.BUNDLE)
            opts_b[k_i, int(S.OptionCol.POS)] = k_i
            opts_b[k_i, int(S.OptionCol.GROUP)] = k_i
            t_bu[int(S.Table.ACTIONS)][k_i, int(S.ActionCol.SRC_TABLE)] = int(S.Table.OPTIONS)
            t_bu[int(S.Table.ACTIONS)][k_i, int(S.ActionCol.SRC_ROW)] = k_i
        t_bu[int(S.Table.OPTIONS)] = opts_b
        fb_bu2 = bytes(le.repack_frame(fr_bu, tables=t_bu).payload)
        rb = self.eng.infer(req_id=72, game="bundle_test", frame_bytes=fb_bu2)
        self.assertTrue(rb["ok"])
        exb = self.eng.explain(req_id=73, game="bundle_test")
        self.assertTrue(exb["ok"])
        self.assertEqual([c["kind"] for c in exb["counterfactuals"]].count("bundle_take"), 2)

        # 3. UXGuard deterministic override (prob=1.0 on lower raw logit) MUST keep margin_logit >= 0!
        acts_ux = [
            {"row": 2, "prob": 1.0, "logit": -2.5, "banned": False},
            {"row": 0, "prob": 0.0, "logit": 3.5, "banned": False},
            {"row": 1, "prob": 0.0, "logit": 1.0, "banned": False},
        ]
        pd_ux = le.analyze_policy_dist(fr_tr, acts_ux, entropy=0.0, entropy_norm=0.0, vocab=self.vocab, catalog=self.catalog)
        self.assertEqual(pd_ux["top1_row"], 2)
        self.assertGreaterEqual(pd_ux["margin_logit"], 50.0)
        self.assertEqual(pd_ux["conviction"], "locked")

    def test_orbs_causal_ablation_and_class_combat_resources(self) -> None:
        vh, ch = int(self.vocab.hash), int(self.catalog.hash)
        silent = self._id("character", "SILENT")
        strike = self._id("card", "STRIKE_SILENT")
        defend = self._id("card", "DEFEND_SILENT")

        fb = self._enrich(
            _pack_obs_frame(
                vocab_hash=vh, catalog_hash=ch, episode_id=97, step_id=1,
                kind=int(S.Kind.COMBAT), in_combat=True, floor=6,
                seats=[(0, silent, 3)], creatures=[(0, 1, 45, 0), (-1, 1, 25, 0)],
                cards=[
                    (int(S.Zone.HAND), 0, 1, strike, 0),
                    (int(S.Zone.HAND), 1, 1, defend, 0),
                ],
                map_nodes=3,
                actions=[
                    (int(S.Verb.PLAY_CARD), 0, 1),
                    (int(S.Verb.PLAY_CARD), 1, -1),
                    (int(S.Verb.END_TURN), -1, -1),
                ],
                include_forecast=True, include_calc=True, include_struct_ref=True,
                include_public_v2=True, include_calc5=True, include_calc6=True,
            ),
            hp=45, max_hp=70, card_src_rows={0: 0, 1: 1},
        )
        fr0 = parse_frame(fb, verify_hashes=False)
        t = [le._tbl(fr0, i).copy() for i in range(int(S.N_TABLES))]
        t[int(S.Table.SEATS)][0, int(S.SeatCol.ORB_CAPACITY)] = 3
        t[int(S.Table.SEATS)][0, int(S.SeatCol.STARS)] = 4
        t[int(S.Table.SEATS)][0, int(S.SeatCol.ARROW_SLOTS)] = 3
        t[int(S.Table.SEATS)][0, int(S.SeatCol.ARROWS_AVAILABLE)] = 2
        orbs = np.zeros((1, int(S.N_COLS[int(S.Table.ORBS)])), dtype=np.int32)
        orbs[0, int(S.OrbCol.SEAT)] = 0
        orbs[0, int(S.OrbCol.POS)] = 0
        orbs[0, int(S.OrbCol.ORB_ID)] = 1
        orbs[0, int(S.OrbCol.PASSIVE)] = 6
        orbs[0, int(S.OrbCol.EVOKE)] = 18
        t[int(S.Table.ORBS)] = orbs
        tc6 = np.zeros((1, int(S.TURN_CALC6_N_COLS)), dtype=np.int32)
        tc6[0, int(S.TurnCalc6Col.FLAGS)] = int(S.TurnCalc6Flag.ORB_DARK_LETHAL_NOW)
        fb2 = bytes(le.repack_frame(fr0, tables=t, replace_ext={int(S.TURN_CALC6_TABLE): tc6}).payload)
        r = self.eng.infer(req_id=80, game="orb_ablate_test", frame_bytes=fb2)
        self.assertTrue(r["ok"])
        cm = r["tactical_facts"]["combat"]
        self.assertEqual(cm["stars"], 4)
        self.assertEqual(cm["arrows_avail"], 2)
        self.assertEqual(cm["arrow_slots"], 3)
        self.assertEqual(cm["orb_count"], 1)
        self.assertIn("orb_dark_lethal", cm["calc6_flags"])
        ex = self.eng.explain(req_id=81, game="orb_ablate_test")
        self.assertTrue(ex["ok"])
        self.assertIn("orbs", {d["group"] for d in ex["causal_drivers"]})

    def test_distinct_branches_compare_row_guard_and_refined_roles(self) -> None:
        vh, ch = int(self.vocab.hash), int(self.catalog.hash)
        silent = self._id("character", "SILENT")
        strike = self._id("card", "STRIKE_SILENT")
        defend = self._id("card", "DEFEND_SILENT")
        blade = self._id("card", "BLADE_DANCE")

        # 1. Duplicate-card combat frame: distinct_branches collapses duplicate Strike copies,
        #    compare_row selects a 3rd distinct branch, and rejects duplicate/banned compare_row.
        fb = self._enrich(
            _pack_obs_frame(
                vocab_hash=vh, catalog_hash=ch, episode_id=98, step_id=1,
                kind=int(S.Kind.COMBAT), in_combat=True, floor=4,
                seats=[(0, silent, 3)], creatures=[(0, 1, 50, 0), (-1, 1, 28, 0)],
                cards=[
                    (int(S.Zone.HAND), 0, 1, strike, 0),
                    (int(S.Zone.HAND), 1, 1, strike, 0),
                    (int(S.Zone.HAND), 2, 1, defend, 0),
                    (int(S.Zone.HAND), 3, 1, blade, 0),
                ],
                map_nodes=3,
                actions=[
                    (int(S.Verb.PLAY_CARD), 0, 1),
                    (int(S.Verb.PLAY_CARD), 1, 1),
                    (int(S.Verb.PLAY_CARD), 2, -1),
                    (int(S.Verb.PLAY_CARD), 3, -1),
                    (int(S.Verb.END_TURN), -1, -1),
                ],
                include_forecast=True, include_calc=True, include_struct_ref=True,
                include_public_v2=True, include_calc5=True, include_calc6=True,
            ),
            hp=50, max_hp=70, card_src_rows={0: 0, 1: 1, 2: 2, 3: 3},
        )
        r = self.eng.infer(req_id=90, game="compare_branch_test", frame_bytes=fb)
        self.assertTrue(r["ok"])
        dbs = r["policy_dist"]["distinct_branches"]
        # 5 raw actions (2 identical Strikes + Defend + Blade Dance + End Turn) -> 4 distinct branches!
        self.assertEqual(len(dbs), 4)
        self.assertEqual(sum(int(b["copies"]) for b in dbs), 5)
        self.assertAlmostEqual(sum(float(b["prob"]) for b in dbs), 1.0, places=3)
        top_row = int(dbs[0]["row"])
        third_row = int(dbs[2]["row"])
        ex_custom = self.eng.explain(req_id=91, game="compare_branch_test", compare_row=third_row)
        self.assertTrue(ex_custom["ok"])
        self.assertEqual(int(ex_custom["alt_row"]), third_row)
        # If top_row is one of the duplicate Strikes (0 or 1), requesting the other copy as compare_row must fall back to #2!
        if top_row in (0, 1):
            dup_copy = 1 - top_row
            ex_dup = self.eng.explain(req_id=92, game="compare_branch_test", compare_row=dup_copy)
            self.assertTrue(ex_dup["ok"])
            self.assertNotEqual(int(ex_dup["alt_row"]), dup_copy)

        # 2. CARD_SELECT HAND_DISCARD refined roles (discard_attack / discard_block)
        fb_dis = self._enrich(
            _pack_obs_frame(
                vocab_hash=vh, catalog_hash=ch, episode_id=99, step_id=1,
                kind=int(S.Kind.CARD_SELECT), kind_sub=int(S.CardSelectSub.HAND_DISCARD), in_combat=True, floor=4,
                seats=[(0, silent, 2)], creatures=[(0, 1, 50, 0), (-1, 1, 28, 0)],
                cards=[
                    (int(S.Zone.HAND), 0, 1, strike, 0),
                    (int(S.Zone.HAND), 1, 1, defend, 0),
                ],
                map_nodes=3,
                actions=[
                    (int(S.Verb.SELECT_CARD), 0, -1),
                    (int(S.Verb.SELECT_CARD), 1, -1),
                ],
                include_forecast=True, include_calc=True, include_struct_ref=True,
                include_public_v2=True, include_calc5=True, include_calc6=True,
            ),
            hp=50, max_hp=70, card_src_rows={0: 0, 1: 1},
        )
        fr_dis = parse_frame(fb_dis, verify_hashes=False)
        r_atk = le._classify_action_role(fr_dis, 0, self.vocab, self.catalog, set())
        r_blk = le._classify_action_role(fr_dis, 1, self.vocab, self.catalog, set())
        self.assertEqual(r_atk, "discard_attack")
        self.assertEqual(r_blk, "discard_block")

        # 3. EVENT lethal option flagging + CRYSTAL_CLICK big/small roles (vocab enum:CrystalSphereToolType)
        fb_ev = _pack_obs_frame(
            vocab_hash=vh, catalog_hash=ch, episode_id=100, step_id=1,
            kind=int(S.Kind.EVENT), in_combat=False, floor=7,
            seats=[(0, silent, 3)],
            cards=[(int(S.Zone.DECK), -1, 5, strike, 0)],
            map_nodes=3,
            actions=[(int(S.Verb.CHOOSE_OPTION), 0, -1), (int(S.Verb.CHOOSE_OPTION), 1, -1)],
            include_forecast=True, include_calc=True, include_struct_ref=True,
            include_public_v2=True, include_calc5=True, include_calc6=True,
        )
        fr_ev = parse_frame(fb_ev, verify_hashes=False)
        t_e = [le._tbl(fr_ev, i).copy() for i in range(int(S.N_TABLES))]
        opts_e = np.zeros((2, int(S.N_COLS[int(S.Table.OPTIONS)])), dtype=np.int32)
        opts_e[:, int(S.OptionCol.VAR_OFF)] = -1
        opts_e[:, int(S.OptionCol.REF_OFF)] = -1
        opts_e[0, int(S.OptionCol.KIND)] = int(S.OptionKind.EVENT_OPTION)
        opts_e[0, int(S.OptionCol.FLAGS)] = int(S.OptionFlag.LETHAL)
        opts_e[1, int(S.OptionCol.KIND)] = int(S.OptionKind.EVENT_OPTION)
        t_e[int(S.Table.OPTIONS)] = opts_e
        t_e[int(S.Table.ACTIONS)][0, int(S.ActionCol.SRC_TABLE)] = int(S.Table.OPTIONS)
        t_e[int(S.Table.ACTIONS)][0, int(S.ActionCol.SRC_ROW)] = 0
        t_e[int(S.Table.ACTIONS)][1, int(S.ActionCol.SRC_TABLE)] = int(S.Table.OPTIONS)
        t_e[int(S.Table.ACTIONS)][1, int(S.ActionCol.SRC_ROW)] = 1
        fr_ev2 = le.repack_frame(fr_ev, tables=t_e)
        facts_ev = le.extract_tactical_facts(fr_ev2, self.vocab, self.catalog)
        self.assertEqual(facts_ev.get("event_lethal_rows"), [0])

        big_id = self._id("enum:CrystalSphereToolType", "Big")
        small_id = self._id("enum:CrystalSphereToolType", "Small")
        fb_cr = _pack_obs_frame(
            vocab_hash=vh, catalog_hash=ch, episode_id=101, step_id=1,
            kind=int(S.Kind.CRYSTAL), in_combat=False, floor=8,
            seats=[(0, silent, 3)],
            cards=[(int(S.Zone.DECK), -1, 5, strike, 0)],
            map_nodes=3,
            actions=[(int(S.Verb.CRYSTAL_CLICK), 0, -1), (int(S.Verb.CRYSTAL_CLICK), 1, -1)],
            include_forecast=True, include_calc=True, include_struct_ref=True,
            include_public_v2=True, include_calc5=True, include_calc6=True,
        )
        fr_cr = parse_frame(fb_cr, verify_hashes=False)
        t_cr = [le._tbl(fr_cr, i).copy() for i in range(int(S.N_TABLES))]
        t_cr[int(S.Table.ACTIONS)][0, int(S.ActionCol.AUX)] = big_id
        t_cr[int(S.Table.ACTIONS)][1, int(S.ActionCol.AUX)] = small_id
        fr_cr2 = le.repack_frame(fr_cr, tables=t_cr)
        self.assertEqual(le._classify_action_role(fr_cr2, 0, self.vocab, self.catalog, set()), "crystal_big")
        self.assertEqual(le._classify_action_role(fr_cr2, 1, self.vocab, self.catalog, set()), "crystal_small")

    def test_cache_hit_no_duplicate_review_and_combat_exit_stochastic(self) -> None:
        vh, ch = int(self.vocab.hash), int(self.catalog.hash)
        silent = self._id("character", "SILENT")
        strike = self._id("card", "STRIKE_SILENT")
        defend = self._id("card", "DEFEND_SILENT")
        footwork = self._id("card", "FOOTWORK")

        # Step 1: Combat frame with two identical Strikes + End Turn
        fb1 = self._enrich(
            _pack_obs_frame(
                vocab_hash=vh, catalog_hash=ch, episode_id=120, step_id=1,
                kind=int(S.Kind.COMBAT), in_combat=True, floor=5,
                seats=[(0, silent, 2)], creatures=[(0, 1, 50, 0), (-1, 1, 6, 0)],
                cards=[
                    (int(S.Zone.HAND), 0, 1, strike, 0),
                    (int(S.Zone.HAND), 1, 1, strike, 0),
                ],
                map_nodes=3,
                actions=[
                    (int(S.Verb.PLAY_CARD), 0, 1),
                    (int(S.Verb.PLAY_CARD), 1, 1),
                    (int(S.Verb.END_TURN), -1, -1),
                ],
                include_forecast=True, include_calc=True, include_struct_ref=True,
                include_public_v2=True, include_calc5=True, include_calc6=True,
            ),
            hp=50, max_hp=70, card_src_rows={0: 0, 1: 1},
        )
        r1 = self.eng.infer(req_id=201, game="w7_reg", frame_bytes=fb1, prev_action=-1, peek=False)
        self.assertTrue(r1["ok"])
        top1 = int(r1["policy_dist"]["top1_row"])
        # Pick the alternate copy if top1 is one of the duplicate Strikes
        chosen = (1 - top1) if top1 in (0, 1) else top1

        # Interleaved peek=True frame MUST NOT clobber prev_eval or emit step_review
        r_peek = self.eng.infer(req_id=202, game="w7_reg", frame_bytes=fb1, prev_action=-1, peek=True)
        self.assertNotIn("step_review", r_peek)

        # Step 2: Transition COMBAT -> CARD_REWARD (ending combat reveals random card offers -> stochastic=True!)
        fb2 = _pack_obs_frame(
            vocab_hash=vh, catalog_hash=ch, episode_id=120, step_id=2,
            kind=int(S.Kind.CARD_REWARD), in_combat=False, floor=5,
            seats=[(0, silent, 3)],
            cards=[
                (int(S.Zone.DECK), -1, 5, strike, 0),
                (int(S.Zone.DECK), -1, 4, defend, 0),
                (int(S.Zone.OFFER), 0, 1, footwork, 0),
            ],
            map_nodes=3,
            actions=[(int(S.Verb.PICK_OFFER_CARD), 2, -1), (int(S.Verb.SKIP), -1, -1)],
            include_forecast=True, include_calc=True, include_struct_ref=True,
            include_public_v2=True, include_calc5=True, include_calc6=True,
        )
        fr2 = parse_frame(fb2, verify_hashes=False)
        t2 = [le._tbl(fr2, i).copy() for i in range(int(S.N_TABLES))]
        t2[int(S.Table.ACTIONS)][0, int(S.ActionCol.SRC_TABLE)] = int(S.Table.CARDS)
        t2[int(S.Table.ACTIONS)][0, int(S.ActionCol.SRC_ROW)] = 2
        fb2 = bytes(le.repack_frame(fr2, tables=t2).payload)

        r2 = self.eng.infer(req_id=203, game="w7_reg", frame_bytes=fb2, prev_action=chosen, peek=False)
        self.assertIn("step_review", r2)
        sr2 = r2["step_review"]
        self.assertTrue(sr2["agreed"])
        self.assertEqual(sr2["grade"], "top")
        self.assertTrue(sr2["stochastic_transition"])
        self.assertIsNone(sr2["delta_hp_pred"])

        # Re-sending the exact same (episode_id=120, step_id=2) cache hit MUST NOT re-emit step_review!
        r2_cached = self.eng.infer(req_id=204, game="w7_reg", frame_bytes=fb2, prev_action=-1, peek=False)
        self.assertTrue(r2_cached["ok"])
        self.assertNotIn("step_review", r2_cached)

        # Defensive banned alt_row fallback in explain_frame
        st = self.eng._get_game("w7_reg")
        top2 = int(r2["policy_dist"]["top1_row"])
        alt2 = int(r2["policy_dist"]["top2_row"])
        for a in st.last_response["actions"]:
            if int(a["row"]) == alt2:
                a["banned"] = True
                a["prob"] = 0.0
        ex_ban = self.eng.explain(req_id=205, game="w7_reg", compare_row=alt2)
        self.assertTrue(ex_ban["ok"])
        self.assertNotEqual(int(ex_ban["alt_row"]), alt2)


if __name__ == "__main__":
    unittest.main()
