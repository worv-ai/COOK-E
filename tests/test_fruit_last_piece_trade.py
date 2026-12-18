"""The last-piece trade: pair-qwen talk seed 7 deadlocked
with person 0 holding [kiwi, orange], person 1 [strawberry, kiwi], the last strawberry and the last orange each on the
other's skewer, and nothing offered to either (ORDER_GUARD hid TakeOffTop). fruit_skewer.qwen_person.last_piece_trade.

    python -m pytest tests/test_fruit_last_piece_trade.py -q
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/run"))

from cooke.tasks.fruit_skewer import profile as fp  # noqa: E402
from cooke.tasks.fruit_skewer import qwen_person as fq  # noqa: E402

SCRIPT = yaml.safe_load((ROOT / "configs/tasks/fruit-skewer/recipe.yaml").read_text())
SPO, SKO = ["strawberry", "pineapple", "orange"], ["strawberry", "kiwi", "orange"]
FRUITS = ("strawberry", "pineapple", "orange", "kiwi")


def scene(mine, theirs, mine_name="skewer_4", their_name="skewer_6", stock=None, loose=None):
    """The stalled scene from one person's view: three served skewers (both s-p-o and one s-k-o), his held skewer,
    the other's held skewer ("held_robot") and ``loose`` pieces {name: (kind, where)}."""
    served = [SKO, SPO, SPO]
    skewers = {f"skewer_{i}": dict(stack=list(s), served=True, where="plate") for i, s in zip((2, 5, 3), served)}
    skewers[mine_name] = dict(stack=list(mine), served=False, where="held_person")
    skewers[their_name] = dict(stack=list(theirs), served=False, where="held_robot")
    pieces = {}
    for n, s in skewers.items():
        for i, kind in enumerate(s["stack"]):
            pieces[f"{kind}_{n}_{i}"] = dict(kind=kind, where="skewer", skewer=n, place=i + 1)
    for n, (kind, where) in (loose or {}).items():
        pieces[n] = dict(kind=kind, where=where)
    stock = dict(pineapple=1, kiwi=1) if stock is None else stock
    return dict(t=311.1, skewers=skewers, pieces=pieces, stock=stock, saucer=[], robot_holds=[their_name])


def feasible(state, k, reach=()):
    """His engine's SkewerPiece reasons: a fruit he can take is one in its bowl or in ``reach`` (board pieces)."""
    return {f"SkewerPiece_{f}_{k}": "" if state["stock"].get(f, 0) > 0 or f in reach else f"no {f} left in its bowl"
            for f in FRUITS} | {f"TakeOffTop_{k}": "", f"ServeSkewer_{k}": ""}  # fmt: skip


class LastPieceTradeTest(unittest.TestCase):
    def setUp(self):
        self.p = fp.sample_types2x2(7, SCRIPT)
        self.assertEqual(sorted(map(sorted, self.p["types"])), sorted(map(sorted, (SPO, SKO))))

    def trade(self, state, k, reach=()):
        held = next(n for n, s in state["skewers"].items() if s["where"] == "held_person")
        view = fq.order_progress(self.p, state)["held_skewer"]
        feas = feasible(state, k, reach)
        avail = sorted(t for t, why in feas.items() if not why)
        return fq.last_piece_trade(self.p, state, held, view, feas), fq.order_blocked(held, view, avail), avail

    def test_the_stall_offers_take_off_to_the_one_whose_top_piece_is_needed(self):
        st = scene(["kiwi", "orange"], ["strawberry", "kiwi"], loose={"pineapple_3": ("pineapple", "board_robot")})
        trade, blocked, avail = self.trade(st, "4", reach=("pineapple",))
        self.assertIn("TakeOffTop_4", blocked)
        self.assertEqual(sorted(set(avail) - set(blocked)), [])
        self.assertTrue(trade["takeoff"])
        self.assertEqual(trade["block"], {})
        self.assertIn("strawberry", trade["note"])
        self.assertIn("orange", trade["note"])
        self.assertIn("TakeOffTop", trade["note"])
        st1 = scene(["strawberry", "kiwi"], ["kiwi", "orange"], "skewer_6", "skewer_4",
                    loose={"pineapple_3": ("pineapple", "board_person")})  # fmt: skip
        trade1, _, _ = self.trade(st1, "6", reach=("pineapple",))
        self.assertFalse(trade1["takeoff"])
        self.assertIn("their top piece", trade1["note"])

    def test_both_tops_or_neither_top_needed_offer_it_to_both(self):
        st = scene(["kiwi", "orange"], ["kiwi", "strawberry"])
        self.assertTrue(self.trade(st, "4")[0]["takeoff"])
        st1 = scene(["kiwi", "strawberry"], ["kiwi", "orange"], "skewer_6", "skewer_4")
        self.assertTrue(self.trade(st1, "6")[0]["takeoff"])
        st = scene(["orange", "kiwi"], ["strawberry", "kiwi"])
        self.assertTrue(self.trade(st, "4")[0]["takeoff"])

    def test_after_the_take_off_he_does_not_put_it_back(self):
        st = scene(["kiwi"], ["strawberry", "kiwi"], loose={"orange_x": ("orange", "board_person")})
        trade, blocked, avail = self.trade(st, "4", reach=("orange",))
        self.assertIn("SkewerPiece_orange_4", avail)
        self.assertNotIn("SkewerPiece_orange_4", blocked)
        self.assertNotIn("takeoff", trade)
        self.assertNotIn("note", trade)
        self.assertIn("the last strawberry is on their skewer", trade["block"]["SkewerPiece_orange_4"])
        st1 = scene(["strawberry", "kiwi"], ["kiwi"], "skewer_6", "skewer_4",
                    loose={"orange_x": ("orange", "board_robot")})  # fmt: skip
        self.assertIsNone(self.trade(st1, "6", reach=("orange",))[0])

    def test_nothing_changes_outside_the_deadlock(self):
        st = scene(["kiwi", "orange"], ["strawberry", "kiwi"], stock=dict(strawberry=1, kiwi=1))
        self.assertIsNone(self.trade(st, "4")[0])
        st = scene(["kiwi", "orange"], ["kiwi"], loose={"strawberry_x": ("strawberry", "held_robot")})
        self.assertIsNone(self.trade(st, "4")[0])
        st = scene(["kiwi"], ["strawberry"], stock=dict(orange=2, kiwi=1))
        trade, blocked, avail = self.trade(st, "4")
        self.assertNotIn("takeoff", trade or {})
        self.assertNotIn("note", trade or {})
        pol = SimpleNamespace(order_blocked=dict(blocked))
        obs = dict(available_tasks=list(avail), you_hold=dict(skewer="skewer_4"))
        if trade:
            fq.apply_last_piece_trade(pol, trade, "skewer_4", obs)
        self.assertEqual(pol.order_blocked, blocked)
        self.assertEqual(obs, dict(available_tasks=list(avail), you_hold=dict(skewer="skewer_4")))
        st = scene(["kiwi", "orange"], ["strawberry", "kiwi"])
        st["skewers"]["skewer_6"]["where"] = "table"
        self.assertIsNone(self.trade(st, "4")[0])
        st = scene(["kiwi", "orange"], ["strawberry", "kiwi"])
        self.assertIsNone(fq.last_piece_trade(self.p, st, None, None, {}))
        self.assertIsNone(fq.last_piece_trade(self.p, st, "skewer_4", fq.order_progress(self.p, st)["held_skewer"], {}))
        st = scene(["strawberry", "kiwi", "orange"], ["strawberry", "kiwi"])
        self.assertIsNone(self.trade(st, "4")[0])
        st = scene(["kiwi", "orange"], ["strawberry", "kiwi"])
        with mock.patch.object(fq, "LAST_PIECE_TRADE", False):
            self.assertIsNone(self.trade(st, "4")[0])

    def test_apply_offers_take_off_then_keeps_the_piece_off(self):
        st = scene(["kiwi", "orange"], ["strawberry", "kiwi"])
        trade, blocked, avail = self.trade(st, "4")
        pol = SimpleNamespace(order_blocked=dict(blocked))
        obs = dict(available_tasks=list(avail), you_hold=dict(skewer="skewer_4"))
        fq.apply_last_piece_trade(pol, trade, "skewer_4", obs)
        self.assertTrue(pol.trade_seen)
        self.assertNotIn("TakeOffTop_4", pol.order_blocked)
        self.assertIn("TakeOffTop_4", [t for t in obs["available_tasks"] if t not in pol.order_blocked])
        self.assertIn("cannot_finish", obs["you_hold"])
        st = scene(["kiwi"], ["strawberry", "kiwi"], loose={"orange_x": ("orange", "board_person")})
        trade, blocked, avail = self.trade(st, "4", reach=("orange",))
        pol.order_blocked = dict(blocked)
        obs = dict(available_tasks=list(avail), you_hold=dict(skewer="skewer_4"))
        fq.apply_last_piece_trade(pol, trade, "skewer_4", obs)
        self.assertIn("SkewerPiece_orange_4", pol.order_blocked)
        self.assertIn("TakeOffTop_4", pol.order_blocked)
        self.assertNotIn("cannot_finish", obs["you_hold"])
        fresh = SimpleNamespace(order_blocked=dict(blocked))
        fq.apply_last_piece_trade(fresh, trade, "skewer_4", dict(available_tasks=list(avail)))
        self.assertEqual(fresh.order_blocked, blocked)

    def test_observation_calls_it_only_when_there_is_a_trade(self):
        import inspect

        src = inspect.getsource(fq.QwenFruitPolicy.observation)
        i = src.index("trade = last_piece_trade(")
        self.assertIn("if trade:", src[i : i + 200])
        self.assertIn("apply_last_piece_trade(self, trade, held, obs)", src[i : i + 400])

if __name__ == "__main__":
    unittest.main()
