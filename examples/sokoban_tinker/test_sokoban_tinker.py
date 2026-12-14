# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Offline checks: board rules, the exact solver, grading, the author's verifier, the
rule author, and the trainer's live-mix re-read. No Tinker call."""

import argparse
import json
import random

from examples.sokoban_tinker import author, game, prepare, train

BOARD = "######\n#@$-.#\n######"


def test_push_and_grade():
    b = game.Board.parse(BOARD)
    assert b.solve() == "RR"
    assert game.grade(BOARD, "think... <answer>RR</answer>") == 1.0
    assert game.grade(BOARD, "<answer>R</answer>") == 0.0
    assert game.grade(BOARD, "<answer>r, r</answer>") == 1.0
    assert game.grade(BOARD, "RR") == 0.0  # no answer tags


def test_blocked_push_and_walls():
    b = game.Board.parse("#######\n#@$$..#\n#######")
    p, boxes, pushed = b.step(b.player, b.boxes, "R")
    assert p == b.player and boxes == b.boxes and not pushed


def test_parse_rejects_bad_boards():
    for bad in [
        "#####\n#@$-#\n#####",
        "######\n-@$-.#\n######",
        "######\n#-$-.#\n######",
    ]:
        try:
            game.Board.parse(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_generated_boards_are_solvable_and_optimal():
    rng = random.Random(0)
    for boxes in (1, 2):
        board, sol = game.generate(rng, height=7, width=7, boxes=boxes, min_moves=4)
        assert board.solved_by(sol) and len(sol) >= 4
        assert game.Board.parse(str(board)) == board
        # The generator reports the exact optimum.
        assert len(board.solve()) == len(sol)


ROOM = "######\n#----#\n#-@$-#\n#---.#\n#----#\n######"  # 6 x 6, push right then down


def test_verify_direction():
    old = author.measure(ROOM)
    harder = "#######\n#-----#\n#-@-$-#\n#-----#\n#----.#\n#-----#\n#######"
    m, why = author.verify(old, harder, "harder", set())
    assert m and m["moves"] > old["moves"], why
    assert author.verify(old, harder, "easier", set())[0] is None
    assert (
        author.verify(old, ROOM, "easier", {ROOM})[1] == "identical to a held-out board"
    )
    unsolvable = "######\n#$---#\n#-@--#\n#---.#\n#----#\n######"  # box in a corner
    assert author.verify(old, unsolvable, "easier", set())[0] is None


def test_verify_rejects_corridors_and_tiny_rooms():
    old = author.measure(ROOM)
    assert author.verify(old, BOARD, "easier", set())[1].startswith("smaller than")
    corridor = "######\n#@$-.#\n######\n######\n######\n######"
    assert author.degenerate(corridor)
    assert not author.degenerate(ROOM)


def test_rule_author_moves_in_direction():
    rng = random.Random(1)
    base = author.measure("#######\n#-----#\n#-@$-.#\n#-----#\n#######")
    items = [
        dict(id="a", kind="harder", board=base["board"], boxes=1, moves=base["moves"])
    ]
    out = author.rule_author(items, rng)
    m, why = author.verify(items[0], out["a"]["board_text"], "harder", set())
    assert m is not None, why


def test_mix_reread_after_publish(tmp_path):
    pool = tmp_path / "pool.jsonl"
    m = author.measure("#######\n#@-$-.#\n#######")
    pool.write_text(json.dumps({"id": "t0", "band": "x", **m}) + "\n")
    import sys

    sys.argv = ["prepare", "--pool", str(pool), "--root", str(tmp_path / "r")]
    prepare.main()
    root = tmp_path / "r"
    mix = train.LiveMix(root, 0)
    assert mix.refresh() and mix.take(1)[0]["board"] == m["board"]
    args = argparse.Namespace(root=str(root), seed=0, banned=[], author="rule")
    a = author.Author(args)
    new = author.measure(BOARD)
    a.publish([({"label": "t0", "board": m["board"], "kind": "easier"}, new, {})])
    assert mix.refresh()
    row = mix.take(1)[0]
    assert row["board"] == BOARD and row["rev"] == 1 and not mix.refresh()
