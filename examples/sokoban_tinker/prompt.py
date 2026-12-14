# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The task prompt: the board as XSB text plus the coordinates of every object (the
coordinates help small models read the grid, as RAGEN's CoordSokoban found)."""

from __future__ import annotations

from examples.sokoban_tinker.game import Board

RULES = """Solve this Sokoban puzzle.

Symbols: # wall, - floor, . goal, $ box, * box on a goal, @ you, + you on a goal.
Rows are numbered from 0 at the top, columns from 0 at the left.
Moves: U (up, row - 1), D (down, row + 1), L (left, col - 1), R (right, col + 1).
Moving into a box pushes it one cell in the same direction, but only if the cell beyond it
is free (not a wall and not another box). Boxes can only be pushed, never pulled. Moving
into a wall, or pushing a blocked box, does nothing. The puzzle is solved when every box
is on a goal."""


def _cells(cells) -> str:
    return ", ".join(f"({r},{c})" for r, c in sorted(cells))


def render(board_text: str) -> str:
    b = Board.parse(board_text)
    return (
        f"{RULES}\n\nBoard ({b.height} rows x {b.width} columns):\n{board_text}\n\n"
        f"You are at {_cells([b.player])}.\nBoxes: {_cells(b.boxes)}\nGoals: {_cells(b.goals)}\n\n"
        "Give the complete sequence of moves that solves the puzzle. End your reply with the\n"
        "moves inside answer tags, for example <answer>RRUL</answer>."
    )
