# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sokoban boards: parse, play, solve, generate, and grade an answer.

Boards are XSB text, one row per line: ``#`` wall, ``-`` floor (a space is read as
floor too), ``.`` goal, ``$`` box, ``*`` box on goal, ``@`` player, ``+`` player on
goal. Moves are ``U D L R``. A move into a wall does nothing; a move into a box pushes
it one cell when the cell beyond is floor or goal, otherwise nothing moves. The board
is solved when every box is on a goal. Every board has as many goals as boxes.

``solve`` is an exact breadth-first search over (player, boxes) states, so the optimal
move count it returns is the true one; it gives up past ``max_states`` states and
returns None. ``generate`` builds a board by pulling boxes backwards from the goals, so
every generated board is solvable, then measures it with ``solve``.
"""

from __future__ import annotations

import collections
import dataclasses
import random
import re

Cell = tuple[int, int]
STEPS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
ANSWER_RE = re.compile(r"<answer>\s*([UDLRudlr,\s]*?)\s*</answer>", re.S)


@dataclasses.dataclass(frozen=True)
class Board:
    height: int
    width: int
    walls: frozenset[Cell]
    goals: frozenset[Cell]
    boxes: frozenset[Cell]
    player: Cell

    # ------------------------------------------------------------------ text
    @classmethod
    def parse(cls, text: str) -> "Board":
        rows = [r for r in text.strip("\n").split("\n")]
        if not rows:
            raise ValueError("empty board")
        height, width = len(rows), max(len(r) for r in rows)
        walls, goals, boxes, players = set(), set(), set(), []
        for r, row in enumerate(rows):
            for c, ch in enumerate(row.ljust(width, "#")):
                cell = (r, c)
                if ch == "#":
                    walls.add(cell)
                elif ch in "-_ ":
                    pass
                elif ch == ".":
                    goals.add(cell)
                elif ch == "$":
                    boxes.add(cell)
                elif ch == "*":
                    boxes.add(cell)
                    goals.add(cell)
                elif ch == "@":
                    players.append(cell)
                elif ch == "+":
                    players.append(cell)
                    goals.add(cell)
                else:
                    raise ValueError(f"invalid character {ch!r} in board")
        if len(players) != 1:
            raise ValueError(f"board needs exactly one player, found {len(players)}")
        if not boxes:
            raise ValueError("board has no box")
        if len(boxes) != len(goals):
            raise ValueError(f"{len(boxes)} boxes but {len(goals)} goals")
        board = cls(
            height,
            width,
            frozenset(walls),
            frozenset(goals),
            frozenset(boxes),
            players[0],
        )
        # The player must not be able to walk off the grid: its region is walled in.
        reach = board.open_cells()
        if any(r in (0, height - 1) or c in (0, width - 1) for r, c in reach):
            raise ValueError("board is not enclosed by walls")
        if not (board.boxes | board.goals) <= reach:
            raise ValueError("a box or goal is outside the player's region")
        return board

    def open_cells(self) -> set[Cell]:
        """Cells connected to the player's cell through non-wall cells."""
        seen, todo = {self.player}, [self.player]
        while todo:
            r, c = todo.pop()
            for dr, dc in STEPS.values():
                n = (r + dr, c + dc)
                if (
                    0 <= n[0] < self.height
                    and 0 <= n[1] < self.width
                    and n not in self.walls
                    and n not in seen
                ):
                    seen.add(n)
                    todo.append(n)
        return seen

    def render(
        self, player: Cell | None = None, boxes: frozenset[Cell] | None = None
    ) -> str:
        player = self.player if player is None else player
        boxes = self.boxes if boxes is None else boxes
        lines = []
        for r in range(self.height):
            row = []
            for c in range(self.width):
                cell = (r, c)
                if cell in self.walls:
                    ch = "#"
                elif cell == player:
                    ch = "+" if cell in self.goals else "@"
                elif cell in boxes:
                    ch = "*" if cell in self.goals else "$"
                else:
                    ch = "." if cell in self.goals else "-"
                row.append(ch)
            lines.append("".join(row))
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.render()

    # ------------------------------------------------------------------ play
    def step(
        self, player: Cell, boxes: frozenset[Cell], move: str
    ) -> tuple[Cell, frozenset[Cell], bool]:
        """One move from ``(player, boxes)``: the new state and whether a box moved."""
        dr, dc = STEPS[move]
        nxt = (player[0] + dr, player[1] + dc)
        if nxt in self.walls or not (
            0 <= nxt[0] < self.height and 0 <= nxt[1] < self.width
        ):
            return player, boxes, False
        if nxt in boxes:
            beyond = (nxt[0] + dr, nxt[1] + dc)
            if beyond in self.walls or beyond in boxes:
                return player, boxes, False
            return nxt, (boxes - {nxt}) | {beyond}, True
        return nxt, boxes, False

    def play(self, moves: str) -> tuple[Cell, frozenset[Cell]]:
        player, boxes = self.player, self.boxes
        for m in moves:
            player, boxes, _ = self.step(player, boxes, m)
        return player, boxes

    def solved_by(self, moves: str) -> bool:
        _, boxes = self.play(moves)
        return boxes <= self.goals

    # ------------------------------------------------------------------ solve
    def dead_cells(self) -> set[Cell]:
        """Non-goal cells from which a box can never reach any goal (simple deadlocks)."""
        floor = self.open_cells() | set(self.boxes) | set(self.goals)
        alive = set(self.goals)
        todo = list(self.goals)
        # Pull a box backwards from every goal: the cells it can be pulled to are alive.
        while todo:
            r, c = todo.pop()
            for dr, dc in STEPS.values():
                prev = (r + dr, c + dc)  # box came from here
                stand = (r + 2 * dr, c + 2 * dc)  # player stood here to pull
                if prev in floor and stand in floor and prev not in alive:
                    alive.add(prev)
                    todo.append(prev)
        return floor - alive

    def solve(self, max_states: int = 2_000_000) -> str | None:
        """An optimal (fewest moves) solution, or None if none exists or the search
        exceeded ``max_states``. Returns ``""`` for an already-solved board."""
        if self.boxes <= self.goals:
            return ""
        dead = self.dead_cells()
        if any(b in dead for b in self.boxes):
            return None
        start = (self.player, self.boxes)
        parent: dict = {start: None}
        frontier = collections.deque([start])
        while frontier:
            state = frontier.popleft()
            player, boxes = state
            for m in "UDLR":
                np_, nb, pushed = self.step(player, boxes, m)
                if np_ == player:
                    continue
                if pushed and any(b in dead for b in nb - boxes):
                    continue
                key = (np_, nb)
                if key in parent:
                    continue
                parent[key] = (state, m)
                if nb <= self.goals:
                    path = []
                    cur = key
                    while parent[cur] is not None:
                        cur, mv = parent[cur]
                        path.append(mv)
                    return "".join(reversed(path))
                if len(parent) > max_states:
                    return None
                frontier.append(key)
        return None


# ---------------------------------------------------------------------- answers


def parse_answer(text: str) -> str | None:
    """The moves in the last ``<answer>...</answer>`` of ``text``, upper-cased with
    separators dropped; None when there is none or it holds anything but moves."""
    found = ANSWER_RE.findall(text or "")
    if not found:
        return None
    moves = re.sub(r"[\s,]", "", found[-1]).upper()
    return moves or None


def grade(board_text: str, response: str, max_moves: int = 200) -> float:
    moves = parse_answer(response)
    if moves is None or len(moves) > max_moves:
        return 0.0
    try:
        return 1.0 if Board.parse(board_text).solved_by(moves) else 0.0
    except ValueError:
        return 0.0


# ---------------------------------------------------------------------- generate


def _random_room(
    rng: random.Random, height: int, width: int, wall_frac: float
) -> set[Cell] | None:
    """Walls of a ``height x width`` grid (border included) with random interior walls,
    keeping the floor connected."""
    walls = {
        (r, c)
        for r in range(height)
        for c in range(width)
        if r in (0, height - 1) or c in (0, width - 1)
    }
    interior = [(r, c) for r in range(1, height - 1) for c in range(1, width - 1)]
    n_walls = int(round(wall_frac * len(interior)))
    rng.shuffle(interior)
    for cell in interior[:n_walls]:
        walls.add(cell)
        floor = [x for x in interior if x not in walls]
        if not floor:
            return None
        seen, todo = {floor[0]}, [floor[0]]
        while todo:
            r, c = todo.pop()
            for dr, dc in STEPS.values():
                n = (r + dr, c + dc)
                if n not in walls and n not in seen:
                    seen.add(n)
                    todo.append(n)
        if len(seen) != len(floor):
            walls.discard(cell)
    return walls


def generate(
    rng: random.Random,
    *,
    height: int = 7,
    width: int = 7,
    boxes: int = 1,
    wall_frac: float = 0.1,
    pulls: int = 60,
    min_moves: int = 1,
    max_moves: int = 10_000,
    tries: int = 200,
    max_states: int = 300_000,
) -> tuple[Board, str] | None:
    """A random solvable board and its optimal solution, or None after ``tries``.

    Goals are placed at random, boxes start on them, and the player then walks and
    pulls boxes backwards for ``pulls`` random actions; the end state is the puzzle.
    """
    for _ in range(tries):
        walls = _random_room(rng, height, width, wall_frac)
        if walls is None:
            continue
        floor = [
            (r, c)
            for r in range(1, height - 1)
            for c in range(1, width - 1)
            if (r, c) not in walls
        ]
        if len(floor) < boxes + 2:
            continue
        cells = rng.sample(floor, boxes + 1)
        goals, player = frozenset(cells[:boxes]), cells[boxes]
        bx = set(goals)
        for _ in range(pulls):
            dr, dc = STEPS[rng.choice("UDLR")]
            nxt = (player[0] + dr, player[1] + dc)
            if nxt in walls or nxt in bx:
                continue
            behind = (
                player[0] - dr,
                player[1] - dc,
            )  # a box behind the player is pulled along
            if behind in bx and rng.random() < 0.7:
                bx.remove(behind)
                bx.add(player)
            player = nxt
        board = Board(height, width, frozenset(walls), goals, frozenset(bx), player)
        if board.boxes <= board.goals:
            continue
        sol = board.solve(max_states=max_states)
        if sol is None or not (min_moves <= len(sol) <= max_moves):
            continue
        return board, sol
    return None


def pushes(board: Board, moves: str) -> int:
    player, boxes, n = board.player, board.boxes, 0
    for m in moves:
        player, boxes, pushed = board.step(player, boxes, m)
        n += pushed
    return n
