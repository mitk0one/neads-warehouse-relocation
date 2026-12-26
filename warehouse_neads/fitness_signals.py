"""Signals used by the evaluation function: progress, loops and blocked loads."""
from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional, Set, Tuple

import numpy as np


Layers = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # (walls, goals, boxes, player)


# ============================================================
# Basic signals
# ============================================================

def boxes_on_goals(layers: Optional[Layers]) -> int:
    if layers is None:
        return 0
    _w, g, b, _p = layers
    try:
        return int((g.astype(bool) & b.astype(bool)).sum())
    except Exception:
        return 0


def moved_box(prev_layers: Optional[Layers], curr_layers: Optional[Layers]) -> bool:
    if prev_layers is None or curr_layers is None:
        return False
    try:
        _w0, _g0, b0, _p0 = prev_layers
        _w1, _g1, b1, _p1 = curr_layers
        return bool(np.any(b0 != b1))
    except Exception:
        return False


def moved_player(prev_layers: Optional[Layers], curr_layers: Optional[Layers]) -> bool:
    if prev_layers is None or curr_layers is None:
        return False
    try:
        _w0, _g0, _b0, p0 = prev_layers
        _w1, _g1, _b1, p1 = curr_layers
        return bool(np.any(p0 != p1))
    except Exception:
        return False


# ============================================================
# Loop patterns
# ============================================================

def tail_is_ababab(actions: Deque[int], repeats: int = 3) -> bool:
    """
    Detect ABABAB...(A != B) repeated `repeats` times at the tail.
    repeats=3 -> need 6 actions: A,B,A,B,A,B.
    """
    need = 2 * int(repeats)
    if need <= 0 or len(actions) < need:
        return False

    tail = list(actions)[-need:]
    a = tail[0]
    b = tail[1]
    if a == b:
        return False

    for i in range(need):
        expected = a if (i % 2 == 0) else b
        if tail[i] != expected:
            return False

    return True


def tail_is_aaaaa(actions: Deque[int], n: int = 5) -> bool:
    """
    Detect AAAAA... repeated `n` times at the tail.
    """
    need = int(n)
    if need <= 0 or len(actions) < need:
        return False

    tail = list(actions)[-need:]
    a = tail[0]
    return all(x == a for x in tail)


def tail_is_repeated_chunk(actions: Deque[int], chunk_len: int, repeats: int) -> bool:
    """
    Detect tail == chunk repeated `repeats` times.
    """
    L = int(chunk_len)
    R = int(repeats)
    need = L * R
    if L <= 0 or R <= 1 or len(actions) < need:
        return False

    tail = list(actions)[-need:]
    chunk0 = tail[:L]
    for i in range(1, R):
        if tail[i * L:(i + 1) * L] != chunk0:
            return False
    return True


def _is_rev5_chunk(chunk: List[int]) -> bool:
    """
    REV5 definition (length 5):
      A B C B A

    This catches the symmetric "go out then partially return" style patterns
    (not the strict opposite-direction undo).
    """
    if len(chunk) != 5:
        return False
    return chunk[0] == chunk[4] and chunk[1] == chunk[3]


def tail_is_repeated_rev5(actions: Deque[int], repeats: int) -> bool:
    """
    Detect tail == (A B C B A) repeated `repeats` times.
    """
    R = int(repeats)
    L = 5
    need = L * R
    if R <= 1 or len(actions) < need:
        return False

    tail = list(actions)[-need:]
    chunk0 = tail[:L]
    if not _is_rev5_chunk(chunk0):
        return False

    for i in range(1, R):
        if tail[i * L:(i + 1) * L] != chunk0:
            return False

    return True


# ============================================================
# Dead squares (static): reverse push reachability from goals
# ============================================================

def compute_good_squares_via_reverse_push(walls: np.ndarray, goals: np.ndarray) -> Set[Tuple[int, int]]:
    walls = walls.astype(bool)
    goals = goals.astype(bool)
    H, W = walls.shape

    def inb(r: int, c: int) -> bool:
        return 0 <= r < H and 0 <= c < W

    def is_floor(r: int, c: int) -> bool:
        return inb(r, c) and (not walls[r, c])

    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    reachable: Set[Tuple[int, int]] = set()
    q: Deque[Tuple[int, int]] = deque()

    ys, xs = np.where(goals)
    for y, x in zip(ys, xs):
        y = int(y); x = int(x)
        if is_floor(y, x):
            reachable.add((y, x))
            q.append((y, x))

    while q:
        r, c = q.popleft()
        for dr, dc in dirs:
            prev_r, prev_c = r - dr, c - dc
            push_r, push_c = r - 2 * dr, c - 2 * dc
            if not is_floor(prev_r, prev_c):
                continue
            if not is_floor(push_r, push_c):
                continue
            if (prev_r, prev_c) not in reachable:
                reachable.add((prev_r, prev_c))
                q.append((prev_r, prev_c))

    return reachable


def dead_square_boxes(layers: Optional[Layers], good_squares: Set[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if layers is None:
        return []
    _w, g, b, _p = layers
    goals = g.astype(bool)
    boxes = b.astype(bool)

    ys, xs = np.where(boxes)
    out: List[Tuple[int, int]] = []
    for y, x in zip(ys, xs):
        y = int(y); x = int(x)
        if goals[y, x]:
            continue
        if (y, x) not in good_squares:
            out.append((y, x))
    return out


# ============================================================
# Corner deadlocks (strict wall corners)
# ============================================================

def strict_wall_corner_deadlocks(layers: Optional[Layers]) -> List[Tuple[int, int]]:
    if layers is None:
        return []
    w, g, b, _p = layers
    try:
        walls = w.astype(bool)
        goals = g.astype(bool)
        boxes = b.astype(bool)
        H, W = walls.shape

        pad = np.ones((H + 2, W + 2), dtype=bool)
        pad[1:-1, 1:-1] = walls

        ys, xs = np.where(boxes)
        out: List[Tuple[int, int]] = []
        for y, x in zip(ys, xs):
            y = int(y); x = int(x)
            if goals[y, x]:
                continue
            yp, xp = y + 1, x + 1
            up = pad[yp - 1, xp]
            down = pad[yp + 1, xp]
            left = pad[yp, xp - 1]
            right = pad[yp, xp + 1]
            if (up and left) or (up and right) or (down and left) or (down and right):
                out.append((y, x))
        return out
    except Exception:
        return []


# ============================================================
# Dynamic pushability (safe no-push termination)
# ============================================================

def player_reachable_cells(layers: Layers) -> Set[Tuple[int, int]]:
    w, _g, b, p = layers
    walls = w.astype(bool)
    boxes = b.astype(bool)
    H, W = walls.shape

    ys, xs = np.where(p)
    if len(ys) == 0:
        return set()
    start = (int(ys[0]), int(xs[0]))

    def inb(r: int, c: int) -> bool:
        return 0 <= r < H and 0 <= c < W

    def is_free(r: int, c: int) -> bool:
        return inb(r, c) and (not walls[r, c]) and (not boxes[r, c])

    if not is_free(*start):
        return set()

    q: Deque[Tuple[int, int]] = deque([start])
    seen: Set[Tuple[int, int]] = {start}

    while q:
        r, c = q.popleft()
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if (nr, nc) in seen:
                continue
            if is_free(nr, nc):
                seen.add((nr, nc))
                q.append((nr, nc))

    return seen


def pushability_report(layers: Optional[Layers]) -> Tuple[int, Dict[Tuple[int, int], int]]:
    if layers is None:
        return 0, {}

    w, _g, b, _p = layers
    walls = w.astype(bool)
    boxes = b.astype(bool)
    H, W = walls.shape

    reach = player_reachable_cells(layers)

    def inb(r: int, c: int) -> bool:
        return 0 <= r < H and 0 <= c < W

    def is_free_cell(r: int, c: int) -> bool:
        return inb(r, c) and (not walls[r, c]) and (not boxes[r, c])

    box_push_counts: Dict[Tuple[int, int], int] = {}
    total = 0

    ys, xs = np.where(boxes)
    for r0, c0 in zip(ys, xs):
        r0 = int(r0); c0 = int(c0)
        cnt = 0
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            pr, pc = r0 - dr, c0 - dc
            nr, nc = r0 + dr, c0 + dc
            if (pr, pc) not in reach:
                continue
            if not is_free_cell(nr, nc):
                continue
            cnt += 1
        box_push_counts[(r0, c0)] = cnt
        total += cnt

    return total, box_push_counts
