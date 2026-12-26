"""Encoding of the warehouse state into the 880 inputs of the network."""
from __future__ import annotations

import numpy as np

# Convention A (policy outputs match env action IDs we use):
# 0 noop, 1 push_up, 2 push_down, 3 push_left, 4 push_right
ACTION_IDS = [0, 1, 2, 3, 4]

# ---------------------------------------------------------------------
# FIXED-LENGTH ENCODING SETTINGS (for curriculum across all env sizes)
# ---------------------------------------------------------------------
# Warehouse sizes: 7x7, 10x10, 13x11 and 13x13.
#
# We encode all boards into a fixed 13x13 canvas (pad/crop) so input size is constant.
ENC_H = 13
ENC_W = 13

# max boxes across all supported warehouse sizes
ENC_MAX_BOXES = 5

# Placement of smaller boards into the 13x13 canvas:
# - "topleft" keeps coordinates stable (no shifting between envs)
# - "center" recenters boards (sometimes nicer, but changes absolute coords across envs)
ENC_ALIGN = "topleft"  # or "center"


def map_action(output, env=None) -> int:
    """
    Select action based on output activations and return action id.

    Convention A:
      output index 0..4 == action id 0..4

    Environment actions:
      0 noop
      1 push_up
      2 push_down
      3 push_left
      4 push_right
      5 move_up
      6 move_down
      7 move_left
      8 move_right

    We intentionally restrict the policy to actions 0..4 (noop + pushes).
    """
    compact_id = int(np.argmax(output))  # 0..4
    action = int(ACTION_IDS[compact_id])

    if env is not None:
        n = int(getattr(env.action_space, "n", 0))
        if n <= action:
            raise RuntimeError(f"Action {action} invalid for env.action_space.n={n}")

    return action


# ---------- helpers ---------------------------------------------------------

def _adjacent_blocks_safe(blocking: np.ndarray, y: int, x: int) -> tuple[bool, bool, bool, bool]:
    """
    Returns (up, down, left, right) for a blocking mask with boundary safety.
    Out-of-bounds treated as blocking=True.
    """
    H, W = blocking.shape
    up = True if (y - 1) < 0 else bool(blocking[y - 1, x])
    down = True if (y + 1) >= H else bool(blocking[y + 1, x])
    left = True if (x - 1) < 0 else bool(blocking[y, x - 1])
    right = True if (x + 1) >= W else bool(blocking[y, x + 1])
    return up, down, left, right


def _is_corner_locked(blocking: np.ndarray, y: int, x: int) -> bool:
    up, down, left, right = _adjacent_blocks_safe(blocking, y, x)
    return (up and left) or (up and right) or (down and left) or (down and right)


def _nearest_goal_for_box(box_y: int, box_x: int, goal_xy: np.ndarray) -> tuple[int, int, int]:
    """
    Return (gy, gx, manhattan_dist) for nearest goal to this box.
    If no goals, returns (box_y, box_x, 0).
    """
    if goal_xy.size == 0:
        return box_y, box_x, 0
    d = np.abs(goal_xy[:, 0] - box_y) + np.abs(goal_xy[:, 1] - box_x)
    j = int(np.argmin(d))
    return int(goal_xy[j, 0]), int(goal_xy[j, 1]), int(d[j])


def _place_into_canvas(src: np.ndarray, canvas: np.ndarray, y0: int, x0: int) -> None:
    """
    Copy src into canvas at offset (y0, x0), cropping if needed.
    """
    Hs, Ws = src.shape
    Hc, Wc = canvas.shape

    ys0 = 0
    xs0 = 0
    ye0 = Hs
    xe0 = Ws

    # crop if starts before 0 (shouldn't happen with our offsets, but safe)
    if y0 < 0:
        ys0 = -y0
        y0 = 0
    if x0 < 0:
        xs0 = -x0
        x0 = 0

    # crop if extends past canvas
    if y0 + (ye0 - ys0) > Hc:
        ye0 = ys0 + (Hc - y0)
    if x0 + (xe0 - xs0) > Wc:
        xe0 = xs0 + (Wc - x0)

    if ye0 <= ys0 or xe0 <= xs0:
        return

    canvas[y0 : y0 + (ye0 - ys0), x0 : x0 + (xe0 - xs0)] = src[ys0:ye0, xs0:xe0]


# ---------- main encoder ----------------------------------------------------

def process_state(env, raw_layers=None) -> np.ndarray:
    """
    Fixed-length encoder across all warehouse sizes.

    Output vector:
      - (ENC_H * ENC_W * 5)  one-hot cells on fixed canvas:
            [walls, boxes, player, goals, empty]
      - 5 global stats:
            [boxes_on_goals, total_boxes, total_goals,
             total_box_goal_manhattan, any_corner_deadlock]
      - 6 * ENC_MAX_BOXES per-box features (sorted boxes, padded with zeros):
            [dx, dy, on_goal, stuck_corner, dist_player, mobility]

    Total length = ENC_H*ENC_W*5 + 5 + 6*ENC_MAX_BOXES
                 = 13*13*5 + 5 + 30
                 = 880
    """
    if raw_layers is None:
        raw_layers = env.unwrapped.render("raw")  # walls, goals, boxes, player
    walls, goals, boxes, player = raw_layers

    # Ensure boolean-ish arrays
    walls = (np.asarray(walls) > 0)
    goals = (np.asarray(goals) > 0)
    boxes = (np.asarray(boxes) > 0)
    player = (np.asarray(player) > 0)

    Hs, Ws = walls.shape

    # Decide placement in fixed canvas
    if ENC_ALIGN == "center":
        y0 = (ENC_H - Hs) // 2
        x0 = (ENC_W - Ws) // 2
    else:
        y0 = 0
        x0 = 0

    # Build fixed-size layers
    cw = np.zeros((ENC_H, ENC_W), dtype=bool)
    cg = np.zeros((ENC_H, ENC_W), dtype=bool)
    cb = np.zeros((ENC_H, ENC_W), dtype=bool)
    cp = np.zeros((ENC_H, ENC_W), dtype=bool)

    _place_into_canvas(walls, cw, y0, x0)
    _place_into_canvas(goals, cg, y0, x0)
    _place_into_canvas(boxes, cb, y0, x0)
    _place_into_canvas(player, cp, y0, x0)

    # ------------- one-hot grid on fixed canvas
    one_hot = np.zeros((ENC_H, ENC_W, 5), dtype=np.float32)
    one_hot[..., 0] = cw.astype(np.float32)  # walls
    one_hot[..., 1] = cb.astype(np.float32)  # boxes
    one_hot[..., 2] = cp.astype(np.float32)  # player
    one_hot[..., 3] = cg.astype(np.float32)  # goals
    occ = cw | cb | cp | cg
    one_hot[..., 4] = (~occ).astype(np.float32)  # empty
    flat_grid = one_hot.ravel()

    # ------------- globals computed on ORIGINAL board coords (not padded)
    boxes_on_goals = float((boxes & goals).sum())
    total_boxes = float(boxes.sum())
    total_goals = float(goals.sum())

    box_xy = np.column_stack(np.where(boxes))  # (y, x) in src coords
    goal_xy = np.column_stack(np.where(goals))

    total_dist = 0.0
    if box_xy.size and goal_xy.size:
        for (by, bx) in box_xy:
            _, _, d = _nearest_goal_for_box(int(by), int(bx), goal_xy)
            total_dist += float(d)

    blocking_src = (walls | boxes)
    any_deadlock = float(any(
        _is_corner_locked(blocking_src, int(y), int(x))
        for (y, x) in box_xy
        if not bool(goals[int(y), int(x)])
    ))

    global_vec = np.array(
        [boxes_on_goals, total_boxes, total_goals, float(total_dist), any_deadlock],
        dtype=np.float32,
    )

    # ------------- per-box features (sorted, padded to ENC_MAX_BOXES)
    # Normalization denominators based on FIXED canvas so scaling is consistent across env sizes
    board_max = float(max(ENC_H - 1, ENC_W - 1))  # 12
    max_manh_player = float((ENC_H - 1) + (ENC_W - 1))  # 24

    # player position in src coords
    try:
        py, px = np.argwhere(player)[0]
        py, px = int(py), int(px)
    except Exception:
        py, px = 0, 0

    # stable box ordering
    if box_xy.size:
        box_xy = box_xy[np.lexsort((box_xy[:, 1], box_xy[:, 0]))]  # sort by y then x

    feats: list[float] = []
    count = 0

    for (y, x) in box_xy:
        if count >= ENC_MAX_BOXES:
            break
        y = int(y)
        x = int(x)

        gy, gx, _d = _nearest_goal_for_box(y, x, goal_xy)

        # normalized direction to nearest goal
        dx = (float(gx - x) / board_max) if board_max > 0 else 0.0
        dy = (float(gy - y) / board_max) if board_max > 0 else 0.0

        on_goal = float(bool(goals[y, x]))
        stuck = float(_is_corner_locked(blocking_src, y, x) and not bool(on_goal))

        d_player = (abs(y - py) + abs(x - px)) / max_manh_player if max_manh_player > 0 else 0.0

        up, down, left, right = _adjacent_blocks_safe(blocking_src, y, x)
        mobility = (4.0 - float(up + down + left + right)) / 4.0

        feats.extend([dx, dy, on_goal, stuck, float(d_player), float(mobility)])
        count += 1

    # pad to fixed length
    needed = 6 * ENC_MAX_BOXES
    if len(feats) < needed:
        feats.extend([0.0] * (needed - len(feats)))
    else:
        feats = feats[:needed]

    box_vec = np.asarray(feats, dtype=np.float32)

    return np.concatenate([flat_grid, global_vec, box_vec]).astype(np.float32)
