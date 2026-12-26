"""Drawing of the warehouse as a management task: racks, loads, storage targets and a worker."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

RACK = "#6B7A94"
RACK_LINE = "#FFFFFF"
FLOOR = "#FFFFFF"
FLOOR_LINE = "#BFBFBF"
LOAD = "#F5DFC3"
NAVY = "#1F3864"
TARGET = "#B5651D"

SCALE = 3  # drawn larger and reduced, for smooth edges
Cell = Tuple[int, int]


def _dashed_square(draw, x0, y0, x1, y1, width, dash):
    """Draw a dashed square with an equal pattern on every side."""
    count = max(3, int(round((x1 - x0) / dash)) | 1)
    part = (x1 - x0) / count
    for i in range(0, count, 2):
        a, b = i * part, (i + 1) * part
        for y in (y0, y1):
            draw.line([(x0 + a, y), (x0 + b, y)], fill=TARGET, width=width)
        for x in (x0, x1):
            draw.line([(x, y0 + a), (x, y0 + b)], fill=TARGET, width=width)


def _arrow(draw, start: Cell, end: Cell, cell):
    """Arrow beside the cells passed by the last push."""
    (r0, c0), (r1, c1) = start, end
    dr, dc = r1 - r0, c1 - c0
    offset = 0.40 * cell
    ox, oy = (0, -offset) if dc else (offset, 0)
    x0, y0 = (c0 + 0.5) * cell + ox, (r0 + 0.5) * cell + oy
    x1, y1 = (c1 + 0.5) * cell + ox, (r1 + 0.5) * cell + oy
    head = 0.16 * cell
    draw.line([(x0, y0), (x1 - dc * head * 0.8, y1 - dr * head * 0.8)], fill=TARGET,
              width=max(1, int(0.05 * cell)))
    draw.polygon([
        (x1, y1),
        (x1 - dc * head - dr * head * 0.55, y1 - dr * head - dc * head * 0.55),
        (x1 - dc * head + dr * head * 0.55, y1 - dr * head + dc * head * 0.55),
    ], fill=TARGET)


def render_warehouse(
    room_fixed: np.ndarray,
    room_state: np.ndarray,
    cell_size: int = 64,
    last_push: Optional[Tuple[Cell, Cell]] = None,
) -> np.ndarray:
    """Return an RGB image. ``last_push`` holds the old and new cell of the moved load."""
    rows, cols = room_state.shape
    cell = cell_size * SCALE
    image = Image.new("RGB", (cols * cell, rows * cell), FLOOR)
    draw = ImageDraw.Draw(image)
    line = max(1, int(0.03 * cell))

    for r in range(rows):
        for c in range(cols):
            box = [c * cell, r * cell, (c + 1) * cell, (r + 1) * cell]
            if room_fixed[r, c] == 0:
                draw.rectangle(box, fill=RACK, outline=RACK_LINE, width=max(1, line // 2))
            else:
                draw.rectangle(box, fill=FLOOR, outline=FLOOR_LINE, width=max(1, line // 2))

    for r, c in np.argwhere(room_fixed == 2):
        x, y = (c + 0.5) * cell, (r + 0.5) * cell
        half, cross = 0.36 * cell, 0.12 * cell
        _dashed_square(draw, x - half, y - half, x + half, y + half, int(0.05 * cell), 0.13 * cell)
        for sign in (1, -1):
            draw.line([(x - cross, y - sign * cross), (x + cross, y + sign * cross)],
                      fill=TARGET, width=line)

    for r, c in np.argwhere((room_state == 3) | (room_state == 4)):
        x, y, half = (c + 0.5) * cell, (r + 0.5) * cell, 0.27 * cell
        draw.rounded_rectangle([x - half, y - half, x + half, y + half], radius=0.07 * cell,
                               fill=LOAD, outline=NAVY, width=int(0.05 * cell))
        if room_state[r, c] == 3:  # check mark: the load is on its target
            draw.line([(x - 0.13 * cell, y), (x - 0.03 * cell, y + 0.11 * cell),
                       (x + 0.14 * cell, y - 0.11 * cell)],
                      fill=NAVY, width=int(0.06 * cell), joint="curve")

    for r, c in np.argwhere(room_state == 5):
        x, y, radius = (c + 0.5) * cell, (r + 0.5) * cell, 0.31 * cell
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=NAVY)

    if last_push is not None:
        _arrow(draw, *last_push, cell)

    return np.array(image.resize((cols * cell_size, rows * cell_size), Image.LANCZOS))


def record_actions(env, actions: Sequence[int], cell_size: int = 64) -> List[np.ndarray]:
    """Repeat a list of actions in an environment and return one image per state."""
    frames = [render_warehouse(env.room_fixed, env.room_state, cell_size)]
    for action in actions:
        before = np.isin(env.room_state, (3, 4))
        env.step(action)
        after = np.isin(env.room_state, (3, 4))
        push = None
        if (before != after).any():
            old, new = np.argwhere(before & ~after)[0], np.argwhere(after & ~before)[0]
            push = (tuple(map(int, old)), tuple(map(int, new)))
        frames.append(render_warehouse(env.room_fixed, env.room_state, cell_size, push))
    return frames


def save_image(frame: np.ndarray, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(path)


def save_animation(frames: Sequence[np.ndarray], path, milliseconds: int = 500) -> None:
    """Save a looping GIF; the last state stays longer on the screen."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(f).quantize(32, dither=Image.Dither.NONE) for f in frames]
    durations = [milliseconds] * (len(images) - 1) + [4 * milliseconds]
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations, loop=0)
