"""Warehouse relocation environment (the rules of the Sokoban problem).

The transition and reward rules follow gym-sokoban (MIT License, see
THIRD_PARTY_NOTICES.md). There is no dependency on gym or gym-sokoban, and all
images are drawn by ``warehouse_env.renderer``.

Actions: 0 wait, 1-4 push or move up/down/left/right, 5-8 move only.
"""
from __future__ import annotations

import random
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .layouts import CHANGE_COORDINATES, generate_room
from .renderer import render_warehouse

WALL, FLOOR, TARGET, LOAD_ON_TARGET, LOAD, WORKER = range(6)

# In the original run, layout "seed s" was generated from the random state s + 17.
# This was confirmed against the recorded images of all 12 cases in Table 20.6.3-3.
LAYOUT_SEED_OFFSET = 17

ACTION_NAMES = {
    0: "wait",
    1: "push up", 2: "push down", 3: "push left", 4: "push right",
    5: "move up", 6: "move down", 7: "move left", 8: "move right",
}

# warehouse-<rows>x<columns>-<number of loads>. Same sizes as the gym-sokoban variants
# used in the original experiments (small, normal, large and huge).
ENVIRONMENTS: Dict[str, Dict[str, Any]] = {
    "warehouse-7x7-2": dict(dim_room=(7, 7), max_steps=200, num_boxes=2),
    "warehouse-7x7-3": dict(dim_room=(7, 7), max_steps=200, num_boxes=3),
    "warehouse-10x10-3": dict(dim_room=(10, 10), max_steps=200, num_boxes=3),
    "warehouse-10x10-4": dict(dim_room=(10, 10), max_steps=200, num_boxes=4),
    "warehouse-10x10-5": dict(dim_room=(10, 10), max_steps=200, num_boxes=5, num_gen_steps=40),
    "warehouse-13x11-3": dict(dim_room=(13, 11), max_steps=200, num_boxes=3),
    "warehouse-13x11-4": dict(dim_room=(13, 11), max_steps=200, num_boxes=4),
    "warehouse-13x11-5": dict(dim_room=(13, 11), max_steps=200, num_boxes=5),
    "warehouse-13x13-5": dict(dim_room=(13, 13), max_steps=200, num_boxes=5),
}


class ActionSpace:
    """Minimal discrete action space."""

    def __init__(self, n: int):
        self.n = n
        self._rng = np.random.default_rng()

    def seed(self, seed: Optional[int] = None) -> None:
        self._rng = np.random.default_rng(seed)

    def sample(self) -> int:
        return int(self._rng.integers(self.n))


class WarehouseEnv:
    """A worker moves loads to storage targets inside a warehouse."""

    def __init__(
        self,
        dim_room: Tuple[int, int] = (10, 10),
        max_steps: int = 200,
        num_boxes: int = 4,
        num_gen_steps: Optional[int] = None,
        layout: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ):
        self.dim_room = dim_room
        self.max_steps = max_steps
        self.num_boxes = num_boxes
        self.num_gen_steps = (
            int(1.7 * (dim_room[0] + dim_room[1])) if num_gen_steps is None else num_gen_steps
        )
        self.layout = layout
        self.action_space = ActionSpace(len(ACTION_NAMES))
        if layout is not None:
            self.num_boxes = int(np.isin(layout[1], (LOAD, LOAD_ON_TARGET)).sum())
        self.reset()

    @property
    def unwrapped(self) -> "WarehouseEnv":
        return self

    def reset(self, seed: Optional[int] = None):
        """Start again. The same seed always gives the same generated layout."""
        if seed is not None:
            random.seed(int(seed) + LAYOUT_SEED_OFFSET)
            np.random.seed(int(seed) + LAYOUT_SEED_OFFSET)
        if self.layout is not None:
            self.room_fixed, self.room_state = (a.copy() for a in self.layout)
        else:
            while True:
                try:
                    self.room_fixed, self.room_state, self.box_mapping = generate_room(
                        dim=self.dim_room, num_steps=self.num_gen_steps, num_boxes=self.num_boxes
                    )
                    break
                except (RuntimeError, RuntimeWarning):
                    continue
        self.player_position = np.argwhere(self.room_state == WORKER)[0]
        self.num_env_steps = 0
        self.boxes_on_target = 0
        return self.layers()

    def step(self, action: int):
        action = int(action)
        if action not in ACTION_NAMES:
            raise ValueError(f"Unknown action: {action}")
        self.num_env_steps += 1
        moved_worker, moved_load = False, False
        if action:
            moved_worker, moved_load = self._act(action, may_push=action < 5)
        reward = self._reward()
        solved = self.all_loads_on_target()
        done = solved or self.num_env_steps == self.max_steps
        info = {
            "action.name": ACTION_NAMES[action],
            "action.moved_player": moved_worker,
            "action.moved_box": moved_load,
        }
        if done:
            info["maxsteps_used"] = self.num_env_steps == self.max_steps
            info["all_boxes_on_target"] = solved
        return self.layers(), reward, done, info

    def _act(self, action: int, may_push: bool) -> Tuple[bool, bool]:
        change = np.array(CHANGE_COORDINATES[(action - 1) % 4])
        old = tuple(self.player_position)
        new = tuple(self.player_position + change)
        beyond = tuple(self.player_position + 2 * change)
        rows, cols = self.room_state.shape
        inside = 0 <= beyond[0] < rows and 0 <= beyond[1] < cols

        if may_push and inside and self.room_state[new] in (LOAD_ON_TARGET, LOAD) \
                and self.room_state[beyond] in (FLOOR, TARGET):
            self.room_state[beyond] = LOAD_ON_TARGET if self.room_fixed[beyond] == TARGET else LOAD
            moved_load = True
        elif self.room_state[new] in (FLOOR, TARGET):
            moved_load = False
        else:
            return False, False

        self.room_state[new] = WORKER
        self.room_state[old] = self.room_fixed[old]
        self.player_position = np.array(new)
        return True, moved_load

    def _open_targets(self) -> int:
        covered_by_worker = (self.room_fixed == TARGET) & (self.room_state == WORKER)
        return int(((self.room_state == TARGET) | covered_by_worker).sum())

    def _reward(self) -> float:
        on_target = self.num_boxes - self._open_targets()
        reward = -0.1
        if on_target > self.boxes_on_target:
            reward += 1.0
        elif on_target < self.boxes_on_target:
            reward -= 1.0
        if self.all_loads_on_target():
            reward += 10.0
        self.boxes_on_target = on_target
        return reward

    def all_loads_on_target(self) -> bool:
        return self._open_targets() == 0

    def layers(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return the wall, target, load and worker masks."""
        return (
            (self.room_fixed == WALL).astype(np.int8),
            (self.room_fixed == TARGET).astype(np.int8),
            np.isin(self.room_state, (LOAD, LOAD_ON_TARGET)).astype(np.int8),
            (self.room_state == WORKER).astype(np.int8),
        )

    def render(self, mode: str = "rgb_array", **kwargs):
        if mode == "raw":
            return self.layers()
        if mode == "rgb_array":
            return render_warehouse(self.room_fixed, self.room_state, **kwargs)
        raise ValueError(f"Unsupported render mode: {mode}")

    def close(self) -> None:
        pass


def make(env_id: str) -> WarehouseEnv:
    """Create one of the predefined environments."""
    return WarehouseEnv(**ENVIRONMENTS[env_id])
