"""The two fixed 7x7 warehouses with three loads used in the first experiments (Section 20.6.1).

Codes: 0 rack, 1 free floor, 2 storage target. Loads and worker are given as (row, column).
"""
import numpy as np

from warehouse_env import WarehouseEnv

LEVELS = {
    # Solved by NEAT in the saved experiment of 2024 (5 steps).
    "neat_layout": dict(
        rows=["0000000", "0110000", "0111120", "0121110", "0110110", "0000210", "0000000"],
        worker=(1, 2), loads=[(2, 2), (2, 4), (4, 4)],
    ),
    # Solved by Q-learning in the saved experiment of 2024 (20 steps); also shown in Figure 12.4-1.
    "q_learning_layout": dict(
        rows=["0000000", "0112000", "0111000", "0111000", "0112200", "0111100", "0000000"],
        worker=(3, 1), loads=[(2, 2), (3, 2), (4, 2)],
    ),
}


def make_level(name: str) -> WarehouseEnv:
    level = LEVELS[name]
    fixed = np.array([[int(x) for x in row] for row in level["rows"]])
    state = fixed.copy()
    for load in level["loads"]:
        state[load] = 3 if fixed[load] == 2 else 4
    state[level["worker"]] = 5
    return WarehouseEnv(dim_room=fixed.shape, max_steps=200, layout=(fixed, state))


def encode(env: WarehouseEnv) -> np.ndarray:
    """49 inputs: 0 floor, 1 rack, 2 load, 3 target, 4 load on target, 5 worker."""
    walls, targets, loads, worker = env.layers()
    grid = walls.astype(int)
    grid[targets == 1] = 3
    grid[loads == 1] = 2
    grid[(loads == 1) & (targets == 1)] = 4
    grid[worker == 1] = 5
    return grid.flatten()


def play(env: WarehouseEnv, choose):
    """Play one episode. Return the actions, the total reward and whether it is solved."""
    env.reset()
    actions, total, done = [], 0.0, False
    while not done:
        action = int(choose(env))
        _, reward, done, _ = env.step(action)
        actions.append(action)
        total += reward
    return actions, total, env.all_loads_on_target()
