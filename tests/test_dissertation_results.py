"""Checks that the saved files give the values reported in the dissertation."""
import csv
import statistics
from pathlib import Path

import numpy as np
import pytest

from method_comparison import run_neat, run_q_learning
from method_comparison.levels import make_level, play, encode
from warehouse_neads.evaluation import group_score, play_all
from warehouse_neads.network_io import load_neads_config, load_network
from warehouse_neads.settings import load_settings

ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "original_results"


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


TABLE_20_11 = {
    6: (8, 52.308, "solved"), 13: (3, 52.703, "solved"), 14: (6, -2.694, "blocked"),
    18: (9, -1.891, "cycle"), 19: (9, -0.791, "cycle"), 20: (7, -4.993, "cycle"),
    21: (6, 52.306, "solved"), 22: (6, 53.006, "solved"), 25: (8, -1.292, "cycle"),
    27: (3, -1.697, "blocked"), 29: (3, 53.203, "solved"), 30: (9, -2.491, "cycle"),
}


def test_table_20_11():
    settings = load_settings(ROOT / "configs/warehouse_task.ini")
    network = load_network(SAVED / "table_20_11/best_network.pkl")
    episodes = play_all(network, load_neads_config(ROOT / "configs/neads_table_20_11.ini"), settings)
    assert {e.seed: (len(e.actions), round(e.score, 3), e.outcome) for e in episodes} == TABLE_20_11
    assert group_score(episodes, settings) == pytest.approx(20.63975)
    for e in episodes:
        original = read(SAVED / f"table_20_11/action_records/layout_{e.seed:02d}.csv")
        assert e.actions == [int(row["action"]) for row in original]


def test_neat_solution_of_table_20_5():
    config = run_neat.load_config(ROOT / "method_comparison/configs/neat_solving_run.ini")
    winner = load_network(SAVED / "table_20_5/neat_winner.pkl")
    actions, reward, solved = run_neat.play_network(winner, config, make_level("neat_layout"))
    assert solved and actions == [2, 4, 4, 2, 2] and reward == pytest.approx(12.5)


def test_q_learning_of_table_20_5():
    env = make_level("q_learning_layout")
    table, _ = run_q_learning.train(env, episodes=1000)
    default = np.zeros(env.action_space.n)
    actions, _, solved = play(env, lambda e: np.argmax(table.get(encode(e).tobytes(), default)))
    assert solved and len(actions) == 20


TABLE_20_6 = {
    "1_repetition": {"cartpole_bo": (369.667, 315.250), "cartpole_grid": (440.167, 230.417),
                     "cartpole_random": (290.333, 225.833), "xor_bo": (1.000, 0.873),
                     "xor_grid": (1.000, 0.796), "xor_random": (0.812, 0.750)},
    "3_repetitions": {"cartpole_bo": (463.333, 337.500), "cartpole_grid": (392.833, 238.083),
                      "cartpole_random": (379.167, 265.583), "xor_bo": (1.000, 0.880),
                      "xor_grid": (1.000, 0.806), "xor_random": (0.992, 0.750)},
    "5_repetitions": {"cartpole_bo": (445.533, 395.700), "cartpole_grid": (308.600, 248.833),
                      "cartpole_random": (362.533, 294.700), "xor_bo": (1.000, 0.903),
                      "xor_grid": (0.950, 0.808), "xor_random": (0.871, 0.871)},
}


@pytest.mark.parametrize("check", TABLE_20_6)
def test_table_20_6(check):
    for name, (best, median) in TABLE_20_6[check].items():
        scores = [float(r["score"]) for r in read(SAVED / f"table_20_6/{check}/{name}.csv")]
        assert max(scores) == pytest.approx(best, abs=0.00051), name
        assert statistics.median(scores) == pytest.approx(median, abs=0.00051), name


def test_table_20_8():
    for name, expected in {"bo": (0.250, -2.579, -1.050), "grid": (-0.350, -1.496, -1.600)}.items():
        scores = [float(r["score"]) for r in read(SAVED / f"table_20_8/warehouse_{name}.csv")]
        assert len(scores) == 20
        actual = (max(scores), statistics.mean(scores), statistics.median(scores))
        assert actual == pytest.approx(expected, abs=0.00051), name
