"""Tabular Q-learning on one warehouse (settings of Section 20.5.1)."""
import argparse
import csv
import random
from pathlib import Path

import numpy as np

from method_comparison.levels import LEVELS, encode, make_level, play
from warehouse_env.renderer import record_actions, save_animation

ROOT = Path(__file__).resolve().parents[1]


def train(env, episodes=1000, alpha=0.1, gamma=0.99, epsilon=0.1, seed=42):
    """Return the table of action values and one (episode, reward, steps, solved) row per episode."""
    rng = random.Random(seed)
    table, rows = {}, []
    n = env.action_space.n
    values = lambda key: table.setdefault(key, np.zeros(n))  # noqa: E731
    for episode in range(1, episodes + 1):
        env.reset()
        key, done, total = encode(env).tobytes(), False, 0.0
        while not done:
            if rng.random() < epsilon or key not in table:
                action = rng.randrange(n)
            else:
                action = int(np.argmax(table[key]))
            _, reward, done, _ = env.step(action)
            following = encode(env).tobytes()
            target = reward + gamma * np.max(values(following))
            values(key)[action] += alpha * (target - values(key)[action])
            key, total = following, total + reward
        rows.append([episode, round(total, 4), env.num_env_steps, int(env.all_loads_on_target())])
    return table, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=LEVELS, default="q_learning_layout")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "results/q_learning")
    args = parser.parse_args()

    env = make_level(args.layout)
    table, rows = train(env, args.episodes, seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.output / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["episode", "reward", "steps", "solved"], *rows])

    default = np.zeros(env.action_space.n)
    actions, reward, solved = play(env, lambda e: np.argmax(table.get(encode(e).tobytes(), default)))
    env.reset()
    save_animation(record_actions(env, actions[:60]), args.output / "q_learning_solution.gif")
    print(f"Solved training episodes: {sum(r[3] for r in rows)} of {args.episodes}")
    print(f"Learned solution: {'yes' if solved else 'no'}, steps: {len(actions)}, reward: {reward:.2f}")
    print(f"Files saved in: {args.output}")


if __name__ == "__main__":
    main()
