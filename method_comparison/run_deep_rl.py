"""DQN and PPO on one warehouse. Needs the packages in requirements-rl.txt."""
import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN, PPO

from method_comparison.levels import LEVELS, make_level, play
from warehouse_env.renderer import record_actions, save_animation

ROOT = Path(__file__).resolve().parents[1]
CELL = 16  # 112 x 112 image, the size used in the original experiments


class WarehouseGym(gym.Env):
    """Connects the warehouse to stable-baselines3. The observation is an image."""

    def __init__(self, layout, shaped_reward):
        self.env, self.shaped = make_level(layout), shaped_reward
        rows, cols = self.env.dim_room
        self.observation_space = gym.spaces.Box(0, 255, (rows * CELL, cols * CELL, 3), np.uint8)
        self.action_space = gym.spaces.Discrete(self.env.action_space.n)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.env.reset()
        return self.env.render(cell_size=CELL), {}

    def step(self, action):
        _, reward, done, info = self.env.step(int(action))
        solved = self.env.all_loads_on_target()
        if self.shaped:
            reward += -0.01 + (10.0 if solved else 0.0)
        return self.env.render(cell_size=CELL), reward, solved, done and not solved, info


# Settings of the original notebooks. Values that are not listed are the library defaults.
METHODS = {
    "dqn": (DQN, "MlpPolicy", True, dict(
        learning_rate=1e-3, buffer_size=50000, learning_starts=1000, batch_size=32, tau=0.1,
        gamma=0.99, train_freq=4, gradient_steps=1, target_update_interval=500,
        exploration_fraction=0.1, exploration_final_eps=0.02, max_grad_norm=10)),
    "ppo": (PPO, "MlpPolicy", False, {}),
    "ppo_tuned": (PPO, "MlpPolicy", True, dict(
        learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10, gamma=0.99,
        gae_lambda=0.95, clip_range=0.2, ent_coef=0.01)),
    "ppo_cnn": (PPO, "CnnPolicy", False, {}),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--layout", choices=LEVELS, default="q_learning_layout")
    parser.add_argument("--timesteps", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or ROOT / "results" / args.method

    algorithm, policy, shaped, options = METHODS[args.method]
    model = algorithm(policy, WarehouseGym(args.layout, shaped), seed=args.seed, verbose=1, **options)
    model.learn(total_timesteps=args.timesteps)

    env = make_level(args.layout)
    actions, reward, solved = play(
        env, lambda e: model.predict(e.render(cell_size=CELL), deterministic=True)[0])
    env.reset()
    save_animation(record_actions(env, actions[:60]), output / f"{args.method}_test.gif")
    print(f"{args.method}: solved: {'yes' if solved else 'no'}, steps: {len(actions)}, reward: {reward:.2f}")
    print(f"Files saved in: {output}")


if __name__ == "__main__":
    main()
