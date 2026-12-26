"""Bayesian optimization, grid search and random search for the hyperparameters of NEADS.

Needs the packages in requirements-tuning.txt.
"""
import argparse
import csv
import json
import os
import random
import time
from itertools import islice, product
from pathlib import Path

import gymnasium as gym
import numpy as np
from skopt import gp_minimize
from skopt.space import Space

import neat_custom as neat
from hyperparameter_search import spaces
from neat_custom.parallel import ParallelEvaluator
from warehouse_neads.evaluation import Evaluator
from warehouse_neads.network_io import load_neads_config
from warehouse_neads.settings import load_settings

ROOT = Path(__file__).resolve().parents[1]
FAILED = -1e9


def xor_fitness(genome, config):
    network = neat.nn.FeedForwardNetwork.create(genome, config)
    cases = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]
    return 1.0 - float(np.mean([(np.clip(network.activate(x)[0], 0, 1) - y) ** 2 for x, y in cases]))


class CartPoleFitness:
    """Mean reward of three episodes with at most 500 steps."""

    def __init__(self):
        self.env = gym.make("CartPole-v1")

    def __call__(self, genome, config):
        network = neat.nn.FeedForwardNetwork.create(genome, config)
        total = 0.0
        for _ in range(3):
            state, _ = self.env.reset(seed=random.randrange(2**31))
            done = False
            while not done:
                action = int(network.activate(state.tolist())[0] > 0)
                state, reward, terminated, truncated, _ = self.env.step(action)
                total += reward
                done = terminated or truncated
        return total / 3


# task: (configuration, search space, grid, default generations)
TASKS = {
    "xor": ("neads_xor.ini", spaces.xor_space, spaces.GRID_XOR, 20),
    "cartpole": ("neads_cartpole.ini", spaces.cartpole_space, spaces.GRID_CARTPOLE, 100),
    "warehouse": ("neads_table_20_11.ini", spaces.warehouse_space, spaces.GRID_WAREHOUSE, 50),
}


def apply_parameters(config, parameters):
    """Write one combination of hyperparameters into a NEADS configuration."""
    sections = [config, config.genome_config, config.species_set_config,
                config.stagnation_config, config.reproduction_config]
    for name, value in parameters.items():
        name = "local_elitism" if name == "elitism" else name
        for section in sections:
            if hasattr(section, name):
                setattr(section, name, value)
                break
        else:
            raise KeyError(f"Unknown hyperparameter: {name}")
    genome = config.genome_config
    genome.activation_options = sorted({"relu", "tanh", "sigmoid", genome.activation_default})
    config.reset_on_extinction = True


def evaluate_combination(task, parameters, generations, seeds, workers):
    """Train one model per seed and return the mean best score and the mean time."""
    scores, times = [], []
    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        config = load_neads_config(ROOT / "configs" / TASKS[task][0])
        apply_parameters(config, parameters)
        population = neat.Population(config)
        started, pool = time.time(), None
        if task == "warehouse":
            pool = ParallelEvaluator(workers, Evaluator(load_settings(ROOT / "configs/warehouse_task.ini")))
            fitness = pool.evaluate
        else:
            score = xor_fitness if task == "xor" else CartPoleFitness()

            def fitness(genomes, cfg):
                for _, genome in genomes:
                    genome.fitness = score(genome, cfg)
        try:
            scores.append(float(population.run(fitness, generations).fitness))
        except neat.CompleteExtinctionException:
            scores.append(FAILED)
        finally:
            if pool:
                pool.close()
        times.append(time.time() - started)
    return float(np.mean(scores)), float(np.mean(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--method", choices=["bayes", "grid", "random"], default="bayes")
    parser.add_argument("--budget", type=int, default=40, help="number of combinations")
    parser.add_argument("--initial", type=int, default=10, help="random combinations before the Bayesian model")
    parser.add_argument("--generations", type=int)
    parser.add_argument("--seeds", default="0", help="for example 0,1,2")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--output", type=Path, default=ROOT / "results/hyperparameters")
    args = parser.parse_args()

    _, make_space, grid, default_generations = TASKS[args.task]
    generations = args.generations or default_generations
    seeds = [int(x) for x in args.seeds.split(",")]
    space = Space(make_space())
    names = [d.name for d in space.dimensions]
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{args.task}_{args.method}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    scores = []

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "method", "score", "mean_time", "params"])

        def test(values):
            parameters = {n: v.item() if hasattr(v, "item") else v for n, v in zip(names, values)}
            score, seconds = evaluate_combination(args.task, parameters, generations, seeds, args.workers)
            scores.append(score)
            writer.writerow([args.task, args.method, score, round(seconds, 3), json.dumps(parameters)])
            f.flush()
            print(f"Combination {len(scores)} of {args.budget}: score {score:.3f}, {seconds:.1f} s", flush=True)
            return -score

        if args.method == "bayes":
            gp_minimize(test, space.dimensions, acq_func="EI", n_calls=args.budget,
                        n_initial_points=min(args.initial, args.budget), noise="gaussian", random_state=0)
        elif args.method == "random":
            for values in space.rvs(args.budget, random_state=0):
                test(values)
        else:
            for values in islice(product(*(grid[n] for n in names)), args.budget):
                test(values)

    print(f"Best: {max(scores):.3f}, mean: {np.mean(scores):.3f}, median: {np.median(scores):.3f}")
    print(f"File saved: {path}")


if __name__ == "__main__":
    main()
