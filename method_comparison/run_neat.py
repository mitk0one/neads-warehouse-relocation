"""Train NEAT on one warehouse, or replay the saved solution of 2024 with --replay."""
import argparse
import csv
import random
from pathlib import Path

import neat
import numpy as np

from method_comparison.levels import LEVELS, encode, make_level, play
from warehouse_env.renderer import record_actions, save_animation
from warehouse_neads.network_io import load_network, save_network

ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "original_results/table_20_5"


def load_config(path):
    return neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                       neat.DefaultSpeciesSet, neat.DefaultStagnation, str(path))


def play_network(genome, config, env):
    """Test a network. Return the actions, the total reward and whether the task is solved."""
    if not config.genome_config.feed_forward:
        network = neat.nn.RecurrentNetwork.create(genome, config)
        return play(env, lambda e: np.argmax(network.activate(encode(e).tolist())))

    # Without feedback connections the same state always gives the same action. When a state
    # repeats, the rest of the episode repeats too, so it is filled in without simulation.
    network = neat.nn.FeedForwardNetwork.create(genome, config)
    env.reset()
    first_step, actions, rewards, done = {}, [], [], False
    while not done:
        state = tuple(encode(env).tolist())
        if state in first_step:
            period = len(actions) - first_step[state]
            while len(actions) < env.max_steps:
                actions.append(actions[-period])
                rewards.append(rewards[-period])
            return actions, sum(rewards), False
        first_step[state] = len(actions)
        action = int(np.argmax(network.activate(state)))
        _, reward, done, _ = env.step(action)
        actions.append(action)
        rewards.append(reward)
    return actions, sum(rewards), env.all_loads_on_target()


class GenerationTable(neat.reporting.BaseReporter):
    def __init__(self, path):
        self.path, self.generation = path, 0
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["generation", "best_reward", "mean_reward", "species"])

    def start_generation(self, generation):
        self.generation = generation

    def post_evaluate(self, config, population, species, best_genome):
        mean = float(np.mean([g.fitness for g in population.values()]))
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([self.generation, round(best_genome.fitness, 4), round(mean, 4),
                                    len(species.species)])
        print(f"Generation {self.generation}: best {best_genome.fitness:.2f}, mean {mean:.2f}", flush=True)


def train(config, env, generations, seed, output):
    random.seed(seed)
    np.random.seed(seed)
    output.mkdir(parents=True, exist_ok=True)

    def fitness(genomes, cfg):
        for _, genome in genomes:
            genome.fitness = play_network(genome, cfg, env)[1]

    population = neat.Population(config)
    population.add_reporter(GenerationTable(output / "generations.csv"))
    winner = population.run(fitness, generations)
    save_network(winner, output / "winner.pkl")
    return winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="replay the saved solution of 2024")
    parser.add_argument("--config", default=ROOT / "method_comparison/configs/neat_solving_run.ini")
    parser.add_argument("--layout", choices=LEVELS, default="neat_layout")
    parser.add_argument("--generations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "results/neat")
    args = parser.parse_args()

    config, env = load_config(args.config), make_level(args.layout)
    if args.replay:
        winner = load_network(SAVED / "neat_winner.pkl")
    else:
        winner = train(config, env, args.generations, args.seed, args.output)
    actions, reward, solved = play_network(winner, config, env)
    env.reset()
    save_animation(record_actions(env, actions[:60]), args.output / "neat_solution.gif")
    print(f"Solved: {'yes' if solved else 'no'}, steps: {len(actions)}, reward: {reward:.2f}")
    if solved:
        print("Actions:", *actions)
    print(f"Files saved in: {args.output}")


if __name__ == "__main__":
    main()
