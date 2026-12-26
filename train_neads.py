"""Train NEADS on the warehouse task.

Saved files: one table row per generation, the best network, the last checkpoint and,
at the end, the test of the best network on all layouts.
"""
import argparse
import csv
import os
import random
import time
from pathlib import Path

import numpy as np

import neat_custom as neat
from neat_custom.parallel import ParallelEvaluator
from replay_neads import replay
from warehouse_neads.evaluation import Evaluator, group_score, play_all
from warehouse_neads.network_io import load_neads_config, load_network, save_network
from warehouse_neads.settings import load_settings

ROOT = Path(__file__).resolve().parent
COLUMNS = ["generation", "stage", "difficulty", "best_score", "mean_score", "solved_layouts",
           "layouts", "nodes", "active_connections", "species", "seconds"]


class Curriculum:
    """Evaluates every generation and moves to the next group of layouts when it is solved."""

    def __init__(self, settings, workers):
        self.settings = settings
        self.next_context = None
        self.evaluator = Evaluator(settings)
        self.workers = workers
        self.pool = ParallelEvaluator(workers, self.evaluator) if workers > 1 else None

    def evaluate(self, genomes, config):
        if self.pool:
            self.pool.evaluate(genomes, config)
        else:
            for _, genome in genomes:
                genome.fitness = self.evaluator(genome, config)

    def __call__(self, genomes, config):
        s = self.settings
        if self.next_context:
            s.stage, s.difficulty = self.next_context
            self.next_context = None
            print(f"Next group of layouts: {s.stage}, {s.difficulty}")
        self.evaluate(genomes, config)
        best = max((g for _, g in genomes), key=lambda g: g.fitness)
        solved = all(e.solved for e in play_all(best, config, s))
        if solved or best.fitness >= s.score_thresholds[s.difficulty]:
            contexts = s.contexts()
            position = contexts.index((s.stage, s.difficulty)) + 1
            if position < len(contexts):
                self.next_context = contexts[position]

    def local_optimization_fitness_function(self, genomes, config):
        """Used by the particle swarm optimization; it does not change the group."""
        self.evaluate(genomes, config)

    def close(self):
        if self.pool:
            self.pool.close()


class RunRecorder(neat.reporting.BaseReporter):
    """Writes the small set of files that describe a run."""

    def __init__(self, output: Path, settings, checkpoint_every: int):
        self.output, self.settings, self.every = output, settings, checkpoint_every
        self.generation, self.started = 0, time.time()
        self.best = None
        self.best_context = None
        self.table = output / "generations.csv"
        if not self.table.exists():
            with open(self.table, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(COLUMNS)

    def start_generation(self, generation):
        self.generation, self.started = generation, time.time()

    def post_evaluate(self, config, population, species, best_genome):
        s = self.settings
        episodes = play_all(best_genome, config, s)
        score = group_score(episodes, s)
        context = (s.stage, s.difficulty)
        if self.best_context != context or self.best is None or score > self.best:
            self.best, self.best_context = score, context
            save_network(best_genome, self.output / "best_network.pkl")
        fitness = [g.fitness for g in population.values() if g.fitness is not None]
        row = [self.generation, *context, round(score, 6), round(float(np.mean(fitness)), 6),
               sum(e.solved for e in episodes), len(episodes), len(best_genome.nodes),
               sum(c.enabled for c in best_genome.connections.values()), len(species.species),
               round(time.time() - self.started, 1)]
        with open(self.table, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
        print(f"Generation {row[0]}: best {score:.3f}, mean {row[4]:.3f}, "
              f"solved {row[5]}/{row[6]}, {row[10]} s", flush=True)

    def end_generation(self, config, population, species_set):
        if (self.generation + 1) % self.every == 0:
            self.save_checkpoint(config, population, species_set)

    def save_checkpoint(self, config, population, species_set):
        """Keep only the last checkpoint."""
        old = list(self.output.glob("checkpoint-*"))
        prefix = str(self.output / "checkpoint-")
        neat.Checkpointer(filename_prefix=prefix).save_checkpoint(
            config, population, species_set, self.generation)
        for path in old:
            if path.name != f"checkpoint-{self.generation}":
                path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ROOT / "configs/neads_table_20_11.ini")
    parser.add_argument("--task", default=ROOT / "configs/warehouse_task.ini")
    parser.add_argument("--generations", type=int, default=1236)
    parser.add_argument("--population", type=int, help="default: the value in the configuration")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--output", type=Path, default=ROOT / "results/train_neads")
    args = parser.parse_args()

    if (args.output / "generations.csv").exists():
        parser.error(f"{args.output} already holds a run. Choose another folder with --output.")
    args.output.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    settings = load_settings(args.task)
    config = load_neads_config(args.config)
    if args.population:
        config.pop_size = args.population

    population = neat.Population(config)
    recorder = RunRecorder(args.output, settings, args.checkpoint_every)
    population.add_reporter(recorder)
    curriculum = Curriculum(settings, args.workers)
    try:
        population.run(curriculum, args.generations)
    except KeyboardInterrupt:
        print("Stopped by the user. The best network so far is tested below.")
    finally:
        curriculum.close()

    settings.stage, settings.difficulty = recorder.best_context
    replay(load_network(args.output / "best_network.pkl"), config, settings, args.output / "best_network_test")
    print(f"Files saved in: {args.output}")


if __name__ == "__main__":
    main()
