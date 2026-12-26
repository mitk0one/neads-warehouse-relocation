# neat_custom/population.py
"""Implements the core evolution algorithm."""

import copy

from neat_custom.local_optimization import LocalOptimizationRuntimeState, optimize_population_once
from neat_custom.math_util import mean
from neat_custom.reporting import ReporterSet


class CompleteExtinctionException(Exception):
    pass


class Population(object):
    """
    This class implements the core evolution algorithm:
        1. Evaluate fitness of all genomes.
        2. Check to see if the termination criterion is satisfied; exit if it is.
        3. Generate the next generation from the current population.
        4. Partition the new generation into species based on genetic similarity.
        5. Go to 1.
    """

    def __init__(self, config, initial_state=None):
        self.reporters = ReporterSet()
        self.config = config
        self.reporters.config = config
        stagnation = config.stagnation_type(config.stagnation_config, self.reporters)
        self.reproduction = config.reproduction_type(config.reproduction_config,
                                                     self.reporters,
                                                     stagnation)
        if config.fitness_criterion == 'max':
            self.fitness_criterion = max
        elif config.fitness_criterion == 'min':
            self.fitness_criterion = min
        elif config.fitness_criterion == 'mean':
            self.fitness_criterion = mean
        elif not config.no_fitness_termination:
            raise RuntimeError(
                "Unexpected fitness_criterion: {0!r}".format(config.fitness_criterion))

        if initial_state is None:
            # Create a population from scratch, then partition into species.
            self.population = {}
            for _i in range(config.pop_size):
                key = next(self.reproduction.genome_indexer)
                genome = config.genome_type(key)
                genome.configure_new(config.genome_config)
                self.population[key] = genome

            self.species = config.species_set_type(config.species_set_config, self.reporters)
            self.generation = 0
            self.species.speciate(config, self.population, self.generation)
        else:
            self.population, self.species, self.generation = initial_state

        # Best genome ever seen (reference to an in-population object).
        self.best_genome = None

        # NEW: frozen snapshot of the best genome at the moment it became best-ever.
        # This prevents "winner drift" if any code accidentally mutates the referenced object later.
        self.best_genome_snapshot = None
        self.best_genome_snapshot_generation = None

        self.local_optimization_state = LocalOptimizationRuntimeState()
        self.local_optimization_history = []

    def add_reporter(self, reporter):
        self.reporters.add(reporter)

    def remove_reporter(self, reporter):
        self.reporters.remove(reporter)

    def run(self, fitness_function, n=None):
        """
        Runs NEAT's genetic algorithm for at most n generations.  If n
        is None, run until solution is found or extinction occurs.

        The user-provided fitness_function must take only two arguments:
            1. The population as a list of (genome id, genome) tuples.
            2. The current configuration object.

        The return value of the fitness function is ignored, but it must assign
        a Python float to the `fitness` member of each genome.

        The fitness function is free to maintain external state, perform
        evaluations in parallel, etc.

        It is assumed that fitness_function does not modify the list of genomes,
        the genomes themselves (apart from updating the fitness member),
        or the configuration object.
        """

        if self.config.no_fitness_termination and (n is None):
            raise RuntimeError("Cannot have no generational limit with no fitness termination")

        k = 0
        while n is None or k < n:
            k += 1

            self.reporters.start_generation(self.generation)

            # Evaluate all genomes using the user-provided function.
            fitness_function(list(self.population.items()), self.config)

            self.local_optimization_state.update_from_population(self.population, self.config.genome_config)
            local_optimization_events = optimize_population_once(
                self.config,
                self.population,
                self.species,
                self.generation,
                fitness_function,
                self.local_optimization_state,
                reporters=self.reporters,
            )
            if local_optimization_events:
                self.local_optimization_history.extend(local_optimization_events)

            # Gather and report statistics.
            best = None
            for g in self.population.values():
                if g.fitness is None:
                    raise RuntimeError("Fitness not assigned to genome {}".format(g.key))

                if best is None or g.fitness > best.fitness:
                    best = g

            # Optional domain hook: after any local optimization has committed
            # updates and the final generation-best genome is known, allow the
            # experiment runner to refresh generation-best artifacts (for
            # example Sokoban replay traces/renders) without changing evolution
            # state. This keeps PSO particle evaluations replay-suppressed while
            # preserving one trace for the actual best genome of each generation.
            try:
                generation_best_artifact_fn = getattr(
                    fitness_function,
                    'generation_best_artifact_function',
                    None,
                )
                if generation_best_artifact_fn is not None:
                    generation_best_artifact_fn(best, self.config, self.generation)
            except Exception as e:
                try:
                    self.reporters.warning(
                        f"[Artifacts] generation-best artifact refresh failed at "
                        f"gen {self.generation}: {type(e).__name__}: {e}"
                    )
                except Exception:
                    pass

            self.reporters.post_evaluate(self.config, self.population, self.species, best)

            # Track the best genome ever seen.
            if self.best_genome is None or best.fitness > self.best_genome.fitness:
                self.best_genome = best

                # NEW: freeze a snapshot at the moment this genome becomes best-ever.
                try:
                    snap = copy.deepcopy(best)
                except Exception:
                    # fallback: if deepcopy fails for some reason, at least keep reference
                    snap = best
                self.best_genome_snapshot = snap
                self.best_genome_snapshot_generation = int(self.generation)

                # optional info line (safe; doesn't affect logic)
                try:
                    gid = getattr(best, "key", None)
                    hof_id = getattr(best, "hof_id", None)
                    self.reporters.info(
                        f"[BEST-EVER] Updated at gen {self.generation}: fitness={best.fitness:.6f}, "
                        f"id={gid}, hof_id={hof_id}"
                    )
                except Exception:
                    pass

            if not self.config.no_fitness_termination:
                # End if the fitness threshold is reached.
                fv = self.fitness_criterion(g.fitness for g in self.population.values())
                if fv >= self.config.fitness_threshold:
                    self.reporters.found_solution(self.config, self.generation, best)
                    break

            # Create the next generation from the current generation.
            self.population = self.reproduction.reproduce(self.config, self.species,
                                                         self.config.pop_size, self.generation)

            # Check for complete extinction.
            if not self.species.species:
                self.reporters.complete_extinction()

                # If requested by the user, create a completely new population,
                # otherwise raise an exception.
                if self.config.reset_on_extinction:
                    self.population = self.reproduction.create_new(self.config.genome_type,
                                                                  self.config.genome_config,
                                                                  self.config.pop_size)
                else:
                    raise CompleteExtinctionException()

            # Divide the new population into species.
            self.species.speciate(self.config, self.population, self.generation)

            # Optional diagnostic: after re-speciation, show which species received
            # preserved HOF/global-elite genomes. This does not affect evolution.
            try:
                self.reproduction.report_elite_species_trace(self.species, self.generation)
            except AttributeError:
                pass

            self.reporters.end_generation(self.config, self.population, self.species)

            self.generation += 1

        if self.config.no_fitness_termination:
            # NOTE: keep the behavior (report "found_solution") the same, but pass best-ever.
            self.reporters.found_solution(self.config, self.generation, self.best_genome)

        # Return the frozen snapshot if available (prevents winner drift).
        return self.best_genome_snapshot if self.best_genome_snapshot is not None else self.best_genome
