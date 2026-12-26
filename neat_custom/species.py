"""Divides the population into species based on genomic distances."""
import sys
from itertools import count

from neat_custom.config import ConfigParameter, DefaultClassConfig
from neat_custom.math_util import mean, stdev
from neat_custom.species_metrics import ensure_species_runtime_state


class Species(object):
    def __init__(self, key, generation):
        self.key = key
        self.created = generation

        # Backward-compatible field used by some NEAT codebases.
        # Our updated stagnation code also maintains last_improved_gen.
        self.last_improved = generation
        self.last_improved_gen = generation

        self.representative = None
        self.members = {}
        self.fitness = None
        self.adjusted_fitness = None

        # Fitness history for rejuvenation baseline modes (rolling_mean / ema).
        self.fitness_history = []

        # Best fitness ever (per species) for tracking.
        self.best_fitness = -sys.float_info.max

        # EMA state for baseline_mode="ema"
        self.fitness_ema = None

        # Rejuvenation window state (used by stagnation + reproduction)
        self.rejuvenation_active = False
        self.rejuvenation_start_gen = None
        self.rejuvenation_until = None
        self.rejuvenation_baseline = None
        self.rejuvenation_baseline_mode = None
        self.rejuvenation_cooldown_until = None

    def __setstate__(self, state):
        """
        Backfill new attributes for older checkpoints that were pickled
        before these fields existed.
        """
        self.__dict__.update(state)

        ensure_species_runtime_state(self, getattr(self, 'created', 0))

    def update(self, representative, members):
        self.representative = representative
        self.members = members

    def get_fitnesses(self):
        return [m.fitness for m in self.members.values()]


class GenomeDistanceCache(object):
    def __init__(self, config):
        self.distances = {}
        self.config = config
        self.hits = 0
        self.misses = 0

    def __call__(self, genome0, genome1):
        g0 = genome0.key
        g1 = genome1.key
        d = self.distances.get((g0, g1))
        if d is None:
            d = genome0.distance(genome1, self.config)
            self.distances[(g0, g1)] = d
            self.distances[(g1, g0)] = d
            self.misses += 1
        else:
            self.hits += 1
        return d


class DefaultSpeciesSet(DefaultClassConfig):
    """Encapsulates the default speciation scheme."""

    def __init__(self, config, reporters):
        # pylint: disable=super-init-not-called
        self.species_set_config = config
        self.reporters = reporters
        self.indexer = count(1)
        self.species = {}
        self.genome_to_species = {}

    @classmethod
    def parse_config(cls, param_dict):
        return DefaultClassConfig(param_dict,
                                  [ConfigParameter('compatibility_threshold', float)])

    def speciate(self, config, population, generation):
        """
        Place genomes into species by genetic similarity.

        Assumes the current representatives are from the OLD generation.
        After speciation, representatives are replaced with representatives from NEW generation.
        """
        assert isinstance(population, dict)

        compatibility_threshold = self.species_set_config.compatibility_threshold

        # Guard: empty population
        if not population:
            self.species = {}
            self.genome_to_species = {}
            return

        # Find the best representatives for each existing species.
        unspeciated = set(population)
        distances = GenomeDistanceCache(config.genome_config)
        new_representatives = {}
        new_members = {}

        # We may need to drop species that have no representative (can happen after resets/extinctions).
        # Also guard against having more species than genomes.
        for sid, s in list(self.species.items()):
            if not unspeciated:
                break  # no genomes left to assign as representatives

            if s.representative is None:
                # Drop species with invalid representative.
                del self.species[sid]
                continue

            candidates = []
            for gid in unspeciated:
                g = population[gid]
                d = distances(s.representative, g)
                candidates.append((d, g))

            if not candidates:
                # Nothing left to represent this species.
                del self.species[sid]
                continue

            ignored_rdist, new_rep = min(candidates, key=lambda x: x[0])
            new_rid = new_rep.key
            new_representatives[sid] = new_rid
            new_members[sid] = [new_rid]
            unspeciated.remove(new_rid)

        # Partition remaining population into species based on genetic similarity.
        while unspeciated:
            gid = unspeciated.pop()
            g = population[gid]

            candidates = []
            for sid, rid in new_representatives.items():
                rep = population[rid]
                d = distances(rep, g)
                if d < compatibility_threshold:
                    candidates.append((d, sid))

            if candidates:
                ignored_sdist, sid = min(candidates, key=lambda x: x[0])
                new_members[sid].append(gid)
            else:
                # No species is similar enough, create a new species using this genome as rep.
                sid = next(self.indexer)
                new_representatives[sid] = gid
                new_members[sid] = [gid]

        # Update species collection based on new speciation.
        self.genome_to_species = {}

        # Remove species that didn't get any new representative this generation.
        keep_sids = set(new_representatives.keys())
        for sid in list(self.species.keys()):
            if sid not in keep_sids:
                del self.species[sid]

        for sid, rid in new_representatives.items():
            s = self.species.get(sid)
            if s is None:
                s = Species(sid, generation)
                self.species[sid] = s

            members = new_members[sid]
            for gid in members:
                self.genome_to_species[gid] = sid

            member_dict = {gid: population[gid] for gid in members}
            s.update(population[rid], member_dict)

        # Mean and std genetic distance info report
        if len(population) > 1 and distances.distances:
            gdmean = mean(distances.distances.values())
            gdstdev = stdev(distances.distances.values())
            self.reporters.info(
                'Mean genetic distance {0:.3f}, standard deviation {1:.3f}'.format(gdmean, gdstdev))

    def get_species_id(self, individual_id):
        # Fast path
        if individual_id in self.genome_to_species:
            return self.genome_to_species[individual_id]

        # Fallback: search live species membership (robust to mapping drift)
        for sid, s in getattr(self, "species", {}).items():
            members = getattr(s, "members", None)
            if members and individual_id in members:
                # repair mapping for future calls
                self.genome_to_species[individual_id] = sid
                return sid

        # Still not found: provide a better error
        raise KeyError(
            f"{individual_id} not found in genome_to_species and not present in any species.members "
            f"(population/speciation bookkeeping out of sync)."
        )


    def get_species(self, individual_id):
        sid = self.genome_to_species[individual_id]
        return self.species[sid]
