# neat_custom/checkpoint.py
"""Uses `pickle` to save and restore populations (and other aspects of the simulation state)."""

import gzip
import pickle
import random
import time
from pathlib import Path

from neat_custom.population import Population
from neat_custom.reporting import BaseReporter


class Checkpointer(BaseReporter):
    """
    A reporter class that performs checkpointing using `pickle`
    to save and restore populations (and other aspects of the simulation state).
    """

    def __init__(self, generation_interval=100, time_interval_seconds=None,
                 filename_prefix='neat_custom-checkpoint-', debug=False):
        """
        Saves at end of generation every generation_interval gens and/or time_interval_seconds (optional).

        IMPORTANT:
          - time_interval_seconds default is None to avoid accidental "save every gen"
            when gens are long.
          - checkpoint filenames are unpadded: <prefix><generation>  (e.g. ...-9, ...-10)
        """
        self.generation_interval = generation_interval
        self.time_interval_seconds = time_interval_seconds
        self.filename_prefix = filename_prefix
        self.debug = debug

        self.current_generation = None
        self.last_generation_checkpoint = -1
        self.last_time_checkpoint = time.time()

        if self.debug:
            print("[DEBUG] CustomCheckpointer initialized")

    def start_generation(self, generation):
        self.current_generation = generation

    def end_generation(self, config, population, species_set):
        checkpoint_due = False

        if self.time_interval_seconds is not None:
            dt = time.time() - self.last_time_checkpoint
            if dt >= float(self.time_interval_seconds):
                checkpoint_due = True

        if (not checkpoint_due) and (self.generation_interval is not None):
            dg = self.current_generation - self.last_generation_checkpoint
            if dg >= int(self.generation_interval):
                checkpoint_due = True

        if checkpoint_due:
            self.save_checkpoint(config, population, species_set, self.current_generation)
            self.last_generation_checkpoint = self.current_generation
            self.last_time_checkpoint = time.time()

        if self.debug:
            print(f"[DEBUG] End of generation {self.current_generation} (interval={self.generation_interval})")

    def save_checkpoint(self, config, population, species_set, generation):
        """Save the current simulation state."""
        base = f"{self.filename_prefix}{int(generation)}"  # <-- unpadded
        filename = self._next_available_filename(base)

        print(f"Saving checkpoint to {filename}")

        with gzip.open(filename, "wb", compresslevel=5) as f:
            data = (generation, config, population, species_set, random.getstate())
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def _next_available_filename(base: str) -> str:
        """
        Prevent overwriting. If <base> exists, use <base>__dup1, __dup2, ...
        """
        p = Path(base)
        if not p.exists():
            return str(p)

        i = 1
        while True:
            cand = Path(f"{base}__dup{i}")
            if not cand.exists():
                return str(cand)
            i += 1

    @staticmethod
    def restore_checkpoint(filename):
        """Resumes the simulation from a saved point."""
        with gzip.open(filename, "rb") as f:
            generation, config, population, species_set, rndstate = pickle.load(f)
            random.setstate(rndstate)
            return Population(config, (population, species_set, generation))
