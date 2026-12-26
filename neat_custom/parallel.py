"""Parallel evaluation of genomes in worker subprocesses."""

from __future__ import annotations

from multiprocessing import Pool


class ParallelEvaluator(object):
    def __init__(self, num_workers, eval_function, timeout=None, maxtasksperchild=None):
        """
        ``eval_function`` should take two arguments, ``(genome, config)``, and
        return a single float fitness value.
        """
        if num_workers < 1:
            raise ValueError("num_workers must be at least 1")

        self.eval_function = eval_function
        self.timeout = timeout
        self.requested_num_workers = int(num_workers)
        self.num_workers = int(num_workers)
        self.maxtasksperchild = maxtasksperchild
        self.pool = None
        self._closed = False
        self._ensure_pool()

    def _ensure_pool(self):
        if self.pool is None and not self._closed:
            self.pool = Pool(
                processes=self.num_workers,
                maxtasksperchild=self.maxtasksperchild,
            )

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.pool is None:
            return
        try:
            self.pool.close()
            self.pool.join()
        finally:
            self.pool = None

    def terminate(self):
        if self.pool is None:
            self._closed = True
            return
        try:
            self.pool.terminate()
            self.pool.join()
        finally:
            self.pool = None
            self._closed = True

    def __enter__(self):
        self._ensure_pool()
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self.terminate()
        return False

    def __del__(self):  # pragma: no cover - best effort cleanup only
        try:
            self.terminate()
        except Exception:
            pass

    def evaluate(self, genomes, config):
        self._ensure_pool()
        jobs = []
        for ignored_genome_id, genome in genomes:
            jobs.append(self.pool.apply_async(self.eval_function, (genome, config)))

        for job, (ignored_genome_id, genome) in zip(jobs, genomes):
            genome.fitness = job.get(timeout=self.timeout)
