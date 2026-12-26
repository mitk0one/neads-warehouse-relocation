"""Loading of configurations and saving of networks."""
from __future__ import annotations

import pickle
from pathlib import Path

import neat_custom as neat


def load_neads_config(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    return neat.Config(
        neat.DefaultGenome, neat.DefaultReproduction,
        neat.DefaultSpeciesSet, neat.DefaultStagnation, str(path),
    )


def save_network(genome, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(genome, f)


def load_network(path):
    """Read a saved network. Pickle files must come only from a trusted source."""
    with open(path, "rb") as f:
        return pickle.load(f)
