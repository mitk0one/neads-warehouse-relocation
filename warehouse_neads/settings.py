"""Settings of the warehouse task, read from an INI file."""
from __future__ import annotations

import configparser
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class TaskSettings:
    # Layouts: {stage: (environment, {difficulty: [seeds]})}
    stages: Dict[str, Tuple[str, Dict[str, List[int]]]] = field(default_factory=dict)
    stage: str = "warehouse-7x7-2"
    difficulty: str = "easy"

    score_thresholds: Dict[str, float] = field(default_factory=dict)

    timesteps_per_episode: int = 100
    min_reward: float = -10.0
    level_success_bonus: float = 50.0
    stage_success_bonus: float = 1000.0

    # Rewards and penalties
    alive_reward: float = 0.001
    push_reward: float = 0.10
    no_move_penalty: float = -0.5
    pen_deadlock_corner: float = -3.0
    pen_deadlock_dead_square: float = -2.0
    pen_deadlock_no_pushes: float = -1.0

    # Loop detection
    loop_ab_repeats: int = 3
    loop_aaaaa_len: int = 5
    loop_penalty: float = -1.5
    loop_complex_penalty: float = -2.0
    loop_abcd_len: int = 8
    loop_abcd_repeats: int = 3
    loop_rev5_repeats: int = 3
    periodic_max_chunk_len: int = 10
    periodic_repeats: int = 3

    # No progress
    stall_fraction: float = 0.40
    stall_penalty: float = -2.0

    @property
    def environment(self) -> str:
        return self.stages[self.stage][0]

    @property
    def seeds(self) -> List[int]:
        return self.stages[self.stage][1][self.difficulty]

    def contexts(self) -> List[Tuple[str, str]]:
        """All (stage, difficulty) pairs in the order of the curriculum."""
        return [(s, d) for s, (_, groups) in self.stages.items() for d in groups]


def load_settings(path: str | Path) -> TaskSettings:
    parser = configparser.ConfigParser(inline_comment_prefixes=("#",))
    if not parser.read(path, encoding="utf-8"):
        raise FileNotFoundError(f"Configuration file not found: {path}")

    settings = TaskSettings()
    for item in fields(TaskSettings):
        if parser.has_option("Game", item.name):
            cast = {"int": int, "float": float}[item.type]
            setattr(settings, item.name, cast(parser.get("Game", item.name)))

    for section in parser.sections():
        if section.startswith("Stage."):
            groups = {
                key.removeprefix("level_seeds_"): [int(x) for x in value.replace(",", " ").split()]
                for key, value in parser.items(section)
                if key.startswith("level_seeds_")
            }
            settings.stages[section.removeprefix("Stage.")] = (parser.get(section, "env_id"), groups)
    settings.score_thresholds = {
        key.removeprefix("score_threshold_"): float(value)
        for key, value in parser.items("Curriculum")
    }
    settings.stage, settings.difficulty = settings.contexts()[0]
    return settings
