"""Evaluation of one NEADS network on a group of warehouse layouts."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

import numpy as np

import neat_custom as neat
from warehouse_env import make

from .encoding import map_action, process_state
from .fitness_signals import (
    boxes_on_goals,
    compute_good_squares_via_reverse_push,
    dead_square_boxes,
    moved_box,
    moved_player,
    pushability_report,
    strict_wall_corner_deadlocks,
    tail_is_aaaaa,
    tail_is_ababab,
    tail_is_repeated_chunk,
    tail_is_repeated_rev5,
)
from .settings import TaskSettings


@dataclass
class Episode:
    """One attempt to solve one layout."""

    seed: int
    actions: List[int] = field(default_factory=list)
    score: float = 0.0
    solved: bool = False
    end_reason: str = ""

    @property
    def outcome(self) -> str:
        """Short label used in Table 20.6.3-3."""
        if self.solved:
            return "solved"
        return {"deadlock": "blocked", "loop": "cycle"}.get(self.end_reason.split(":")[0], self.end_reason)

    def as_row(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "steps": len(self.actions),
            "score": round(self.score, 6),
            "result": self.outcome,
            "end_reason": self.end_reason,
            "actions": " ".join(map(str, self.actions)),
        }


def create_network(genome, config):
    if config.genome_config.feed_forward:
        return neat.nn.FeedForwardNetwork.create(genome, config)
    return neat.nn.RecurrentNetwork.create(genome, config)


def network_policy(network) -> Callable:
    """Turn a network into a function that selects an action for a warehouse state."""
    return lambda env: map_action(network.activate(process_state(env).tolist()), env)


def _loop(actions, moves, steps_without_progress, progress, s: TaskSettings):
    """Return the reason and penalty for repeated actions, or an empty reason."""
    if not progress and steps_without_progress >= max(6, s.periodic_max_chunk_len):
        for length in range(2, s.periodic_max_chunk_len + 1):
            if tail_is_repeated_chunk(actions, length, s.periodic_repeats):
                return f"PERIODIC_L{length}_R{s.periodic_repeats}", s.loop_complex_penalty
    if tail_is_repeated_chunk(actions, s.loop_abcd_len, s.loop_abcd_repeats):
        return f"CHUNKx{s.loop_abcd_repeats}_len{s.loop_abcd_len}", s.loop_complex_penalty
    if tail_is_repeated_rev5(actions, s.loop_rev5_repeats):
        return f"REV5x{s.loop_rev5_repeats}", s.loop_complex_penalty
    if tail_is_ababab(actions, s.loop_ab_repeats):
        return "ABABAB", s.loop_penalty
    n = s.loop_aaaaa_len
    if tail_is_aaaaa(actions, n) and len(moves) >= n and not any(list(moves)[-n:]):
        return "AAAAA_no_move", s.loop_penalty
    return "", 0.0


def _deadlock(layers, good_squares, finished, s: TaskSettings):
    """Return the reason and penalty for a blocked load, or an empty reason."""
    if not finished and pushability_report(layers)[0] == 0:
        return "no_pushes", s.pen_deadlock_no_pushes
    if dead_square_boxes(layers, good_squares):
        return "dead_square", s.pen_deadlock_dead_square
    if strict_wall_corner_deadlocks(layers):
        return "corner", s.pen_deadlock_corner
    return "", 0.0


def play_layout(policy: Callable, environment: str, seed: int, s: TaskSettings) -> Episode:
    """Let the policy work on one layout and compute its score."""
    env = make(environment)
    env.reset(seed=seed)
    layers = env.layers()
    good_squares = compute_good_squares_via_reverse_push(layers[0], layers[1])
    most_on_target = boxes_on_goals(layers)
    stall_steps = max(1, round(s.stall_fraction * s.timesteps_per_episode))

    actions, moves = deque(maxlen=256), deque(maxlen=256)
    steps_without_progress = 0
    total = 0.0
    episode = Episode(seed)

    for step in range(s.timesteps_per_episode):
        action = int(policy(env))
        episode.actions.append(action)
        previous = layers
        layers, _, finished, _ = env.step(action)

        pushed = moved_box(previous, layers)
        moved = pushed or moved_player(previous, layers)
        moves.append(moved)

        on_target = boxes_on_goals(layers)
        milestone = 0.0
        if on_target > most_on_target:
            milestone, most_on_target = float(on_target), on_target

        progress = pushed or milestone > 0
        if progress:
            steps_without_progress = 0
            actions.clear()
            moves.clear()
        else:
            steps_without_progress += 1
        actions.append(action)

        loop, loop_penalty = _loop(actions, moves, steps_without_progress, progress, s)
        blocked, blocked_penalty = _deadlock(layers, good_squares, finished, s)
        stalled = not finished and steps_without_progress >= stall_steps

        total += (
            s.alive_reward
            + milestone
            + (s.push_reward if pushed else 0.0)
            + (0.0 if moved else s.no_move_penalty)
            + blocked_penalty
            + (s.stall_penalty if stalled else 0.0)
            + loop_penalty
        )

        if finished:
            episode.solved = env.all_loads_on_target()
            episode.end_reason = "all_loads_on_target" if episode.solved else "max_steps"
        elif blocked:
            episode.end_reason = f"deadlock:{blocked}"
        elif stalled:
            episode.end_reason = f"stall:{stall_steps}"
        elif loop:
            episode.end_reason = f"loop:{loop}"
        elif step + 1 == s.timesteps_per_episode:
            episode.end_reason = "max_steps"
        if episode.end_reason:
            break

    episode.score = max(s.min_reward, total) + (s.level_success_bonus if episode.solved else 0.0)
    return episode


def play_all(genome, config, settings: TaskSettings) -> List[Episode]:
    """Test one network on every layout of the active group."""
    network = create_network(genome, config)
    policy = network_policy(network)
    episodes = []
    for seed in settings.seeds:
        if hasattr(network, "reset"):
            network.reset()
        episodes.append(play_layout(policy, settings.environment, seed, settings))
    return episodes


def group_score(episodes: List[Episode], settings: TaskSettings) -> float:
    """Mean score, plus a bonus when the whole group is solved."""
    score = float(np.mean([e.score for e in episodes]))
    if all(e.solved for e in episodes):
        score += settings.stage_success_bonus
    return max(settings.min_reward, score)


class Evaluator:
    """Fitness function that can be sent to worker processes."""

    def __init__(self, settings: TaskSettings):
        self.settings = settings

    def __call__(self, genome, config) -> float:
        return group_score(play_all(genome, config, self.settings), self.settings)
