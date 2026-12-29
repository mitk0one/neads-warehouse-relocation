"""Test a saved NEADS network on the 12 warehouse layouts (Table 20.6.3-3)."""
import argparse
import csv
from pathlib import Path

from warehouse_env import make
from warehouse_env.renderer import record_actions, save_animation
from warehouse_neads.evaluation import group_score, play_all
from warehouse_neads.network_io import load_neads_config, load_network
from warehouse_neads.settings import load_settings

ROOT = Path(__file__).resolve().parent


def replay(network, config, settings, output: Path, animations: bool = True):
    """Play all layouts, save one table and, optionally, one animation per layout."""
    episodes = play_all(network, config, settings)
    output.mkdir(parents=True, exist_ok=True)
    with open(output / "layouts.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0].as_row()))
        writer.writeheader()
        writer.writerows(e.as_row() for e in episodes)
    if animations:
        for e in episodes:
            env = make(settings.environment)
            env.reset(seed=e.seed)
            save_animation(record_actions(env, e.actions), output / f"layout_{e.seed:02d}_{e.outcome}.gif")

    print(f"{'Layout':>6} {'Steps':>6} {'Score':>9}  Result")
    for e in episodes:
        print(f"{e.seed:>6} {len(e.actions):>6} {e.score:>9.3f}  {e.outcome}")
    print(f"Solved: {sum(e.solved for e in episodes)} of {len(episodes)}")
    print(f"Mean score: {group_score(episodes, settings):.5f}")
    return episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", default=ROOT / "original_results/table_20_11/best_network.pkl")
    parser.add_argument("--config", default=ROOT / "configs/neads_table_20_11.ini")
    parser.add_argument("--task", default=ROOT / "configs/warehouse_task.ini")
    parser.add_argument("--output", type=Path, default=ROOT / "results/replay_neads")
    parser.add_argument("--no-animations", action="store_true")
    args = parser.parse_args()
    replay(load_network(args.network), load_neads_config(args.config), load_settings(args.task),
           args.output, not args.no_animations)
    print(f"Files saved in: {args.output}")


if __name__ == "__main__":
    main()
