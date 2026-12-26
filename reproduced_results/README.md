# Reproduced results

`neat_reruns.csv` contains new NEAT runs made with this repository in December 2026. They are not the
original runs of 2024 (see `original_results/table_20_5/`). Each run has at most 50 generations and stops
at the first network that solves the task. Sets 4 and 6 were run with one seed only. Sets 2, 3 and 5 were
not run to completion.

```bash
python -m method_comparison.run_neat --config method_comparison/configs/set_1.ini --seed 1
```
