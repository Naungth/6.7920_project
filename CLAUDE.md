# Notes for Claude

- Experiments live in `experiments/<NAME>/` (one folder each, see README). To verify the project end to end, run `bash experiments.sh smoke` (a few minutes, about 1 GB) and `uv run pytest`. Never start `bash experiments.sh local`, `train` or a full-length `ppo.py` run to check things: the full grid is about 105 runs of 2M steps and is the user's to launch.
- This is an 18 GB laptop with about 6 to 8 GB free. Run at most one heavy command at a time (no parallel subagents or background jobs that each train or evaluate), and keep `JOBS` at 2 or less locally.
- If a run is interrupted, check for leftover `python` worker processes (`pgrep -fl multiprocessing`) before starting another.
