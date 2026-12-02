# fpl-project

Final year project (EEE521, Ulster University, 2026/27) by Ethan McManus.

An AI/ML-driven predictive analytics and squad optimisation platform for Fantasy Premier League (FPL): predict each player's points for the next gameweek, compare the models with simple baselines and FPL's own projection (ep_next), and pick the best valid squad with linear programming.

## Run the pipeline

Install the packages once:

```
pip install -r requirements.txt
```

Then run the scripts in this order:

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `collect_history.py` | Downloads past seasons (2019/20 to 2025/26) from the vaastav FPL Historical Dataset into `data/raw/history/` |
| 2 | `collect_current.py` | Downloads the current season (2026/27) from the FPL API into `data/raw/current/` |
| 3 | `clean_data.py` | Builds one row per player per gameweek in `data/clean/player_gw_clean.csv`, plus a data quality report |
| 4 | `make_features.py` | Builds leakage-safe features in `data/clean/model_table.csv` and scores the baselines |
| 5 | `scale_and_cluster.py` | Exploratory: scales stats per position and clusters players by playing style |

`data/raw/` and `data/clean/` are not stored on GitHub because the scripts can recreate them.

## Daily ep_next snapshot

FPL's API only shows the current ep_next, so it has to be saved before each gameweek or it is lost. A GitHub Action (`.github/workflows/ep_next_snapshot.yml`) runs `snapshot_ep_next.py` every day at 05:17 UTC and commits:

- `data/snapshots/ep_next_daily.csv`: one row per player per day (ep_next, status, chance of playing, news, price)
- `data/snapshots/bootstrap/bootstrap_<date>.json.gz`: a compressed copy of the full API reply

To use it, run `load_snapshots.py` (or import it). It fills blank `chance_of_playing_next_round` values with 100 (blank means FPL has never flagged the player) and picks FPL's final ep_next for each gameweek: the last snapshot taken before that gameweek's deadline.

To run it by hand: Actions tab, "Daily ep_next snapshot", "Run workflow". Because the Action commits every day, run `git pull` before working on the code locally.
