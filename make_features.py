"""Step 4: build leakage-safe features and score the simple baselines.

Every feature for a gameweek uses ONLY earlier gameweeks of the same season (shift(1)),
so no future information leaks into the prediction.
Writes data/clean/model_table.csv and prints MAE / RMSE of three baselines per season.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "clean"

def main():
    df = pd.read_csv(OUT / "player_gw_clean.csv")
    df = df.sort_values(["season", "element", "gw_seq"]).reset_index(drop=True)
    g = df.groupby(["season", "element"])

    prev_pts = g.total_points.shift(1)
    df["pts_last1"] = prev_pts
    for w in (3, 5):
        df[f"pts_roll{w}"] = prev_pts.groupby([df.season, df.element]).transform(lambda s: s.rolling(w, min_periods=1).mean())
    prev_min = g.minutes.shift(1)
    df["mins_roll3"] = prev_min.groupby([df.season, df.element]).transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["pts_season_avg"] = prev_pts.groupby([df.season, df.element]).transform(lambda s: s.expanding().mean())
    df["games_so_far"] = g.cumcount()

    # keep rows that have at least one earlier gameweek (so a prediction is possible)
    model = df[df.games_so_far >= 1].copy()
    cols = ["season", "element", "name", "position", "team", "opponent", "gw_seq", "total_points",
            "pts_last1", "pts_roll3", "pts_roll5", "pts_season_avg", "mins_roll3",
            "difficulty", "home_share", "n_fixtures", "price_m"]
    model[cols].to_csv(OUT / "model_table.csv", index=False)

    def score(y, p):
        e = y - p
        return pd.Series({"MAE": e.abs().mean(), "RMSE": float(np.sqrt((e ** 2).mean()))})

    rows = []
    for season, d in model.groupby("season"):
        d = d.dropna(subset=["pts_roll5", "pts_last1", "pts_season_avg"])
        for name, col in (("rolling 5-GW average", "pts_roll5"), ("last gameweek", "pts_last1"),
                          ("season-to-date average", "pts_season_avg")):
            s = score(d.total_points, d[col]); s["season"] = season; s["baseline"] = name; s["n"] = len(d)
            rows.append(s)
    res = pd.DataFrame(rows)[["season", "baseline", "n", "MAE", "RMSE"]].round(3)
    print("\nBASELINE ERRORS (lower is better), all players, every gameweek with history:")
    print(res.to_string(index=False))
    res.to_csv(OUT / "baseline_results.csv", index=False)
    print(f"\nSaved {OUT / 'model_table.csv'} ({len(model):,} rows) and baseline_results.csv")

if __name__ == "__main__":
    main()
