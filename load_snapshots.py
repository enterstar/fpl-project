"""Load the daily ep_next snapshots, ready to use.

Reads data/snapshots/ep_next_daily.csv (saved every day by snapshot_ep_next.py)
and does two things:

1. Fills blank chance_of_playing_next_round with 100.
   FPL leaves it blank for players it has never flagged, so blank = available.

2. Picks FPL's FINAL prediction for each gameweek: the last snapshot taken
   before that gameweek's deadline. This is the ep_next baseline that the
   models are compared against.

Use it from other scripts:
    from load_snapshots import load_snapshots, final_ep_next
    snaps = load_snapshots()
    baseline = final_ep_next(snaps)

Or run it on its own to see which gameweeks are covered:
    python load_snapshots.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent
SNAP_FILE = ROOT / "data" / "snapshots" / "ep_next_daily.csv"


def load_snapshots(path=SNAP_FILE):
    """All snapshot rows, with blanks in chance_of_playing filled in."""
    df = pd.read_csv(path)
    df["snapshot_utc"] = pd.to_datetime(df["snapshot_utc"], utc=True)
    df["next_deadline_utc"] = pd.to_datetime(df["next_deadline_utc"], utc=True)
    # blank = never flagged by FPL = available
    df["chance_of_playing_next_round"] = df["chance_of_playing_next_round"].fillna(100)
    return df


def final_ep_next(df):
    """One row per player per gameweek: the last snapshot before that gameweek's deadline."""
    before = df[df["snapshot_utc"] < df["next_deadline_utc"]]
    last_time = before.groupby("next_gw")["snapshot_utc"].transform("max")
    final = before[before["snapshot_utc"] == last_time]
    return final.rename(columns={"next_gw": "gw"})[
        ["gw", "element", "web_name", "team", "position", "now_cost",
         "status", "chance_of_playing_next_round", "ep_next", "snapshot_utc"]
    ].reset_index(drop=True)


def main():
    snaps = load_snapshots()
    final = final_ep_next(snaps)
    print(f"{snaps['snapshot_date'].nunique()} daily snapshots, {len(snaps):,} rows in total\n")
    print("Gameweeks with an ep_next baseline (last snapshot before the deadline):")
    summary = final.groupby("gw").agg(players=("element", "size"), snapshot_used=("snapshot_utc", "first"))
    print(summary.to_string())
    print("\nAvailability in the latest of those snapshots:")
    latest = final[final["gw"] == final["gw"].max()]
    print(latest["chance_of_playing_next_round"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
