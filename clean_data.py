"""Step 3: clean everything into ONE table (one row per player per gameweek).

Reads:  data/raw/history/<season>/*.csv   (from collect_history.py)
        data/raw/current/*.json           (from collect_current.py, optional)
Writes: data/clean/player_gw_clean.csv
        data/clean/data_quality_report.txt
"""
import json, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
HIST = ROOT / "data" / "raw" / "history"
CUR = ROOT / "data" / "raw" / "current"
OUT = ROOT / "data" / "clean"
CURRENT_SEASON = "2026-27"
POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD", 5: "MNG"}   # 5 = team managers (not playable squad members)

# columns that are ADDED UP when a player has two fixtures in one gameweek
SUM_COLS = ["total_points", "minutes", "goals_scored", "assists", "clean_sheets", "goals_conceded",
            "own_goals", "penalties_saved", "penalties_missed", "yellow_cards", "red_cards", "saves",
            "bonus", "bps", "influence", "creativity", "threat", "ict_index", "starts",
            "expected_goals", "expected_assists", "expected_goal_involvements", "expected_goals_conceded",
            "clearances_blocks_interceptions", "recoveries", "tackles", "defensive_contribution"]
# columns where the LAST fixture of the gameweek is used
LAST_COLS = ["value", "selected", "transfers_in", "transfers_out", "transfers_balance"]
report = []

def log(msg=""):
    print(msg); report.append(msg)

def read_csv(path):
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")

def norm_name(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return " ".join(s.lower().split())

def build_season(season, merged, players, teams, fixtures):
    """merged: per-fixture rows. players: id, first_name, second_name, web_name, element_type.
    teams: id, name. fixtures: id, team_h, team_a, team_h_difficulty, team_a_difficulty."""
    df = merged.copy()
    df["season"] = season
    stats = {"season": season, "raw_rows": len(df)}

    # ---- player info (name, position) ----
    pl = players[["id", "first_name", "second_name", "web_name", "element_type"]].copy()
    pl["name"] = (pl.first_name.fillna("") + " " + pl.second_name.fillna("")).str.strip()
    pl["position"] = pl.element_type.map(POS)
    df = df.drop(columns=[c for c in ("name", "position", "team") if c in df.columns])
    df = df.merge(pl[["id", "name", "web_name", "position"]], left_on="element", right_on="id", how="left").drop(columns="id")
    stats["rows_missing_player_info"] = int(df.name.isna().sum())
    stats["manager_rows_removed"] = int((df.position == "MNG").sum())
    df = df[df.position != "MNG"]

    # ---- fixture info (own team, difficulty) ----
    df["was_home"] = df.was_home.astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
    fx = fixtures[["id", "team_h", "team_a", "team_h_difficulty", "team_a_difficulty"]].rename(columns={"id": "fixture"})
    df = df.merge(fx, on="fixture", how="left")
    df["team_id"] = np.where(df.was_home, df.team_h, df.team_a)
    df["difficulty"] = np.where(df.was_home, df.team_h_difficulty, df.team_a_difficulty)
    tm = teams.set_index("id")["name"]
    df["team"] = df.team_id.map(tm)
    df["opponent"] = df.opponent_team.map(tm)
    stats["rows_missing_difficulty"] = int(df.difficulty.isna().sum())

    # ---- types and basic cleaning ----
    df["kickoff_time"] = pd.to_datetime(df.kickoff_time, errors="coerce", utc=True)
    stats["rows_missing_kickoff"] = int(df.kickoff_time.isna().sum())
    df = df.dropna(subset=["kickoff_time", "total_points", "minutes"])
    before = len(df)
    df = df.drop_duplicates(subset=["element", "fixture"])
    stats["duplicate_rows_removed"] = before - len(df)
    for c in SUM_COLS + LAST_COLS + ["difficulty"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    bad_minutes = (df.minutes < 0) | (df.minutes > 130)
    stats["rows_impossible_minutes"] = int(bad_minutes.sum())
    df = df[~bad_minutes]
    df = df.sort_values(["element", "kickoff_time"])

    # ---- one row per player per gameweek (handles double gameweeks) ----
    df["GW"] = pd.to_numeric(df.GW, errors="coerce")
    df = df.dropna(subset=["GW"])
    sums = [c for c in SUM_COLS if c in df.columns]
    lasts = [c for c in LAST_COLS if c in df.columns]
    agg = {c: "sum" for c in sums}
    agg.update({c: "last" for c in lasts})
    agg.update({"difficulty": "mean", "was_home": "mean", "kickoff_time": "min", "fixture": "count",
                "name": "first", "web_name": "first", "position": "first", "team": "first", "opponent": "last"})
    g = df.groupby(["season", "element", "GW"], as_index=False).agg(agg).rename(columns={"fixture": "n_fixtures"})
    g = g.rename(columns={"was_home": "home_share"})
    stats["double_gameweek_rows"] = int((g.n_fixtures > 1).sum())

    # sequential gameweek number 1..38 (2019-20 was numbered 1-29 then 39-47 after the COVID break)
    order = {gw: i + 1 for i, gw in enumerate(sorted(g.GW.unique()))}
    g["gw_seq"] = g.GW.map(order)
    g["price_m"] = g["value"] / 10.0
    g["name_norm"] = g.name.map(norm_name)
    stats.update(clean_rows=len(g), players=g.element.nunique(), gameweeks=g.gw_seq.nunique())
    return g, stats

def load_history():
    out, stats = [], []
    for sdir in sorted(HIST.glob("20*")):
        s = sdir.name
        try:
            g, st = build_season(s, read_csv(sdir / "merged_gw.csv"), read_csv(sdir / "players_raw.csv"),
                                 read_csv(sdir / "teams.csv"), read_csv(sdir / "fixtures.csv"))
        except FileNotFoundError as e:
            log(f"!! {s}: missing file ({e.filename}) - run collect_history.py again"); continue
        out.append(g); stats.append(st)
    return out, stats

def load_current():
    bs = CUR / "bootstrap-static.json"
    if not bs.exists():
        log("(no current-season data found - run collect_current.py to add 2026-27)")
        return [], []
    boot = json.loads(bs.read_text())
    fixtures = pd.DataFrame(json.loads((CUR / "fixtures.json").read_text()))
    rows = []
    for f in (CUR / "element_summary").glob("*.json"):
        pid = int(f.stem)
        for h in json.loads(f.read_text()).get("history", []):
            h["element"] = pid
            rows.append(h)
    if not rows:
        log("(current-season player histories not downloaded yet)"); return [], []
    merged = pd.DataFrame(rows).rename(columns={"round": "GW"})
    players = pd.DataFrame(boot["elements"])
    teams = pd.DataFrame(boot["teams"])[["id", "name"]]
    g, st = build_season(CURRENT_SEASON, merged, players, teams, fixtures)
    return [g], [st]

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log("=== FPL DATA CLEANING REPORT ===")
    hist, hstats = load_history()
    cur, cstats = load_current()
    frames, stats = hist + cur, hstats + cstats
    if not frames:
        raise SystemExit("No data found. Run collect_history.py first.")
    all_df = pd.concat(frames, ignore_index=True)
    all_df = all_df.sort_values(["season", "element", "gw_seq"]).reset_index(drop=True)

    log("\nPer season:")
    log(pd.DataFrame(stats).set_index("season").T.to_string())
    log("\nMissing values in key columns (whole dataset):")
    key = ["total_points", "minutes", "position", "team", "opponent", "difficulty", "price_m", "home_share"]
    log(all_df[key].isna().sum().to_string())
    log("\nColumns only available in newer seasons (blank earlier): " +
        ", ".join(c for c in all_df.columns if all_df[c].isna().any() and c not in key and c.startswith(("expected", "defensive", "starts", "tackles", "recoveries", "clearances"))))
    log(f"\nTOTAL: {len(all_df):,} rows (player-gameweeks), {all_df.season.nunique()} seasons, "
        f"{all_df.groupby('season').element.nunique().sum():,} player-seasons")
    log("\nNotes: 2022-23 has 37 gameweeks because GW7 was postponed (no fixtures). 2019-20 was numbered 1-29 then 39-47 "
        "after the COVID break, so gw_seq gives a clean 1-38. Team managers (position 5 in the API) are removed because "
        "they are not part of a normal squad.")
    log("\nCleaning steps applied: encoding fixed, duplicates removed, rows without kickoff/points/minutes dropped, "
        "impossible minutes removed, positions/teams/fixture difficulty added, double gameweeks merged into one row "
        "(points and stats added up, n_fixtures recorded), gameweek numbering made sequential (gw_seq), price in £m.")
    all_df.to_csv(OUT / "player_gw_clean.csv", index=False)
    (OUT / "data_quality_report.txt").write_text("\n".join(report), encoding="utf-8")
    print(f"\nSaved {OUT / 'player_gw_clean.csv'}")

if __name__ == "__main__":
    main()
