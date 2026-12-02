"""Daily snapshot of FPL's own predictions (ep_next) and player availability.

Why this exists: ep_next is one of the two baselines, and the FPL API only ever
shows the CURRENT value. Once a gameweek has passed, its ep_next is gone for good.
This script saves it every day so it can be compared with the models later.

Run by GitHub Actions every day (see .github/workflows/ep_next_snapshot.yml),
or by hand:   python snapshot_ep_next.py

Saves:
  data/snapshots/ep_next_daily.csv                  one row per player per day
  data/snapshots/bootstrap/bootstrap_<date>.json.gz  full compressed copy of the API reply

Which snapshot to use later: for gameweek N, take the LAST snapshot taken before
gameweek N's deadline (next_gw == N and snapshot_utc < deadline_utc).
"""
import csv, gzip, json, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
import requests

ROOT = Path(__file__).parent
BASE = os.environ.get("FPL_BASE", "https://fantasy.premierleague.com/api").rstrip("/")
SNAP = ROOT / "data" / "snapshots"
LOG = SNAP / "ep_next_daily.csv"
COLUMNS = ["snapshot_utc", "snapshot_date", "current_gw", "next_gw", "next_deadline_utc",
           "element", "web_name", "team", "position", "now_cost", "status",
           "chance_of_playing_next_round", "news", "form", "ep_this", "ep_next", "selected_by_percent"]


def get_bootstrap(tries=5):
    """Ask the API for bootstrap-static, waiting and retrying if it is busy."""
    url = f"{BASE}/bootstrap-static/"
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, timeout=30, headers={"User-Agent": "fpl-fyp-student-project"})
            if r.status_code == 200:
                return r.json()
            print(f"Attempt {attempt}: API answered {r.status_code}")   # 503 = game updating
        except requests.RequestException as e:
            print(f"Attempt {attempt}: {e}")
        time.sleep(60 * attempt)        # wait 1, 2, 3, 4 minutes between tries
    return None


def main():
    now = datetime.now(timezone.utc)
    today = now.date().isoformat()
    force = "--force" in sys.argv

    # Already saved today? Then do nothing (stops duplicate rows if run twice).
    if LOG.exists() and not force:
        with LOG.open(encoding="utf-8") as f:
            if any(row["snapshot_date"] == today for row in csv.DictReader(f)):
                print(f"Snapshot for {today} already saved. Use --force to save another.")
                return

    boot = get_bootstrap()
    if boot is None:
        sys.exit("Could not reach the FPL API after several tries.")   # a failed run makes GitHub email you

    events = boot["events"]
    current = next((e for e in events if e.get("is_current")), None)
    nxt = next((e for e in events if e.get("is_next")), None)
    teams = {t["id"]: t["short_name"] for t in boot["teams"]}
    positions = {p["id"]: p["singular_name_short"] for p in boot["element_types"]}

    # 1) full compressed copy (about 0.3 MB a day)
    (SNAP / "bootstrap").mkdir(parents=True, exist_ok=True)
    with gzip.open(SNAP / "bootstrap" / f"bootstrap_{today}.json.gz", "wt", encoding="utf-8") as f:
        json.dump(boot, f)

    # 2) one row per player in the daily log
    new_file = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(COLUMNS)
        for p in boot["elements"]:
            w.writerow([now.strftime("%Y-%m-%dT%H:%M:%SZ"), today,
                        current["id"] if current else "", nxt["id"] if nxt else "",
                        nxt["deadline_time"] if nxt else "",
                        p["id"], p["web_name"], teams.get(p["team"]), positions.get(p["element_type"]),
                        p.get("now_cost"), p.get("status"), p.get("chance_of_playing_next_round"),
                        (p.get("news") or "").replace("\n", " "), p.get("form"),
                        p.get("ep_this"), p.get("ep_next"), p.get("selected_by_percent")])

    print(f"Saved {len(boot['elements'])} players for {today}. "
          f"Current GW {current['id'] if current else '-'}, ep_next is for GW {nxt['id'] if nxt else '-'}.")


if __name__ == "__main__":
    main()
