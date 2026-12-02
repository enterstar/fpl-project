"""Step 2: download the CURRENT season (2026/27) from the official FPL API.

Saves:
  data/raw/current/bootstrap-static.json   players, teams, gameweeks
  data/raw/current/fixtures.json           all fixtures with difficulty ratings
  data/raw/current/element_summary/<id>.json   every player's gameweek history
  data/snapshots/bootstrap_<date>.json     dated copy (keeps FPL's ep_next for later)
  data/snapshots/ep_next_log.csv           one row per player per run: ep_next, form, price

Run it again each week. Players already downloaded today are skipped
(use  python collect_current.py --force  to re-download everything).
"""
import csv, json, os, sys, time
from datetime import date
from pathlib import Path
import requests

ROOT = Path(__file__).parent
BASE = os.environ.get("FPL_BASE", "https://fantasy.premierleague.com/api").rstrip("/")
RAW = ROOT / "data" / "raw" / "current"
SUM_DIR = RAW / "element_summary"
SNAP = ROOT / "data" / "snapshots"
DELAY = 0.3          # seconds between requests (be polite to the API)
HEADERS = {"User-Agent": "fpl-fyp-student-project"}
FORCE = "--force" in sys.argv

def get_json(path, tries=4):
    url = f"{BASE}/{path}"
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, timeout=30, headers=HEADERS)
            if r.status_code == 503:
                print("FPL says the game is being updated. Try again in an hour.")
                sys.exit(1)
            if r.status_code == 429:
                time.sleep(10 * attempt); continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            print(f"   {path} attempt {attempt} failed: {e}")
            time.sleep(2 * attempt)
    return None

def fresh_today(p: Path):
    return p.exists() and date.fromtimestamp(p.stat().st_mtime) == date.today() and not FORCE

def main():
    for d in (RAW, SUM_DIR, SNAP):
        d.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()

    print("Downloading bootstrap-static...")
    boot = get_json("bootstrap-static/")
    if boot is None:
        sys.exit("Could not reach the FPL API. Check your internet connection.")
    (RAW / "bootstrap-static.json").write_text(json.dumps(boot))
    (SNAP / f"bootstrap_{today}.json").write_text(json.dumps(boot))

    current = next((e["id"] for e in boot["events"] if e.get("is_current")), None)
    log = SNAP / "ep_next_log.csv"
    new = not log.exists()
    with log.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["snapshot_date", "current_gw", "element", "web_name", "ep_this", "ep_next", "form", "now_cost", "status"])
        for p in boot["elements"]:
            w.writerow([today, current, p["id"], p["web_name"], p.get("ep_this"), p.get("ep_next"),
                        p.get("form"), p.get("now_cost"), p.get("status")])
    print(f"  {len(boot['elements'])} players, {len(boot['teams'])} teams, current gameweek = {current}")
    print(f"  ep_next snapshot saved for {today}")

    print("Downloading fixtures...")
    fx = get_json("fixtures/")
    if fx is not None:
        (RAW / "fixtures.json").write_text(json.dumps(fx))
        print(f"  {len(fx)} fixtures")

    ids = [p["id"] for p in boot["elements"]]
    todo = [i for i in ids if not fresh_today(SUM_DIR / f"{i}.json")]
    print(f"Downloading player histories: {len(todo)} to fetch ({len(ids) - len(todo)} already done today)")
    failed = []
    for n, pid in enumerate(todo, 1):
        data = get_json(f"element-summary/{pid}/")
        if data is None:
            failed.append(pid)
        else:
            (SUM_DIR / f"{pid}.json").write_text(json.dumps(data))
        if n % 50 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)}")
        time.sleep(DELAY)
    if failed:
        print(f"\n{len(failed)} players failed: {failed[:10]}... Run the script again to retry them.")
    else:
        print("\nDONE. All player histories downloaded.")

if __name__ == "__main__":
    main()
