"""Step 1: download past FPL seasons (2019-20 to 2025-26) from the public
vaastav/Fantasy-Premier-League dataset on GitHub into data/raw/history/."""
from pathlib import Path
import time
import requests

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "raw" / "history"
BASE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
SEASONS = ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
FILES = {  # local name : path inside the season folder
    "merged_gw.csv": "gws/merged_gw.csv",
    "players_raw.csv": "players_raw.csv",
    "teams.csv": "teams.csv",
    "fixtures.csv": "fixtures.csv",
}

def download(url, dest, tries=3):
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent": "fpl-fyp-student-project"})
            r.raise_for_status()
            dest.write_bytes(r.content)
            return True
        except Exception as e:
            print(f"   attempt {attempt} failed: {e}")
            time.sleep(2 * attempt)
    return False

def main():
    failed = []
    for season in SEASONS:
        folder = OUT / season
        folder.mkdir(parents=True, exist_ok=True)
        for local, remote in FILES.items():
            dest = folder / local
            if dest.exists() and dest.stat().st_size > 0:
                print(f"{season}/{local}: already downloaded")
                continue
            print(f"{season}/{local}: downloading...")
            if not download(f"{BASE}/{season}/{remote}", dest):
                failed.append(f"{season}/{local}")
    print("\nDONE." if not failed else f"\nFAILED: {failed} - run the script again.")

if __name__ == "__main__":
    main()
