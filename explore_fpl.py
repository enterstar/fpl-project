import requests, pandas as pd

d = requests.get("https://fantasy.premierleague.com/api/bootstrap-static/").json()
p = pd.DataFrame(d["elements"])

print(len(p), "players,", len(d["events"]), "gameweeks")
print(p[["web_name", "total_points", "form", "now_cost", "minutes", "ep_next"]]
      .sort_values("total_points", ascending=False).head(10))

p.to_csv("players_sample.csv", index=False)