"""Step 5: make every column comparable, keep only the columns that make sense for each
position, and plot the players in clusters.

Reads:   data/clean/player_gw_clean.csv   (from clean_data.py)
Writes:  data/clean/position_sheets/<POS>_raw.csv      only the columns that apply to that position
         data/clean/position_sheets/<POS>_scaled.csv   same columns, every stat squeezed to 0-1
         data/clean/scaling_summary.csv                min / max before and after scaling
         data/clean/alignment_check.csv                % of rows with a non-zero value, per position
         data/clean/cluster_profiles.csv               what each cluster looks like
         data/figures/*.png                            the three figures

Usage:  python scale_and_cluster.py            (or give a different csv:  python scale_and_cluster.py path/to/file.csv)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ROOT = Path(__file__).parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "clean" / "player_gw_clean.csv"
SHEETS = ROOT / "data" / "clean" / "position_sheets"
FIGS = ROOT / "data" / "figures"
POSITIONS = ["GK", "DEF", "MID", "FWD"]
RNG = 42

# ---- which columns make sense for which position (based on the FPL scoring rules) ----
COMMON = ["minutes", "bonus", "bps", "influence", "ict_index", "yellow_cards", "red_cards", "own_goals"]
POS_COLS = {
    "GK":  COMMON + ["saves", "penalties_saved", "clean_sheets", "goals_conceded"],
    "DEF": COMMON + ["goals_scored", "assists", "clean_sheets", "goals_conceded", "creativity", "threat"],
    "MID": COMMON + ["goals_scored", "assists", "clean_sheets", "creativity", "threat", "penalties_missed"],
    "FWD": COMMON + ["goals_scored", "assists", "creativity", "threat", "penalties_missed"],
}
CONTEXT = ["price_m", "difficulty", "n_fixtures", "home_share", "selected"]
IDS = ["season", "element", "name", "team", "opponent", "GW", "gw_seq", "position"]
TARGET = "total_points"            # the thing we predict: kept in real points, NOT scaled
ALL_STATS = sorted({c for v in POS_COLS.values() for c in v})

def minmax(df, cols):
    """Squeeze every column to 0-1:  (value - smallest) / (largest - smallest)."""
    out = df.copy()
    sc = MinMaxScaler()
    out[cols] = sc.fit_transform(df[cols])
    return out

def main():
    SHEETS.mkdir(parents=True, exist_ok=True); FIGS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SRC)
    print(f"Loaded {len(df):,} rows from {SRC.name}")

    # ---------- 1. alignment check: does a stat even exist for that position? ----------
    nz = (df[ALL_STATS] != 0).groupby(df.position).mean().reindex(POSITIONS).T * 100
    nz.round(2).to_csv(ROOT / "data" / "clean" / "alignment_check.csv")
    print("\n% of rows with a non-zero value (0 = the stat never happens for that position):")
    print(nz.round(1).to_string())

    # ---------- 2. per-position sheets: raw (aligned) and scaled ----------
    summary = []
    scaled_by_pos = {}
    for pos in POSITIONS:
        d = df[df.position == pos]
        stat_cols = POS_COLS[pos] + CONTEXT
        keep = IDS + stat_cols + [TARGET]
        raw = d[keep].reset_index(drop=True)
        scaled = minmax(raw, stat_cols)
        raw.to_csv(SHEETS / f"{pos}_raw.csv", index=False)
        scaled.to_csv(SHEETS / f"{pos}_scaled.csv", index=False)
        scaled_by_pos[pos] = (raw, scaled, stat_cols)
        for c in stat_cols:
            summary.append({"position": pos, "column": c,
                            "raw_min": raw[c].min(), "raw_max": raw[c].max(), "raw_mean": raw[c].mean(),
                            "scaled_min": scaled[c].min(), "scaled_max": scaled[c].max(), "scaled_mean": scaled[c].mean()})
        print(f"{pos}: {len(raw):,} rows, {len(stat_cols)} stat columns kept "
              f"(dropped: {', '.join(c for c in ALL_STATS if c not in POS_COLS[pos])})")
    pd.DataFrame(summary).round(4).to_csv(ROOT / "data" / "clean" / "scaling_summary.csv", index=False)

    # ---------- 3. clustering (one row per player per season) ----------
    prof_rows = []
    simple = []
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    palette = ["#1f77b4", "#d95f02", "#2ca02c", "#7570b3", "#e7298a", "#666666"]
    for ax, pos in zip(axes.ravel(), POSITIONS):
        raw, scaled, stat_cols = scaled_by_pos[pos]
        feats = [c for c in stat_cols if c not in ("difficulty", "home_share", "n_fixtures", "selected")]
        played = scaled["minutes"] > 0
        g = scaled[played].groupby(["season", "element"])
        agg = g[feats].mean()
        agg["appearances"] = g.size()
        agg = agg[agg.appearances >= 10]                      # need enough games for a stable average
        raw_agg = raw[raw.minutes > 0].groupby(["season", "element"])[[TARGET] + feats].mean().loc[agg.index]
        names = raw.groupby(["season", "element"]).name.first().loc[agg.index]
        X = StandardScaler().fit_transform(agg[feats])          # equal weight for every column
        best = (-1, None, None)
        for k in range(3, 6):
            lab = KMeans(n_clusters=k, n_init=10, random_state=RNG).fit_predict(X)
            s = silhouette_score(X, lab)
            if s > best[0]: best = (s, k, lab)
        sil, k, lab = best
        pca = PCA(n_components=2, random_state=RNG)
        xy = pca.fit_transform(X)
        for c in range(k):
            m = lab == c
            ax.scatter(xy[m, 0], xy[m, 1], s=14, alpha=0.55, color=palette[c], label=f"Cluster {c + 1} (n={m.sum()})")
            top = raw_agg[TARGET][m].idxmax()                   # label the best scorer in each cluster
            i = list(agg.index).index(top)
            ax.annotate(f"{names.loc[top]} {top[0]}", xy[i], fontsize=7, xytext=(4, 4), textcoords="offset points")
            prof_rows.append({"position": pos, "cluster": c + 1, "players": int(m.sum()),
                              "points_per_game": raw_agg[TARGET][m].mean(), "price_m": raw_agg["price_m"][m].mean(),
                              "minutes_per_game": raw_agg["minutes"][m].mean(),
                              **{f"avg_{f}": raw_agg[f][m].mean() for f in feats if f not in ("price_m", "minutes")}})
        simple.append((pos, raw_agg.copy(), lab, k, sil, names))
        ev = pca.explained_variance_ratio_ * 100
        ax.set_title(f"{pos}: {k} clusters ({len(agg):,} player-seasons, silhouette {sil:.2f})", fontsize=11)
        ax.set_xlabel(f"Component 1 ({ev[0]:.0f}% of variation)"); ax.set_ylabel(f"Component 2 ({ev[1]:.0f}% of variation)")
        ax.legend(fontsize=8, loc="best"); ax.grid(alpha=0.25)
        print(f"{pos}: {k} clusters, silhouette {sil:.2f}, 2D plot shows {ev.sum():.0f}% of the variation")
    fig.suptitle("Players grouped by playing style (scaled stats, only columns that apply to each position)", fontsize=13)
    fig.tight_layout(); fig.savefig(FIGS / "clusters_by_position.png", dpi=150); plt.close(fig)
    # simple version: real, easy-to-read axes (same colours as the PCA plot)
    fig, axes2 = plt.subplots(2, 2, figsize=(13, 10))
    for ax, (pos, ra, lab, k, sil, names) in zip(axes2.ravel(), simple):
        for c in range(k):
            m = lab == c
            ax.scatter(ra[TARGET][m], ra["price_m"][m], s=14, alpha=0.55, color=palette[c], label=f"Cluster {c + 1} (n={m.sum()})")
            top = ra[TARGET][m].idxmax()
            ax.annotate(f"{names.loc[top]} {top[0]}", (ra[TARGET][top], ra["price_m"][top]), fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax.set_title(f"{pos}: {k} clusters", fontsize=11)
        ax.set_xlabel("Average points per game played"); ax.set_ylabel("Price (£m)")
        ax.legend(fontsize=8, loc="best"); ax.grid(alpha=0.25)
    fig.suptitle("Same clusters, plotted on points per game (x) and price (y)", fontsize=13)
    fig.tight_layout(); fig.savefig(FIGS / "clusters_simple_axes.png", dpi=150); plt.close(fig)
    pd.DataFrame(prof_rows).round(3).to_csv(ROOT / "data" / "clean" / "cluster_profiles.csv", index=False)

    # ---------- 4. figure: before / after scaling (defenders as the example) ----------
    raw, scaled, stat_cols = scaled_by_pos["DEF"]
    cols = [c for c in stat_cols if c != "home_share"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    a.barh(cols, [raw[c].max() for c in cols], color="#d95f02"); a.set_xscale("log")
    a.set_title("BEFORE: largest value in each column (log scale)\nranges from 1 to millions"); a.set_xlabel("largest value")
    b.barh(cols, [scaled[c].max() for c in cols], color="#1f77b4"); b.set_xlim(0, 1.1)
    b.set_title("AFTER: every column runs from 0 to 1"); b.set_xlabel("largest value")
    fig.suptitle("Scaling the defender columns", fontsize=13); fig.tight_layout()
    fig.savefig(FIGS / "scaling_before_after.png", dpi=150); plt.close(fig)

    # ---------- 5. figure: which stats exist for which position ----------
    fig, ax = plt.subplots(figsize=(7.5, 8))
    im = ax.imshow(nz.values, cmap="Blues", vmin=0, vmax=60, aspect="auto")
    ax.set_xticks(range(4)); ax.set_xticklabels(POSITIONS); ax.set_yticks(range(len(nz))); ax.set_yticklabels(nz.index)
    for i, c in enumerate(nz.index):
        for j, p in enumerate(POSITIONS):
            kept = c in POS_COLS[p]
            ax.text(j, i, f"{nz.iloc[i, j]:.0f}%" if kept else "removed", ha="center", va="center", fontsize=8,
                    color="white" if nz.iloc[i, j] > 35 and kept else ("#999999" if not kept else "black"))
            if not kept: ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=True, color="#eeeeee", zorder=3)); \
                         ax.text(j, i, "removed", ha="center", va="center", fontsize=8, color="#777777", zorder=4)
    ax.set_title("Share of rows where the stat is non-zero\n(grey = removed for that position)")
    fig.colorbar(im, ax=ax, label="% of rows non-zero"); fig.tight_layout()
    fig.savefig(FIGS / "columns_by_position.png", dpi=150); plt.close(fig)
    print(f"\nSaved sheets to {SHEETS} and figures to {FIGS}")

if __name__ == "__main__":
    main()
