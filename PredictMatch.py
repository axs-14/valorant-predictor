"""
Single-match predictor with polished match card visualization.
Usage: edit TEAM_A / TEAM_B / rosters at the bottom, then run.
"""

import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.gridspec import GridSpec
from zipfile import ZipFile
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score

# ── Palette ───────────────────────────────────────────────────
BG        = "#0d1117"
CARD_BG   = "#161b22"
HEADER_BG = "#1f2937"
BORDER_OK = "#3fb950"
BORDER_ERR= "#f85149"
BLUE      = "#79c0ff"
ORANGE    = "#ffa657"
TEXT_PRI  = "#e6edf3"
TEXT_SEC  = "#8b949e"
GOLD      = "#e3b341"
DIVIDER   = "#30363d"
VLR_RED   = "#ff4655"

# ── Config ────────────────────────────────────────────────────
ZIP_PATH  = "valorant-dataset.zip"
ALL_YEARS = [2021, 2022, 2023, 2024, 2025]
STAT_COLS = ["Rating","ACS","KD","KAST","ADR","KPR","FKPR","FDPR",
             "HS_pct","Clutch_pct","Rounds_Played"]
FEAT_COLS = [f"A_{c}" for c in STAT_COLS] + \
            [f"B_{c}" for c in STAT_COLS] + \
            [f"diff_{c}" for c in STAT_COLS]
YEAR_W    = {2021:.20, 2022:.40, 2023:.60, 2024:.85, 2025:1.0}

DISPLAY_STATS = ["Rating","ACS","KD","KAST","ADR","HS_pct"]
STAT_LABELS   = {
    "Rating": "Rating", "ACS": "Avg Combat Score", "KD": "K/D Ratio",
    "KAST": "KAST %", "ADR": "Avg Dmg / Round", "HS_pct": "Headshot %",
}

# ── Load & parse ──────────────────────────────────────────────
def read_zip(path, internal):
    with ZipFile(path) as z:
        with z.open(internal) as f:
            return pd.read_csv(f)

def strip_pct(s):
    return pd.to_numeric(
        s.astype(str).str.replace("%","",regex=False).str.strip().replace("",np.nan),
        errors="coerce")

print("Loading data …")
pl, sc = [], []
for yr in ALL_YEARS:
    for lst, p in [(pl, f"vct_{yr}/players_stats/players_stats.csv"),
                   (sc, f"vct_{yr}/matches/scores.csv")]:
        try:
            df = read_zip(ZIP_PATH, p); df["Year"]=yr; lst.append(df)
        except KeyError: pass

players_raw = pd.concat(pl, ignore_index=True)
scores_all  = pd.concat(sc, ignore_index=True)

# exclude Champions 2025 from training base
players = players_raw[
    ~((players_raw["Year"]==2025) &
      (players_raw["Tournament"]=="Valorant Champions 2025"))].copy()

for col, src in [("Rating","Rating"),("ACS","Average Combat Score"),
                 ("KD","Kills:Deaths"),("ADR","Average Damage Per Round"),
                 ("KPR","Kills Per Round"),("FKPR","First Kills Per Round"),
                 ("FDPR","First Deaths Per Round"),("Rounds_Played","Rounds Played")]:
    players[col] = pd.to_numeric(players[src], errors="coerce")
players["KAST"]       = strip_pct(players["Kill, Assist, Trade, Survive %"])
players["HS_pct"]     = strip_pct(players["Headshot %"])
players["Clutch_pct"] = strip_pct(players["Clutch Success %"])

# ── Career stats ──────────────────────────────────────────────
print("Building career stats …")
players["weight"]       = players["Year"].map(YEAR_W).fillna(0.5)
players["Player_lower"] = players["Player"].str.lower().str.strip()
latest = (players.sort_values("Year")
          .groupby("Player_lower")[["Player","Teams","Year"]].last().reset_index())
rows = []
for key, grp in players.groupby("Player_lower"):
    w = grp["weight"].values
    row = {"Player_lower": key}
    for c in STAT_COLS:
        v = grp[c].values; ok = ~np.isnan(v)
        row[c] = np.average(v[ok], weights=w[ok]) if ok.any() else np.nan
    rows.append(row)
career = (pd.DataFrame(rows)
          .merge(latest, on="Player_lower", how="left")
          .set_index("Player_lower"))
GLOBAL_AVG = career[STAT_COLS].mean()
print(f"  {len(career):,} players in database")

# ── Train model ───────────────────────────────────────────────
print("Training model …")
scores_tr = scores_all[
    ~((scores_all["Year"]==2025) &
      (scores_all["Tournament"]=="Valorant Champions 2025"))].copy()
GK = ["Year","Tournament","Stage","Match Type","Teams"]
MK = ["Year","Tournament","Stage","Match Type"]
ts = players.groupby(GK)[STAT_COLS].mean().reset_index()
sa = ts.rename(columns={"Teams":"Team A",**{c:f"A_{c}" for c in STAT_COLS}})
sb = ts.rename(columns={"Teams":"Team B",**{c:f"B_{c}" for c in STAT_COLS}})
mdf = (scores_tr
       .merge(sa, on=MK+["Team A"], how="inner")
       .merge(sb, on=MK+["Team B"], how="inner"))
mdf["Winner"] = mdf.apply(
    lambda r: 1 if str(r["Match Result"]).startswith(str(r["Team A"])) else 0, axis=1)
for c in STAT_COLS:
    mdf[f"diff_{c}"] = mdf[f"A_{c}"] - mdf[f"B_{c}"]
mdf.dropna(subset=FEAT_COLS, inplace=True)
model = GradientBoostingClassifier(n_estimators=300, max_depth=4,
                                   learning_rate=0.05, random_state=42)
cv = cross_val_score(model, mdf[FEAT_COLS].values, mdf["Winner"].values,
                     cv=5, scoring="accuracy")
model.fit(mdf[FEAT_COLS].values, mdf["Winner"].values)
print(f"  CV accuracy: {cv.mean():.3f} ± {cv.std():.3f}")


# ── Lookup & predict ──────────────────────────────────────────
def lookup(name: str):
    """Return (stats, found, display_name, last_team, last_year)."""
    key = name.lower().strip()
    if key in career.index:
        row = career.loc[key]
        return row[STAT_COLS], True, row["Player"], row["Teams"], int(row["Year"])
    return GLOBAL_AVG, False, name, "Unknown", 0

def team_vector(roster: list):
    stats, info = [], []
    for p in roster:
        s, found, disp, last_team, last_yr = lookup(p)
        stats.append(s)
        info.append({"name": p, "display": disp, "found": found,
                     "last_team": last_team, "last_year": last_yr,
                     **{c: s[c] for c in STAT_COLS}})
    return pd.DataFrame([s for s in stats])[STAT_COLS].mean(), info

def predict_match(team_a: str, roster_a: list, team_b: str, roster_b: list):
    sa, info_a = team_vector(roster_a)
    sb, info_b = team_vector(roster_b)
    feat = {**{f"A_{c}": sa[c] for c in STAT_COLS},
            **{f"B_{c}": sb[c] for c in STAT_COLS},
            **{f"diff_{c}": sa[c]-sb[c] for c in STAT_COLS}}
    X = np.array([[feat[c] for c in FEAT_COLS]])
    proba = model.predict_proba(X)[0]
    return {
        "pa": proba[1], "pb": proba[0],
        "winner": team_a if proba[1] > 0.5 else team_b,
        "sa": sa, "sb": sb,
        "info_a": info_a, "info_b": info_b,
    }


# ── Visualization ──────────────────────────────────────────────
def visualize_match(team_a: str, roster_a: list,
                    team_b: str, roster_b: list,
                    result: dict, filename: str = "match_prediction.png"):

    pa, pb = result["pa"], result["pb"]
    sa, sb = result["sa"], result["sb"]
    info_a, info_b = result["info_a"], result["info_b"]
    winner = result["winner"]
    conf   = max(pa, pb)

    fig = plt.figure(figsize=(20, 14), facecolor=BG)
    gs  = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35,
                   left=0.04, right=0.96, top=0.88, bottom=0.04)

    # ── Header banner ───────────────────────────────────────
    fig.text(0.5, 0.95, "MATCH PREDICTION", ha="center", fontsize=13,
             fontweight="bold", color=TEXT_SEC, family="monospace")
    fig.text(0.5, 0.915,
             f"{team_a.upper()}  vs  {team_b.upper()}",
             ha="center", fontsize=26, fontweight="bold", color=TEXT_PRI,
             family="monospace")
    fig.text(0.5, 0.885,
             f"Predicted winner:  {winner.upper()}  ·  confidence {conf:.1%}",
             ha="center", fontsize=14,
             color=GOLD, fontweight="bold")

    # Thin red separator
    fig.add_artist(plt.Line2D([0.04,0.96],[0.875,0.875],
                              transform=fig.transFigure, color=VLR_RED, lw=1.5))

    # ── Win probability bar (top, spans full width) ──────────
    ax_bar = fig.add_subplot(gs[0, :])
    ax_bar.set_facecolor(CARD_BG)
    ax_bar.set_xlim(0, 1)
    ax_bar.set_ylim(0, 1)
    ax_bar.axis("off")

    # Blue side (Team A)
    ax_bar.add_patch(Rectangle((0, 0.1), pa, 0.8, color=BLUE, zorder=3, alpha=0.9))
    # Orange side (Team B)
    ax_bar.add_patch(Rectangle((pa, 0.1), pb, 0.8, color=ORANGE, zorder=3, alpha=0.9))
    # Centre divider
    ax_bar.axvline(0.5, color=BG, lw=3, zorder=4)

    ax_bar.text(pa/2, 0.5, f"{team_a}  {pa:.1%}", ha="center", va="center",
                fontsize=14, fontweight="bold", color=BG, zorder=5)
    ax_bar.text(pa + pb/2, 0.5, f"{pb:.1%}  {team_b}", ha="center", va="center",
                fontsize=14, fontweight="bold", color=BG, zorder=5)
    ax_bar.set_title("WIN PROBABILITY", fontsize=9, color=TEXT_SEC, pad=4,
                     family="monospace")

    # ── Roster cards (row 1: left = Team A, right = Team B) ──
    ROSTER_COLS = ["Rating","ACS","KD","KAST","ADR","HS_pct"]
    ROSTER_HDRS = ["Rating","ACS","K/D","KAST%","ADR","HS%"]

    for side, info, col_slice, team_color, team_name in [
        ("A", info_a, slice(0, 1), BLUE,   team_a),
        ("B", info_b, slice(2, 3), ORANGE, team_b),
    ]:
        ax = fig.add_subplot(gs[1, col_slice])
        ax.set_facecolor(CARD_BG)
        ax.axis("off")

        # Team header
        ax.add_patch(FancyBboxPatch((0,0.88), 1, 0.12, boxstyle="round,pad=0.01",
                                    transform=ax.transAxes, clip_on=False,
                                    facecolor=HEADER_BG, edgecolor=team_color, lw=2,
                                    zorder=3))
        ax.text(0.5, 0.94, team_name.upper(), ha="center", va="center",
                fontsize=14, fontweight="bold", color=team_color,
                transform=ax.transAxes, family="monospace")

        # Column headers
        n_cols = len(ROSTER_COLS)
        col_positions = np.linspace(0.28, 0.98, n_cols)
        ax.text(0.14, 0.82, "Player", ha="center", va="center",
                fontsize=8, color=TEXT_SEC, transform=ax.transAxes, fontweight="bold")
        for xc, h in zip(col_positions, ROSTER_HDRS):
            ax.text(xc, 0.82, h, ha="center", va="center",
                    fontsize=7.5, color=TEXT_SEC, transform=ax.transAxes, fontweight="bold")

        # Divider line
        ax.plot([0, 1], [0.80, 0.80], color=DIVIDER, lw=0.8, transform=ax.transAxes)

        # Player rows
        row_ys = np.linspace(0.68, 0.10, len(info))
        for p_info, ry in zip(info, row_ys):
            name_color = TEXT_PRI if p_info["found"] else BORDER_ERR
            flag = "" if p_info["found"] else " *"
            ax.text(0.14, ry, p_info["display"]+flag, ha="center", va="center",
                    fontsize=9, color=name_color, transform=ax.transAxes,
                    fontweight="bold")
            for xc, sc_key in zip(col_positions, ROSTER_COLS):
                val = p_info[sc_key]
                ax.text(xc, ry, f"{val:.1f}", ha="center", va="center",
                        fontsize=8, color=TEXT_SEC, transform=ax.transAxes)

        # Last seen footnote
        ax.text(0.5, 0.02,
                "* Not in database — global avg used",
                ha="center", va="center", fontsize=6.5, color=TEXT_SEC,
                transform=ax.transAxes, style="italic")

        for spine in ax.spines.values():
            spine.set_edgecolor(team_color); spine.set_linewidth(1.5); spine.set_visible(True)

    # ── Stat comparison bar chart (centre, row 1) ────────────
    ax_cmp = fig.add_subplot(gs[1, 1])
    ax_cmp.set_facecolor(CARD_BG)
    for spine in ax_cmp.spines.values():
        spine.set_edgecolor(DIVIDER); spine.set_linewidth(1); spine.set_visible(True)

    stat_names = [STAT_LABELS[s] for s in DISPLAY_STATS]
    vals_a     = [sa[s] for s in DISPLAY_STATS]
    vals_b     = [sb[s] for s in DISPLAY_STATS]
    y_pos      = np.arange(len(DISPLAY_STATS))

    bars_a = ax_cmp.barh(y_pos+0.20, vals_a, height=0.36, color=BLUE,   alpha=0.88, zorder=3)
    bars_b = ax_cmp.barh(y_pos-0.20, vals_b, height=0.36, color=ORANGE, alpha=0.88, zorder=3)

    for bar, v in zip(bars_a, vals_a):
        ax_cmp.text(bar.get_width()+0.8, bar.get_y()+bar.get_height()/2,
                    f"{v:.2f}", va="center", fontsize=7.5, color=BLUE)
    for bar, v in zip(bars_b, vals_b):
        ax_cmp.text(bar.get_width()+0.8, bar.get_y()+bar.get_height()/2,
                    f"{v:.2f}", va="center", fontsize=7.5, color=ORANGE)

    ax_cmp.set_yticks(y_pos)
    ax_cmp.set_yticklabels(stat_names, fontsize=8, color=TEXT_SEC)
    ax_cmp.tick_params(colors=TEXT_SEC)
    ax_cmp.set_facecolor(CARD_BG)
    ax_cmp.grid(axis="x", color=DIVIDER, alpha=0.5, zorder=0)
    ax_cmp.set_title("TEAM AVG STAT COMPARISON", fontsize=9,
                     color=TEXT_SEC, family="monospace", pad=8)
    ax_cmp.legend([mpatches.Patch(color=BLUE), mpatches.Patch(color=ORANGE)],
                  [team_a, team_b], fontsize=8, loc="lower right",
                  facecolor=CARD_BG, edgecolor=DIVIDER, labelcolor=TEXT_PRI)

    # ── Stat advantage panel (row 2, full width) ─────────────
    ax_adv = fig.add_subplot(gs[2, :])
    ax_adv.set_facecolor(CARD_BG)
    ax_adv.axis("off")
    ax_adv.set_title("STAT ADVANTAGE  (Team A − Team B, normalized to team avg)",
                     fontsize=9, color=TEXT_SEC, family="monospace", pad=8)
    for spine in ax_adv.spines.values():
        spine.set_visible(True); spine.set_edgecolor(DIVIDER)

    adv_stats = STAT_COLS[:-1]   # all except Rounds_Played
    adv_labels = ["Rating","ACS","K/D","KAST%","ADR","KPR","FK Rate","FD Rate","HS%","Clutch%"]
    diffs  = [sa[s]-sb[s] for s in adv_stats]
    # normalize each diff by global std so bars are comparable
    stds   = [career[s].std() for s in adv_stats]
    norm_d = [d/st if st>0 else 0 for d,st in zip(diffs, stds)]

    x_pos  = np.arange(len(adv_stats))
    colors = [BLUE if d>=0 else ORANGE for d in norm_d]
    bars   = ax_adv.bar(x_pos, norm_d, color=colors, alpha=0.85, zorder=3,
                        width=0.6, edgecolor=BG, linewidth=0.5)
    ax_adv.axhline(0, color=TEXT_SEC, lw=1.0, zorder=4)
    ax_adv.set_xticks(x_pos)
    ax_adv.set_xticklabels(adv_labels, fontsize=8.5, color=TEXT_SEC)
    ax_adv.tick_params(colors=TEXT_SEC)
    ax_adv.set_facecolor(CARD_BG)
    ax_adv.grid(axis="y", color=DIVIDER, alpha=0.5, zorder=0)

    for bar, d, raw in zip(bars, norm_d, diffs):
        va = "bottom" if d >= 0 else "top"
        offset = 0.04 if d >= 0 else -0.04
        ax_adv.text(bar.get_x()+bar.get_width()/2, bar.get_height()+offset,
                    f"{raw:+.3f}", ha="center", va=va, fontsize=7,
                    color=BLUE if d>=0 else ORANGE)

    # Advantage label
    a_adv = sum(1 for d in norm_d if d > 0)
    b_adv = sum(1 for d in norm_d if d < 0)
    ax_adv.text(0.02, 0.93,
                f"← {team_b} leads in {b_adv}/10 stats",
                transform=ax_adv.transAxes, fontsize=8, color=ORANGE, va="top")
    ax_adv.text(0.98, 0.93,
                f"{team_a} leads in {a_adv}/10 stats →",
                transform=ax_adv.transAxes, fontsize=8, color=BLUE, va="top", ha="right")
    ax_adv.text(0.5, 0.93,
                f"Bars above 0 → {team_a} advantage  |  Below 0 → {team_b} advantage",
                transform=ax_adv.transAxes, fontsize=7.5, color=TEXT_SEC,
                va="top", ha="center", style="italic")

    fig.savefig(filename, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"Saved → {filename}")
    plt.show()


# ═══════════════════════════════════════════════════════════════
# MATCH: NRG vs PRX (with roster changes)
# ═══════════════════════════════════════════════════════════════

TEAM_A  = "NRG"
ROSTER_A = [
    "Ethan",   # stayed
    "skuba",   # stayed
    "mada",    # stayed
    "brawk",   # stayed
    "Keiko",   # new (replaces s0m, from Team Liquid)
]

TEAM_B  = "Paper Rex"
ROSTER_B = [
    "invy",       # new (replaces PatMen, from Team Secret)
    "f0rsakeN",   # stayed
    "Jinggg",     # stayed
    "d4v41",      # stayed
    "something",  # stayed
]

print(f"\nPredicting: {TEAM_A} vs {TEAM_B}")
print(f"  {TEAM_A} roster : {ROSTER_A}")
print(f"  {TEAM_B} roster : {ROSTER_B}")

result = predict_match(TEAM_A, ROSTER_A, TEAM_B, ROSTER_B)

print(f"\n  {TEAM_A} win probability : {result['pa']:.1%}")
print(f"  {TEAM_B} win probability : {result['pb']:.1%}")
print(f"  Predicted winner        : {result['winner']}  (confidence {max(result['pa'],result['pb']):.1%})")

print("\nPlayer lookup results:")
for side, info in [("NRG", result["info_a"]), ("PRX", result["info_b"])]:
    print(f"  {side}:")
    for p in info:
        status = f"last on {p['last_team']} ({p['last_year']})" if p["found"] else "NOT FOUND – global avg"
        print(f"    {p['display']:<12}  Rating={p['Rating']:.3f}  ACS={p['ACS']:.1f}  K/D={p['KD']:.3f}  {status}")

visualize_match(TEAM_A, ROSTER_A, TEAM_B, ROSTER_B, result,
                filename="nrg_vs_prx_prediction.png")
