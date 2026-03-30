"""
VCT Champions 2025 — Full Tournament Simulator
================================================
Uses ONLY 2021-2024 data (pre-Champions 2025) to build team strength models,
then simulates the entire tournament (group stage + playoffs) via Monte Carlo.

Format:
  - Group Stage : 4 groups of 4 teams, double-elimination (BO3)
  - Playoffs    : 8 teams, double-elimination (BO3 / BO5 grand final)
  - Top 2 from each group advance; seeded into upper bracket by group finish.

No actual Champions 2025 results used — everything is simulated from scratch.
"""

import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — no display needed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from zipfile import ZipFile
from collections import defaultdict

rng = np.random.default_rng(42)

# ── Palette ───────────────────────────────────────────────────
BG       = "#0d1117"
CARD_BG  = "#161b22"
HDR_BG   = "#1f2937"
DIVIDER  = "#30363d"
VLR_RED  = "#ff4655"
TEXT_PRI = "#e6edf3"
TEXT_SEC = "#8b949e"
GOLD     = "#e3b341"

REGION_CLR = {
    "Americas": "#79c0ff",
    "EMEA":     "#ffa657",
    "Pacific":  "#3fb950",
    "China":    "#e3b341",
}

# ── Config ─────────────────────────────────────────────────────
ZIP_PATH    = "valorant-dataset.zip"
TRAIN_YEARS = [2021, 2022, 2023, 2024]
YEAR_WEIGHTS = {2021: 0.20, 2022: 0.40, 2023: 0.60, 2024: 0.85}
N_SIMS = 20_000


# ── Team registry ─────────────────────────────────────────────
# region + dataset aliases (to handle rebrands)
TEAMS = {
    "Paper Rex":            {"region": "Pacific",  "aliases": ["Paper Rex"]},
    "GIANTX":               {"region": "EMEA",     "aliases": ["GIANTX"]},
    "Xi Lai Gaming":        {"region": "China",    "aliases": ["Xi Lai Gaming"]},
    "Sentinels":            {"region": "Americas", "aliases": ["Sentinels"]},
    "NRG":                  {"region": "Americas", "aliases": ["NRG Esports", "NRG", "Mega Minors"]},
    "EDward Gaming":        {"region": "China",    "aliases": ["EDward Gaming"]},
    "Team Liquid":          {"region": "EMEA",     "aliases": ["Team Liquid"]},
    "DRX":                  {"region": "Pacific",  "aliases": ["DRX"]},
    "Dragon Ranger Gaming": {"region": "China",    "aliases": ["Dragon Ranger Gaming"]},
    "T1":                   {"region": "Pacific",  "aliases": ["T1"]},
    "G2 Esports":           {"region": "EMEA",     "aliases": ["G2 Esports"]},
    "Team Heretics":        {"region": "EMEA",     "aliases": ["Team Heretics"]},
    "Bilibili Gaming":      {"region": "China",    "aliases": ["Bilibili Gaming"]},
    "MIBR":                 {"region": "Americas", "aliases": ["MIBR"]},
    "Rex Regum Qeon":       {"region": "Pacific",  "aliases": ["Rex Regum Qeon"]},
    "FNATIC":               {"region": "EMEA",     "aliases": ["FNATIC", "Fnatic"]},
}

# ── Group Stage draw (actual pre-tournament draw — NOT results) ─
# First WB match is 1v2, second is 3v4 within each group
GROUPS = {
    "A": ["Paper Rex",   "Xi Lai Gaming", "GIANTX",               "Sentinels"],
    "B": ["NRG",         "EDward Gaming", "Team Liquid",           "DRX"],
    "C": ["Dragon Ranger Gaming", "T1",  "G2 Esports",            "Team Heretics"],
    "D": ["Bilibili Gaming",      "MIBR","Rex Regum Qeon",         "FNATIC"],
}
# First pair = WB match 1, second pair = WB match 2
GROUP_PAIRINGS = {
    "A": [("Paper Rex", "Xi Lai Gaming"), ("GIANTX", "Sentinels")],
    "B": [("NRG", "EDward Gaming"),       ("Team Liquid", "DRX")],
    "C": [("Dragon Ranger Gaming", "T1"), ("G2 Esports", "Team Heretics")],
    "D": [("Bilibili Gaming", "MIBR"),    ("Rex Regum Qeon", "FNATIC")],
}

# ── Playoff cross-seeding (A#1 vs C#1, D#1 vs B#2, B#1 vs A#2, C#2 vs D#2) ─
# (G, seed) pairs defining upper-bracket QF opponents
UQF_PAIRINGS = [
    (("A", 1), ("C", 1)),
    (("D", 1), ("B", 2)),
    (("B", 1), ("A", 2)),
    (("C", 2), ("D", 2)),
]


# ══════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════

def read_zip(internal):
    with ZipFile(ZIP_PATH) as z:
        with z.open(internal) as f:
            return pd.read_csv(f)

print("Loading 2021–2024 data …")
maps_l, players_l = [], []
for yr in TRAIN_YEARS:
    try:
        df = read_zip(f"vct_{yr}/matches/maps_scores.csv")
        df["Year"] = yr; maps_l.append(df)
    except KeyError: pass
    try:
        df = read_zip(f"vct_{yr}/players_stats/players_stats.csv")
        df["Year"] = yr; players_l.append(df)
    except KeyError: pass

maps_all    = pd.concat(maps_l,    ignore_index=True)
players_all = pd.concat(players_l, ignore_index=True)
print(f"  Maps: {len(maps_all):,}  |  Players: {len(players_all):,}")


# ══════════════════════════════════════════════════════════════
# TEAM STRENGTH MODEL
# ══════════════════════════════════════════════════════════════

def _build_maps_index():
    """Pre-process maps_all into vectorized form for fast team lookups."""
    df = maps_all.copy()
    df["w"] = df["Year"].map(YEAR_WEIGHTS).fillna(0.5)
    df["total"] = df["Team A Score"] + df["Team B Score"]
    # Side A view
    a = df[["Team A","Team B","Team A Score","Team B Score",
            "Team A Attacker Score","Team A Defender Score","total","w"]].copy()
    a.columns = ["team","opp","score","opp_score","atk","def","rounds","w"]
    a["win"] = (a["score"] > a["opp_score"]).astype(int)
    # Side B view
    b = df[["Team B","Team A","Team B Score","Team A Score",
            "Team B Attacker Score","Team B Defender Score","total","w"]].copy()
    b.columns = ["team","opp","score","opp_score","atk","def","rounds","w"]
    b["win"] = (b["score"] > b["opp_score"]).astype(int)
    return pd.concat([a, b], ignore_index=True)

_MAPS_IDX = _build_maps_index()

def team_map_stats(aliases):
    """Recency-weighted overall map win rate, atk_wr, def_wr."""
    df = _MAPS_IDX[_MAPS_IDX["team"].isin(aliases)]
    if df.empty:
        return {"map_wr": 0.50, "atk_wr": 0.50, "def_wr": 0.50, "n": 0}
    ws           = df["w"]
    total_rounds = (df["rounds"] * ws).sum()
    return {
        "map_wr": (df["win"] * ws).sum() / (ws.sum() + 1e-9),
        "atk_wr": np.clip((df["atk"] * ws).sum() / (total_rounds / 2 + 1e-9), 0.1, 0.9),
        "def_wr": np.clip((df["def"] * ws).sum() / (total_rounds / 2 + 1e-9), 0.1, 0.9),
        "n": len(df),
    }


def team_player_stats(aliases):
    """Recency-weighted ACS, KAST, Rating, Clutch from player data."""
    mask = players_all["Teams"].isin(aliases)
    df   = players_all[mask].copy()
    if df.empty:
        return {"acs": 220.0, "kast": 0.72, "rating": 1.0, "clutch": 0.25}
    df["w"] = df["Year"].map(YEAR_WEIGHTS).fillna(0.5)

    def snum(col):
        if col not in df.columns: return pd.Series([np.nan]*len(df))
        return pd.to_numeric(df[col].astype(str).str.replace("%","").str.strip(),
                             errors="coerce")

    df["_acs"]    = snum("Average Combat Score")
    df["_kast"]   = snum("Kill, Assist, Trade, Survive %") / 100
    df["_rating"] = snum("Rating")
    df["_clutch"] = snum("Clutch Success %") / 100

    def wavg(col):
        v = df[["w", col]].dropna()
        if v.empty: return np.nan
        return (v[col] * v["w"]).sum() / (v["w"].sum() + 1e-9)

    return {
        "acs":    wavg("_acs")    or 220.0,
        "kast":   np.clip(wavg("_kast")   or 0.72, 0.50, 0.90),
        "rating": wavg("_rating") or 1.0,
        "clutch": np.clip(wavg("_clutch") or 0.25, 0.05, 0.60),
    }


print("Building team profiles …")
raw_stats = {}
for name, info in TEAMS.items():
    mp = team_map_stats(info["aliases"])
    pp = team_player_stats(info["aliases"])
    raw_stats[name] = {**mp, **pp}

# Normalise each metric using global mean/std across all 16 teams
# so that above-average teams get > 1.0 and below-average get < 1.0
metrics  = ["map_wr", "atk_wr", "def_wr", "acs", "kast", "rating"]
vals     = {m: [raw_stats[t][m] for t in TEAMS] for m in metrics}
mu       = {m: np.mean(vals[m]) for m in metrics}
sd       = {m: np.std(vals[m])  + 1e-9 for m in metrics}

def z(team, metric):
    return (raw_stats[team][metric] - mu[metric]) / sd[metric]

# Composite strength — higher z-score = stronger team
# Weights: 25% map_wr, 15% atk, 15% def, 25% ACS, 15% KAST, 5% Rating
WEIGHTS = {"map_wr": 0.25, "atk_wr": 0.15, "def_wr": 0.15,
           "acs": 0.25, "kast": 0.15, "rating": 0.05}
STRENGTH = {}
for t in TEAMS:
    s = sum(WEIGHTS[m] * z(t, m) for m in WEIGHTS)
    STRENGTH[t] = s   # raw z-score composite (mean 0, std ~1)

# Scale to [0.5, 2.0] range for cleaner probability maths
s_min = min(STRENGTH.values())
s_max = max(STRENGTH.values())
for t in TEAMS:
    STRENGTH[t] = 0.5 + 1.5 * (STRENGTH[t] - s_min) / (s_max - s_min + 1e-9)

print("  Team strength scores:")
for t, s in sorted(STRENGTH.items(), key=lambda x: -x[1]):
    region = TEAMS[t]["region"]
    print(f"    {t:<25} {s:.3f}  [{region}]  "
          f"(map_wr={raw_stats[t]['map_wr']:.1%}  "
          f"ACS={raw_stats[t]['acs']:.0f}  n={raw_stats[t]['n']})")


# ══════════════════════════════════════════════════════════════
# MATCH SIMULATION HELPERS
# ══════════════════════════════════════════════════════════════

def p_win_map(t_a, t_b):
    """P(team A wins a single map) from strength ratio."""
    sa, sb = STRENGTH[t_a], STRENGTH[t_b]
    return sa / (sa + sb)

def p_win_bo3(t_a, t_b):
    """P(team A wins BO3) = p²(3-2p)."""
    p = p_win_map(t_a, t_b)
    return p * p * (3 - 2 * p)

def p_win_bo5(t_a, t_b):
    """P(team A wins BO5)."""
    p  = p_win_map(t_a, t_b)
    q  = 1 - p
    return p**3 * (1 + 3*q + 6*q**2)

def sim_match(t_a, t_b, bo=3):
    """Randomly simulate a match. Returns winner."""
    p = p_win_bo3(t_a, t_b) if bo == 3 else p_win_bo5(t_a, t_b)
    return t_a if rng.random() < p else t_b


# ══════════════════════════════════════════════════════════════
# GROUP STAGE SIMULATION
# ══════════════════════════════════════════════════════════════

def simulate_group(group_name):
    """
    Double-elimination within a group of 4 teams.
    Returns (seed1, seed2) — the two teams that advance.

    WB Match 1 (wb1): pair1[0] vs pair1[1]
    WB Match 2 (wb2): pair2[0] vs pair2[1]
    LB Match 1 (lb1): loser(wb1) vs loser(wb2)      — elimination
    WB Final  (wbf):  winner(wb1) vs winner(wb2)     — determines group #1
    LB Final  (lbf):  winner(lb1) vs loser(wbf)      — determines group #2
    """
    p1, p2 = GROUP_PAIRINGS[group_name]
    wb1_w  = sim_match(*p1)
    wb1_l  = p1[1] if wb1_w == p1[0] else p1[0]
    wb2_w  = sim_match(*p2)
    wb2_l  = p2[1] if wb2_w == p2[0] else p2[0]

    lb1_w  = sim_match(wb1_l, wb2_l)   # loser is eliminated

    wbf_w  = sim_match(wb1_w, wb2_w)   # group #1 seed
    wbf_l  = wb2_w if wbf_w == wb1_w else wb1_w

    lbf_w  = sim_match(lb1_w, wbf_l)   # group #2 seed

    return wbf_w, lbf_w   # (#1 seed, #2 seed)


# ══════════════════════════════════════════════════════════════
# PLAYOFF SIMULATION (8-team double-elimination)
# ══════════════════════════════════════════════════════════════

def simulate_playoffs(seeds):
    """
    seeds: {("A",1): team, ("A",2): team, ("B",1): ..., ...}
    Runs the full 8-team double-elim bracket.
    Returns champion.

    Upper Bracket:
      QF1: (A,1) vs (C,1)
      QF2: (D,1) vs (B,2)
      QF3: (B,1) vs (A,2)
      QF4: (C,2) vs (D,2)
      SF1: QF1W vs QF2W
      SF2: QF3W vs QF4W
      UF : SF1W vs SF2W  → winner to Grand Final, loser to Lower Final

    Lower Bracket:
      LR1a: QF1L vs QF2L
      LR1b: QF3L vs QF4L
      LR2a: LR1aW vs SF1L
      LR2b: LR1bW vs SF2L
      LR3 : LR2aW vs LR2bW  (lower semi-final)
      LF  : LR3W vs UFL     → winner to Grand Final

    Grand Final (BO5): UF winner vs LF winner → champion
    """
    def s(g, r): return seeds[(g, r)]

    # Upper QFs
    qf1w = sim_match(s("A",1), s("C",1))
    qf1l = s("C",1) if qf1w == s("A",1) else s("A",1)
    qf2w = sim_match(s("D",1), s("B",2))
    qf2l = s("B",2) if qf2w == s("D",1) else s("D",1)
    qf3w = sim_match(s("B",1), s("A",2))
    qf3l = s("A",2) if qf3w == s("B",1) else s("B",1)
    qf4w = sim_match(s("C",2), s("D",2))
    qf4l = s("D",2) if qf4w == s("C",2) else s("C",2)

    # Upper SFs
    sf1w = sim_match(qf1w, qf2w)
    sf1l = qf2w if sf1w == qf1w else qf1w
    sf2w = sim_match(qf3w, qf4w)
    sf2l = qf4w if sf2w == qf3w else qf3w

    # Upper Final
    ufw = sim_match(sf1w, sf2w)
    ufl = sf2w if ufw == sf1w else sf1w   # drops to lower final

    # Lower Bracket R1
    lr1aw = sim_match(qf1l, qf2l)
    lr1bw = sim_match(qf3l, qf4l)

    # Lower Bracket R2 (upper SF losers enter)
    lr2aw = sim_match(lr1aw, sf1l)
    lr2bw = sim_match(lr1bw, sf2l)

    # Lower Semi-Final
    lr3w  = sim_match(lr2aw, lr2bw)

    # Lower Final: lower survivor vs upper final loser
    lfw   = sim_match(lr3w, ufl)

    # Grand Final (BO5)
    champion = sim_match(ufw, lfw, bo=5)
    return champion


# ══════════════════════════════════════════════════════════════
# FULL MONTE CARLO
# ══════════════════════════════════════════════════════════════

print(f"\nRunning {N_SIMS:,} tournament simulations …")
team_names = list(TEAMS.keys())
group_names = ["A", "B", "C", "D"]

# Counters
advance_count   = defaultdict(int)   # team → times reached playoffs
champion_count  = defaultdict(int)   # team → times won tournament
group_wins      = defaultdict(int)   # team → times earned #1 group seed
# Playoff stage reach counts
stage_reach = {t: defaultdict(int) for t in team_names}

for sim_i in range(N_SIMS):
    seeds = {}
    for g in group_names:
        s1, s2 = simulate_group(g)
        seeds[(g, 1)] = s1
        seeds[(g, 2)] = s2
        group_wins[s1] += 1
        advance_count[s1]  += 1
        advance_count[s2]  += 1

    # Determine who is in each playoff role
    def sv(g, r): return seeds[(g, r)]

    # Upper QFs
    def sim_and_track(ta, tb, stage):
        w = sim_match(ta, tb)
        l = tb if w == ta else ta
        stage_reach[w][stage] += 1
        return w, l

    qf1w, qf1l = sim_and_track(sv("A",1), sv("C",1), "UQF")
    qf2w, qf2l = sim_and_track(sv("D",1), sv("B",2), "UQF")
    qf3w, qf3l = sim_and_track(sv("B",1), sv("A",2), "UQF")
    qf4w, qf4l = sim_and_track(sv("C",2), sv("D",2), "UQF")

    sf1w, sf1l = sim_and_track(qf1w, qf2w, "USF")
    sf2w, sf2l = sim_and_track(qf3w, qf4w, "USF")

    ufw, ufl   = sim_and_track(sf1w, sf2w, "UF")
    stage_reach[ufw]["GF"] += 1

    lr1aw, _   = sim_and_track(qf1l, qf2l, "LR1")
    lr1bw, _   = sim_and_track(qf3l, qf4l, "LR1")

    lr2aw, _   = sim_and_track(lr1aw, sf1l, "LR2")
    lr2bw, _   = sim_and_track(lr1bw, sf2l, "LR2")

    lr3w, _    = sim_and_track(lr2aw, lr2bw, "LR3")

    lfw, _     = sim_and_track(lr3w, ufl, "LF")
    stage_reach[lfw]["GF"] += 1

    champion   = sim_match(ufw, lfw, bo=5)
    champion_count[champion] += 1

print("  Done.")

# Derive probabilities
adv_prob   = {t: advance_count[t]  / N_SIMS for t in team_names}
champ_prob = {t: champion_count[t] / N_SIMS for t in team_names}
gw_prob    = {t: group_wins[t]     / N_SIMS for t in team_names}   # #1 seed rate
gf_prob    = {t: stage_reach[t]["GF"] / N_SIMS for t in team_names}

print("\nChampionship probabilities:")
for t, p in sorted(champ_prob.items(), key=lambda x: -x[1]):
    print(f"  {t:<25} {p:.1%}  (GF reach: {gf_prob[t]:.1%}  "
          f"| Advance: {adv_prob[t]:.1%})")


# ══════════════════════════════════════════════════════════════
# MOST LIKELY BRACKET — deterministic "expected" path
# ══════════════════════════════════════════════════════════════

def det_group(group_name):
    """Deterministic group: higher strength always wins."""
    def dwin(a, b): return a if STRENGTH[a] >= STRENGTH[b] else b

    p1, p2 = GROUP_PAIRINGS[group_name]
    wb1_w = dwin(*p1); wb1_l = p1[1] if wb1_w == p1[0] else p1[0]
    wb2_w = dwin(*p2); wb2_l = p2[1] if wb2_w == p2[0] else p2[0]
    lb1_w = dwin(wb1_l, wb2_l)
    wbf_w = dwin(wb1_w, wb2_w)
    wbf_l = wb2_w if wbf_w == wb1_w else wb1_w
    lbf_w = dwin(lb1_w, wbf_l)
    return wbf_w, lbf_w

det_seeds = {}
det_group_results = {}
for g in group_names:
    s1, s2 = det_group(g)
    det_seeds[(g, 1)] = s1
    det_seeds[(g, 2)] = s2
    det_group_results[g] = {
        "teams": GROUPS[g],
        "seed1": s1, "seed2": s2,
    }
    print(f"  Group {g}: #1={s1}  #2={s2}")


def dwin(a, b): return a if STRENGTH[a] >= STRENGTH[b] else b

def det_playoffs(seeds):
    def s(g, r): return seeds[(g, r)]
    qf1w=dwin(s("A",1),s("C",1)); qf1l=s("C",1) if qf1w==s("A",1) else s("A",1)
    qf2w=dwin(s("D",1),s("B",2)); qf2l=s("B",2) if qf2w==s("D",1) else s("D",1)
    qf3w=dwin(s("B",1),s("A",2)); qf3l=s("A",2) if qf3w==s("B",1) else s("B",1)
    qf4w=dwin(s("C",2),s("D",2)); qf4l=s("D",2) if qf4w==s("C",2) else s("C",2)
    sf1w=dwin(qf1w,qf2w); sf1l=qf2w if sf1w==qf1w else qf1w
    sf2w=dwin(qf3w,qf4w); sf2l=qf4w if sf2w==qf3w else qf3w
    ufw=dwin(sf1w,sf2w); ufl=sf2w if ufw==sf1w else sf1w
    lr1aw=dwin(qf1l,qf2l); lr1bw=dwin(qf3l,qf4l)
    lr2aw=dwin(lr1aw,sf1l); lr2bw=dwin(lr1bw,sf2l)
    lr3w=dwin(lr2aw,lr2bw); lfw=dwin(lr3w,ufl)
    champion=dwin(ufw,lfw)
    return {
        "uqf": [(s("A",1),s("C",1),qf1w),(s("D",1),s("B",2),qf2w),
                (s("B",1),s("A",2),qf3w),(s("C",2),s("D",2),qf4w)],
        "usf": [(qf1w,qf2w,sf1w),(qf3w,qf4w,sf2w)],
        "uf":  (sf1w,sf2w,ufw),
        "lr1": [(qf1l,qf2l,lr1aw),(qf3l,qf4l,lr1bw)],
        "lr2": [(lr1aw,sf1l,lr2aw),(lr1bw,sf2l,lr2bw)],
        "lr3": (lr2aw,lr2bw,lr3w),
        "lf":  (lr3w,ufl,lfw),
        "gf":  (ufw,lfw,champion),
    }

det_bracket = det_playoffs(det_seeds)
champion    = det_bracket["gf"][2]
print(f"\n  Most likely champion: {champion}  "
      f"(MC probability: {champ_prob[champion]:.1%})")


# ══════════════════════════════════════════════════════════════
# VISUALISATION
# ══════════════════════════════════════════════════════════════

print("\nDrawing visualisation …")

def team_color(t):
    return REGION_CLR[TEAMS[t]["region"]]

def card(ax, x, y, w, h, team, prob=None, winner=False, seed=None):
    """Draw a team card."""
    ec  = team_color(team) if winner else "#444"
    lw  = 2.2 if winner else 1.0
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                facecolor=CARD_BG, edgecolor=ec, lw=lw, zorder=3))
    fs  = 7.5 if prob is None else 7.0
    label = f"{'★ ' if winner else ''}{team}"
    ax.text(x + 0.03*w, y + h/2, label, va="center", ha="left",
            fontsize=fs, color=TEXT_PRI if winner else TEXT_SEC,
            fontweight="bold" if winner else "normal", zorder=4)
    if prob is not None:
        ax.text(x + w - 0.03*w, y + h/2, f"{prob:.0%}", va="center", ha="right",
                fontsize=6.5, color=team_color(team), zorder=4)
    if seed is not None:
        ax.text(x + w*0.5, y + h/2, f"#{seed}", va="center", ha="center",
                fontsize=6, color="#555", zorder=4)


# ── Figure layout ─────────────────────────────────────────────
fig = plt.figure(figsize=(26, 20), facecolor=BG)
gs_outer = GridSpec(3, 1, figure=fig, height_ratios=[0.6, 3.5, 1.2],
                    hspace=0.12, top=0.97, bottom=0.03, left=0.02, right=0.98)


# ── 0. Header ─────────────────────────────────────────────────
ax_h = fig.add_subplot(gs_outer[0])
ax_h.set_facecolor(BG); ax_h.axis("off")
ax_h.set_xlim(0,1); ax_h.set_ylim(0,1)
ax_h.add_patch(FancyBboxPatch((0,0.05),1,0.90,boxstyle="round,pad=0.02",
               facecolor=HDR_BG, edgecolor=VLR_RED, lw=2))
ax_h.text(0.5,0.72,"VCT CHAMPIONS 2025 — TOURNAMENT SIMULATION",
          ha="center",va="center",fontsize=20,fontweight="bold",
          color=TEXT_PRI,family="monospace")
ax_h.text(0.5,0.38,"Predicted from 2021-2024 data only · No Champions 2025 results used",
          ha="center",va="center",fontsize=10,color=TEXT_SEC)
ax_h.text(0.5,0.18,f"Based on {N_SIMS:,} Monte Carlo tournament simulations",
          ha="center",va="center",fontsize=9,color=TEXT_SEC)


# ── 1. Main content: groups (left) + bracket (right) ──────────
gs_main = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1],
                                  width_ratios=[1, 2.8], wspace=0.06)

# ── 1a. Group stage panels ────────────────────────────────────
gs_grp = GridSpecFromSubplotSpec(4, 1, subplot_spec=gs_main[0], hspace=0.25)

for gi, g in enumerate(group_names):
    ax = fig.add_subplot(gs_grp[gi])
    ax.set_facecolor(CARD_BG); ax.axis("off")
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor(DIVIDER); sp.set_linewidth(1)

    ax.text(0.03, 0.90, f"GROUP {g}", va="top", fontsize=9,
            color=TEXT_SEC, fontweight="bold", family="monospace")

    teams_g   = GROUPS[g]
    s1        = det_group_results[g]["seed1"]
    s2        = det_group_results[g]["seed2"]
    sorted_t  = sorted(teams_g, key=lambda t: -champ_prob[t])

    cell_h = 0.75 / len(teams_g)
    for ti, t in enumerate(sorted_t):
        y  = 0.85 - (ti + 1) * cell_h
        adv = adv_prob[t]
        is_seed1 = (t == s1)
        is_seed2 = (t == s2)
        passes = is_seed1 or is_seed2
        ec = team_color(t) if passes else "#333"
        ax.add_patch(FancyBboxPatch((0.02, y), 0.96, cell_h*0.88,
                     boxstyle="round,pad=0.01", facecolor="#1a1f2a" if passes else "#111",
                     edgecolor=ec, lw=1.2, zorder=3))
        seed_lbl = " #1" if is_seed1 else (" #2" if is_seed2 else "")
        ax.text(0.06, y + cell_h*0.44, t + seed_lbl, va="center",
                fontsize=6.5, color=TEXT_PRI if passes else TEXT_SEC,
                fontweight="bold" if passes else "normal", zorder=4)
        ax.text(0.94, y + cell_h*0.44, f"Adv:{adv:.0%}  🏆{champ_prob[t]:.1%}",
                va="center", ha="right", fontsize=5.8,
                color=team_color(t) if passes else "#555", zorder=4)


# ── 1b. Playoff bracket ───────────────────────────────────────
ax_b = fig.add_subplot(gs_main[1])
ax_b.set_facecolor(BG); ax_b.axis("off")
ax_b.set_xlim(0, 10); ax_b.set_ylim(0, 10)

CW, CH = 2.3, 0.52   # card width and height
GAP    = 0.18

def bcard(ax, x, y, team, prob=None, is_winner=False):
    ec  = team_color(team) if is_winner else "#555"
    lw  = 2.2 if is_winner else 1.0
    ax.add_patch(FancyBboxPatch((x, y), CW, CH, boxstyle="round,pad=0.02",
                 facecolor="#1e2736" if is_winner else CARD_BG,
                 edgecolor=ec, lw=lw, zorder=3))
    lbl = ("★ " if is_winner else "") + team
    ax.text(x + 0.08, y + CH/2, lbl, va="center", ha="left",
            fontsize=6.5, color=TEXT_PRI if is_winner else TEXT_SEC,
            fontweight="bold" if is_winner else "normal", zorder=4)
    if prob is not None:
        pct = champ_prob[team]
        ax.text(x + CW - 0.06, y + CH/2, f"{pct:.0%}", va="center", ha="right",
                fontsize=6, color=team_color(team), zorder=4)

def connector(ax, x0, y0, x1, y1, color="#555", lw=1.0, style="-"):
    xm = (x0 + x1) / 2
    ax.plot([x0, xm, xm, x1], [y0, y0, y1, y1], color=color, lw=lw,
            linestyle=style, zorder=2)

# ── UQF positions (leftmost) ─────────────────────────────────
UQF_X   = 0.0
UQF_YS  = [8.4, 6.7, 5.0, 3.3]   # y positions for 4 UQFs
USF_X   = 2.6
USF_YS  = [7.6, 4.2]
UF_X    = 5.2
UF_Y    = 5.9
GF_X    = 7.8
GF_Y    = 5.2

LR1_X   = 0.0
LR1_YS  = [1.6, 0.0]    # was behind UQF but below
LR2_X   = 2.6
LR2_YS  = [2.0, 0.3]
LR3_X   = 5.2
LR3_Y   = 1.2
LF_X    = 7.8
LF_Y    = 2.0

# Upper bracket label
ax_b.text(0.02, 9.75, "UPPER BRACKET", fontsize=8, color=TEXT_SEC,
          fontweight="bold", family="monospace")
ax_b.text(0.02, 2.55, "LOWER BRACKET", fontsize=8, color=TEXT_SEC,
          fontweight="bold", family="monospace")
ax_b.axhline(2.7, 0, 1, color=DIVIDER, lw=1, linestyle="--")

uqf = det_bracket["uqf"]
usf = det_bracket["usf"]
uf  = det_bracket["uf"]
lr1 = det_bracket["lr1"]
lr2 = det_bracket["lr2"]
lr3 = det_bracket["lr3"]
lf  = det_bracket["lf"]
gf  = det_bracket["gf"]

# Draw UQFs
for i, (ta, tb, w) in enumerate(uqf):
    y = UQF_YS[i]
    bcard(ax_b, UQF_X, y + GAP,  ta, is_winner=(ta==w))
    bcard(ax_b, UQF_X, y - GAP - CH, tb, is_winner=(tb==w))
    ax_b.text(UQF_X + CW/2, y, "UQF", ha="center", va="center",
              fontsize=5.5, color=TEXT_SEC)

# Draw USFs
for i, (ta, tb, w) in enumerate(usf):
    y = USF_YS[i]
    bcard(ax_b, USF_X, y + GAP,      ta, is_winner=(ta==w))
    bcard(ax_b, USF_X, y - GAP - CH, tb, is_winner=(tb==w))
    ax_b.text(USF_X + CW/2, y, "USF", ha="center", va="center",
              fontsize=5.5, color=TEXT_SEC)
    # connectors from UQF winners
    connector(ax_b, UQF_X+CW, UQF_YS[i*2]+GAP+CH/2,
                    USF_X, y+GAP+CH/2, color=team_color(ta), lw=1.2)
    connector(ax_b, UQF_X+CW, UQF_YS[i*2+1]-GAP-CH/2,
                    USF_X, y-GAP-CH/2, color=team_color(tb), lw=1.2)

# Draw Upper Final
ta,tb,w = uf
bcard(ax_b, UF_X, UF_Y + GAP,      ta, is_winner=(ta==w))
bcard(ax_b, UF_X, UF_Y - GAP - CH, tb, is_winner=(tb==w))
ax_b.text(UF_X + CW/2, UF_Y, "UPPER FINAL", ha="center", va="center",
          fontsize=5.5, color=TEXT_SEC)
connector(ax_b, USF_X+CW, USF_YS[0]+GAP+CH/2, UF_X, UF_Y+GAP+CH/2,
          color=team_color(ta), lw=1.2)
connector(ax_b, USF_X+CW, USF_YS[1]+GAP+CH/2, UF_X, UF_Y-GAP-CH/2,
          color=team_color(tb), lw=1.2)

# Draw Lower R1
for i, (ta, tb, w) in enumerate(lr1):
    y = LR1_YS[i]
    bcard(ax_b, LR1_X, y + GAP,      ta, is_winner=(ta==w))
    bcard(ax_b, LR1_X, y - GAP - CH, tb, is_winner=(tb==w))
    ax_b.text(LR1_X + CW/2, y, "LR1", ha="center", va="center",
              fontsize=5.5, color=TEXT_SEC)

# Draw Lower R2
for i, (ta, tb, w) in enumerate(lr2):
    y = LR2_YS[i]
    bcard(ax_b, LR2_X, y + GAP,      ta, is_winner=(ta==w))
    bcard(ax_b, LR2_X, y - GAP - CH, tb, is_winner=(tb==w))
    ax_b.text(LR2_X + CW/2, y, "LR2", ha="center", va="center",
              fontsize=5.5, color=TEXT_SEC)
    connector(ax_b, LR1_X+CW, LR1_YS[i]+GAP+CH/2, LR2_X, y+GAP+CH/2,
              color=team_color(ta), lw=1.0, style="--")

# Draw Lower R3
ta,tb,w = lr3
bcard(ax_b, LR3_X, LR3_Y + GAP,      ta, is_winner=(ta==w))
bcard(ax_b, LR3_X, LR3_Y - GAP - CH, tb, is_winner=(tb==w))
ax_b.text(LR3_X + CW/2, LR3_Y, "LR3", ha="center", va="center",
          fontsize=5.5, color=TEXT_SEC)
connector(ax_b, LR2_X+CW, LR2_YS[0]+GAP+CH/2, LR3_X, LR3_Y+GAP+CH/2,
          color=team_color(ta), lw=1.0, style="--")
connector(ax_b, LR2_X+CW, LR2_YS[1]+GAP+CH/2, LR3_X, LR3_Y-GAP-CH/2,
          color=team_color(tb), lw=1.0, style="--")

# Draw Lower Final
ta,tb,w = lf
bcard(ax_b, LF_X, LF_Y + GAP,      ta, is_winner=(ta==w))
bcard(ax_b, LF_X, LF_Y - GAP - CH, tb, is_winner=(tb==w))
ax_b.text(LF_X + CW/2, LF_Y, "LOWER FINAL", ha="center", va="center",
          fontsize=5.5, color=TEXT_SEC)
connector(ax_b, LR3_X+CW, LR3_Y+GAP+CH/2, LF_X, LF_Y+GAP+CH/2,
          color=team_color(ta), lw=1.0, style="--")

# Upper Final loser → Lower Final
connector(ax_b, UF_X+CW, UF_Y-GAP-CH/2, LF_X, LF_Y-GAP-CH/2,
          color=team_color(uf[1]), lw=1.0, style=":")

# Draw Grand Final
ta,tb,champ = gf
bcard(ax_b, GF_X, GF_Y + GAP,      ta, prob=champ_prob[ta], is_winner=(ta==champ))
bcard(ax_b, GF_X, GF_Y - GAP - CH, tb, prob=champ_prob[tb], is_winner=(tb==champ))
ax_b.text(GF_X + CW/2, GF_Y, "GRAND FINAL\n(BO5)", ha="center", va="center",
          fontsize=6, color=GOLD, fontweight="bold")
connector(ax_b, UF_X+CW, UF_Y+GAP+CH/2, GF_X, GF_Y+GAP+CH/2,
          color=team_color(ta), lw=1.5)
connector(ax_b, LF_X+CW, LF_Y+GAP+CH/2, GF_X, GF_Y-GAP-CH/2,
          color=team_color(tb), lw=1.2, style="--")

# Champion label
ax_b.text(GF_X + CW/2, GF_Y + GAP + CH + 0.15,
          f"PREDICTED CHAMPION", ha="center", va="bottom",
          fontsize=7, color=GOLD, fontweight="bold", family="monospace")
ax_b.text(GF_X + CW/2, GF_Y + GAP + CH + 0.55,
          champ, ha="center", va="bottom",
          fontsize=11, color=GOLD, fontweight="bold")


# ── 2. Championship probability bar chart ─────────────────────
ax_c = fig.add_subplot(gs_outer[2])
ax_c.set_facecolor(CARD_BG)
for sp in ax_c.spines.values(): sp.set_edgecolor(DIVIDER)
ax_c.tick_params(colors=TEXT_SEC, labelsize=7.5)
ax_c.set_facecolor(CARD_BG)

sorted_teams = sorted(team_names, key=lambda t: -champ_prob[t])
xs     = np.arange(len(sorted_teams))
colors = [team_color(t) for t in sorted_teams]
bars   = ax_c.bar(xs, [champ_prob[t] for t in sorted_teams],
                  color=colors, alpha=0.85, width=0.7, zorder=3)
ax_c.set_xticks(xs)
ax_c.set_xticklabels([t.replace(" ","\\n") if len(t)>12 else t
                       for t in sorted_teams], rotation=30, ha="right",
                      fontsize=6.5, color=TEXT_SEC)
ax_c.set_ylabel("Championship probability", fontsize=8, color=TEXT_SEC)
ax_c.set_facecolor(CARD_BG)
ax_c.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f"{v:.0%}"))
ax_c.tick_params(colors=TEXT_SEC)
ax_c.grid(axis="y", color=DIVIDER, alpha=0.4, zorder=0)
ax_c.set_title("Championship Win Probability by Team", fontsize=9,
               color=TEXT_SEC, pad=5)
for bar, t in zip(bars, sorted_teams):
    h = bar.get_height()
    ax_c.text(bar.get_x() + bar.get_width()/2, h + 0.001,
              f"{h:.1%}", ha="center", va="bottom",
              fontsize=5.5, color=team_color(t))

# Region legend
handles = [mpatches.Patch(color=c, label=r) for r,c in REGION_CLR.items()]
ax_c.legend(handles=handles, loc="upper right", fontsize=7,
            facecolor=CARD_BG, edgecolor=DIVIDER, labelcolor=TEXT_PRI)

plt.savefig("champions2025_sim.png", dpi=150, bbox_inches="tight", facecolor=BG)
print("Saved → champions2025_sim.png")
plt.show()
