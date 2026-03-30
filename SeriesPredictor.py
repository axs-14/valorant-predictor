"""
Valorant Series Predictor — Round by Round, Map by Map
=======================================================
Uses historical map win rates, attacker/defender splits, and
economy-round (pistol / eco / force / bonus / full) conversion
rates to simulate a best-of-3 series round by round.

Steps:
  1. Build per-team, per-map stats from eco_stats + maps_scores
  2. Derive historical ban/pick tendencies per team
  3. Simulate the ban phase (or accept manual picks)
  4. For each map: Monte Carlo round-by-round simulation
  5. Dashboard visualisation
"""

import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Rectangle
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
BLUE     = "#79c0ff"
ORANGE   = "#ffa657"
GOLD     = "#e3b341"
GREEN    = "#3fb950"

# Economy tier colours (used in round grid)
ECO_COLORS = {
    "PISTOL": "#a78bfa",   # purple
    "ECO":    "#6b7280",   # grey
    "FORCE":  "#f59e0b",   # amber
    "BONUS":  "#10b981",   # teal
    "FULL":   "#3b82f6",   # blue
}

# ── Config ────────────────────────────────────────────────────
ZIP_PATH  = "valorant-dataset.zip"
ALL_YEARS = [2021, 2022, 2023, 2024, 2025]

# Team aliases (handle rebrands)
TEAM_ALIASES = {
    "NRG":        ["NRG Esports", "NRG", "Mega Minors"],
    "Paper Rex":  ["Paper Rex"],
}
TEAM_COLOR = {"NRG": BLUE, "Paper Rex": ORANGE}

# Map pool for 2026 (Ascent, Fracture, Icebox, Lotus, Sunset removed; Breeze added)
MAP_POOL = ["Abyss", "Bind", "Breeze", "Corrode", "Haven", "Pearl", "Split"]

# NOTE: Timeouts — 2 per team per map, +1 extra if overtime is reached.
# Timeouts affect the next round's strategy (opponent has time to prepare counter-strat).
# We cannot model this from available data — acknowledged as a known gap.

# Maps eco_stats 'Type' strings → our state names
TYPE_MAP = {
    "Pistol Won": "PISTOL",
    "Eco (won)":  "ECO",
    "$ (won)":    "FORCE",
    "$$ (won)":   "BONUS",
    "$$$ (won)":  "FULL",
}
N_SIM = 5000   # Monte Carlo runs per map

# ── Recency weights ──────────────────────────────────────────
YEAR_WEIGHTS = {2021: 0.20, 2022: 0.40, 2023: 0.60, 2024: 0.85, 2025: 1.0}

# ── Round-win model weights ────────────────────────────────────
H2H_BLEND      = 0.12    # max H2H signal contribution
PLAYER_WEIGHT  = 0.06    # max player-strength contribution
OP_DEF_BOOST   = 0.04    # DEF FULL/BONUS OP advantage
OP_ATK_PENALTY = 0.02    # ATK FULL/BONUS OP downside
ULT_MAX_BOOST  = 0.03    # max ult-cycle delta
CLUTCH_WEIGHT  = 0.05    # max clutch adjustment
CLUTCH_BASELINE = 0.25   # league-average clutch success
MIN_H2H        = 3       # minimum H2H maps to trust per-map figure

# ── Realistic credit economy model ────────────────────────────
# Source: official Valorant credit rules
ROUND_WIN_CREDITS    = 3000          # flat win bonus
LOSS_CREDITS         = [1800, 2400, 2900]  # 1st, 2nd, 3rd+ consecutive loss
KILL_BONUS_PER_KILL  = 200
AVG_KILLS_WINNER     = 3.5           # avg kills earned by winning team per round
AVG_KILLS_LOSER      = 1.2           # avg kills earned by losing team per round
PLANT_BONUS_PP       = 300           # per player when attacker plants spike
ATK_PLANT_RATE       = 0.42          # default plant rate
# ECO teams on attack plant more often (they sacrifice to bank credits)
ATK_PLANT_RATE_BY_STATE = {
    "PISTOL": 0.35, "ECO": 0.60, "FORCE": 0.48, "BONUS": 0.44, "FULL": 0.42,
}
PISTOL_CREDITS       = 800           # credits at start of each half
CREDITS_CAP          = 9000          # hard cap per player

# Buy-decision thresholds (average credits per player)
BUY_THRESH_FULL  = 3900   # rifle + heavy armor (Phantom/Vandal + Heavy Shield)
BUY_THRESH_BONUS = 5000   # full buy + extra util/op (rare; only after pistol+eco wins)
# below FULL → team evaluates whether to SAVE or FORCE

# Average spend per round type
BUY_COST = {
    "PISTOL": 700,    # Sheriff/Frenzy + light util
    "FULL":   3900,
    "BONUS":  4800,   # Full kit + operator/extra util (pistol winner R3)
    "FORCE":  1800,   # Spectre/Guardian + light armor
    "ECO":    300,    # Classic save
}

def decide_buy(credits: float, loss_streak: int) -> str:
    """
    Realistic Valorant buy decision:
    - FULL  : can afford rifle + heavy armor (≥ 3900)
    - BONUS : has so many credits from win streak that they splurge (≥ 5000)
    - ECO   : saving so they can full buy NEXT round
    - FORCE : can't full buy now and can't reach full buy through saving either
    """
    if credits >= BUY_THRESH_BONUS:
        return "BONUS"
    if credits >= BUY_THRESH_FULL:
        return "FULL"
    # Check whether saving lets you full buy next round
    after_save       = max(credits - BUY_COST["ECO"], 0)
    next_loss_bonus  = LOSS_CREDITS[min(loss_streak, 2)]
    can_full_next    = (after_save + next_loss_bonus) >= BUY_THRESH_FULL
    if can_full_next:
        return "ECO"   # Smart save — full buy guaranteed next round
    # Can't reach full buy by saving → force it
    return "FORCE"

def advance_credits(credits: float, state: str, won: bool,
                    loss_streak: int, is_attacker: bool) -> float:
    """Compute credits going into the NEXT round after this round resolves."""
    remaining = max(credits - BUY_COST.get(state, 0), 0)
    # State-specific plant rate
    plant_rate = ATK_PLANT_RATE_BY_STATE.get(state, ATK_PLANT_RATE)
    if won:
        income = ROUND_WIN_CREDITS + AVG_KILLS_WINNER * KILL_BONUS_PER_KILL
        if is_attacker:
            income += PLANT_BONUS_PP * plant_rate
    else:
        streak_idx = min(loss_streak - 1, 2)
        income = LOSS_CREDITS[max(streak_idx, 0)]
        income += AVG_KILLS_LOSER * KILL_BONUS_PER_KILL
        if is_attacker:
            # ECO teams often plant before losing to bank credits
            income += PLANT_BONUS_PP * plant_rate * 0.4
    return min(remaining + income, CREDITS_CAP)


# ── Load data ─────────────────────────────────────────────────
def read_zip(path, internal):
    with ZipFile(path) as z:
        with z.open(internal) as f:
            return pd.read_csv(f)

print("Loading data …")
eco_l, maps_l, draft_l = [], [], []
for yr in ALL_YEARS:
    for lst, name in [(eco_l,"eco_stats"), (maps_l,"maps_scores"), (draft_l,"draft_phase")]:
        try:
            df = read_zip(ZIP_PATH, f"vct_{yr}/matches/{name}.csv")
            df["Year"] = yr; lst.append(df)
        except KeyError: pass

eco_all   = pd.concat(eco_l,   ignore_index=True)
maps_all  = pd.concat(maps_l,  ignore_index=True)
draft_all = pd.concat(draft_l, ignore_index=True)

# Load player stats
players_l = []
for yr in ALL_YEARS:
    try:
        df = read_zip(ZIP_PATH, f"vct_{yr}/players_stats/players_stats.csv")
        df["Year"] = yr; players_l.append(df)
    except KeyError: pass
players_all = pd.concat(players_l, ignore_index=True)
print(f"  Eco rows: {len(eco_all):,}  |  Map rows: {len(maps_all):,}  |  "
      f"Draft rows: {len(draft_all):,}  |  Player rows: {len(players_all):,}")


# ── Build team profiles ───────────────────────────────────────

def get_alias_mask(df, col, team_name):
    aliases = TEAM_ALIASES.get(team_name, [team_name])
    return df[col].isin(aliases)

MIN_ECO_ROUNDS  = 20    # below this, fall back fully to overall
SHRINK_BASELINE = 80    # rounds at which map-specific weight reaches ~50%
# Blending: w_map = n / (n + SHRINK_BASELINE), so sparse maps lean toward overall

def build_eco_profile(team_name: str) -> dict:
    """
    Returns dict: {map: {eco_state: win_rate}}
    eco_state in {PISTOL, ECO, FORCE, BONUS, FULL}
    Win rate = Won / Initiated (Pistol: Won / 2)
    Falls back to overall if map-specific data is sparse.
    """
    mask  = get_alias_mask(eco_all, "Team", team_name)
    df    = eco_all[mask].copy()
    df    = df[df["Map"] != "All Maps"]
    df["State"]  = df["Type"].map(TYPE_MAP)
    df    = df.dropna(subset=["State"])
    # Recency weighting
    df["Weight"] = df["Year"].map(YEAR_WEIGHTS).fillna(0.20)

    # ── Overall win rates (used as Bayesian prior) ────────────
    overall = {}
    for state, sgrp in df.groupby("State"):
        if state == "PISTOL":
            won   = (sgrp["Won"]  * sgrp["Weight"]).sum()
            total = (sgrp["Weight"] * 2).sum()
            wr    = won / total if total > 0 else 0.5
        else:
            init  = (sgrp["Initiated"] * sgrp["Weight"]).sum()
            won   = (sgrp["Won"]       * sgrp["Weight"]).sum()
            wr    = won / init if init > 0 else 0.5
        overall[state] = np.clip(wr, 0.05, 0.95)

    # ── Per-map with Bayesian shrinkage + recency weighting ───
    profile = {}
    for map_name, grp in df.groupby("Map"):
        total_rounds = (grp["Initiated"] * grp["Weight"]).sum()
        if total_rounds < MIN_ECO_ROUNDS:
            continue
        w_map = total_rounds / (total_rounds + SHRINK_BASELINE)

        profile[map_name] = {}
        for state, sgrp in grp.groupby("State"):
            if state == "PISTOL":
                won   = (sgrp["Won"]  * sgrp["Weight"]).sum()
                total = (sgrp["Weight"] * 2).sum()
                raw   = won / total if total > 0 else overall.get(state, 0.5)
            else:
                init = (sgrp["Initiated"] * sgrp["Weight"]).sum()
                won  = (sgrp["Won"]       * sgrp["Weight"]).sum()
                raw  = won / init if init > 0 else overall.get(state, 0.5)
            blended = w_map * raw + (1 - w_map) * overall.get(state, 0.5)
            profile[map_name][state] = np.clip(blended, 0.05, 0.95)

        for state in ["PISTOL","ECO","FORCE","BONUS","FULL"]:
            if state not in profile[map_name]:
                profile[map_name][state] = overall.get(state, 0.5)

    profile["_overall"] = overall
    return profile


def build_map_profile(team_name: str) -> dict:
    """
    Returns dict: {map: {atk_wr, def_wr, map_wr, n_maps}}
    Pools appearances as both Team A and Team B.
    """
    aliases = TEAM_ALIASES.get(team_name, [team_name])
    rows = []

    for _, r in maps_all.iterrows():
        w = YEAR_WEIGHTS.get(int(r.get("Year", 2023)), 0.5)
        if r["Team A"] in aliases:
            total = r["Team A Score"] + r["Team B Score"]
            rows.append({
                "Map":    r["Map"],
                "atk":    r["Team A Attacker Score"],
                "def":    r["Team A Defender Score"],
                "rounds": total,
                "win":    1 if r["Team A Score"] > r["Team B Score"] else 0,
                "weight": w,
            })
        elif r["Team B"] in aliases:
            total = r["Team A Score"] + r["Team B Score"]
            rows.append({
                "Map":    r["Map"],
                "atk":    r["Team B Attacker Score"],
                "def":    r["Team B Defender Score"],
                "rounds": total,
                "win":    1 if r["Team B Score"] > r["Team A Score"] else 0,
                "weight": w,
            })

    if not rows:
        return {}

    df = pd.DataFrame(rows)
    profile = {}
    for map_name, grp in df.groupby("Map"):
        wt = grp["weight"]
        total_atk   = (grp["atk"]    * wt).sum()
        total_def   = (grp["def"]    * wt).sum()
        total_rounds = (grp["rounds"] * wt).sum()
        w_sum        = wt.sum()
        profile[map_name] = {
            "atk_wr": np.clip(total_atk  / (total_rounds/2 + 1e-6), 0.1, 0.9),
            "def_wr": np.clip(total_def  / (total_rounds/2 + 1e-6), 0.1, 0.9),
            "map_wr": (grp["win"] * wt).sum() / (w_sum + 1e-9),
            "n_maps": len(grp),
        }
    # overall fallback
    wt           = df["weight"]
    total_atk    = (df["atk"]    * wt).sum()
    total_def    = (df["def"]    * wt).sum()
    total_rds    = (df["rounds"] * wt).sum()
    w_sum        = wt.sum()
    profile["_overall"] = {
        "atk_wr": np.clip(total_atk / (total_rds/2 + 1e-6), 0.1, 0.9),
        "def_wr": np.clip(total_def / (total_rds/2 + 1e-6), 0.1, 0.9),
        "map_wr": (df["win"] * wt).sum() / (w_sum + 1e-9),
        "n_maps": len(df),
    }
    return profile


def build_ban_profile(team_name: str) -> dict:
    """Returns {map: {'ban_rate': float, 'pick_rate': float}}"""
    aliases  = TEAM_ALIASES.get(team_name, [team_name])
    mask     = draft_all["Team"].isin(aliases)
    df       = draft_all[mask]
    n_matches = df.groupby("Action").size().get("ban", 1)   # proxy for match count

    bans  = df[df["Action"]=="ban"]["Map"].value_counts()
    picks = df[df["Action"]=="pick"]["Map"].value_counts()

    total_matches = max(n_matches, 1)
    profile = {}
    for m in MAP_POOL:
        profile[m] = {
            "ban_rate":  bans.get(m, 0)  / total_matches,
            "pick_rate": picks.get(m, 0) / total_matches,
        }
    return profile


def build_player_profile(team_name: str) -> dict:
    """
    Returns recency-weighted team stats from player data.
    Keys: acs, rating, kast, clutch
    """
    aliases = TEAM_ALIASES.get(team_name, [team_name])
    mask    = players_all["Teams"].isin(aliases)
    df      = players_all[mask].copy()
    if df.empty:
        return {"acs": 220.0, "rating": 1.0, "kast": 0.72, "clutch": 0.25}

    df["Weight"] = df["Year"].map(YEAR_WEIGHTS).fillna(0.5)

    def safe_num(col):
        if col not in df.columns: return pd.Series([float("nan")] * len(df))
        s = df[col].astype(str).str.replace("%","").str.strip()
        return pd.to_numeric(s, errors="coerce")

    df["_acs"]    = safe_num("Average Combat Score")
    df["_rating"] = safe_num("Rating")
    df["_kast"]   = safe_num("Kill, Assist, Trade, Survive %") / 100.0
    df["_clutch"] = safe_num("Clutch Success %") / 100.0

    def wavg(col):
        valid = df[["Weight", col]].dropna()
        if valid.empty: return float("nan")
        w = valid["Weight"]
        return (valid[col] * w).sum() / (w.sum() + 1e-9)

    return {
        "acs":    wavg("_acs")    or 220.0,
        "rating": wavg("_rating") or 1.0,
        "kast":   np.clip(wavg("_kast")   or 0.72, 0.50, 0.90),
        "clutch": np.clip(wavg("_clutch") or 0.25, 0.05, 0.60),
    }


def build_h2h_profile(team_a: str, team_b: str) -> dict:
    """
    Direct head-to-head map win rates for team_a vs team_b.
    Returns {map_name: wr_a, "_overall": wr_a_overall}
    """
    aliases_a = TEAM_ALIASES.get(team_a, [team_a])
    aliases_b = TEAM_ALIASES.get(team_b, [team_b])
    rows = []
    for _, r in maps_all.iterrows():
        w = YEAR_WEIGHTS.get(int(r.get("Year", 2023)), 0.5)
        if r["Team A"] in aliases_a and r["Team B"] in aliases_b:
            rows.append({"Map": r["Map"],
                         "win": 1 if r["Team A Score"] > r["Team B Score"] else 0,
                         "weight": w})
        elif r["Team A"] in aliases_b and r["Team B"] in aliases_a:
            rows.append({"Map": r["Map"],
                         "win": 1 if r["Team B Score"] > r["Team A Score"] else 0,
                         "weight": w})
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    profile = {}
    for map_name, grp in df.groupby("Map"):
        if len(grp) < MIN_H2H:
            continue
        w = grp["weight"]
        profile[map_name] = (grp["win"] * w).sum() / (w.sum() + 1e-9)
    w = df["weight"]
    profile["_overall"] = (df["win"] * w).sum() / (w.sum() + 1e-9)
    return profile


# ── Round win probability helpers ─────────────────────────────

def _compute_op_delta(state_a: str, state_b: str, a_is_atk: bool) -> float:
    """OP advantage for FULL/BONUS on defense."""
    a_has_op = state_a in ("FULL", "BONUS")
    b_has_op = state_b in ("FULL", "BONUS")
    if a_has_op and b_has_op:
        return 0.0   # both can OP — effects cancel
    if a_has_op:
        return -OP_ATK_PENALTY if a_is_atk else OP_DEF_BOOST
    if b_has_op:
        return  OP_ATK_PENALTY if a_is_atk else -OP_DEF_BOOST
    return 0.0


def _ult_boost(half_rnd: int, kast: float) -> float:
    """Ult readiness ramps up within each half."""
    ramp = max(0.0, 1.0 - abs(half_rnd - 6) / 6.0)   # peaks at round 6
    return ULT_MAX_BOOST * ramp * (kast - 0.70) / 0.15


def _compute_clutch_delta(state_a: str, state_b: str,
                           clutch_a: float, clutch_b: float) -> float:
    """Clutch bonus when team is in a disadvantaged buy."""
    a_down = state_a in ("ECO", "FORCE") and state_b == "FULL"
    b_down = state_b in ("ECO", "FORCE") and state_a == "FULL"
    if a_down:
        return  CLUTCH_WEIGHT * (clutch_a - CLUTCH_BASELINE) / (CLUTCH_BASELINE + 1e-9)
    if b_down:
        return -CLUTCH_WEIGHT * (clutch_b - CLUTCH_BASELINE) / (CLUTCH_BASELINE + 1e-9)
    return 0.0


print("Building team profiles …")
eco_a        = build_eco_profile("NRG")
eco_b        = build_eco_profile("Paper Rex")
map_a        = build_map_profile("NRG")
map_b        = build_map_profile("Paper Rex")
ban_a        = build_ban_profile("NRG")
ban_b        = build_ban_profile("Paper Rex")
player_prof_a = build_player_profile("NRG")
player_prof_b = build_player_profile("Paper Rex")
h2h_ab        = build_h2h_profile("NRG", "Paper Rex")
print(f"  Done.  H2H maps found: {[k for k in h2h_ab if not k.startswith('_')]}")
print(f"  NRG   player stats: ACS={player_prof_a['acs']:.0f}  KAST={player_prof_a['kast']:.1%}  "
      f"Clutch={player_prof_a['clutch']:.1%}")
print(f"  PRX   player stats: ACS={player_prof_b['acs']:.0f}  KAST={player_prof_b['kast']:.1%}  "
      f"Clutch={player_prof_b['clutch']:.1%}")


# ── Ban-phase simulation ──────────────────────────────────────

def simulate_ban_phase(ban_profile_a: dict, ban_profile_b: dict,
                        available_maps: list,
                        manual_bans_a=None, manual_bans_b=None,
                        manual_picks_a=None, manual_picks_b=None):
    """
    BO3 draft for 7-map pool:
      A ban → B ban → A pick → B pick → A ban → B ban → decider
    Returns (picks, bans_a, bans_b)
    """
    pool   = list(available_maps)
    bans_a = []
    bans_b = []
    picks  = []   # [(map, picked_by)]

    def best_ban(profile, pool_, excluded):
        candidates = [m for m in pool_ if m not in excluded]
        if not candidates:
            return pool_[0]
        scores = {m: profile.get(m, {}).get("ban_rate", 0) for m in candidates}
        return max(scores, key=scores.get)

    def best_pick(profile, pool_):
        if not pool_:
            return pool_[0]
        scores = {m: profile.get(m, {}).get("pick_rate", 0) for m in pool_}
        return max(scores, key=scores.get)

    def do_ban(manual, idx, profile, already):
        m = (manual[idx] if manual and len(manual) > idx
             else best_ban(profile, pool, already))
        pool.remove(m)
        return m

    def do_pick(manual, idx, profile, team_label):
        m = (manual[idx] if manual and len(manual) > idx
             else best_pick(profile, pool))
        pool.remove(m)
        picks.append((m, team_label))

    bans_a.append(do_ban(manual_bans_a, 0, ban_profile_a, bans_a+bans_b))
    bans_b.append(do_ban(manual_bans_b, 0, ban_profile_b, bans_a+bans_b))
    do_pick(manual_picks_a, 0, ban_profile_a, "NRG")
    do_pick(manual_picks_b, 0, ban_profile_b, "Paper Rex")
    bans_a.append(do_ban(manual_bans_a, 1, ban_profile_a, bans_a+bans_b))
    bans_b.append(do_ban(manual_bans_b, 1, ban_profile_b, bans_a+bans_b))

    if pool:                              # 1 map remains → decider
        picks.append((pool[0], "Decider"))

    return picks, bans_a, bans_b


# ── Round win probability ─────────────────────────────────────

def round_win_prob(team_a_state, team_b_state,
                   a_eco, b_eco,
                   a_side_wr, b_side_wr,
                   map_name,
                   *,
                   h2h_wr_a=0.5,           # H2H win rate for team A
                   player_strength_a=0.5,   # composite player strength
                   a_is_atk=True,           # for OP delta
                   kast_a=0.72,             # ult cycle
                   kast_b=0.72,
                   half_rnd=6,
                   clutch_a=0.25,
                   clutch_b=0.25,
                   timeout_pull=0.0):       # pulls p toward 0.5
    """
    P(team A wins this round) combining eco, side, and 6 additional signals.
    """
    def eco_wr(eco_profile, map_n, state):
        mp = eco_profile.get(map_n, eco_profile.get("_overall", {}))
        return mp.get(state, eco_profile.get("_overall", {}).get(state, 0.5))

    wa = eco_wr(a_eco, map_name, team_a_state)
    wb = eco_wr(b_eco, map_name, team_b_state)

    p_eco  = wa / (wa + (1.0 - wb) + 1e-9)
    p_side = a_side_wr / (a_side_wr + b_side_wr + 1e-9)
    p_base = 0.65 * p_eco + 0.35 * p_side

    # ── Additive deltas (each clipped individually) ───────────
    d_h2h    = np.clip(H2H_BLEND    * (h2h_wr_a          - 0.5), -0.05, 0.05)
    d_player = np.clip(PLAYER_WEIGHT * (player_strength_a - 0.5), -0.05, 0.05)
    d_op     = np.clip(_compute_op_delta(team_a_state, team_b_state, a_is_atk),
                       -0.05, 0.05)
    d_ult    = np.clip(_ult_boost(half_rnd, kast_a) - _ult_boost(half_rnd, kast_b),
                       -ULT_MAX_BOOST, ULT_MAX_BOOST)
    d_clutch = np.clip(_compute_clutch_delta(team_a_state, team_b_state,
                                              clutch_a, clutch_b),
                       -0.05, 0.05)

    p = p_base + d_h2h + d_player + d_op + d_ult + d_clutch
    # Timeout effect pulls p toward 0.5
    p = p + timeout_pull * (0.5 - p)

    return float(np.clip(p, 0.05, 0.95))


# ── Single map simulation ─────────────────────────────────────

def simulate_map(map_name, eco_a, eco_b, map_prof_a, map_prof_b,
                 a_attacks_first=True, n_sim=N_SIM,
                 h2h_profile=None, player_prof_a=None, player_prof_b=None):
    """
    Runs N Monte Carlo simulations of a single map.
    Returns per-simulation round-by-round outcomes and scores,
    plus aggregated stats.
    """
    mp_a = map_prof_a.get(map_name, map_prof_a.get("_overall",{}))
    mp_b = map_prof_b.get(map_name, map_prof_b.get("_overall",{}))

    a_atk = mp_a.get("atk_wr", 0.5)
    a_def = mp_a.get("def_wr", 0.5)
    b_atk = mp_b.get("atk_wr", 0.5)
    b_def = mp_b.get("def_wr", 0.5)

    # ── Resolve per-map constants (computed once) ─────────────
    # H2H
    h2h_wr_a = 0.5
    if h2h_profile:
        h2h_wr_a = h2h_profile.get(map_name,
                    h2h_profile.get("_overall", 0.5))
        if isinstance(h2h_wr_a, dict): h2h_wr_a = 0.5

    # Player strength
    pa = player_prof_a or {}
    pb = player_prof_b or {}
    acs_a  = pa.get("acs",    220.0); acs_b  = pb.get("acs",    220.0)
    kast_a = pa.get("kast",   0.72);  kast_b = pb.get("kast",   0.72)
    cl_a   = pa.get("clutch", 0.25);  cl_b   = pb.get("clutch", 0.25)
    player_strength_a = 0.6 * (acs_a  / (acs_a  + acs_b  + 1e-9)) + \
                        0.4 * (kast_a / (kast_a + kast_b + 1e-9))

    # Store results across simulations
    a_wins_sim, b_wins_sim = 0, 0
    round_a_wins = np.zeros(26)
    eco_types_a  = defaultdict(int)
    eco_types_b  = defaultdict(int)
    all_rounds   = []

    for sim_i in range(n_sim):
        score_a, score_b = 0, 0
        credits_a = credits_b = PISTOL_CREDITS
        loss_a, loss_b = 0, 0
        a_first    = a_attacks_first
        sim_rounds = []
        in_ot      = False
        ot_a_first = a_attacks_first
        # Timeout tracking
        timeouts_a = 2; timeouts_b = 2
        ot_to_given = False

        rnd = 0
        while True:
            rnd += 1

            # ── Regular time ────────────────────────────────
            if not in_ot:
                if rnd == 13:
                    a_first   = not a_first
                    credits_a = credits_b = PISTOL_CREDITS
                    loss_a = loss_b = 0

                state_a   = "PISTOL" if rnd in (1, 13) else decide_buy(credits_a, loss_a)
                state_b   = "PISTOL" if rnd in (1, 13) else decide_buy(credits_b, loss_b)
                cur_atk_a = a_first
                if a_first:
                    a_side_wr, b_side_wr = a_atk, b_def
                else:
                    a_side_wr, b_side_wr = a_def, b_atk
                half_rnd = rnd if rnd <= 12 else rnd - 12

            # ── Overtime ──────────────────────────────────────
            else:
                ot_rnd_local = (rnd - 25)
                pair_pos     = ot_rnd_local % 2
                cur_atk_a    = ot_a_first if pair_pos == 0 else not ot_a_first
                if pair_pos == 1:
                    ot_a_first = not ot_a_first
                state_a = state_b = "FULL"
                credits_a = credits_b = 5000
                if cur_atk_a:
                    a_side_wr, b_side_wr = a_atk, b_def
                else:
                    a_side_wr, b_side_wr = a_def, b_atk
                half_rnd = 1   # OT treated as early-half for ult purposes
                # Grant OT timeout once
                if not ot_to_given:
                    timeouts_a += 1; timeouts_b += 1; ot_to_given = True

            # Timeout logic (called on 3+ loss streak)
            timeout_pull = 0.0
            if loss_a >= 3 and timeouts_a > 0:
                timeouts_a -= 1
                timeout_pull += 0.40   # pull A's probability toward 0.5
            if loss_b >= 3 and timeouts_b > 0:
                timeouts_b -= 1
                timeout_pull -= 0.40   # pull B's probability toward 0.5

            # Win probability
            p_a = round_win_prob(state_a, state_b,
                                  eco_a, eco_b,
                                  a_side_wr, b_side_wr, map_name,
                                  h2h_wr_a=h2h_wr_a,
                                  player_strength_a=player_strength_a,
                                  a_is_atk=cur_atk_a,
                                  kast_a=kast_a, kast_b=kast_b,
                                  half_rnd=half_rnd,
                                  clutch_a=cl_a, clutch_b=cl_b,
                                  timeout_pull=timeout_pull)
            a_wins_round = rng.random() < p_a

            sim_rounds.append({
                "round":   rnd,
                "a_wins":  int(a_wins_round),
                "state_a": state_a,
                "state_b": state_b,
                "a_side":  "ATK" if cur_atk_a else "DEF",
                "p_a":     p_a,
                "ot":      in_ot,
            })

            # ── Update scores and credits ────────────────────
            if a_wins_round:
                score_a += 1
                loss_b  += 1; loss_a = 0
                new_a = advance_credits(credits_a, state_a, True,  loss_a, cur_atk_a)
                new_b = advance_credits(credits_b, state_b, False, loss_b, not cur_atk_a)
            else:
                score_b += 1
                loss_a  += 1; loss_b = 0
                new_a = advance_credits(credits_a, state_a, False, loss_a, cur_atk_a)
                new_b = advance_credits(credits_b, state_b, True,  loss_b, not cur_atk_a)
            if not in_ot:
                credits_a, credits_b = new_a, new_b

            # ── Win condition ────────────────────────────────
            if not in_ot:
                if score_a == 12 and score_b == 12:
                    in_ot = True
                    ot_a_first = a_attacks_first
                    continue
                if score_a >= 13 and score_a - score_b >= 1:
                    a_wins_sim += 1; break
                if score_b >= 13 and score_b - score_a >= 1:
                    b_wins_sim += 1; break
            else:
                if score_a - score_b >= 2:
                    a_wins_sim += 1; break
                if score_b - score_a >= 2:
                    b_wins_sim += 1; break
                if rnd > 60:
                    if score_a > score_b: a_wins_sim += 1
                    else:                 b_wins_sim += 1
                    break

        if sim_i == 0:
            all_rounds = sim_rounds

        for r in sim_rounds:
            idx = min(r["round"]-1, len(round_a_wins)-1)
            round_a_wins[idx] += r["a_wins"]
        for r in sim_rounds:
            eco_types_a[r["state_a"]] += 1
            eco_types_b[r["state_b"]] += 1

    # Most likely round-by-round (probability each round is won by A)
    round_probs = round_a_wins / n_sim
    a_map_wr = a_wins_sim / n_sim

    # Reconstruct expected game (deterministic — most likely outcome each round)
    median_rounds = []
    credits_a = credits_b = PISTOL_CREDITS
    loss_a, loss_b = 0, 0
    a_first = a_attacks_first
    score_a, score_b = 0, 0
    in_ot = False
    ot_a_first = a_attacks_first

    for rnd in range(1, 61):
        if not in_ot:
            if rnd == 13:
                a_first   = not a_first
                credits_a = credits_b = PISTOL_CREDITS
                loss_a = loss_b = 0
            state_a   = "PISTOL" if rnd in (1, 13) else decide_buy(credits_a, loss_a)
            state_b   = "PISTOL" if rnd in (1, 13) else decide_buy(credits_b, loss_b)
            cur_atk_a = a_first
            if a_first: a_side_wr, b_side_wr = a_atk, b_def
            else:        a_side_wr, b_side_wr = a_def, b_atk
            half_rnd = rnd if rnd <= 12 else rnd - 12
        else:
            ot_local  = (rnd - 25)
            pair_pos  = ot_local % 2
            cur_atk_a = ot_a_first if pair_pos == 0 else not ot_a_first
            if pair_pos == 1: ot_a_first = not ot_a_first
            state_a = state_b = "FULL"
            credits_a = credits_b = 5000
            if cur_atk_a: a_side_wr, b_side_wr = a_atk, b_def
            else:          a_side_wr, b_side_wr = a_def, b_atk
            half_rnd = 1

        p_a = round_win_prob(state_a, state_b, eco_a, eco_b,
                              a_side_wr, b_side_wr, map_name,
                              h2h_wr_a=h2h_wr_a,
                              player_strength_a=player_strength_a,
                              a_is_atk=cur_atk_a,
                              kast_a=kast_a, kast_b=kast_b,
                              half_rnd=half_rnd,
                              clutch_a=cl_a, clutch_b=cl_b)
        a_wins_round = p_a >= 0.5

        if a_wins_round: score_a += 1
        else:            score_b += 1

        median_rounds.append({
            "round":   rnd,
            "a_wins":  int(a_wins_round),
            "state_a": state_a,
            "state_b": state_b,
            "a_side":  "ATK" if cur_atk_a else "DEF",
            "p_a":     p_a,
            "score_a": score_a,
            "score_b": score_b,
            "ot":      in_ot,
        })

        if not in_ot:
            if a_wins_round:
                loss_b += 1; loss_a = 0
                new_a = advance_credits(credits_a, state_a, True,  0,      cur_atk_a)
                new_b = advance_credits(credits_b, state_b, False, loss_b, not cur_atk_a)
            else:
                loss_a += 1; loss_b = 0
                new_a = advance_credits(credits_a, state_a, False, loss_a, cur_atk_a)
                new_b = advance_credits(credits_b, state_b, True,  0,      not cur_atk_a)
            credits_a, credits_b = new_a, new_b
            if score_a == 12 and score_b == 12:
                in_ot = True; ot_a_first = a_attacks_first
            elif (score_a >= 13 and score_a-score_b >= 1) or \
                 (score_b >= 13 and score_b-score_a >= 1):
                break
        else:
            if score_a - score_b >= 2 or score_b - score_a >= 2:
                break

    return {
        "map": map_name,
        "a_win_prob": a_map_wr,
        "final_score_a": score_a,
        "final_score_b": score_b,
        "rounds": median_rounds,
        "round_a_win_prob": round_probs,
        "eco_dist_a": dict(eco_types_a),
        "eco_dist_b": dict(eco_types_b),
    }


# ── Run simulation ────────────────────────────────────────────

print("Simulating ban phase …")
picks, bans_a, bans_b = simulate_ban_phase(ban_a, ban_b, MAP_POOL)

print(f"  NRG bans:       {bans_a}")
print(f"  Paper Rex bans: {bans_b}")
print(f"  Maps played:    {[p[0] for p in picks]}")

print(f"\nSimulating {N_SIM:,} games per map …")
map_results = []
for i, (map_name, picked_by) in enumerate(picks):
    # Team that picks a map usually defends on it first
    a_atk_first = (picked_by != "NRG")   # if PRX picked, NRG attacks first; if NRG, PRX attacks
    res = simulate_map(map_name, eco_a, eco_b, map_a, map_b,
                       a_attacks_first=a_atk_first,
                       h2h_profile=h2h_ab,
                       player_prof_a=player_prof_a,
                       player_prof_b=player_prof_b)
    res["picked_by"] = picked_by
    map_results.append(res)
    verdict = "NRG wins" if res["a_win_prob"] > 0.5 else "PRX wins"
    print(f"  {map_name:<12} ({picked_by:<12}) → {verdict}  "
          f"({res['a_win_prob']:.1%} NRG  "
          f"| Expected {res['final_score_a']}-{res['final_score_b']})")

# Series win prob (sum over which team wins 2+ maps)
# Simplified: multiply map win probabilities
p_a  = [r["a_win_prob"] for r in map_results]
maps = [r["map"]        for r in map_results]

if len(p_a) >= 3:
    p_nrg_series = (p_a[0]*p_a[1]
                    + p_a[0]*(1-p_a[1])*p_a[2]
                    + (1-p_a[0])*p_a[1]*p_a[2])
else:
    p_nrg_series = np.mean(p_a)

p_prx_series = 1 - p_nrg_series
print(f"\nSeries win probability — NRG: {p_nrg_series:.1%}  |  PRX: {p_prx_series:.1%}")


# ═══════════════════════════════════════════════════════════════
# VISUALISATION
# ═══════════════════════════════════════════════════════════════

print("\nDrawing dashboard …")
n_maps = len(map_results)
fig = plt.figure(figsize=(24, 6 + n_maps * 5.5), facecolor=BG)
fig.patch.set_facecolor(BG)

outer = GridSpec(2 + n_maps, 1, figure=fig,
                 hspace=0.55, top=0.96, bottom=0.02,
                 left=0.04, right=0.96)

# ── 0. Header ────────────────────────────────────────────────
ax_hdr = fig.add_subplot(outer[0])
ax_hdr.set_facecolor(BG); ax_hdr.axis("off")
ax_hdr.set_xlim(0,1); ax_hdr.set_ylim(0,1)

ax_hdr.add_patch(FancyBboxPatch((0,0), 1, 1, boxstyle="round,pad=0.02",
                                 facecolor=HDR_BG, edgecolor=VLR_RED, lw=2.5))

ax_hdr.text(0.5, 0.78, "NRG  vs  PAPER REX", ha="center", va="center",
            fontsize=24, fontweight="bold", color=TEXT_PRI, family="monospace")
ax_hdr.text(0.5, 0.48, "ROUND-BY-ROUND SERIES SIMULATION  ·  Economy-aware Monte Carlo",
            ha="center", va="center", fontsize=11, color=TEXT_SEC)

nrg_str = f"NRG wins series  {p_nrg_series:.1%}"
prx_str = f"{p_prx_series:.1%}  PRX wins series"
ax_hdr.text(0.27, 0.18, nrg_str, ha="center", va="center", fontsize=14,
            fontweight="bold", color=BLUE)
ax_hdr.text(0.5,  0.18, "·", ha="center", va="center", fontsize=14, color=TEXT_SEC)
ax_hdr.text(0.73, 0.18, prx_str, ha="center", va="center", fontsize=14,
            fontweight="bold", color=ORANGE)


# ── 1. Ban Phase ──────────────────────────────────────────────
ax_ban = fig.add_subplot(outer[1])
ax_ban.set_facecolor(CARD_BG); ax_ban.axis("off")
ax_ban.set_xlim(0, len(MAP_POOL)); ax_ban.set_ylim(-0.5, 2.5)
ax_ban.set_title("BAN / PICK PHASE", fontsize=10, color=TEXT_SEC,
                  family="monospace", pad=6, loc="left")
for sp in ax_ban.spines.values():
    sp.set_visible(True); sp.set_edgecolor(DIVIDER); sp.set_linewidth(1)

# Map status (banned / NRG pick / PRX pick / decider)
map_status = {}
for m in bans_a:   map_status[m] = ("BAN", "NRG")
for m in bans_b:   map_status[m] = ("BAN", "Paper Rex")
for m, by in picks:
    if by == "NRG":          map_status[m] = ("PICK", "NRG")
    elif by == "Paper Rex":  map_status[m] = ("PICK", "Paper Rex")
    else:                    map_status[m] = ("DECIDER", "—")

for xi, m in enumerate(MAP_POOL):
    status, by = map_status.get(m, ("BAN", "?"))
    if status == "PICK" and by == "NRG":
        facecolor = "#1e3a5f"; ec = BLUE
    elif status == "PICK" and by == "Paper Rex":
        facecolor = "#3f1f0a"; ec = ORANGE
    elif status == "DECIDER":
        facecolor = "#1a2a1a"; ec = GOLD
    else:
        facecolor = "#111"; ec = "#444"
    ax_ban.add_patch(FancyBboxPatch((xi+0.08, 0.1), 0.84, 1.9,
                                     boxstyle="round,pad=0.04",
                                     facecolor=facecolor, edgecolor=ec, lw=1.8))
    ax_ban.text(xi+0.5, 1.35, m, ha="center", va="center",
                fontsize=8.5, color=TEXT_PRI if status!="BAN" else TEXT_SEC,
                fontweight="bold" if status!="BAN" else "normal")
    lbl = (f"{by}\n{status}" if status=="PICK" else
           f"{by}\nBANS" if status=="BAN" else "DECIDER")
    ax_ban.text(xi+0.5, 0.5, lbl, ha="center", va="center",
                fontsize=6.5, color=ec)


# ── 2. Per-map round grids ────────────────────────────────────

def draw_map_panel(fig, outer_row, result):
    """Draw one map's round-by-round analysis panel."""
    inner = GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer[outer_row],
        width_ratios=[3.5, 1.4, 1.0], wspace=0.35)

    map_name = result["map"]
    rounds   = result["rounds"]
    pa_win   = result["a_win_prob"]
    pb_win   = 1 - pa_win
    winner   = "NRG" if pa_win > 0.5 else "Paper Rex"
    w_color  = BLUE if winner == "NRG" else ORANGE

    # ── 2a. Round grid ───────────────────────────────────────
    ax_grid = fig.add_subplot(inner[0])
    ax_grid.set_facecolor(CARD_BG)
    ax_grid.axis("off")
    for sp in ax_grid.spines.values():
        sp.set_visible(True); sp.set_edgecolor(w_color); sp.set_linewidth(2)

    n_rounds  = len(rounds)
    cell_w, cell_h = 1.0, 1.0
    grid_w, grid_h = n_rounds * cell_w, 3 * cell_h

    ax_grid.set_xlim(0, grid_w + 0.5)
    ax_grid.set_ylim(-0.8, grid_h + 1.2)

    # Title
    ax_grid.set_title(
        f"MAP {result.get('map_num','')}: {map_name.upper()}  "
        f"(Picked by: {result['picked_by']})",
        fontsize=11, color=w_color, fontweight="bold",
        pad=6, family="monospace", loc="left")

    # Row labels
    for ri, label in enumerate(["NRG\nEconomy", "NRG\nATK/DEF", "PRX\nEconomy"]):
        ax_grid.text(-0.1, (2-ri)*cell_h + cell_h/2, label,
                     ha="right", va="center", fontsize=6.5, color=TEXT_SEC)

    half_labels = {0: "HALF 1", 12: "HALF 2"}

    for ci, r in enumerate(rounds):
        rn = r["round"]
        xc = ci * cell_w
        a_wins = r["a_wins"]

        # Highlight round number
        is_pistol = r["state_a"] == "PISTOL" or r["state_b"] == "PISTOL"
        if rn == 13:
            ax_grid.axvline(xc, color="#555", lw=1.5, ymin=0, ymax=1, zorder=0)
        # Half labels
        if rn in (1, 13):
            label_x = xc + (12 * cell_w / 2)
            ax_grid.text(label_x, grid_h + 0.7,
                         "HALF 1" if rn==1 else "HALF 2",
                         ha="center", va="center", fontsize=7.5,
                         color=TEXT_SEC, fontweight="bold")

        # Round number label
        ax_grid.text(xc + cell_w/2, -0.45, str(rn),
                     ha="center", va="center", fontsize=6.5, color=TEXT_SEC)

        # Row 0: NRG economy state
        eco_col_a = ECO_COLORS.get(r["state_a"], "#555")
        alpha_a   = 0.9 if a_wins else 0.35
        ax_grid.add_patch(Rectangle((xc+0.05, 2*cell_h+0.05),
                                     cell_w-0.1, cell_h-0.1,
                                     color=eco_col_a, alpha=alpha_a, zorder=3))
        ax_grid.text(xc+cell_w/2, 2*cell_h+cell_h/2,
                     r["state_a"][:3], ha="center", va="center",
                     fontsize=6, color="white", fontweight="bold")

        # Row 1: Which side NRG is + round winner
        side_col = BLUE if a_wins else ORANGE
        ax_grid.add_patch(Rectangle((xc+0.05, cell_h+0.05),
                                     cell_w-0.1, cell_h-0.1,
                                     color=side_col, alpha=0.8, zorder=3))
        ax_grid.text(xc+cell_w/2, cell_h+cell_h*0.65,
                     r["a_side"], ha="center", va="center",
                     fontsize=6, color="white", fontweight="bold")
        ax_grid.text(xc+cell_w/2, cell_h+cell_h*0.25,
                     f"{r['p_a']:.0%}", ha="center", va="center",
                     fontsize=5.5, color="white")

        # Row 2: PRX economy state
        eco_col_b = ECO_COLORS.get(r["state_b"], "#555")
        alpha_b   = 0.9 if not a_wins else 0.35
        ax_grid.add_patch(Rectangle((xc+0.05, 0.05),
                                     cell_w-0.1, cell_h-0.1,
                                     color=eco_col_b, alpha=alpha_b, zorder=3))
        ax_grid.text(xc+cell_w/2, cell_h/2,
                     r["state_b"][:3], ha="center", va="center",
                     fontsize=6, color="white", fontweight="bold")

    # Final score annotation
    fs_a = result["final_score_a"]
    fs_b = result["final_score_b"]
    score_txt = (f"NRG  {fs_a} — {fs_b}  PRX" if pa_win > 0.5
                 else f"NRG  {fs_a} — {fs_b}  PRX")
    ax_grid.text(grid_w/2, -0.75, score_txt,
                 ha="center", va="top", fontsize=9, fontweight="bold",
                 color=w_color)

    # ── 2b. Economy breakdown bars ───────────────────────────
    ax_eco = fig.add_subplot(inner[1])
    ax_eco.set_facecolor(CARD_BG)
    for sp in ax_eco.spines.values():
        sp.set_visible(True); sp.set_edgecolor(DIVIDER); sp.set_linewidth(1)
    ax_eco.set_title("Economy\nBreakdown", fontsize=9, color=TEXT_SEC, pad=4)

    states = ["PISTOL","ECO","FORCE","BONUS","FULL"]
    def get_wr(eco_prof, map_n, state):
        return eco_prof.get(map_n, eco_prof.get("_overall",{})).get(state, 0.5)

    wr_a = [get_wr(eco_a, map_name, s) for s in states]
    wr_b = [get_wr(eco_b, map_name, s) for s in states]
    y    = np.arange(len(states))

    ax_eco.barh(y+0.2, wr_a, height=0.35, color=BLUE,   alpha=0.85, label="NRG")
    ax_eco.barh(y-0.2, wr_b, height=0.35, color=ORANGE, alpha=0.85, label="PRX")
    ax_eco.set_yticks(y)
    ax_eco.set_yticklabels(states, fontsize=8, color=TEXT_SEC)
    ax_eco.set_xlim(0, 1.05)
    ax_eco.axvline(0.5, color=DIVIDER, lw=1, linestyle="--")
    ax_eco.tick_params(colors=TEXT_SEC, labelsize=7)
    ax_eco.set_facecolor(CARD_BG)
    ax_eco.grid(axis="x", color=DIVIDER, alpha=0.4)
    ax_eco.legend(fontsize=7.5, facecolor=CARD_BG, edgecolor=DIVIDER,
                  labelcolor=TEXT_PRI, loc="lower right")
    ax_eco.set_xlabel("Win Rate", fontsize=7.5, color=TEXT_SEC)

    # ── 2c. Map verdict card ─────────────────────────────────
    ax_vrd = fig.add_subplot(inner[2])
    ax_vrd.set_facecolor(CARD_BG); ax_vrd.axis("off")
    for sp in ax_vrd.spines.values():
        sp.set_visible(True); sp.set_edgecolor(w_color); sp.set_linewidth(2.5)
    ax_vrd.set_xlim(0,1); ax_vrd.set_ylim(0,1)

    ax_vrd.text(0.5, 0.85, map_name, ha="center", va="center",
                fontsize=12, fontweight="bold", color=w_color, family="monospace")

    # Big probability donut (simple semicircle bars)
    theta = np.linspace(0, np.pi, 200)
    ax_vrd.fill_between(0.5+0.32*np.cos(theta), 0.50+0.32*np.sin(theta),
                         0.50+0.22*np.sin(theta),
                         color=BLUE, alpha=0.85)
    ax_vrd.fill_between(0.5+0.32*np.cos(theta)*pb_win/max(pa_win,pb_win),
                         0.50+0.32*np.sin(theta)*pb_win/max(pa_win,pb_win),
                         0.50+0.22*np.sin(theta)*pb_win/max(pa_win,pb_win),
                         color=ORANGE, alpha=0.85)

    ax_vrd.text(0.5, 0.62, f"NRG {pa_win:.0%}", ha="center", va="center",
                fontsize=10, fontweight="bold", color=BLUE)
    ax_vrd.text(0.5, 0.52, f"PRX {pb_win:.0%}", ha="center", va="center",
                fontsize=10, fontweight="bold", color=ORANGE)

    ax_vrd.text(0.5, 0.36, f"Expected:", ha="center", va="center",
                fontsize=8, color=TEXT_SEC)
    ax_vrd.text(0.5, 0.26, f"{fs_a} — {fs_b}", ha="center", va="center",
                fontsize=16, fontweight="bold",
                color=BLUE if fs_a > fs_b else ORANGE)
    ax_vrd.text(0.5, 0.13, f"← NRG      PRX →", ha="center", va="center",
                fontsize=7, color=TEXT_SEC)

    mp_a_wr = map_a.get(map_name, {}).get("map_wr", 0.5)
    mp_b_wr = map_b.get(map_name, {}).get("map_wr", 0.5)
    ax_vrd.text(0.5, 0.04,
                f"Historical map win rate — NRG:{mp_a_wr:.0%} PRX:{mp_b_wr:.0%}",
                ha="center", va="center", fontsize=6, color=TEXT_SEC, style="italic")


for i, res in enumerate(map_results):
    res["map_num"] = i + 1
    draw_map_panel(fig, 2 + i, res)

# ── Legend ────────────────────────────────────────────────────
legend_ax = fig.add_axes([0.04, 0.005, 0.92, 0.018])
legend_ax.axis("off"); legend_ax.set_facecolor(BG)
handles = (
    [mpatches.Patch(color=c, label=f"{k} round") for k,c in ECO_COLORS.items()]
    + [mpatches.Patch(color=BLUE,   label="NRG wins round / advantage"),
       mpatches.Patch(color=ORANGE, label="PRX wins round / advantage")]
)
legend_ax.legend(handles=handles, loc="center", ncol=len(handles),
                 fontsize=8, frameon=True, facecolor=CARD_BG,
                 edgecolor=DIVIDER, labelcolor=TEXT_PRI)

fig.savefig("nrg_vs_prx_series.png", dpi=150, bbox_inches="tight", facecolor=BG)
print("Saved → nrg_vs_prx_series.png")
plt.show()
