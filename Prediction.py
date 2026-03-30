"""
Valorant VCT Match Prediction
==============================
Predicts match winners using team-aggregated player performance statistics
from VCT 2021–2025 professional data.

Pipeline:
  1. Load scores + player stats from the dataset zip
  2. Parse and clean raw stat columns
  3. Aggregate player stats to team level per Tournament/Stage/Match Type
  4. Build a per-match feature matrix (Team A stats vs Team B stats + diffs)
  5. Train-test split by year (train <= 2023, test >= 2024)
  6. Train Logistic Regression, Random Forest, Gradient Boosting
  7. Evaluate and visualize results
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from zipfile import ZipFile

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay,
)
from sklearn.model_selection import cross_val_score

# ──────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────
ZIP_PATH = "valorant-dataset.zip"
YEARS = [2021, 2022, 2023, 2024, 2025]
TRAIN_YEARS = [2021, 2022, 2023]
TEST_YEARS  = [2024, 2025]
RANDOM_SEED = 42

STAT_COLS = [
    "Rating", "ACS", "KD", "KAST",
    "ADR", "KPR", "FKPR", "FDPR",
    "HS_pct", "Clutch_pct", "Rounds_Played",
]

sns.set_theme(style="whitegrid", palette="muted")


# ──────────────────────────────────────────────────────────────
# 1. Data Loading
# ──────────────────────────────────────────────────────────────

def read_from_zip(zip_path: str, internal_path: str) -> pd.DataFrame:
    with ZipFile(zip_path) as z:
        with z.open(internal_path) as f:
            return pd.read_csv(f)


print("Loading data from zip...")
scores_parts, players_parts, maps_parts = [], [], []

for year in YEARS:
    for target, path in [
        (scores_parts,  f"vct_{year}/matches/scores.csv"),
        (players_parts, f"vct_{year}/players_stats/players_stats.csv"),
        (maps_parts,    f"vct_{year}/matches/maps_scores.csv"),
    ]:
        try:
            df = read_from_zip(ZIP_PATH, path)
            df["Year"] = year
            target.append(df)
        except KeyError:
            pass  # year not present in zip

scores      = pd.concat(scores_parts,  ignore_index=True)
players_raw = pd.concat(players_parts, ignore_index=True)
maps_scores = pd.concat(maps_parts,    ignore_index=True)

print(f"  Matches loaded        : {len(scores):,}")
print(f"  Player records loaded : {len(players_raw):,}")
print(f"  Map records loaded    : {len(maps_scores):,}")


# ──────────────────────────────────────────────────────────────
# 2. Parse and Clean Player Stats
# ──────────────────────────────────────────────────────────────

def strip_pct(series: pd.Series) -> pd.Series:
    """Convert '73%' -> 73.0 (kept as percentage points for readability)."""
    return (
        series.astype(str)
        .str.replace("%", "", regex=False)
        .str.strip()
        .replace("", np.nan)
        .astype(float)
    )


players = players_raw.copy()
players["Rating"]       = pd.to_numeric(players["Rating"],                           errors="coerce")
players["ACS"]          = pd.to_numeric(players["Average Combat Score"],             errors="coerce")
players["KD"]           = pd.to_numeric(players["Kills:Deaths"],                     errors="coerce")
players["KAST"]         = strip_pct(players["Kill, Assist, Trade, Survive %"])
players["ADR"]          = pd.to_numeric(players["Average Damage Per Round"],         errors="coerce")
players["KPR"]          = pd.to_numeric(players["Kills Per Round"],                  errors="coerce")
players["FKPR"]         = pd.to_numeric(players["First Kills Per Round"],            errors="coerce")
players["FDPR"]         = pd.to_numeric(players["First Deaths Per Round"],           errors="coerce")
players["HS_pct"]       = strip_pct(players["Headshot %"])
players["Clutch_pct"]   = strip_pct(players["Clutch Success %"])
players["Rounds_Played"] = pd.to_numeric(players["Rounds Played"],                  errors="coerce")


# ──────────────────────────────────────────────────────────────
# 3. Aggregate to Team Level
# ──────────────────────────────────────────────────────────────
# Average across all players on a team within the same Tournament/Stage/Match Type.

GROUP_KEYS = ["Year", "Tournament", "Stage", "Match Type", "Teams"]

team_stats = (
    players
    .groupby(GROUP_KEYS)[STAT_COLS]
    .mean()
    .reset_index()
)

print(f"\nTeam-level stat blocks : {len(team_stats):,}")


# ──────────────────────────────────────────────────────────────
# 4. Build Per-Match Feature Matrix
# ──────────────────────────────────────────────────────────────

MERGE_KEYS = ["Year", "Tournament", "Stage", "Match Type"]

stats_a = (
    team_stats
    .rename(columns={"Teams": "Team A", **{c: f"A_{c}" for c in STAT_COLS}})
)
stats_b = (
    team_stats
    .rename(columns={"Teams": "Team B", **{c: f"B_{c}" for c in STAT_COLS}})
)

match_df = (
    scores
    .merge(stats_a, on=MERGE_KEYS + ["Team A"], how="inner")
    .merge(stats_b, on=MERGE_KEYS + ["Team B"], how="inner")
)

# Label: 1 = Team A wins, 0 = Team B wins
match_df["Winner"] = match_df.apply(
    lambda r: 1 if str(r["Match Result"]).startswith(str(r["Team A"])) else 0,
    axis=1,
)

# Difference features (Team A - Team B) for every stat
for c in STAT_COLS:
    match_df[f"diff_{c}"] = match_df[f"A_{c}"] - match_df[f"B_{c}"]

FEAT_COLS = (
    [f"A_{c}" for c in STAT_COLS]
    + [f"B_{c}" for c in STAT_COLS]
    + [f"diff_{c}" for c in STAT_COLS]
)

match_df.dropna(subset=FEAT_COLS, inplace=True)

print(f"Matches with complete features : {len(match_df):,}")
print(f"Overall Team A win rate        : {match_df['Winner'].mean():.1%}")
print(f"\nMatches per year:")
print(
    match_df.groupby("Year")["Winner"]
    .agg(["count", "mean"])
    .rename(columns={"count": "n_matches", "mean": "team_a_win_rate"})
)


# ──────────────────────────────────────────────────────────────
# 5. Train / Test Split (temporal)
# ──────────────────────────────────────────────────────────────

train_mask = match_df["Year"].isin(TRAIN_YEARS)
test_mask  = match_df["Year"].isin(TEST_YEARS)

X_train = match_df.loc[train_mask, FEAT_COLS]
y_train = match_df.loc[train_mask, "Winner"]
X_test  = match_df.loc[test_mask,  FEAT_COLS]
y_test  = match_df.loc[test_mask,  "Winner"]

print(f"\nTrain set : {len(X_train):,} matches ({TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]})")
print(f"Test set  : {len(X_test):,} matches  ({TEST_YEARS[0]}-{TEST_YEARS[-1]})")

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)


# ──────────────────────────────────────────────────────────────
# 6. Train Models
# ──────────────────────────────────────────────────────────────

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
    "Random Forest":       RandomForestClassifier(n_estimators=300, max_depth=10, random_state=RANDOM_SEED),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=RANDOM_SEED),
}

results = {}

print("\n" + "-" * 55)
print(f"{'Model':<25} {'CV Acc':>8} {'Test Acc':>9} {'ROC-AUC':>9}")
print("-" * 55)

for name, model in models.items():
    # Use scaled features for Logistic Regression, raw for tree-based
    use_scaled = isinstance(model, LogisticRegression)
    Xtr = X_train_sc if use_scaled else X_train.values
    Xte = X_test_sc  if use_scaled else X_test.values

    cv_scores = cross_val_score(model, Xtr, y_train, cv=5, scoring="accuracy")
    model.fit(Xtr, y_train)

    y_pred  = model.predict(Xte)
    y_proba = model.predict_proba(Xte)[:, 1]

    acc     = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

    results[name] = {
        "model":      model,
        "cv_mean":    cv_scores.mean(),
        "cv_std":     cv_scores.std(),
        "acc":        acc,
        "roc_auc":    roc_auc,
        "y_pred":     y_pred,
        "y_proba":    y_proba,
        "use_scaled": use_scaled,
    }

    print(f"{name:<25} {cv_scores.mean():.3f}+/-{cv_scores.std():.3f}  {acc:.3f}     {roc_auc:.3f}")

print("-" * 55)

best_name = max(results, key=lambda k: results[k]["roc_auc"])
print(f"\nBest model (by ROC-AUC): {best_name}")
print("\nDetailed classification report (best model):")
print(classification_report(
    y_test, results[best_name]["y_pred"],
    target_names=["Team B wins", "Team A wins"]
))


# ──────────────────────────────────────────────────────────────
# 7. Visualisations
# ──────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Valorant VCT Match Prediction", fontsize=16, fontweight="bold")

# 7a. Win-rate per year
ax = axes[0, 0]
yr_stats = match_df.groupby("Year")["Winner"].agg(["mean", "count"]).reset_index()
ax.bar(yr_stats["Year"].astype(str), yr_stats["mean"], color=sns.color_palette("muted"))
ax.axhline(0.5, color="red", linestyle="--", linewidth=1, label="50% baseline")
ax.set_title("Team A Win Rate per Year")
ax.set_ylabel("Win Rate")
ax.set_ylim(0, 1)
ax.legend()

# 7b. Feature correlation with outcome (diff features)
ax = axes[0, 1]
diff_cols = [f"diff_{c}" for c in STAT_COLS]
corr = match_df[diff_cols + ["Winner"]].corr()["Winner"].drop("Winner")
corr_df = corr.reset_index()
corr_df.columns = ["Feature", "Correlation"]
corr_df["Feature"] = corr_df["Feature"].str.replace("diff_", "delta_")
corr_df = corr_df.sort_values("Correlation")
colors = ["#d62728" if v < 0 else "#1f77b4" for v in corr_df["Correlation"]]
ax.barh(corr_df["Feature"], corr_df["Correlation"], color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("Feature Correlation with\nTeam A Win (diff features)")
ax.set_xlabel("Pearson Correlation")

# 7c. ROC curves
ax = axes[0, 2]
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    ax.plot(fpr, tpr, label=f"{name} (AUC={res['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
ax.set_title("ROC Curves (Test Set)")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(fontsize=8)

# 7d. Confusion matrix (best model)
ax = axes[1, 0]
ConfusionMatrixDisplay.from_predictions(
    y_test, results[best_name]["y_pred"],
    display_labels=["Team B wins", "Team A wins"],
    ax=ax, colorbar=False,
)
ax.set_title(f"Confusion Matrix\n({best_name})")

# 7e. Feature importance (Random Forest)
ax = axes[1, 1]
rf_model = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=FEAT_COLS)
top_n = importances.nlargest(15).sort_values()
top_n.index = (
    top_n.index
    .str.replace("diff_", "delta_")
    .str.replace("A_", "TeamA_")
    .str.replace("B_", "TeamB_")
)
ax.barh(top_n.index, top_n.values, color=sns.color_palette("muted", len(top_n)))
ax.set_title("Top 15 Feature Importances\n(Random Forest)")
ax.set_xlabel("Importance")

# 7f. Model comparison bar chart
ax = axes[1, 2]
model_names = list(results.keys())
cv_means    = [results[n]["cv_mean"]  for n in model_names]
test_accs   = [results[n]["acc"]      for n in model_names]
roc_aucs    = [results[n]["roc_auc"]  for n in model_names]

x = np.arange(len(model_names))
width = 0.25
ax.bar(x - width, cv_means,  width, label="CV Accuracy")
ax.bar(x,         test_accs, width, label="Test Accuracy")
ax.bar(x + width, roc_aucs,  width, label="ROC-AUC")
ax.set_xticks(x)
ax.set_xticklabels([n.replace(" ", "\n") for n in model_names], fontsize=8)
ax.set_ylim(0, 1)
ax.axhline(0.5, color="red", linestyle="--", linewidth=0.8)
ax.set_title("Model Comparison")
ax.set_ylabel("Score")
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("valorant_prediction_results.png", dpi=150, bbox_inches="tight")
print("\nPlot saved -> valorant_prediction_results.png")
plt.show()


# ──────────────────────────────────────────────────────────────
# 8. Predict a Custom Match
# ──────────────────────────────────────────────────────────────

def predict_match(
    team_a: str,
    team_b: str,
    tournament: str,
    stage: str,
    match_type: str,
    year: int,
    model_name: str = best_name,
) -> None:
    """
    Predict the winner of a match between team_a and team_b using their
    aggregated stats from the specified tournament/stage context.
    """
    def get_team_stats(team: str):
        row = team_stats[
            (team_stats["Year"] == year)
            & (team_stats["Tournament"] == tournament)
            & (team_stats["Stage"] == stage)
            & (team_stats["Match Type"] == match_type)
            & (team_stats["Teams"] == team)
        ]
        if row.empty:
            return None
        return row[STAT_COLS].mean()

    stats_a = get_team_stats(team_a)
    stats_b = get_team_stats(team_b)

    if stats_a is None or stats_b is None:
        missing = team_a if stats_a is None else team_b
        print(f"No stats found for '{missing}' in {year} {stage} {match_type}.")
        return

    feat_row = {}
    for c in STAT_COLS:
        feat_row[f"A_{c}"]    = stats_a[c]
        feat_row[f"B_{c}"]    = stats_b[c]
        feat_row[f"diff_{c}"] = stats_a[c] - stats_b[c]

    X_pred = pd.DataFrame([feat_row])[FEAT_COLS]
    res = results[model_name]

    if res["use_scaled"]:
        X_pred_vals = scaler.transform(X_pred)
    else:
        X_pred_vals = X_pred.values

    proba  = res["model"].predict_proba(X_pred_vals)[0]
    winner = team_a if proba[1] > 0.5 else team_b
    conf   = max(proba)

    print(f"\n{'─'*50}")
    print(f"  Match  : {team_a}  vs  {team_b}")
    print(f"  Model  : {model_name}")
    print(f"  {team_a:<20} win probability : {proba[1]:.1%}")
    print(f"  {team_b:<20} win probability : {proba[0]:.1%}")
    print(f"  Prediction : {winner} wins  (confidence {conf:.1%})")
    print(f"{'─'*50}\n")


# Example predictions using 2024 Champions data
predict_match(
    team_a="Gen.G", team_b="Sentinels",
    tournament="Valorant Champions 2024",
    stage="Group Stage", match_type="Opening (B)",
    year=2024,
)

predict_match(
    team_a="FNATIC", team_b="Bilibili Gaming",
    tournament="Valorant Champions 2024",
    stage="Group Stage", match_type="Opening (A)",
    year=2024,
)


# ──────────────────────────────────────────────────────────────
# 9. Roster-Based Prediction (for 2026 / transferred players)
# ──────────────────────────────────────────────────────────────
#
# Problem: in 2026, rosters have changed. We can't look up "Team X"
# in the database because the players are different people now.
#
# Solution: look up each PLAYER individually by their IGN, grab their
# most recent stats (regardless of which team they were on), then
# aggregate those to form the "team" stat vector.
#
# For players with no history (true rookies / international signings),
# we fall back to the global-average player and flag the warning.
# ──────────────────────────────────────────────────────────────

# Recency weights: more recent seasons count more toward the average.
YEAR_WEIGHTS = {2021: 0.2, 2022: 0.4, 2023: 0.6, 2024: 0.85, 2025: 1.0}


def build_player_career_stats(players_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each player, compute a recency-weighted average of their stats
    across all seasons, plus track their most recent team and year.

    Returns a DataFrame indexed by lowercase player IGN.
    """
    df = players_df.copy()
    df["weight"]       = df["Year"].map(YEAR_WEIGHTS).fillna(0.5)
    df["Player_lower"] = df["Player"].str.lower().str.strip()

    # Latest team/year per player (for display)
    latest = (
        df.sort_values("Year")
        .groupby("Player_lower")[["Player", "Teams", "Year"]]
        .last()
        .reset_index()
    )

    # Weighted mean across all seasons
    rows = []
    for player_key, grp in df.groupby("Player_lower"):
        w = grp["weight"].values
        row = {"Player_lower": player_key}
        for c in STAT_COLS:
            vals = grp[c].values
            valid = ~np.isnan(vals)
            if valid.any():
                row[c] = np.average(vals[valid], weights=w[valid])
            else:
                row[c] = np.nan
        rows.append(row)

    career_df = pd.DataFrame(rows).merge(latest, on="Player_lower", how="left")
    career_df = career_df.set_index("Player_lower")
    return career_df


print("\nBuilding player career stats lookup...")
player_career = build_player_career_stats(players)

# Global fallback: used for players not in the dataset
GLOBAL_AVG_STATS = player_career[STAT_COLS].mean()

print(f"Players in career database : {len(player_career):,}")
print(f"Global avg Rating          : {GLOBAL_AVG_STATS['Rating']:.3f}")
print(f"Global avg ACS             : {GLOBAL_AVG_STATS['ACS']:.1f}")


def lookup_player(name: str):
    """
    Case-insensitive player lookup.
    Returns (stats, found, display_name, last_team, last_year).
    Falls back to GLOBAL_AVG_STATS if the player is not found.
    """
    key = name.lower().strip()
    if key in player_career.index:
        row = player_career.loc[key]
        return (
            row[STAT_COLS],
            True,
            row["Player"],
            row.get("Teams", "Unknown"),
            int(row.get("Year", 0)),
        )
    return GLOBAL_AVG_STATS, False, name, "Unknown", 0


def search_player(query: str, top_n: int = 10) -> None:
    """Find players in the career database by partial IGN match."""
    matches = [idx for idx in player_career.index if query.lower() in idx]
    if not matches:
        print(f"  No players found matching '{query}'")
        return
    print(f"\n  Players matching '{query}':")
    for key in matches[:top_n]:
        row = player_career.loc[key]
        print(f"    {row['Player']:<22} last team: {row['Teams']:<25} year: {int(row['Year'])}")


def predict_match_by_roster(
    team_a: str,
    team_a_players: list,
    team_b: str,
    team_b_players: list,
    model_name: str = best_name,
) -> None:
    """
    Predict a match (e.g. 2026) given the actual rosters.

    Each player is looked up by their IGN in the career database.
    Transferred players are handled automatically — their stats follow
    them regardless of which team they're now on.
    Unknown/rookie players receive a warning and use global-average stats.

    Parameters
    ----------
    team_a / team_b     : Display name for each team
    team_a/b_players    : List of player IGNs (case-insensitive)
    model_name          : Which trained model to use for prediction
    """
    print(f"\n{'='*58}")
    print(f"  {team_a}  vs  {team_b}  [roster-based prediction]")
    print(f"  Model: {model_name}")
    print(f"{'='*58}")

    unknown_players = []

    def aggregate_roster(team_label: str, roster: list) -> pd.Series:
        print(f"\n  [{team_label}] roster lookup:")
        all_stats = []
        for player in roster:
            stats, found, display, last_team, last_year = lookup_player(player)
            if found:
                yr_tag = f"{last_year}" if last_year else "?"
                print(f"    {display:<22} <- last seen: {last_team} ({yr_tag})")
            else:
                print(f"    {player:<22} ** NOT IN DATABASE — using global average **")
                unknown_players.append(player)
            all_stats.append(stats)
        return pd.DataFrame(all_stats)[STAT_COLS].mean()

    stats_a = aggregate_roster(team_a, team_a_players)
    stats_b = aggregate_roster(team_b, team_b_players)

    feat_row = {}
    for c in STAT_COLS:
        feat_row[f"A_{c}"]    = stats_a[c]
        feat_row[f"B_{c}"]    = stats_b[c]
        feat_row[f"diff_{c}"] = stats_a[c] - stats_b[c]

    X_pred = pd.DataFrame([feat_row])[FEAT_COLS]
    res = results[model_name]
    X_pred_vals = scaler.transform(X_pred) if res["use_scaled"] else X_pred.values

    proba  = res["model"].predict_proba(X_pred_vals)[0]
    winner = team_a if proba[1] > 0.5 else team_b
    conf   = max(proba)

    print(f"\n  {'Stat':<15} {'Team A':>10} {'Team B':>10} {'Diff (A-B)':>12}")
    print(f"  {'-'*50}")
    for c in STAT_COLS:
        av, bv = stats_a[c], stats_b[c]
        marker = " <" if av > bv else ("  " if av == bv else "  <")
        print(f"  {c:<15} {av:>10.3f} {bv:>10.3f} {av - bv:>+12.3f}")

    if unknown_players:
        print(f"\n  NOTE: {len(unknown_players)} player(s) used global-average fallback:")
        for p in unknown_players:
            print(f"    - {p}  (use search_player('{p}') to find similar names)")

    print(f"\n  {team_a:<28} win probability : {proba[1]:.1%}")
    print(f"  {team_b:<28} win probability : {proba[0]:.1%}")
    print(f"  --> Prediction: {winner} wins  (confidence {conf:.1%})")
    print(f"{'='*58}\n")


# ── Example: hypothetical 2026 match with mixed/transferred rosters ──
# (Edit these rosters to reflect real 2026 team compositions)

predict_match_by_roster(
    team_a="Sentinels",
    team_a_players=["TenZ", "Zekken", "Sacy", "pANcada", "johnqt"],
    team_b="Team Liquid",
    team_b_players=["Sayf", "Jamppi", "Alive", "NAts", "Chronicle"],
)

# You can search for a player's exact IGN in the database:
# search_player("tenz")
# search_player("nats")
