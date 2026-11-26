"""Case-study fact sheet for the F1 Race Predictor. Writes docs/CASE_STUDY_FACTS.md and docs/plots/.

    python case_study_analysis/analysis.py

Reads the existing races.csv and reuses predictor.add_features / predictor's model settings. It changes no
project file and makes no network calls.
"""
import os
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import RFE, f_regression, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import predictor as P  # noqa: E402

RS = 42
DOCS = os.path.join(os.path.dirname(HERE), "docs")
PLOTS = os.path.join(DOCS, "plots")
os.makedirs(PLOTS, exist_ok=True)
BLUE, ORANGE, INK, INK2, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 10})

out = []
w = out.append


def r4(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:.4f}" if isinstance(x, (float, np.floating)) else str(x))


def table(frame, index=True):
    frame = frame.rename_axis(frame.index.name or "Column").reset_index() if index else frame
    rows = [[r4(v) for v in row] for row in frame.itertuples(index=False)]
    head = [str(c) for c in frame.columns]
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, name), dpi=150)
    plt.close(fig)
    return name


# ---------------- data (exactly the project's pipeline) ----------------
raw = pd.read_csv(P.CSV)
df = P.add_features(raw)
df["Target"] = -1 / df["Position"]  # what predictor.train fits
C, F = list(P.CANDIDATES), list(P.FEATURES)
PRE = [f for f in F if f not in P.QUALI_FEATURES]
train, test = df[df.Year < P.TEST_FROM], df[df.Year >= P.TEST_FROM]
n_races = df.groupby(P.RACE).ngroups


def hgb():
    """The project's model settings (predictor.train), random_state 42 instead of 39."""
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, min_samples_leaf=40, random_state=RS)


def pca_hgb():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA(n_components=0.95, random_state=RS), hgb())


def ranking(frame, pred):
    """Per-race metrics (as predictor.backtest) + position-scale errors of the within-race predicted rank."""
    s = pd.Series(np.asarray(pred), index=frame.index)
    per = []
    for _, r in frame.groupby(P.RACE):
        p, a = s[r.index], r["Position"]
        per.append({"RankCorr": p.rank().corr(a.rank()), "WinnerCorrect": float(a[p.idxmin()] == 1),
                    "Top10Overlap": len(set(p.nsmallest(10).index) & set(a.nsmallest(10).index)) / 10})
    m = pd.DataFrame(per).mean().to_dict()
    prank = s.groupby([frame.Year, frame.Round]).rank(method="first")
    m.update({"Pos_MAE": mean_absolute_error(frame.Position, prank),
              "Pos_RMSE": mean_squared_error(frame.Position, prank) ** 0.5,
              "Pos_R2": r2_score(frame.Position, prank)})
    return m


def regression(y, pred):
    return {"MAE": mean_absolute_error(y, pred), "RMSE": mean_squared_error(y, pred) ** 0.5, "R2": r2_score(y, pred)}


def walk_forward(make, features, target="Target"):
    """predictor.backtest protocol: each race from TEST_FROM predicted by a model trained on all earlier races."""
    preds = []
    for (y, rnd), race in test.groupby(P.RACE):
        hist = df[P.before(df, y, rnd)]
        preds.append(pd.Series(make().fit(hist[features], hist[target]).predict(race[features]), index=race.index))
    return pd.concat(preds).reindex(test.index)


def fit_timed(make, features, repeats=5):
    times, model = [], None
    for _ in range(repeats):
        t = time.perf_counter()
        model = make().fit(train[features], train["Target"])
        times.append(time.perf_counter() - t)
    return model, float(np.median(times))


# ================= 1. overview =================
w("# Case Study Facts — F1 Race Predictor\n")
w("All numbers below were produced by `case_study_analysis/analysis.py` on the local `races.csv` "
  f"({len(raw)} rows). Rounded to 4 decimals. random_state = 42 everywhere.\n")
w("## 1. Project overview\n")
w("- **Title:** F1 Race Predictor: pre-race prediction of the Formula 1 finishing order (title as given in `REPORT_CONTENT.md`).")
w("- **Problem statement:** predict the full finishing order (winner + standings) of an F1 race using only information "
  "available before the race starts (grid, qualifying, recent driver/team form). Each driver gets a score and drivers are "
  "sorted by it. History features may only use earlier races, so nothing about the race being predicted leaks in.")
w("- **Dataset:** `races.csv`, built by the project itself (no Kaggle dataset). Race results, grid, status, qualifying "
  "positions and Q1/Q2/Q3 times come from the Ergast API (jolpica mirror, through FastF1). Rain comes from the Open-Meteo historical "
  f"weather archive. One row per driver per race, seasons {df.Year.min()}–{df.Year.max()}, {n_races} races.")
w("- **Files used by the project:** `predictor.py` (data collection, features, model, backtest, feature selection, CLI), "
  "`app.py` (Streamlit dashboard), `test_predictor.py` (leakage checks), `races.csv` (data, git-ignored), `F1_Cache/` (HTTP cache), "
  "`.streamlit/config.toml`, `requirements.txt`, `README.md`, `REPORT_CONTENT.md`.")
w("- **No notebooks in the current project.** `req.ipynb` and the older scripts `driver_performance.py`, `get_historic_data.py` and `get_recent_data.py` "
  "are deleted in the working tree (they still exist in git history). The deleted `req.ipynb` held only `pip install` cells.")
w("- **Assumption:** the analysis uses the `races.csv` snapshot already on disk and does not call `update_data()`, "
  "because that would download new races and append them to a project file.\n")

# ================= 2. problem formulation =================
meaning = {
    "Abbreviation": "Driver 3-letter code (driver identity)", "TeamName": "Constructor name",
    "GridPosition": "Starting grid slot (0 = pit-lane start; project maps it to last = field size)",
    "Position": "Official finishing/classified position (1 = winner)", "Status": "Result status text (Finished, Lapped, +1 Lap, Retired, …)",
    "Rain": "1 if Open-Meteo shows ≥ 0.5 mm rain in the first two race hours", "Year": "Season", "Round": "Round number within the season",
    "Circuit": "Ergast circuit id", "EventName": "Grand Prix name", "QualiPos": "Qualifying position",
    "QualiTime": "Best of Q1/Q2/Q3 lap time in seconds",
    "QualiGapPct": "Best qualifying lap gap to pole, % (same race)", "DNF": "Helper: 1 if Status is not Finished/+N Lap/Lapped",
    "Win": "Helper: 1 if Position == 1", "Gained": "Helper: GridPosition − Position (same race, used only via history)",
    "DriverForm": "Driver's mean finish, previous 5 races", "SeasonForm": "Driver's mean finish, earlier races this season",
    "TrackHist": "Driver's mean finish at this circuit, earlier visits", "WinRate": "Driver's win share, previous 10 races",
    "PosGained": "Driver's mean places gained, previous 5 races", "DNFRate": "Driver's non-finish share, previous 10 races",
    "TeamForm": "Team's mean finish (both cars averaged per race), previous 5 races",
    "TeamQualiForm": "Team's mean qualifying gap to pole %, previous 5 races",
    "Target": "Model target: −1 / Position (P1 = −1, P2 = −0.5, P20 = −0.05)",
}
w("## 2. Problem formulation\n")
w(f"- **Raw dataset (`races.csv`):** {raw.shape[0]} rows × {raw.shape[1]} columns.")
w(f"- **After `predictor.add_features` + target:** {df.shape[0]} rows × {df.shape[1]} columns "
  "(the 12 candidate model features, 3 helper columns and `Target`).\n")
w("**Raw columns**\n")
w(table(pd.DataFrame({"Column": raw.columns, "dtype": raw.dtypes.astype(str).values,
                      "Meaning": [meaning[c] for c in raw.columns]}), index=False))
eng = [c for c in df.columns if c not in raw.columns]
w("**Columns added by the project's feature engineering (`add_features`) and the target**\n")
w(table(pd.DataFrame({"Column": eng, "dtype": df[eng].dtypes.astype(str).values, "Meaning": [meaning[c] for c in eng]}), index=False))
w("- **Target:** `Position` transformed to `Target = −1 / Position` (from `predictor.train`). Lower prediction means a better finish.")
w("- **Task type:** regression (continuous target) used for **ranking**. Drivers in a race are sorted by the predicted score. "
  "It is not classification: the winner is simply the top-ranked driver.")
w("- **Model output:** one real-valued score per driver (an estimate of −1/Position). Sorting the scores ascending gives the "
  "predicted finishing order 1…N, and the first driver is the predicted winner.\n")
w("**Target summary (all rows)**\n")
w(table(df[["Position", "Target"]].describe().T))
w(f"- Skewness: Position {r4(df.Position.skew())}, Target {r4(df.Target.skew())}.")
w(f"- Rows per finishing position: P1–P20 each have {df.Position.value_counts().loc[1:20].min()}–"
  f"{df.Position.value_counts().loc[1:20].max()} rows. P21 has {int((df.Position == 21).sum())} and P22 has {int((df.Position == 22).sum())} "
  "(only races with more than 20 starters).\n")
w("**Train/test split used by the project**\n")
w(f"- Temporal, not random, and not stratified. `TEST_FROM = {P.TEST_FROM}`.")
w(f"- Project protocol = **walk-forward (expanding window)** in `predictor.backtest`: each of the {test.groupby(P.RACE).ngroups} races from "
  f"{P.TEST_FROM} on is predicted by a model trained on all earlier races. The first fold trains on {len(train)} rows; the last trains on "
  f"{len(df[P.before(df, *max(zip(test.Year, test.Round)))])} rows.")
w(f"- For the single-split analyses in this file (sections 7–10 and the static column in 3), the same boundary is used once: "
  f"train = {P.FIRST_YEAR}–{P.TEST_FROM - 1} ({len(train)} rows, {train.groupby(P.RACE).ngroups} races), test = {P.TEST_FROM}–{df.Year.max()} "
  f"({len(test)} rows, {test.groupby(P.RACE).ngroups} races). Ratio {r4(len(train) / len(df))} / {r4(len(test) / len(df))}.\n")

# ================= 3. models =================
w("## 3. Models\n")
w("Only one algorithm appears in the project: `sklearn.ensemble.HistGradientBoostingRegressor`. "
  "`predictor.train` sets `max_depth=3, learning_rate=0.05, min_samples_leaf=40, random_state=39`. Everything else is a library default "
  "(`max_iter=100, max_bins=255, loss='squared_error', early_stopping='auto'`, which is off for < 10,000 rows). "
  "There is no scaling or imputation, because NaN is handled natively. Variants below come from the project's own code and README: the final 8 "
  "features, all 12 candidates, the pre-qualifying fallback (no grid/quali features) and the raw-position target that the README compares against. "
  "The pole-sitter / grid-order rule is the project's baseline.\n")

# random_state check: project's backtest (rs 39) vs ours (rs 42)
proj = P.summary(P.backtest(df, F))
ours = walk_forward(hgb, F)
ours_m = ranking(test, ours)
same = np.allclose([proj["RankCorr"], proj["WinnerCorrect"], proj["Top10Overlap"]],
                   [round(ours_m["RankCorr"], 3), round(ours_m["WinnerCorrect"], 3), round(ours_m["Top10Overlap"], 3)])
w(f"- **random_state check:** the project's own `backtest(df, FEATURES)` (random_state 39) gives {proj}. The same backtest with "
  f"random_state 42 gives RankCorr {r4(ours_m['RankCorr'])}, WinnerCorrect {r4(ours_m['WinnerCorrect'])}, Top10Overlap {r4(ours_m['Top10Overlap'])}. "
  f"Identical after rounding to 3 decimals: **{same}**. Without early stopping the estimator is deterministic.\n")

variants = {
    "HGBR, 8 selected features (project final)": (F, "Target"),
    "HGBR, all 12 candidates": (C, "Target"),
    "HGBR, pre-qualifying 6 features": (PRE, "Target"),
    "HGBR, 8 features, raw Position target": (F, "Position"),
}
rows_wf, rows_st = [], []
for name, (feats, tgt) in variants.items():
    wf = ours if (feats == F and tgt == "Target") else walk_forward(hgb, feats, tgt)
    st = hgb().fit(train[feats], train[tgt]).predict(test[feats])
    for rows, pred in ((rows_wf, wf), (rows_st, st)):
        m = {"Model": name, "#feat": len(feats)}
        m.update(regression(test.Target, pred) if tgt == "Target" else {"MAE": np.nan, "RMSE": np.nan, "R2": np.nan})
        m.update(ranking(test, pred))
        rows.append(m)
for rows in (rows_wf, rows_st):
    m = {"Model": "Baseline: grid order (pole = predicted winner)", "#feat": 1, "MAE": np.nan, "RMSE": np.nan, "R2": np.nan}
    m.update(ranking(test, test.GridPosition))
    rows.append(m)
wf_tab, st_tab = pd.DataFrame(rows_wf), pd.DataFrame(rows_st)
w("**Hyperparameters (all HGBR variants):** max_depth=3, learning_rate=0.05, min_samples_leaf=40, max_iter=100, max_bins=255, "
  "loss=squared_error, early_stopping off, random_state=42.\n")
w("Metric key: MAE/RMSE/R2 are on the model target (−1/Position) and are not applicable to the raw-Position model or the baseline. "
  "Pos_MAE/Pos_RMSE/Pos_R2 compare the **predicted rank within the race** with the actual position (places). RankCorr is the mean per-race "
  "Spearman correlation. WinnerCorrect is the share of races where the top-ranked driver won. Top10Overlap is the share of the actual top 10 inside "
  "the predicted top 10. Accuracy/precision/recall/F1/ROC-AUC do not apply because this is regression.\n")
w(f"**(a) Walk-forward test, the project's protocol ({test.groupby(P.RACE).ngroups} races, {len(test)} rows)**\n")
w(table(wf_tab, index=False))
w("**(b) Single temporal split (train 2022–2023 once, test 2024–2026)**\n")
w(table(st_tab, index=False))
best = wf_tab.iloc[:4].sort_values("RankCorr", ascending=False).iloc[0]
w(f"- The raw-Position variant names the winner in {r4(wf_tab.iloc[3].WinnerCorrect)} of races. This reproduces the README's \"32%\" claim, "
  "which `REPORT_CONTENT.md` lists as not re-verified.")
w(f"- **Best model (walk-forward RankCorr, the project's selection criterion):** {best.Model}, RankCorr {r4(best.RankCorr)}, "
  f"WinnerCorrect {r4(best.WinnerCorrect)}, Top10Overlap {r4(best.Top10Overlap)}. "
  f"The grid-order baseline names the winner in {r4(wf_tab.iloc[4].WinnerCorrect)} of test races.\n")

# ================= 4. data quality =================
w("## 4. Data quality\n")
miss = pd.DataFrame({"Missing": df.isna().sum(), "Missing %": df.isna().mean() * 100})
miss = miss[miss.Missing > 0]
w("**Missing values (raw `races.csv`)**\n")
mr = pd.DataFrame({"Missing": raw.isna().sum(), "Missing %": raw.isna().mean() * 100})
w(table(mr[mr.Missing > 0]))
w("All other raw columns have 0 missing values.\n")
w("**Missing values after feature engineering (columns with any)**\n")
w(table(miss))
w("Missing history values come from a driver's/team's first race(s), or a first visit to a circuit (TrackHist). "
  "QualiPos/QualiTime are missing when a driver set no qualifying time. Raw Position has no gaps: every driver in the results has a classified position.\n")
w(f"- **Duplicate rows:** {int(raw.duplicated().sum())} exact duplicates; {int(raw.duplicated(['Year', 'Round', 'Abbreviation']).sum())} duplicate (Year, Round, Driver) keys.")
w(f"- **Pit-lane starts (GridPosition == 0 in raw data):** {int((raw.GridPosition == 0).sum())} rows. The project maps them to the field size (last).\n")
cats = ["Abbreviation", "TeamName", "Status", "Circuit", "EventName"]
w("**Categorical columns**\n")
w(table(pd.DataFrame({"Unique values": [raw[c].nunique() for c in cats]}, index=pd.Index(cats, name="Column"))))
num_cols = ["GridPosition", "Position", "QualiPos", "QualiTime", "Rain"] + [c for c in C if c not in raw.columns]
q1, q3 = df[num_cols].quantile(0.25), df[num_cols].quantile(0.75)
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
outl = pd.DataFrame({"Q1": q1, "Q3": q3, "Lower": lo, "Upper": hi,
                     "Outliers": [int(((df[c] < lo[c]) | (df[c] > hi[c])).sum()) for c in num_cols],
                     "Outlier %": [((df[c] < lo[c]) | (df[c] > hi[c])).mean() * 100 for c in num_cols]})
outl.index.name = "Column"
w("**Outliers per numeric column, IQR rule (outside Q1 − 1.5·IQR, Q3 + 1.5·IQR; GridPosition after the pit-lane mapping)**\n")
w(table(outl))
w("Note: Rain is binary with Q1 = Q3 = 0, so every wet-race row counts as an \"outlier\" under IQR. QualiTime outliers reflect "
  "circuit length, not errors.\n")
w("**How the project handles these** (read from `predictor.py`):\n")
w("- Missing values: **no imputation**. `HistGradientBoostingRegressor` routes NaN natively at each split. Rows with missing Position "
  "would be dropped in `train` (none exist).")
w("- Categorical columns: **not encoded and not used as model inputs.** Abbreviation, TeamName and Circuit are only group keys for the rolling "
  "history features. Status becomes the binary DNF helper through a regex (`Finished|+|Lapped` = finished).")
w("- Scaling: **none** (tree model).")
w("- Outliers: **not treated** (trees split on order, so they are insensitive to them). The only value fix is pit-lane start 0 → field size.")
w("- Duplicates: prevented at collection time (`update_data` skips (Year, Round) pairs already in the CSV).")
w("- Leakage control: every history feature uses `shift(1)` within its group, and team features average both cars per race before shifting.")
w("- For the extra analyses here (VIF, PCA, MI, RFE, random forest), NaNs are median-imputed (see each section), because those methods need complete data.\n")

# ================= 5. EDA =================
w("## 5. EDA\n")
eda_cols = num_cols + ["Target"]
w("**df.describe() — numeric columns**\n")
w(table(df[eda_cols].describe().T))
w("**Skewness**\n")
w(table(df[eda_cols].skew().rename("Skewness").to_frame()))
imp_all = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(df[C]), columns=C, index=df.index)
mi_all = pd.Series(mutual_info_regression(imp_all, df.Target, random_state=RS), index=C)
rel = pd.DataFrame({"Pearson r (Target)": df[C].corrwith(df.Target), "Spearman ρ (Target)": df[C].corrwith(df.Target, method="spearman"),
                    "Pearson r (Position)": df[C].corrwith(df.Position), "MI (Target)": mi_all})
rel = rel.reindex(rel["Pearson r (Target)"].abs().sort_values(ascending=False).index)
rel.index.name = "Feature"
w("**Relationship of each candidate feature with the target** (sorted by |Pearson r| with Target; pairwise-complete rows for r; "
  "MI on median-imputed data). Because Target = −1/Position, a *positive* r with Target means a larger value goes with a *worse* finish.\n")
w(table(rel))
w(f"- **Top 5 by |Pearson r| with Target:** {', '.join(rel.index[:5])}.")
w(f"- Top 5 by |Spearman ρ|: {', '.join(rel['Spearman ρ (Target)'].abs().sort_values(ascending=False).index[:5])}. "
  f"Top 5 by MI: {', '.join(rel['MI (Target)'].sort_values(ascending=False).index[:5])}. WinRate is first only on Pearson: it is 0 for "
  f"{r4((df.WinRate == 0).mean())} of rows, and its few large values line up with the extreme Target = −1 (wins).\n")

# patterns
races = df.groupby(P.RACE)
pole = df[df.GridPosition == races.GridPosition.transform("min")].drop_duplicates(P.RACE)
pole_win = (pole.Position == 1).mean()
winners = df[df.Position == 1]
top3_wins = (winners.GridPosition <= 3).mean()
gb = pd.cut(df.GridPosition, [0, 5, 10, 15, 30], labels=["1–5", "6–10", "11–15", "16+"])
by_grid = df.groupby(gb, observed=True).agg(MeanFinish=("Position", "mean"), DNFRate=("DNF", "mean"), MeanGained=("Gained", "mean"), Rows=("Position", "size"))
wet = pole.groupby("Rain").Position.apply(lambda s: (s == 1).mean())
n_wet = int(df.drop_duplicates(P.RACE).Rain.sum())
team_wins = winners.TeamName.value_counts()
drv_wins = winners.Abbreviation.value_counts()
dnf_year = df.groupby("Year").DNF.mean()
team_wins_year = winners.groupby("Year").TeamName.agg(lambda s: f"{s.value_counts().index[0]} ({s.value_counts().iloc[0]}/{len(s)})")
w("**Grid group summary**\n")
w(table(by_grid.rename_axis("Grid")))
w("**DNF rate by season**\n")
w(table(dnf_year.rename("DNF rate").to_frame()))
w("**Most wins per season (team, wins/races)**\n")
w(table(team_wins_year.rename("Top team").to_frame()))
w("**Notable patterns**\n")
w(f"1. **Grid position decides most races.** The pole-sitter won {r4(pole_win)} of all {n_races} races, and {r4(top3_wins)} of winners started in the top 3. "
  f"Pearson r of GridPosition with Position = {r4(df.GridPosition.corr(df.Position))}.")
w(f"2. **Finishing position worsens steadily with grid group.** Mean finish is {r4(by_grid.MeanFinish.iloc[0])} from grid 1–5 and "
  f"{r4(by_grid.MeanFinish.iloc[3])} from grid 16+.")
w(f"3. **Regression to the middle.** Drivers starting 1–5 lose {r4(-by_grid.MeanGained.iloc[0])} places on average, while "
  f"drivers from 16+ gain {r4(by_grid.MeanGained.iloc[3])}. Grid 16+ also has the highest non-finish rate ({r4(by_grid.DNFRate.iloc[3])} vs "
  f"{r4(by_grid.DNFRate.iloc[0])} for 1–5).")
w(f"4. **Wins are concentrated.** {team_wins.index[0]} has {team_wins.iloc[0]} of {len(winners)} wins ({r4(team_wins.iloc[0] / len(winners))}). "
  f"The top driver, {drv_wins.index[0]}, has {drv_wins.iloc[0]} ({r4(drv_wins.iloc[0] / len(winners))}). The leading team changes by season (table above).")
w(f"5. **Reliability is not a steady trend.** The non-finish share was {r4(dnf_year.iloc[0])} in {dnf_year.index[0]}, lowest in {dnf_year.idxmin()} "
  f"({r4(dnf_year.min())}) and highest in {dnf_year.idxmax()} ({r4(dnf_year.max())}; {dnf_year.idxmax()} data is a partial season).")
w(f"6. **Wet races are rare.** {n_wet} of {n_races} races ({r4(n_wet / n_races)}) were wet. The pole-sitter won {r4(wet.get(1, np.nan))} of wet races vs "
  f"{r4(wet.get(0, np.nan))} of dry ones (small wet sample). Rain has Pearson r {r4(df.Rain.corr(df.Target))} with Target, consistent with the project dropping it.")
w(f"7. **Recent form carries signal beyond the grid.** DriverForm has Spearman ρ {r4(df.DriverForm.corr(df.Position, method='spearman'))} with Position, "
  f"and TeamForm {r4(df.TeamForm.corr(df.Position, method='spearman'))}.\n")

# ================= 6. correlation =================
w("## 6. Correlation\n")
corr = df[C].corr()
pairs = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack().rename("r").reset_index()
pairs.columns = ["Feature A", "Feature B", "r"]
pairs["|r|"] = pairs.r.abs()
pairs = pairs.sort_values("|r|", ascending=False).reset_index(drop=True)
w("Pearson correlation on the 12 candidate features (pairwise-complete rows).\n")
w(f"**Pairs with |r| > 0.7:** {int((pairs['|r|'] > 0.7).sum())}\n")
w(table(pairs[pairs["|r|"] > 0.7], index=False) if (pairs["|r|"] > 0.7).any() else "None.\n")
w("**Top 10 correlated pairs**\n")
w(table(pairs.head(10), index=False))
cc = df[C].dropna()
vif = pd.Series(np.diag(np.linalg.inv(cc.corr().values)), index=C, name="VIF").sort_values(ascending=False)
w(f"**VIF** (complete-case rows, n = {len(cc)}; VIF_i = i-th diagonal of the inverse correlation matrix, equivalent to 1/(1 − R²_i))\n")
w(table(vif.to_frame().rename_axis("Feature")))
cc8 = df[F].dropna()
vif8 = pd.Series(np.diag(np.linalg.inv(cc8.corr().values)), index=F, name="VIF").sort_values(ascending=False)
w(f"**VIF for the project's final 8 features** (n = {len(cc8)})\n")
w(table(vif8.to_frame().rename_axis("Feature")))

# ================= 7. feature engineering =================
w("## 7. Feature engineering (new, not in the project)\n")
fe = df.copy()
fe["GridQualiDiff"] = fe.GridPosition - fe.QualiPos
fe["ExpectedFinish"] = fe.GridPosition - fe.PosGained
fe["FormVsTeam"] = fe.DriverForm - fe.TeamForm
fe["LogGrid"] = np.log(fe.GridPosition)
new = {
    "GridQualiDiff": ("GridPosition − QualiPos", ["GridPosition", "QualiPos"], "Places lost between qualifying and the grid (penalties, pit-lane start)."),
    "ExpectedFinish": ("GridPosition − PosGained", ["GridPosition", "PosGained"], "Grid slot adjusted by the driver's usual places gained/lost."),
    "FormVsTeam": ("DriverForm − TeamForm", ["DriverForm", "TeamForm"], "Driver's recent finish relative to the team's (negative = beats the car's average)."),
    "LogGrid": ("ln(GridPosition)", ["GridPosition"], "Compresses the back of the grid, like the −1/Position target compresses the back of the field."),
}
all_fe = list(new) + sorted({c for _, cols, _ in new.values() for c in cols})
imp_fe = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(fe[all_fe]), columns=all_fe, index=fe.index)
mi_fe = pd.Series(mutual_info_regression(imp_fe, fe.Target, random_state=RS), index=all_fe)
w("Correlation = Pearson r with Target (pairwise-complete). MI = mutual_info_regression with Target on median-imputed data "
  "(random_state 42), computed for new and source columns together, so the values are comparable within this table. MI for the same "
  "column differs slightly from section 5 because the estimator's small random noise is drawn over a different column set.\n")
rows = []
for name, (formula, cols, why) in new.items():
    rows.append({"Feature": name, "Formula": formula, "Role": "NEW", "Pearson r": fe[name].corr(fe.Target),
                 "Spearman ρ": fe[name].corr(fe.Target, method="spearman"), "MI": mi_fe[name], "Missing": int(fe[name].isna().sum())})
    for c in cols:
        rows.append({"Feature": c, "Formula": "", "Role": f"source of {name}", "Pearson r": fe[c].corr(fe.Target),
                     "Spearman ρ": fe[c].corr(fe.Target, method="spearman"), "MI": mi_fe[c], "Missing": int(fe[c].isna().sum())})
w(table(pd.DataFrame(rows), index=False))
for name, (formula, cols, why) in new.items():
    w(f"- **{name} = {formula}**: {why} Value spread: mean {r4(fe[name].mean())}, std {r4(fe[name].std())}; "
      f"non-zero share {r4((fe[name].dropna() != 0).mean())}.")
w("")

# ================= 8. PCA =================
w("## 8. PCA\n")
pca_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA(random_state=RS)).fit(df[C])
pca = pca_pipe[-1]
evr = pd.DataFrame({"Explained variance ratio": pca.explained_variance_ratio_, "Cumulative": np.cumsum(pca.explained_variance_ratio_)},
                   index=pd.Index([f"PC{i + 1}" for i in range(len(C))], name="Component"))
n90 = int(np.argmax(evr.Cumulative.values >= 0.90) + 1)
n95 = int(np.argmax(evr.Cumulative.values >= 0.95) + 1)
w(f"Input: the 12 candidate features on all {len(df)} rows, NaN → median, then StandardScaler, then PCA (all components).\n")
w(table(evr))
w(f"- **Components for ≥ 90% variance:** {n90}. **For ≥ 95%:** {n95}.\n")
load = pd.DataFrame(pca.components_.T, index=C, columns=evr.index)
for pc in ["PC1", "PC2", "PC3"]:
    top = load[pc].reindex(load[pc].abs().sort_values(ascending=False).index[:3])
    w(f"- **{pc}** ({r4(evr.loc[pc, 'Explained variance ratio'])} of variance) top loadings: "
      + ", ".join(f"{k} {r4(v)}" for k, v in top.items()))
w("")

# ================= 9. feature selection =================
w("## 9. Feature selection\n")
w(f"Run on the **training split only** (2022–2023, {len(train)} rows) so the test seasons stay unseen. Inputs: the 12 candidates, "
  "NaN → median (fit on train). RFE inputs are also standardized.\n")
imp_tr = SimpleImputer(strategy="median").fit(train[C])
Xtr = pd.DataFrame(imp_tr.transform(train[C]), columns=C, index=train.index)
ytr = train.Target
Xtr_s = StandardScaler().fit_transform(Xtr)
mi = pd.Series(mutual_info_regression(Xtr, ytr, random_state=RS), index=C)
fval, pval = f_regression(Xtr, ytr)
fv = pd.Series(fval, index=C)
rfe = RFE(LinearRegression(), n_features_to_select=1).fit(Xtr_s, ytr)
rfe_rank = pd.Series(rfe.ranking_, index=C)
rf = RandomForestRegressor(n_estimators=300, random_state=RS, n_jobs=-1).fit(Xtr, ytr)
rf_imp = pd.Series(rf.feature_importances_, index=C)
hg = hgb().fit(train[C], ytr)
perm = permutation_importance(hg, train[C], ytr, n_repeats=10, random_state=RS)
pi = pd.Series(perm.importances_mean, index=C)
w("- **Chi-square: not run.** chi² tests a categorical target and the task is regression. Per the brief it is classification-only.")
w("- **RFE:** the project's model (HGBR) exposes neither `coef_` nor `feature_importances_`, so RFE cannot rank with it. RFE used "
  "`LinearRegression` on standardized features (the regression counterpart of logistic regression), eliminating one feature per step down to 1. Rank 1 = kept last.")
w("- **Tree-based importance:** (i) RandomForestRegressor(n_estimators=300, random_state=42) impurity importance; (ii) permutation importance "
  "(R² drop, 10 repeats) of the project's HGBR fitted on the training split.\n")
sel = pd.DataFrame({"MI": mi, "F (f_regression)": fv, "F p-value": pd.Series(pval, index=C), "RFE rank": rfe_rank,
                    "RF importance": rf_imp, "HGBR perm. importance": pi})
ranks = pd.DataFrame({"MI": mi.rank(ascending=False), "F": fv.rank(ascending=False), "RFE": rfe_rank.astype(float),
                      "RF": rf_imp.rank(ascending=False), "HGBR-perm": pi.rank(ascending=False)})
K = 6
sel["Mean rank"] = ranks.mean(axis=1)
sel[f"# methods top-{K}"] = (ranks <= K).sum(axis=1)
sel = sel.sort_values([f"# methods top-{K}", "Mean rank"], ascending=[False, True])
sel.index.name = "Feature"
w("**Scores per method** (sorted by agreement, then mean rank across the 5 methods)\n")
w(table(sel))
for col, s in [("MI", mi), ("F", fv), ("RF", rf_imp), ("HGBR-perm", pi)]:
    w(f"- {col} ranking: " + " > ".join(s.sort_values(ascending=False).index))
w("- RFE ranking: " + " > ".join(rfe_rank.sort_values().index))
SELECTED = list(sel.index[sel[f"# methods top-{K}"] >= 3])
w(f"\n**Final selected set — criterion: feature is in the top {K} (half of 12) of at least 3 of the 5 methods:** {SELECTED} ({len(SELECTED)} features).")
w(f"- Agreed by all 5 methods: {list(sel.index[sel[f'# methods top-{K}'] == 5])}.")
w(f"- Overlap with the project's own backward-elimination set {F}: {sorted(set(SELECTED) & set(F))}. "
  f"Only in this selection: {sorted(set(SELECTED) - set(F))}. Only in the project's: {sorted(set(F) - set(SELECTED))}.\n")

# ================= 10. comparison =================
w("## 10. Comparison: same model (HGBR, project hyperparameters, random_state 42), three inputs\n")
setups = {"(a) all 12 features": (hgb, C), "(b) selected features": (hgb, SELECTED), "(c) PCA ≥ 95% variance": (pca_hgb, C)}
rows_st, rows_wf = [], []
for name, (make, feats) in setups.items():
    model, secs = fit_timed(make, feats)
    nf = model[2].n_components_ if name.startswith("(c)") else len(feats)
    pred = model.predict(test[feats])
    m = {"Setup": name, "#features": nf, "Train time s (median of 5)": secs}
    m.update(regression(test.Target, pred)); m.update(ranking(test, pred))
    rows_st.append(m)
    t = time.perf_counter()
    wf = walk_forward(make, feats)
    m = {"Setup": name, "#features": nf if not name.startswith("(c)") else "per fold", "Backtest time s (68 fits)": time.perf_counter() - t}
    m.update(regression(test.Target, wf)); m.update(ranking(test, wf))
    rows_wf.append(m)
w(f"**Single temporal split** (train 2022–2023 = {len(train)} rows, test 2024–2026 = {len(test)} rows). PCA pipeline: "
  "median imputer → StandardScaler → PCA(0.95) → HGBR, all fit on train only, so the component count here is the training-split count.\n")
w(table(pd.DataFrame(rows_st), index=False))
ncomp = [make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA(n_components=0.95, random_state=RS))
         .fit(df[P.before(df, y, r)][C])[-1].n_components_ for y, r in test.groupby(P.RACE).groups]
w(f"**Walk-forward (the project's protocol)**: the same three setups, refit for each of the 68 test races. For PCA the pipeline is refit per fold "
  f"and keeps {min(ncomp)}–{max(ncomp)} components (95% variance). Reference: the project's backward-elimination 8 features score "
  f"RankCorr {r4(ours_m['RankCorr'])} and WinnerCorrect {r4(ours_m['WinnerCorrect'])} under the same protocol (section 3).\n")
w(table(pd.DataFrame(rows_wf), index=False))
w("Training times are wall-clock on this machine (4 logical cores) and vary from run to run. Treat them as relative, not exact.\n")

# ================= plots =================
plots = []
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
vc = df.Position.value_counts().sort_index()
ax[0].bar(vc.index, vc.values, color=BLUE, width=0.8)
ax[0].set(title="Finishing position (raw)", xlabel="Position", ylabel="Rows")
ax[1].hist(df.Target, bins=40, color=BLUE, edgecolor=SURFACE, linewidth=1)
ax[1].set(title="Model target: −1 / Position", xlabel="Target", ylabel="Rows")
plots.append(savefig(fig, "target_distribution.png"))

cm = LinearSegmentedColormap.from_list("div", [BLUE, "#f0efec", "#e34948"])
hc = df[C + ["Target"]].corr()
fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(hc, cmap=cm, vmin=-1, vmax=1)
ax.set_xticks(range(len(hc)), hc.columns, rotation=45, ha="right"); ax.set_yticks(range(len(hc)), hc.columns); ax.grid(False)
for i in range(len(hc)):
    for j in range(len(hc)):
        ax.text(j, i, f"{hc.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7, color=INK)
fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
ax.set_title("Correlation: 12 candidate features + target")
plots.append(savefig(fig, "correlation_heatmap.png"))

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(1, len(C) + 1)
ax.bar(x, evr["Explained variance ratio"], color=BLUE, width=0.7, label="Per component")
ax.plot(x, evr.Cumulative, color=ORANGE, marker="o", markersize=6, linewidth=2, label="Cumulative")
for lvl in (0.90, 0.95):
    ax.axhline(lvl, color=INK2, linewidth=0.8, linestyle="--")
    ax.text(len(C) + 0.4, lvl, f"{lvl:.0%}", va="center", fontsize=8, color=INK2)
ax.set(xticks=x, xlabel="Principal component", ylabel="Explained variance ratio", ylim=(0, 1.05), title="PCA scree plot (standardized 12 features)")
ax.legend(frameon=False, loc="center right")
plots.append(savefig(fig, "pca_scree.png"))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for a, s, t in ((ax[0], pi, "HGBR permutation importance (R² drop, train)"), (ax[1], rf_imp, "Random forest impurity importance (train)")):
    s = s.sort_values()
    a.barh(s.index, s.values, color=BLUE, height=0.7)
    a.set_title(t, fontsize=10)
plots.append(savefig(fig, "feature_importance.png"))

g = df[df.GridPosition <= 20].groupby("GridPosition")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(g.Position.mean().index, g.Position.mean().values, color=BLUE, marker="o", markersize=6, linewidth=2)
ax[0].plot([1, 20], [1, 20], color=INK2, linewidth=0.8, linestyle="--")
ax[0].set(title="Mean finish by grid slot (dashed = finish where you start)", xlabel="Grid position", ylabel="Mean finishing position", xticks=range(1, 21, 2))
ax[1].bar(g.Win.mean().index, g.Win.mean().values, color=BLUE, width=0.8)
ax[1].set(title="Win rate by grid slot", xlabel="Grid position", ylabel="Share of starts won", xticks=range(1, 21, 2))
plots.append(savefig(fig, "eda_grid_vs_finish.png"))

bins = pd.qcut(df.DriverForm, 10)
dfm = df.groupby(bins, observed=True).agg(Form=("DriverForm", "mean"), Finish=("Position", "mean"))
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(dfm.Form, dfm.Finish, color=BLUE, marker="o", markersize=7, linewidth=2)
ax.set(title="Recent form vs finish (DriverForm deciles)", xlabel="DriverForm (mean finish, last 5 races)", ylabel="Mean finishing position")
plots.append(savefig(fig, "eda_driverform_vs_finish.png"))

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.bar(dnf_year.index.astype(str), dnf_year.values, color=BLUE, width=0.6)
for xi, v in zip(dnf_year.index.astype(str), dnf_year.values):
    ax.text(xi, v, f"{v:.1%}", ha="center", va="bottom", fontsize=9, color=INK)
ax.set(title="Non-finish rate by season", ylabel="Share of starts not finished")
plots.append(savefig(fig, "eda_dnf_rate_by_year.png"))

w("## Plots\n")
w("Saved in `docs/plots/`:\n")
for p in plots:
    w(f"- `{p}`")
w("")

with open(os.path.join(DOCS, "CASE_STUDY_FACTS.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out))
print("Wrote", os.path.join(DOCS, "CASE_STUDY_FACTS.md"))
