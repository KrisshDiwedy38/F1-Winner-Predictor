"""F1 race predictor: predicted finishing order for a race, using only pre-race data.

    python predictor.py                 # next race
    python predictor.py 2026 21         # a specific round (past rounds also show the actual result)
    python predictor.py --evaluate      # rerun the feature selection that produced FEATURES

Data: results and qualifying from the Ergast API (via FastF1), rain from Open-Meteo's weather archive.
"""
import argparse
import logging
import os

import fastf1 as f1
import pandas as pd
import requests
from fastf1.ergast import Ergast
from fastf1.req import RateLimitExceededError
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "races.csv")
FIRST_YEAR = 2022  # start of the ground-effect car regulations
TEST_FROM = 2024   # walk-forward evaluation predicts every race from this season on
RACE = ["Year", "Round"]
WET_MM = 0.5       # rain over the first two race hours that counts as a wet race

CANDIDATES = ["GridPosition", "QualiPos", "QualiGapPct", "DriverForm", "TeamForm", "SeasonForm",
              "TrackHist", "WinRate", "PosGained", "DNFRate", "TeamQualiForm", "Rain"]
# Chosen by `--evaluate` (walk-forward backward elimination over 68 races, 2024-2026):
# dropped QualiGapPct, SeasonForm, TrackHist and Rain, each removal kept or improved rank correlation.
FEATURES = ["GridPosition", "QualiPos", "DriverForm", "TeamForm", "WinRate", "PosGained", "DNFRate", "TeamQualiForm"]
QUALI_FEATURES = {"GridPosition", "QualiPos", "QualiGapPct"}  # unknown until qualifying is over


def setup():
    logging.disable(logging.WARNING)  # FastF1 logs every request
    f1.Cache.enable_cache(os.path.join(HERE, "F1_Cache"))


def utc_now():
    return pd.Timestamp.now("UTC").tz_localize(None)


def start_time(date, time):
    """Session start as a naive UTC timestamp (Ergast gives a date and a UTC time separately)."""
    return date + pd.Timedelta(hours=time.hour, minutes=time.minute)


def before(df, year, rnd):
    """Mask of rows from races earlier than (year, rnd)."""
    return (df.Year < year) | ((df.Year == year) & (df.Round < rnd))


# ---------- data ----------

def schedule(year):
    """One row per round: name, circuit, coordinates and UTC start times of qualifying and the race."""
    s = Ergast().get_race_schedule(year)
    return pd.DataFrame({
        "Round": s["round"], "EventName": s["raceName"], "Circuit": s["circuitId"],
        "Locality": s["locality"], "Lat": s["lat"], "Long": s["long"],
        "QualiStart": [start_time(d, t) for d, t in zip(s["qualifyingDate"], s["qualifyingTime"])],
        "RaceStart": [start_time(d, t) for d, t in zip(s["raceDate"], s["raceTime"])],
    })


def race_done(event):
    return event.RaceStart + pd.Timedelta(hours=4) < utc_now()


def was_wet(event):
    """1 if Open-Meteo's archive shows at least WET_MM of rain in the first two race hours."""
    day = event.RaceStart.date()
    reply = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=30, params={
        "latitude": event.Lat, "longitude": event.Long, "hourly": "precipitation", "timezone": "UTC",
        "start_date": str(day), "end_date": str(day + pd.Timedelta(days=1))}).json()["hourly"]
    rain = pd.Series(reply["precipitation"], index=pd.to_datetime(reply["time"]))
    hour = event.RaceStart.floor("h")
    return int(rain[hour:hour + pd.Timedelta(hours=1)].sum() >= WET_MM)


def best_lap(q):
    """Best of Q1/Q2/Q3, in seconds."""
    laps = q.reindex(columns=["Q1", "Q2", "Q3"]).apply(lambda col: pd.to_timedelta(col, errors="coerce"))
    return laps.min(axis=1).dt.total_seconds()


def fetch_quali(year, rnd):
    content = Ergast().get_qualifying_results(year, rnd).content
    if not content:
        return pd.DataFrame(columns=["Abbreviation", "TeamName", "QualiPos", "QualiTime"])
    q = content[0]
    return pd.DataFrame({"Abbreviation": q["driverCode"], "TeamName": q["constructorName"],
                         "QualiPos": q["position"], "QualiTime": best_lap(q)})


def fetch_race(year, event):
    r = Ergast().get_race_results(year, event.Round).content[0]
    race = pd.DataFrame({"Abbreviation": r["driverCode"], "TeamName": r["constructorName"],
                         "GridPosition": r["grid"], "Position": r["position"], "Status": r["status"]})
    race["Rain"] = was_wet(event)
    race["Year"], race["Round"] = year, event.Round
    race["Circuit"], race["EventName"] = event.Circuit, event.EventName
    quali = fetch_quali(year, event.Round).drop(columns="TeamName")
    return race.merge(quali, on="Abbreviation", how="left")


def update_data(log=print):
    """Bring races.csv up to date. Only missing races are fetched, and each is saved as it arrives."""
    df = pd.read_csv(CSV) if os.path.exists(CSV) else pd.DataFrame(columns=RACE)
    have = set(zip(df.Year, df.Round))
    for year in range(FIRST_YEAR, utc_now().year + 1):
        for event in schedule(year).itertuples():
            if (year, event.Round) in have or not race_done(event):
                continue
            try:
                race = fetch_race(year, event)
            except Exception as e:
                if isinstance(e, RateLimitExceededError) or "Too Many Requests" in str(e):
                    log("Ergast rate limit reached (about 200 calls/hour). Progress is saved; rerun later for the rest.")
                    return pd.read_csv(CSV)
                log(f"Skipped {year} round {event.Round}: {e!r}")  # e.g. results not published yet
                continue
            race.to_csv(CSV, mode="a", header=not os.path.exists(CSV), index=False)
            log(f"Saved {year} round {event.Round}: {event.EventName}")
    return pd.read_csv(CSV)


# ---------- features ----------

def add_features(df):
    """Build model features. Pure function: every history feature uses earlier races only (shift(1))."""
    df = df.sort_values(RACE + ["Position"], na_position="last").reset_index(drop=True)
    field_size = df.groupby(RACE)["Abbreviation"].transform("size")
    df["GridPosition"] = df["GridPosition"].mask(df["GridPosition"] == 0, field_size)  # pit-lane start = last
    pole = df.groupby(RACE)["QualiTime"].transform("min")
    df["QualiGapPct"] = (df["QualiTime"] - pole) / pole * 100

    raced = df["Position"].notna()
    finished = df["Status"].str.match(r"Finished|\+|Lapped", na=False)
    df["DNF"] = (~finished).astype(float).where(raced)
    df["Win"] = (df["Position"] == 1).astype(float).where(raced)
    df["Gained"] = df["GridPosition"] - df["Position"]

    def history(keys, col, last_n=None):
        """Mean of `col` over each group's previous races (the last_n of them, or all)."""
        if last_n:
            return df.groupby(keys)[col].transform(lambda s: s.shift(1).rolling(last_n, min_periods=1).mean())
        return df.groupby(keys)[col].transform(lambda s: s.shift(1).expanding().mean())

    df["DriverForm"] = history("Abbreviation", "Position", last_n=5)
    df["SeasonForm"] = history(["Abbreviation", "Year"], "Position")
    df["TrackHist"] = history(["Abbreviation", "Circuit"], "Position")
    df["WinRate"] = history("Abbreviation", "Win", last_n=10)
    df["PosGained"] = history("Abbreviation", "Gained", last_n=5)
    df["DNFRate"] = history("Abbreviation", "DNF", last_n=10)

    # Team features: average both cars per race first, so a teammate's same-race result can't leak in.
    team = df.groupby(RACE + ["TeamName"])[["Position", "QualiGapPct"]].mean().reset_index()
    by_team = team.groupby("TeamName")
    team["TeamForm"] = by_team["Position"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    team["TeamQualiForm"] = by_team["QualiGapPct"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    return df.merge(team[RACE + ["TeamName", "TeamForm", "TeamQualiForm"]], on=RACE + ["TeamName"], how="left")


# ---------- model ----------

def train(rows, features):
    """Shallow gradient boosting on -1/position. The transform makes P1 vs P2 matter far more than
    P15 vs P16, which lifted winner accuracy from 32% to 57% in the backtest at equal rank quality.
    Lower prediction = better finish."""
    rows = rows[rows["Position"].notna()]
    model = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, min_samples_leaf=40, random_state=39)
    return model.fit(rows[features], -1 / rows["Position"])


def backtest(df, features, start_year=TEST_FROM):
    """Walk-forward: for each race from start_year, train on all earlier races and predict it.
    `df` must already have features. Returns one row of scores per race."""
    scores = []
    for (year, rnd), race in df[df.Year >= start_year].groupby(RACE):
        model = train(df[before(df, year, rnd)], features)
        predicted = pd.Series(model.predict(race[features]), index=race.index)
        actual = race["Position"]
        scores.append({
            "Year": year, "Round": rnd, "EventName": race["EventName"].iloc[0],
            "RankCorr": predicted.rank().corr(actual.rank()),
            "WinnerCorrect": actual[predicted.idxmin()] == 1,
            "PoleWon": actual[race["GridPosition"].idxmin()] == 1,
            "Top10Overlap": len(set(predicted.nsmallest(10).index) & set(actual.nsmallest(10).index)) / 10,
        })
    return pd.DataFrame(scores)


def summary(scores):
    return scores[["RankCorr", "WinnerCorrect", "Top10Overlap"]].mean().round(3).to_dict()


def score_without(df, features, drop):
    """Backtest summary with one feature removed. One thread per fit: faster on small data, run in parallel."""
    with threadpool_limits(1):
        return drop, summary(backtest(df, [f for f in features if f != drop]))


def select_features(df):
    """Backward elimination: keep dropping the feature whose removal helps (or costs < 0.002) rank correlation."""
    df = add_features(df)
    features = list(CANDIDATES)
    scores = backtest(df, features)
    best = summary(scores)
    print(f"{df.groupby(RACE).ngroups} races in data, {len(scores)} test races ({TEST_FROM} onward)")
    print(f"Reference: the pole-sitter won {scores.PoleWon.mean():.1%} of test races\n")
    print(f"All {len(features)} features: {best}")
    while len(features) > 1:
        trials = dict(Parallel(n_jobs=-1)(delayed(score_without)(df, features, f) for f in features))
        drop, score = max(trials.items(), key=lambda kv: kv[1]["RankCorr"])
        if score["RankCorr"] < best["RankCorr"] - 0.002:
            break  # every removal hurts
        features.remove(drop)
        best = score
        print(f"Drop {drop:<14} -> {score}")
    print(f"\nSelected: {features}")
    return features


def prediction_rows(df, year, event):
    """Driver rows for the race to predict, the features usable for it, and a note for the reader."""
    rows = df[(df.Year == year) & (df.Round == event.Round)].copy()
    if len(rows):  # race already run: keep the result aside and hide it from feature building
        rows["Actual"] = rows["Position"]
        rows[["Position", "Status"]] = None
        return rows, FEATURES, ""

    quali = fetch_quali(year, event.Round) if event.QualiStart < utc_now() else None
    if quali is not None and len(quali):
        rows = quali.assign(GridPosition=quali["QualiPos"])
        features, note = FEATURES, "Grid taken from qualifying order (grid penalties not included)."
    else:
        history = df[before(df, year, event.Round)]
        last_year, last_round = max(zip(history.Year, history.Round))  # races.csv isn't in date order
        rows = history[(history.Year == last_year) & (history.Round == last_round)][["Abbreviation", "TeamName"]]
        features = [f for f in FEATURES if f not in QUALI_FEATURES]
        note = "Qualifying hasn't run yet, so this uses form and history only (drivers from the last race)."
    rows = rows.assign(Year=year, Round=event.Round, Circuit=event.Circuit, EventName=event.EventName)
    return rows, features, note


def predict(df, year, rnd):
    """Predicted finishing order for one race. Returns (table sorted by prediction, event, note)."""
    event = schedule(year).set_index("Round", drop=False).loc[rnd]
    rows, features, note = prediction_rows(df, year, event)
    all_rows = add_features(pd.concat([df[before(df, year, rnd)], rows], ignore_index=True))
    race = all_rows[(all_rows.Year == year) & (all_rows.Round == rnd)].copy()
    race["Score"] = train(all_rows[before(all_rows, year, rnd)], features).predict(race[features])
    race = race.sort_values("Score").reset_index(drop=True)
    race.insert(0, "Predicted", range(1, len(race) + 1))
    return race, event, note


def next_race():
    year = utc_now().year
    for y in (year, year + 1):
        for event in schedule(y).itertuples():
            if not race_done(event):
                return y, event.Round
    raise SystemExit("No upcoming race in the schedule.")


def main():
    parser = argparse.ArgumentParser(description="Predict the finishing order of an F1 race.")
    parser.add_argument("year", type=int, nargs="?")
    parser.add_argument("round", type=int, nargs="?")
    parser.add_argument("--evaluate", action="store_true", help="rerun the feature selection")
    args = parser.parse_args()

    setup()
    df = update_data()
    if args.evaluate:
        select_features(df)
        return
    year, rnd = (args.year, args.round) if args.round else next_race()
    race, event, note = predict(df, year, rnd)

    print(f"\n{year} {event.EventName} (round {rnd})")
    if note:
        print(note)
    print(f"Predicted winner: {race.Abbreviation[0]} ({race.TeamName[0]})\n")
    table = race.rename(columns={"Abbreviation": "Driver", "TeamName": "Team"})
    columns = ["Predicted", "Driver", "Team"] + (["Actual"] if "Actual" in table else [])
    table = table[columns]
    if "Actual" in table:
        table["Actual"] = table["Actual"].astype("Int64")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
