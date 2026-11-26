# F1 Race Predictor

Predicts the finishing order of a Formula 1 race (winner + full standings) using only information available
before the race starts. One model, one output, shown in a Streamlit dashboard or in the terminal.

```
pip install -r requirements.txt
streamlit run app.py              # dashboard
python predictor.py               # next race in the terminal
python predictor.py 2026 20       # any round; past rounds also show the actual result
python predictor.py --evaluate    # rerun the feature selection
python test_predictor.py          # data-leakage checks
```

The first run downloads every race since 2022 into `races.csv` (one row per driver per race). Later runs only
fetch races that are missing. If the Ergast API rate limit is reached, progress is kept and a rerun continues.

## Data
| Source | What |
|---|---|
| Ergast API (jolpica mirror, via FastF1) | Race results, grid, status, qualifying positions and Q1/Q2/Q3 times, schedule |
| Open-Meteo weather archive | Rain during the first two race hours at the circuit (wet if ≥ 0.5 mm) |

## Model
A shallow `HistGradientBoostingRegressor` (depth 3, learning rate 0.05) trained on **−1 / finishing position**.
The transform makes P1 vs P2 count far more than P15 vs P16, so the model concentrates on the front of the field.
Drivers are ranked by the model's prediction. Before qualifying has run, the same model is trained without the
grid and qualifying features, and the app says so.

## Features
12 candidates were tested; every history feature uses earlier races only.

| Feature | Meaning | Kept |
|---|---|---|
| GridPosition | Starting slot (pit-lane start = last) | ✅ |
| QualiPos | Qualifying position | ✅ |
| DriverForm | Driver's average finish, last 5 races | ✅ |
| TeamForm | Team's average finish, last 5 races (both cars averaged per race) | ✅ |
| WinRate | Driver's share of wins, last 10 races | ✅ |
| PosGained | Driver's average places gained grid → flag, last 5 races | ✅ |
| DNFRate | Driver's share of non-finishes, last 10 races | ✅ |
| TeamQualiForm | Team's average qualifying gap to pole, last 5 races | ✅ |
| QualiGapPct | Best qualifying lap's gap to pole, % | dropped |
| SeasonForm | Driver's average finish this season | dropped |
| TrackHist | Driver's average finish at this circuit in earlier years | dropped |
| Rain | Wet race | dropped |

**How they were chosen:** a walk-forward backtest predicts each of the 68 races from 2024 to São Paulo 2026 using
a model trained only on the races before it. Starting from all 12 features, backward elimination repeatedly
removed the feature whose removal helped rank correlation the most, stopping when every removal hurt.

| Feature set | Rank correlation | Winner correct | Actual top 10 in predicted top 10 |
|---|---|---|---|
| All 12 | 0.694 | 55.9% | 7.9 / 10 |
| Selected 8 | **0.706** | **58.8%** | **7.9 / 10** |

For context, the pole-sitter won 60.3% of those races. The model matches that for the winner; what it adds is the
order of the whole field. Predicting raw position instead of −1/position got the winner right only 32% of the time.

## Leakage checks
`test_predictor.py` builds a tiny synthetic season and asserts that:
- changing a race's result doesn't change any of that race's features,
- team form never includes a teammate's result from the same race,
- a pit-lane start is treated as starting last.

## Limitations
- Grid comes from qualifying order, so grid penalties are not included.
- Before qualifying, drivers are taken from the last race (stand-ins are missed).
- Open-Meteo rain agrees with F1's on-track rain sensor on 82% of the races where both exist; short showers can be missed.
- Team renames (e.g. Sauber → Audi) start that team's history from scratch.
- 68 test races is a small sample: a couple of upsets move the winner rate by several points.
