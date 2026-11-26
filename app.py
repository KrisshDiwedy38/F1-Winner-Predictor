"""Streamlit dashboard for the F1 race predictor. Run: streamlit run app.py"""
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

import predictor as p

FEATURE_INFO = {
    "GridPosition": "Starting slot (pit-lane start counts as last)",
    "QualiPos": "Qualifying position",
    "QualiGapPct": "Best qualifying lap's gap to pole, in %",
    "DriverForm": "Driver's average finish over the last 5 races",
    "TeamForm": "Team's average finish over the last 5 races",
    "SeasonForm": "Driver's average finish so far this season",
    "TrackHist": "Driver's average finish at this circuit in earlier years",
    "WinRate": "Driver's share of wins in the last 10 races",
    "PosGained": "Driver's average places gained from grid to flag, last 5 races",
    "DNFRate": "Driver's share of non-finishes in the last 10 races",
    "TeamQualiForm": "Team's average qualifying gap over the last 5 races",
    "Rain": "Wet race (Open-Meteo rain archive)",
}

TEAM_COLOURS = {  # Ergast constructor names, 2022 onward
    "Red Bull": "#3671C6", "Ferrari": "#E8002D", "Mercedes": "#27F4D2", "McLaren": "#FF8000",
    "Aston Martin": "#229971", "Alpine F1 Team": "#FF87BC", "Williams": "#64C4FF", "Haas F1 Team": "#B6BABD",
    "RB F1 Team": "#6692FF", "AlphaTauri": "#5E8FAA", "Alfa Romeo": "#C92D4B", "Sauber": "#52E252",
    "Audi": "#F0F0F0", "Cadillac F1 Team": "#D4AF37",
}

st.set_page_config(page_title="F1 Race Predictor", page_icon="🏁", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Titillium+Web:wght@400;600;700;900&display=swap');
html, body, [class*="css"], .stMarkdown, h1, h2, h3 { font-family: 'Titillium Web', sans-serif; }
.block-container { padding-top: 3.5rem; max-width: 1200px; }
.hero { border-left: 6px solid #E10600; padding: 0.2rem 0 0.2rem 1rem; margin-bottom: 1.2rem; }
.hero .kicker { color: #E10600; font-weight: 700; letter-spacing: .18em; text-transform: uppercase; font-size: .8rem; }
.hero h1 { margin: 0; font-weight: 900; font-size: 2.6rem; line-height: 1.1; }
.hero .meta { color: #A0A0AE; }
.podium { display: flex; gap: 1rem; align-items: flex-end; margin: 1rem 0 2rem; }
.step { flex: 1; background: #1F1F2B; border-radius: 12px; padding: 1rem 1.2rem; border-top: 5px solid var(--team); }
.step.p1 { min-height: 210px; } .step.p2 { min-height: 175px; } .step.p3 { min-height: 150px; }
.step .pos { font-size: 2.6rem; font-weight: 900; color: var(--team); line-height: 1; }
.step .code { font-size: 1.9rem; font-weight: 700; letter-spacing: .05em; }
.step .team { color: #A0A0AE; }
.step .tag { display: inline-block; margin-top: .4rem; background: #E10600; color: white; font-size: .72rem;
             font-weight: 700; padding: .1rem .5rem; border-radius: 4px; letter-spacing: .1em; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=3600, show_spinner="Updating race data from FastF1…")
def load_data():
    p.setup()
    return p.update_data(log=lambda message: None)


@st.cache_data(show_spinner=False)
def schedule(year):
    p.setup()
    return p.schedule(year)


@st.cache_data(ttl=900, show_spinner="Running the model…")  # recheck every 15 min, so new qualifying results show up
def run_prediction(year, rnd, data_version):
    return p.predict(load_data(), year, rnd)


@st.cache_data(show_spinner="Backtesting on every race since 2024…")
def run_backtest(data_version):
    return p.backtest(p.add_features(load_data()), p.FEATURES)


def colour(team):
    return TEAM_COLOURS.get(team, "#8A8A96")


def podium(race):
    cards = []
    for i in (1, 0, 2):  # P2, P1, P3 so the winner stands in the middle
        row = race.iloc[i]
        tag = '<div class="tag">PREDICTED WINNER</div>' if i == 0 else ""
        cards.append(f'<div class="step p{i + 1}" style="--team:{colour(row.TeamName)}">'
                     f'<div class="pos">P{i + 1}</div><div class="code">{escape(row.Abbreviation)}</div>'
                     f'<div class="team">{escape(str(row.TeamName))}</div>{tag}</div>')
    st.markdown(f'<div class="podium">{"".join(cards)}</div>', unsafe_allow_html=True)


def order_chart(race):
    chart_data = race.assign(
        Label=race.Predicted.astype(str).str.rjust(2) + "  " + race.Abbreviation,
        Rating=(race.Score / race.Score.min()).clip(lower=0).mul(100).round(),  # leader = 100
        Colour=race.TeamName.map(colour),
    )
    bars = alt.Chart(chart_data).mark_bar(cornerRadiusEnd=5, height=18).encode(
        x=alt.X("Rating:Q", axis=None, scale=alt.Scale(domain=[0, 125])),
        y=alt.Y("Label:N", sort=None, title=None, axis=alt.Axis(labelFontSize=14, labelFont="Titillium Web",
                                                                labelColor="#F5F5F7", ticks=False, domain=False)),
        color=alt.Color("Colour:N", scale=None),
        tooltip=[alt.Tooltip("Abbreviation", title="Driver"), alt.Tooltip("TeamName", title="Team"),
                 alt.Tooltip("Rating", title="Rating (leader = 100)")],
    )
    labels = bars.mark_text(align="left", dx=6, font="Titillium Web").encode(text="TeamName:N", color=alt.value("#A0A0AE"))
    return (bars + labels).properties(height=28 * len(race)).configure_view(stroke=None)


def accuracy_chart(race):
    field = len(race)
    points = alt.Chart(race.assign(Colour=race.TeamName.map(colour))).mark_circle(size=180, opacity=.9).encode(
        x=alt.X("Predicted:Q", scale=alt.Scale(domain=[0, field + 1]), title="Predicted position"),
        y=alt.Y("Actual:Q", scale=alt.Scale(domain=[field + 1, 0]), title="Actual position"),
        color=alt.Color("Colour:N", scale=None),
        tooltip=["Abbreviation", "TeamName", "Predicted", "Actual"],
    )
    perfect = alt.Chart(pd.DataFrame({"x": [0, field + 1]})).mark_line(color="#E10600", strokeDash=[6, 4]).encode(
        x="x:Q", y="x:Q")
    return (perfect + points).properties(height=380)


# ---------- sidebar ----------

data = load_data()
data_version = len(data)
next_year, next_round = p.next_race()

st.sidebar.markdown("## 🏁 Race")
years = list(range(p.FIRST_YEAR, next_year + 1))
year = st.sidebar.selectbox("Season", years, index=len(years) - 1)
events = schedule(year)
completed = set(zip(data.Year, data.Round))
upcoming = {i for i, r in enumerate(events.itertuples()) if not p.race_done(r)}
labels = [f"R{r.Round} · {r.EventName}" + (" (upcoming)" if i in upcoming else "")
          for i, r in enumerate(events.itertuples())]
# Every race already in the data, plus every race still to come this season.
selectable = [i for i, r in enumerate(events.itertuples()) if (year, r.Round) in completed or i in upcoming]
default = selectable.index(next((i for i in selectable if events.Round.iloc[i] == next_round), selectable[-1]))
choice = st.sidebar.selectbox("Round", selectable, index=default, format_func=lambda i: labels[i])
rnd = int(events.Round.iloc[choice])
kicker = "Next race" if (year, rnd) == (next_year, next_round) else "Upcoming race" if choice in upcoming else "Race replay"
st.sidebar.caption(f"{data.groupby(p.RACE).ngroups} races in the dataset, {p.FIRST_YEAR} to today.")

# ---------- main ----------

race, event, note = run_prediction(year, rnd, data_version)
st.markdown(f"""<div class="hero"><div class="kicker">{kicker} · Round {rnd}</div>
<h1>{escape(event.EventName)}</h1><div class="meta">{escape(event.Locality)} · {event.RaceStart:%d %B %Y}</div></div>""",
            unsafe_allow_html=True)
if note:
    st.info(note, icon="ℹ️")

podium(race)

tab_order, tab_details, tab_model = st.tabs(["Predicted order", "Driver details", "How good is the model?"])

with tab_order:
    if "Actual" in race and race.Actual.notna().any():
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.altair_chart(order_chart(race), use_container_width=True)
        with right:
            winner = race.loc[race.Actual == 1, "Abbreviation"].iloc[0]
            hit = "✅ called it" if winner == race.Abbreviation[0] else f"❌ actual winner: {winner}"
            st.metric("Predicted winner", race.Abbreviation[0], hit, delta_color="off")
            st.markdown("**Predicted vs actual** — dots on the red line were predicted exactly")
            st.altair_chart(accuracy_chart(race), use_container_width=True)
    else:
        st.altair_chart(order_chart(race), use_container_width=True)
    st.caption("Bar length = the model's rating of each driver for this race, with the predicted leader at 100.")

with tab_details:
    columns = {"Predicted": "Pred.", "Abbreviation": "Driver", "TeamName": "Team", "GridPosition": "Grid",
               "QualiGapPct": "Quali gap %", "DriverForm": "Form (last 5)", "TeamForm": "Team form",
               "TrackHist": "At this track", "WinRate": "Win rate", "DNFRate": "DNF rate", "Actual": "Actual"}
    table = race[[c for c in columns if c in race]].rename(columns=columns)
    numeric = table.columns.drop(["Driver", "Team"])
    table[numeric] = table[numeric].apply(pd.to_numeric)
    table = table.dropna(axis=1, how="all")  # e.g. grid and quali gap before qualifying
    st.dataframe(table, hide_index=True, use_container_width=True, height=35 * len(table) + 38, column_config={
        "Quali gap %": st.column_config.NumberColumn(format="%.2f"),
        "Form (last 5)": st.column_config.NumberColumn(format="%.1f"),
        "Team form": st.column_config.NumberColumn(format="%.1f"),
        "At this track": st.column_config.NumberColumn(format="%.1f"),
        "Win rate": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
        "DNF rate": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
        "Actual": st.column_config.NumberColumn(format="%d"),
    })
    st.caption("Form and history columns are average finishing positions (lower is better). None = no history yet (e.g. first visit to a track).")

with tab_model:
    scores = run_backtest(data_version)
    st.markdown(f"Walk-forward test on **{len(scores)} races** since {p.TEST_FROM}: each race is predicted by a "
                "model trained only on the races before it, exactly as it would be used for real.")
    a, b, c = st.columns(3)
    a.metric("Winner predicted correctly", f"{scores.WinnerCorrect.mean():.0%}")
    b.metric("Actual top 10 found in predicted top 10", f"{scores.Top10Overlap.mean() * 10:.1f} / 10")
    c.metric("Rank correlation (1 = perfect order)", f"{scores.RankCorr.mean():.2f}")
    st.caption(f"For context: the pole-sitter won {scores.PoleWon.mean():.0%} of these races. The model's edge is the "
               "full order behind the winner, which grid position alone can't give.")
    scores["Race"] = scores.Year.astype(str) + " R" + scores.Round.astype(str) + " · " + scores.EventName
    trend = alt.Chart(scores.reset_index()).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("index:O", axis=None, title=None),
        y=alt.Y("RankCorr:Q", title="Rank correlation", scale=alt.Scale(domain=[-0.2, 1])),
        color=alt.condition("datum.WinnerCorrect", alt.value("#E10600"), alt.value("#4A4A5A")),
        tooltip=["Race", alt.Tooltip("RankCorr", format=".2f"), "WinnerCorrect"],
    ).properties(height=260)
    st.altair_chart(trend, use_container_width=True)
    st.caption("One bar per race. Red = winner predicted correctly.")
    st.markdown("**Features the model uses** (picked by backward elimination, see `python predictor.py --evaluate`)")
    st.dataframe(pd.DataFrame({"Feature": p.FEATURES, "Meaning": [FEATURE_INFO[f] for f in p.FEATURES]}),
                 hide_index=True, use_container_width=True)
