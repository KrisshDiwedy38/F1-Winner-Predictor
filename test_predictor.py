"""Leakage checks for add_features. Run: python test_predictor.py"""
import pandas as pd

from predictor import add_features


def season():
    """3 races, 2 teams x 2 drivers, finishing in a fixed order."""
    rows = []
    for rnd in (1, 2, 3):
        for pos, (driver, team) in enumerate([("AAA", "Red"), ("BBB", "Blue"), ("CCC", "Red"), ("DDD", "Blue")], 1):
            rows.append({"Year": 2024, "Round": rnd, "Abbreviation": driver, "TeamName": team,
                         "GridPosition": pos, "Position": pos, "Status": "Finished", "Rain": 0,
                         "Circuit": "monza", "QualiPos": pos, "QualiTime": 80.0 + pos})
    return pd.DataFrame(rows)


FEATURES = ["DriverForm", "TeamForm", "SeasonForm", "TrackHist", "WinRate", "PosGained", "DNFRate",
            "TeamQualiForm", "QualiGapPct", "GridPosition"]


def race(df, rnd):
    return df[df.Round == rnd].set_index("Abbreviation").sort_index()


def test_result_does_not_leak():
    original = add_features(season())
    changed = season()
    changed.loc[changed.Round == 3, "Position"] = [4, 3, 2, 1]  # reverse race 3's result
    changed.loc[changed.Round == 3, "Status"] = "Retired"
    pd.testing.assert_frame_equal(race(original, 3)[FEATURES], race(add_features(changed), 3)[FEATURES])


def test_team_form_excludes_same_race():
    df = race(add_features(season()), 2)
    assert df.loc["AAA", "TeamForm"] == 2.0  # Red cars finished 1st and 3rd in race 1 only
    assert df.loc["BBB", "TeamForm"] == 3.0  # Blue: 2nd and 4th


def test_pit_lane_start_is_last():
    df = season()
    df.loc[(df.Round == 1) & (df.Abbreviation == "AAA"), "GridPosition"] = 0
    assert race(add_features(df), 1).loc["AAA", "GridPosition"] == 4


if __name__ == "__main__":
    test_result_does_not_leak()
    test_team_form_excludes_same_race()
    test_pit_lane_start_is_last()
    print("All 3 checks passed.")
