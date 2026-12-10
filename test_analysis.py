"""
Tests for analysis.py.

Each test uses a small hand-built or simulated table where the correct
answer is known, so a wrong result shows up as a failed assertion.
Run with either `python test_analysis.py` or `pytest`.
"""

import math

import numpy as np
import pandas as pd

import analysis


def make_panel(seed=0, teams=30):
    """Simulates a merged team-season table for 2014-2025."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(teams):
        skill = rng.normal(150, 50)
        for season in range(2014, 2026):
            prior = rng.uniform(0.1, 0.9)
            ret = rng.uniform(0.2, 0.9)
            net = rng.normal(0, 5) if season >= 2021 else np.nan
            win = (0.1 + 0.4 * prior + 0.001 * skill
                   + rng.normal(0, 0.05))
            rows.append({"team_key": "team{}".format(t),
                         "team": "Team {}".format(t), "season": season,
                         "win_pct": win, "prior_win_pct": prior,
                         "delta_win": win - prior, "talent_4yr": skill,
                         "ret_ppa": ret, "net_portal_talent": net,
                         "n_in": rng.integers(2, 20) if season >= 2021
                         else np.nan,
                         "n_out": rng.integers(2, 25) if season >= 2021
                         else np.nan,
                         "post_portal": season >= 2021})
    return analysis.add_derived_columns(pd.DataFrame(rows))


def test_add_derived_columns():
    df = pd.DataFrame({"n_in": [10, 3], "n_out": [4, 8],
                       "post_portal": [True, False]})
    out = analysis.add_derived_columns(df)
    assert list(out["net_portal_count"]) == [6, -5]
    assert list(out["post_portal_int"]) == [1, 0]


def test_rank_within_season():
    df = pd.DataFrame({"season": [2020, 2020, 2020, 2021, 2021],
                       "x": [5.0, 1.0, 3.0, 10.0, 20.0]})
    out = analysis.rank_within_season(df, ["x"])
    assert list(out["x"].round(3)) == [1.0, 0.333, 0.667, 0.5, 1.0]
    assert list(df["x"]) == [5.0, 1.0, 3.0, 10.0, 20.0]  # input unchanged


def test_select_seasons():
    df = pd.DataFrame({"season": [2019, 2020, 2021, 2022]})
    assert len(analysis.select_seasons(df, None)) == 4
    kept = analysis.select_seasons(df, (2020, 2021))
    assert list(kept["season"]) == [2020, 2021]
    assert len(analysis.select_seasons(df, (2021, 9999))) == 2


def test_key_coefficient_recovers_known_slope():
    rng = np.random.default_rng(1)
    n = 400
    df = pd.DataFrame({"team_key": rng.integers(0, 40, n).astype(str),
                       "x": rng.normal(size=n)})
    df["y"] = 3 * df["x"] + rng.normal(0, 0.5, n)
    df.loc[0, "x"] = np.nan  # rows with missing values are dropped
    out = analysis.key_coefficient(df, "y ~ x", "x", ["y", "x"])
    assert abs(out["coef"] - 3) < 0.15
    assert out["n"] == n - 1
    assert out["ci_low"] < out["coef"] < out["ci_high"]
    assert math.isclose(out["std_effect"], out["coef"] * out["sd_x"])


def test_variance_explained_perfect_and_additive():
    df = pd.DataFrame({"win_pct": [0.1, 0.2, 0.3, 0.4, 0.5],
                       "prior_win_pct": [0.5, 0.1, 0.4, 0.2, 0.3],
                       "talent_4yr": [100, 200, 300, 400, 500]})
    out = analysis.variance_explained(df)
    assert math.isclose(out["r2_talent"], 1.0)
    assert math.isclose(out["r2_both"], 1.0)
    assert math.isclose(out["r2_increment"],
                        out["r2_both"] - out["r2_prior"])
    assert out["n"] == 5


def test_out_of_sample_split_and_error_ordering():
    panel = make_panel()
    out = analysis.out_of_sample(panel)
    # 2014-2022 train, 2023-2025 test, 30 teams each
    assert out["n_train"] == 30 * 9
    assert out["n_test"] == 30 * 3
    # talent really drives win_pct in the simulation, so it must help
    assert out["prior + talent"]["mae"] < out["prior only"]["mae"]
    assert out["mae_improvement"] > 0
    low, high = out["mae_improvement_ci"]
    assert low > 0 and low < high


def test_cluster_bootstrap_diff_constant_difference():
    df = pd.DataFrame({"team_key": ["a", "a", "b", "c"],
                       "d": [0.2, 0.2, 0.2, 0.2]})
    low, high = analysis.cluster_bootstrap_diff(df, "d", n_boot=200)
    assert math.isclose(low, 0.2) and math.isclose(high, 0.2)


def test_era_interaction_no_change_when_slope_is_equal():
    panel = make_panel(seed=3)
    out = analysis.era_interaction(panel)
    assert abs(out["slope_before"] - 0.001) < 0.0003
    assert abs(out["slope_change"]) < 0.0004
    assert 0 <= out["p_change"] <= 1


def test_top_quartile_test_groups_and_means():
    rows = []
    for season in (2021, 2022):
        for i, (net, delta) in enumerate([(1, 0.0), (2, -0.1), (3, 0.0),
                                          (4, 0.4)]):
            rows.append({"season": season, "net_portal_talent": net,
                         "delta_win": delta, "prior_win_pct": 0.5,
                         "post_portal": True})
    rows.append({"season": 2019, "net_portal_talent": 99.0,
                 "delta_win": 9.0, "prior_win_pct": 0.5,
                 "post_portal": False})  # pre-portal row must be ignored
    out = analysis.top_quartile_test(pd.DataFrame(rows))
    assert out["n_top"] == 2 and out["n_rest"] == 6
    assert math.isclose(out["mean_top"], 0.4)
    assert math.isclose(out["mean_rest"], -0.2 / 6)
    assert math.isclose(out["difference"],
                        out["mean_top"] - out["mean_rest"])
    assert 0 <= out["welch_p"] <= 1 and 0 <= out["mannwhitney_p"] <= 1


def test_top_quartile_adjusted_removes_regression_to_the_mean():
    rng = np.random.default_rng(5)
    rows = []
    for season in range(2021, 2026):
        for team in range(80):
            prior = rng.uniform(0.1, 0.9)
            # weaker teams gain more portal talent; delta depends only on
            # prior record, so the adjusted top-group effect should be ~0
            rows.append({"team_key": "t{}".format(team), "season": season,
                         "post_portal": True, "prior_win_pct": prior,
                         "ret_ppa": rng.uniform(0.2, 0.9),
                         "talent_4yr": rng.normal(170, 50),
                         "net_portal_talent": -8 * prior
                         + rng.normal(0, 1.5),
                         "delta_win": 0.5 - prior + rng.normal(0, 0.05)})
    out = analysis.top_quartile_adjusted(pd.DataFrame(rows))
    assert out["n"] == 400
    assert out["unadjusted"]["coef"] > 0.05  # weak priors bounce back
    assert abs(out["prior record"]["coef"]) < 0.03
    assert abs(out["all controls"]["coef"]) < 0.03
    assert out["prior record"]["ci"][0] < 0 < out["prior record"]["ci"][1]


def test_program_residuals_order_and_min_seasons():
    rows = []
    for team, offset in (("a", 0.1), ("b", -0.1)):
        for i in range(4):
            talent = 100 + 50 * i
            rows.append({"team_key": team, "team": team.upper(),
                         "season": 2020 + i, "talent_4yr": talent,
                         "win_pct": 0.3 + 0.002 * (talent - 100) + offset})
    rows.append({"team_key": "c", "team": "C", "season": 2020,
                 "talent_4yr": 150, "win_pct": 0.5})
    out = analysis.program_residuals(pd.DataFrame(rows), min_seasons=2)
    assert list(out.index) == ["b", "a"]  # worst first; "c" has 1 season
    assert out.loc["a", "resid"] > 0 > out.loc["b", "resid"]


def test_prepare_variant_filters_and_formula():
    panel = make_panel()
    panel.loc[0, "ret_ppa"] = 1.7
    tables = {"main": panel, "window3": panel}
    rq2 = analysis.SPECS["RQ2"]
    df, formula = analysis.prepare_variant("exclude 2020-21", rq2, tables)
    assert not df["season"].isin([2020, 2021]).any()
    df, _ = analysis.prepare_variant("ret_ppa in [0, 1]", rq2, tables)
    assert df["ret_ppa"].between(0, 1).all() and len(df) == len(panel) - 1
    _, formula = analysis.prepare_variant("season fixed effects", rq2,
                                          tables)
    assert formula.endswith("+ C(season)")
    df, _ = analysis.prepare_variant("rank-based", rq2, tables)
    assert df["talent_4yr"].between(0, 1).all()
    rq3 = analysis.SPECS["RQ3"]
    df, _ = analysis.prepare_variant("baseline", rq3, tables)
    assert df["season"].min() == 2021


def test_robustness_table_shape():
    panel = make_panel()
    table = analysis.robustness_table({"main": panel, "window3": panel})
    counts = table.groupby("model").size().to_dict()
    # the ret_ppa filter is skipped for RQ1, which does not use ret_ppa
    assert counts == {"RQ1": 5, "RQ2": 6, "RQ3": 6, "RQ3 (count)": 6}
    assert table["coef"].notna().all()
    base = table[(table["model"] == "RQ1") & (table["variant"] == "baseline")]
    assert base.iloc[0]["n"] == 30 * 12


def main():
    """Runs every test_ function in this file without pytest."""
    tests = [(name, func) for name, func in globals().items()
             if name.startswith("test_") and callable(func)]
    for name, func in tests:
        func()
        print("passed", name)
    print("All {} tests passed.".format(len(tests)))


if __name__ == "__main__":
    main()
