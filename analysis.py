"""
Final analysis for the FBS recruiting / returning production / transfer
portal project (CSE 163 Part 3).

Usage:
    python analysis.py [--data-dir data] [--out-dir output]

Builds the merged team-season table with eda.build_table, then answers the
three research questions:

  RQ1  how much of win_pct recruiting explains, and whether it improves
       out-of-sample prediction (train 2014-2022, test 2023-2025)
  RQ2  returning production vs. year-over-year change in win_pct
  RQ3  net transfer-portal talent vs. year-over-year change (2021-2025),
       including a top-quartile vs. everyone-else comparison

It also runs robustness checks, compares the recruiting relationship before
and after the portal era, and lists the programs that most over- and
under-perform their recruiting rating. Every number quoted in the report is
written to <out-dir>/results/analysis_results.txt, tables go to
<out-dir>/results/, and figures go to <out-dir>/figures/ (names beginning
with "final_").
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from scipy import stats  # noqa: E402

import data_prep as prep  # noqa: E402
import eda  # noqa: E402

TRAIN_END = 2022
TEST_START = 2023
N_BOOT = 2000
SEED = 163

# name -> formula, key coefficient, predictors, first season, last season
SPECS = {
    "RQ1": {"formula": "win_pct ~ prior_win_pct + talent_4yr",
            "key": "talent_4yr",
            "outcome": "win_pct",
            "predictors": ["prior_win_pct", "talent_4yr"],
            "seasons": None},
    "RQ2": {"formula": "delta_win ~ ret_ppa + prior_win_pct + talent_4yr",
            "key": "ret_ppa",
            "outcome": "delta_win",
            "predictors": ["ret_ppa", "prior_win_pct", "talent_4yr"],
            "seasons": None},
    "RQ3": {"formula": ("delta_win ~ net_portal_talent + ret_ppa"
                        " + talent_4yr + prior_win_pct"),
            "key": "net_portal_talent",
            "outcome": "delta_win",
            "predictors": ["net_portal_talent", "ret_ppa", "talent_4yr",
                           "prior_win_pct"],
            "seasons": (prep.PORTAL_FIRST_SEASON, 9999)},
    "RQ3 (count)": {"formula": ("delta_win ~ net_portal_count + ret_ppa"
                                " + talent_4yr + prior_win_pct"),
                    "key": "net_portal_count",
                    "outcome": "delta_win",
                    "predictors": ["net_portal_count", "ret_ppa",
                                   "talent_4yr", "prior_win_pct"],
                    "seasons": (prep.PORTAL_FIRST_SEASON, 9999)},
}

VARIANTS = ["baseline", "exclude 2020-21", "3-year window", "rank-based",
            "ret_ppa in [0, 1]", "season fixed effects"]


# ------------------------------------------------------------ preparation
def add_derived_columns(merged):
    """
    Adds columns used only by the final analysis.

    Args:
        merged: merged team-season table from eda.build_table.

    Returns:
        Copy with net_portal_count (transfers in minus transfers out,
        which does not depend on ratings) and post_portal_int (0 or 1).
    """
    out = merged.copy()
    out["net_portal_count"] = out["n_in"] - out["n_out"]
    out["post_portal_int"] = out["post_portal"].astype(int)
    return out


def rank_within_season(df, columns):
    """
    Replaces columns with their within-season percentile ranks (0 to 1).

    Args:
        df: DataFrame with a season column.
        columns: columns to convert.

    Returns:
        Copy of df with the listed columns converted.
    """
    out = df.copy()
    for col in columns:
        out[col] = out.groupby("season")[col].rank(pct=True)
    return out


def select_seasons(df, seasons):
    """
    Keeps rows whose season is inside (first, last), inclusive.

    Args:
        df: DataFrame with a season column.
        seasons: None to keep everything, or a (first, last) tuple.

    Returns:
        The filtered DataFrame.
    """
    if seasons is None:
        return df
    return df[(df["season"] >= seasons[0]) & (df["season"] <= seasons[1])]


# ----------------------------------------------------------------- models
def clustered_fit(df, formula):
    """
    Fits OLS with standard errors clustered by team.

    Args:
        df: complete-case DataFrame with a team_key column.
        formula: statsmodels formula.

    Returns:
        The fitted results object.
    """
    data = df.reset_index(drop=True)
    groups = pd.factorize(data["team_key"])[0]
    model = smf.ols(formula, data=data)
    return model.fit(cov_type="cluster", cov_kwds={"groups": groups})


def key_coefficient(df, formula, key, columns):
    """
    Fits a clustered OLS model and summarizes one coefficient.

    Args:
        df: DataFrame (rows with missing values in `columns` are dropped).
        formula: statsmodels formula.
        key: name of the coefficient to report.
        columns: every column the formula uses.

    Returns:
        Dictionary with coef, se, z, p, ci_low, ci_high, n, teams, r2,
        sd_x, and std_effect (coef times the standard deviation of key).
    """
    data = df.dropna(subset=list(columns) + ["team_key"])
    res = clustered_fit(data, formula)
    low, high = res.conf_int().loc[key]
    sd_x = data[key].std()
    return {"coef": res.params[key], "se": res.bse[key],
            "z": res.tvalues[key], "p": res.pvalues[key],
            "ci_low": low, "ci_high": high, "n": int(res.nobs),
            "teams": data["team_key"].nunique(), "r2": res.rsquared,
            "sd_x": sd_x, "std_effect": res.params[key] * sd_x}


def variance_explained(merged):
    """
    R-squared of simple models of win_pct on the same complete rows.

    Args:
        merged: merged team-season table.

    Returns:
        Dictionary with r2_talent, r2_prior, r2_both, r2_increment (what
        talent_4yr adds to prior_win_pct), and n.
    """
    cols = ["win_pct", "prior_win_pct", "talent_4yr"]
    data = merged.dropna(subset=cols)
    r2 = {}
    for name, formula in (("talent", "win_pct ~ talent_4yr"),
                          ("prior", "win_pct ~ prior_win_pct"),
                          ("both", "win_pct ~ prior_win_pct + talent_4yr")):
        r2[name] = smf.ols(formula, data=data).fit().rsquared
    return {"r2_talent": r2["talent"], "r2_prior": r2["prior"],
            "r2_both": r2["both"],
            "r2_increment": r2["both"] - r2["prior"], "n": len(data)}


def cluster_bootstrap_diff(test, diff_col, n_boot=N_BOOT, seed=SEED):
    """
    Bootstraps the mean of a per-row difference, resampling whole teams.

    Args:
        test: DataFrame with team_key and the difference column.
        diff_col: column holding each row's difference.
        n_boot: number of bootstrap draws.
        seed: random seed.

    Returns:
        Tuple (2.5th percentile, 97.5th percentile) of the mean difference.
    """
    sums = test.groupby("team_key")[diff_col].sum().to_numpy()
    counts = test.groupby("team_key")[diff_col].size().to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def out_of_sample(merged, train_end=TRAIN_END, test_start=TEST_START):
    """
    Compares prediction error with and without recruiting (RQ1).

    Both models are fit on seasons up to train_end and scored on seasons
    from test_start on. A third baseline predicts the training mean.

    Args:
        merged: merged team-season table.
        train_end: last training season.
        test_start: first test season.

    Returns:
        Dictionary of MAE, RMSE, out-of-sample R-squared for each model,
        the MAE improvement from adding talent_4yr, its team-bootstrap
        95% interval, and the train and test sizes.
    """
    cols = ["win_pct", "prior_win_pct", "talent_4yr"]
    data = merged.dropna(subset=cols)
    train = data[data["season"] <= train_end]
    test = data[data["season"] >= test_start].copy()
    fits = {"prior only": smf.ols("win_pct ~ prior_win_pct",
                                  data=train).fit(),
            "prior + talent": smf.ols("win_pct ~ prior_win_pct"
                                      " + talent_4yr", data=train).fit()}
    naive_sse = ((test["win_pct"] - train["win_pct"].mean()) ** 2).sum()
    out = {"n_train": len(train), "n_test": len(test)}
    for name, fit in fits.items():
        err = test["win_pct"] - fit.predict(test)
        test["abs_" + name] = err.abs()
        out[name] = {"mae": err.abs().mean(),
                     "rmse": float(np.sqrt((err ** 2).mean())),
                     "r2": 1 - (err ** 2).sum() / naive_sse}
    test["abs_diff"] = test["abs_prior only"] - test["abs_prior + talent"]
    out["mae_improvement"] = test["abs_diff"].mean()
    out["mae_improvement_ci"] = cluster_bootstrap_diff(test, "abs_diff")
    return out


def era_interaction(merged):
    """
    Tests whether the recruiting-wins link differs after the portal began.

    Args:
        merged: table with post_portal_int.

    Returns:
        Dictionary with the talent_4yr slope before the portal era, the
        change in that slope afterward, and its clustered p-value.
    """
    formula = "win_pct ~ prior_win_pct + talent_4yr * post_portal_int"
    cols = ["win_pct", "prior_win_pct", "talent_4yr", "post_portal_int"]
    data = merged.dropna(subset=cols + ["team_key"])
    res = clustered_fit(data, formula)
    term = "talent_4yr:post_portal_int"
    low, high = res.conf_int().loc[term]
    return {"slope_before": res.params["talent_4yr"],
            "slope_change": res.params[term], "p_change": res.pvalues[term],
            "change_ci": (low, high), "n": int(res.nobs)}


def top_quartile_test(merged, quantile=0.75):
    """
    Compares delta_win of the top quartile by net portal talent to the rest.

    The cutoff is computed within each season, so growth in portal activity
    over time does not decide who is in the top group.

    Args:
        merged: merged team-season table.
        quantile: cutoff within each season.

    Returns:
        Dictionary with group sizes, means, the difference, Welch t-test and
        Mann-Whitney p-values, a 95% interval for the difference, and each
        group's mean prior_win_pct (to flag regression to the mean).
    """
    cols = ["net_portal_talent", "delta_win", "prior_win_pct"]
    data = merged[merged["post_portal"]].dropna(subset=cols).copy()
    cutoff = data.groupby("season")["net_portal_talent"].transform(
        lambda s: s.quantile(quantile))
    top = data[data["net_portal_talent"] >= cutoff]
    rest = data[data["net_portal_talent"] < cutoff]
    welch = stats.ttest_ind(top["delta_win"], rest["delta_win"],
                            equal_var=False)
    ci = welch.confidence_interval()
    mwu = stats.mannwhitneyu(top["delta_win"], rest["delta_win"],
                             alternative="two-sided")
    return {"n_top": len(top), "n_rest": len(rest),
            "mean_top": top["delta_win"].mean(),
            "mean_rest": rest["delta_win"].mean(),
            "sem_top": top["delta_win"].sem(),
            "sem_rest": rest["delta_win"].sem(),
            "difference": top["delta_win"].mean() - rest["delta_win"].mean(),
            "diff_ci": (ci.low, ci.high), "welch_p": welch.pvalue,
            "mannwhitney_p": mwu.pvalue,
            "prior_top": top["prior_win_pct"].mean(),
            "prior_rest": rest["prior_win_pct"].mean()}


def top_quartile_adjusted(merged, quantile=0.75):
    """
    Re-tests the top-quartile gap while controlling for prior record.

    Teams that gain the most portal talent tend to have had weaker prior
    seasons, so part of their bounce-back is regression to the mean. This
    regresses delta_win on a top-quartile indicator (cutoff within each
    season) with and without controls, using team-clustered errors.

    Args:
        merged: merged team-season table.
        quantile: cutoff within each season.

    Returns:
        Dictionary with n, n_top, and for each of "unadjusted",
        "prior record", and "all controls" the top-group coefficient, its
        p-value, and its 95% interval.
    """
    controls = ["prior_win_pct", "ret_ppa", "talent_4yr"]
    cols = ["net_portal_talent", "delta_win"] + controls + ["team_key"]
    data = merged[merged["post_portal"]].dropna(subset=cols).copy()
    cutoff = data.groupby("season")["net_portal_talent"].transform(
        lambda s: s.quantile(quantile))
    data["top"] = (data["net_portal_talent"] >= cutoff).astype(int)
    out = {"n": len(data), "n_top": int(data["top"].sum())}
    formulas = {"unadjusted": "delta_win ~ top",
                "prior record": "delta_win ~ top + prior_win_pct",
                "all controls": "delta_win ~ top + " + " + ".join(controls)}
    for name, formula in formulas.items():
        res = clustered_fit(data, formula)
        low, high = res.conf_int().loc["top"]
        out[name] = {"coef": res.params["top"], "p": res.pvalues["top"],
                     "ci": (low, high)}
    return out


def program_residuals(merged, min_seasons=6):
    """
    Ranks programs by how far they beat or miss their recruiting rating.

    Fits win_pct ~ talent_4yr on every team-season, then averages each
    program's residuals.

    Args:
        merged: merged team-season table.
        min_seasons: programs with fewer seasons are left out.

    Returns:
        DataFrame indexed by team_key with team, seasons, mean talent,
        mean win_pct, and mean residual, sorted from most under- to most
        over-performing.
    """
    data = merged.dropna(subset=["win_pct", "talent_4yr"]).copy()
    data["resid"] = smf.ols("win_pct ~ talent_4yr", data=data).fit().resid
    grouped = data.groupby("team_key").agg(
        team=("team", "last"), seasons=("season", "size"),
        talent=("talent_4yr", "mean"), win_pct=("win_pct", "mean"),
        resid=("resid", "mean"))
    grouped = grouped[grouped["seasons"] >= min_seasons]
    return grouped.sort_values("resid")


# ------------------------------------------------------------- robustness
def prepare_variant(variant, spec, tables):
    """
    Builds the data used for one robustness variant of one model.

    Args:
        variant: one of VARIANTS.
        spec: an entry of SPECS.
        tables: dictionary with "main" and "window3" merged tables.

    Returns:
        Tuple (DataFrame, formula) to pass to key_coefficient.
    """
    formula = spec["formula"]
    df = tables["window3"] if variant == "3-year window" else tables["main"]
    df = select_seasons(df, spec["seasons"])
    if variant == "exclude 2020-21":
        df = df[~df["season"].isin([2020, 2021])]
    elif variant == "rank-based":
        df = rank_within_season(df, spec["predictors"])
    elif variant == "ret_ppa in [0, 1]":
        if "ret_ppa" in spec["predictors"]:
            df = df[df["ret_ppa"].between(0, 1)]
    elif variant == "season fixed effects":
        formula = formula + " + C(season)"
    return df, formula


def robustness_table(tables):
    """
    Re-estimates every model's key coefficient under each variant.

    Args:
        tables: dictionary with "main" and "window3" merged tables (both
            already passed through add_derived_columns).

    Returns:
        DataFrame with one row per (model, variant).
    """
    rows = []
    for name, spec in SPECS.items():
        for variant in VARIANTS:
            df, formula = prepare_variant(variant, spec, tables)
            if variant == "ret_ppa in [0, 1]" and \
                    "ret_ppa" not in spec["predictors"]:
                continue
            cols = [spec["outcome"]] + spec["predictors"]
            row = key_coefficient(df, formula, spec["key"], cols)
            row.update({"model": name, "variant": variant})
            rows.append(row)
    columns = ["model", "variant", "coef", "se", "z", "p", "n", "teams"]
    return pd.DataFrame(rows)[columns]


# ----------------------------------------------------------------- figures
def plot_std_effects(main_rows, fig_dir):
    """
    Saves a coefficient plot of the three main models.

    Each point is the change in the outcome for a one-standard-deviation
    increase in the key predictor, with a 95% interval.

    Args:
        main_rows: dictionary mapping RQ name to key_coefficient output.
        fig_dir: output folder.
    """
    labels = {"RQ1": "RQ1: talent_4yr -> win_pct",
              "RQ2": "RQ2: ret_ppa -> delta_win",
              "RQ3": "RQ3: net_portal_talent -> delta_win"}
    fig, ax = plt.subplots(figsize=(7, 3))
    for i, (name, label) in enumerate(labels.items()):
        row = main_rows[name]
        scale = row["sd_x"]
        ax.errorbar(row["std_effect"], i,
                    xerr=[[row["std_effect"] - row["ci_low"] * scale],
                          [row["ci_high"] * scale - row["std_effect"]]],
                    fmt="o", color="black", capsize=4)
    ax.axvline(0, color="gray", linestyle="--")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(list(labels.values()))
    ax.set_xlabel("Change in win percentage per 1 SD of predictor "
                  "(95% CI)")
    ax.set_title("Effect sizes with team-clustered 95% intervals")
    eda.save_figure(fig, fig_dir, "final_effect_sizes")


def plot_robustness(table, fig_dir):
    """
    Saves a dot plot of z-statistics for every model and variant.

    Args:
        table: output of robustness_table.
        fig_dir: output folder.
    """
    models = list(SPECS)
    fig, axes = plt.subplots(1, len(models), figsize=(13, 3.6),
                             sharey=True)
    for ax, name in zip(axes, models):
        sub = table[table["model"] == name].reset_index(drop=True)
        ax.scatter(sub["z"], range(len(sub)), color="black")
        ax.axvline(1.96, color="gray", linestyle="--")
        ax.axvline(-1.96, color="gray", linestyle="--")
        ax.axvline(0, color="lightgray")
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels(sub["variant"])
        ax.set_title(name)
        ax.set_xlabel("coefficient / standard error")
    fig.suptitle("Robustness: key coefficient's z-statistic by variant "
                 "(dashed = +/-1.96)")
    eda.save_figure(fig, fig_dir, "final_robustness")


def plot_out_of_sample(result, fig_dir):
    """
    Saves a bar chart of test-set error for the two RQ1 models.

    Args:
        result: output of out_of_sample.
        fig_dir: output folder.
    """
    names = ["prior only", "prior + talent"]
    maes = [result[n]["mae"] for n in names]
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.barplot(x=names, y=maes, ax=ax)
    ax.set(title="Test-set error, 2023-2025", ylabel="Mean absolute error "
           "in win percentage", xlabel="Model")
    ax.set_ylim(0, max(maes) * 1.2)
    for i, value in enumerate(maes):
        ax.text(i, value, "{:.4f}".format(value), ha="center", va="bottom")
    eda.save_figure(fig, fig_dir, "final_out_of_sample")


def plot_era(merged, fig_dir):
    """
    Saves recruiting vs. win percentage with a fitted line for each era.

    Args:
        merged: table with post_portal.
        fig_dir: output folder.
    """
    data = merged.dropna(subset=["win_pct", "talent_4yr"])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for flag, label, color in ((False, "2014-2020 (before portal)", "C0"),
                               (True, "2021-2025 (portal era)", "C3")):
        sub = data[data["post_portal"] == flag]
        sns.regplot(data=sub, x="talent_4yr", y="win_pct", color=color,
                    scatter_kws={"alpha": 0.2, "s": 12}, ax=ax,
                    label=label)
    ax.legend()
    ax.set(title="Recruiting rating vs. win percentage, before and after "
           "the portal", xlabel="talent_4yr (mean class points)",
           ylabel="win_pct")
    eda.save_figure(fig, fig_dir, "final_era")


def plot_top_quartile(result, fig_dir):
    """
    Saves mean delta_win for the top portal quartile vs. everyone else.

    Args:
        result: output of top_quartile_test.
        fig_dir: output folder.
    """
    labels = ["Top 25% net portal talent", "All others"]
    means = [result["mean_top"], result["mean_rest"]]
    errors = [1.96 * result["sem_top"], 1.96 * result["sem_rest"]]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(labels, means, yerr=errors, capsize=6, color=["C3", "C0"])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title="Change in win percentage by portal gains\n2021-2025",
           ylabel="Mean delta_win (95% CI)")
    eda.save_figure(fig, fig_dir, "final_top_quartile")


def plot_programs(programs, fig_dir, n=10):
    """
    Saves the programs that most over- and under-perform their recruiting.

    Args:
        programs: output of program_residuals.
        fig_dir: output folder.
        n: number of programs to show on each side.
    """
    shown = pd.concat([programs.head(n), programs.tail(n)])
    colors = ["C0" if r < 0 else "C3" for r in shown["resid"]]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.barh(shown["team"], shown["resid"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(title="Average win percentage above or below what recruiting "
           "predicts", xlabel="Mean residual in win_pct")
    eda.save_figure(fig, fig_dir, "final_programs")


# ----------------------------------------------------------------- report
def fmt_row(name, row):
    """Formats one key_coefficient result as a line of text."""
    return ("{}: coef={coef:.5f} (SE {se:.5f}), 95% CI [{ci_low:.5f}, "
            "{ci_high:.5f}], p={p:.4g}, n={n} ({teams} teams), "
            "R2={r2:.3f}, effect per 1 SD of predictor "
            "({sd_x:.3f}) = {std_effect:+.4f}").format(name, **row)


def write_results(path, main_rows, var, oos, era, topq, adj, robust,
                  programs):
    """
    Writes every number used in the report to a text file.

    Args:
        path: output file.
        main_rows: dictionary of main-model key_coefficient outputs.
        var: output of variance_explained.
        oos: output of out_of_sample.
        era: output of era_interaction.
        topq: output of top_quartile_test.
        adj: output of top_quartile_adjusted.
        robust: output of robustness_table.
        programs: output of program_residuals.
    """
    lines = ["MAIN MODELS (team-clustered standard errors)"]
    lines += [fmt_row(name, row) for name, row in main_rows.items()]
    lines += ["", "RQ1: VARIANCE EXPLAINED (n={})".format(var["n"]),
              "R2 talent_4yr alone: {:.3f}".format(var["r2_talent"]),
              "R2 prior_win_pct alone: {:.3f}".format(var["r2_prior"]),
              "R2 both: {:.3f}".format(var["r2_both"]),
              "R2 added by talent_4yr: {:.3f}".format(var["r2_increment"])]
    lines += ["", "RQ1: OUT-OF-SAMPLE (train n={n_train}, test "
              "n={n_test})".format(**oos)]
    for name in ("prior only", "prior + talent"):
        lines.append("{}: MAE={mae:.4f}, RMSE={rmse:.4f}, "
                     "out-of-sample R2={r2:.3f}".format(name, **oos[name]))
    lines.append("MAE improvement from talent_4yr: {:.4f}, team-bootstrap "
                 "95% CI [{:.4f}, {:.4f}]".format(
                     oos["mae_improvement"], *oos["mae_improvement_ci"]))
    lines += ["", "ERA: talent slope before portal = {slope_before:.5f}, "
              "change after = {slope_change:.5f} (95% CI [{lo:.5f}, "
              "{hi:.5f}], p={p_change:.4g}, n={n})".format(
                  lo=era["change_ci"][0], hi=era["change_ci"][1], **era)]
    lines += ["", "RQ3: TOP QUARTILE BY NET PORTAL TALENT (within season)",
              "top n={n_top}, mean delta_win={mean_top:.4f}; others "
              "n={n_rest}, mean={mean_rest:.4f}".format(**topq),
              "difference={:.4f}, 95% CI [{:.4f}, {:.4f}], Welch p={:.4g}, "
              "Mann-Whitney p={:.4g}".format(
                  topq["difference"], *topq["diff_ci"], topq["welch_p"],
                  topq["mannwhitney_p"]),
              "mean prior_win_pct: top={prior_top:.3f}, "
              "others={prior_rest:.3f}".format(**topq)]
    lines += ["", "RQ3: TOP-QUARTILE GAP AFTER CONTROLS (n={n}, top "
              "n={n_top})".format(**adj)]
    for name in ("unadjusted", "prior record", "all controls"):
        lines.append("{}: top-group coef={coef:.4f}, 95% CI [{lo:.4f}, "
                     "{hi:.4f}], p={p:.4g}".format(
                         name, lo=adj[name]["ci"][0], hi=adj[name]["ci"][1],
                         **adj[name]))
    lines += ["", "ROBUSTNESS", robust.round(5).to_string(index=False)]
    lines += ["", "PROGRAMS ABOVE RECRUITING PREDICTION (top 10)",
              programs.tail(10)[::-1].round(3).to_string(),
              "", "PROGRAMS BELOW RECRUITING PREDICTION (bottom 10)",
              programs.head(10).round(3).to_string()]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# -------------------------------------------------------------------- main
def main():
    """Runs the full final analysis and writes results and figures."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="output")
    args = parser.parse_args()
    fig_dir = os.path.join(args.out_dir, "figures")
    res_dir = os.path.join(args.out_dir, "results")
    os.makedirs(res_dir, exist_ok=True)

    raw = eda.load_data(args.data_dir)
    main_table = add_derived_columns(eda.build_table(raw)[0])
    window3 = add_derived_columns(eda.build_table(raw, window=3)[0])
    tables = {"main": main_table, "window3": window3}

    main_rows = {}
    for name in ("RQ1", "RQ2", "RQ3"):
        spec = SPECS[name]
        df = select_seasons(main_table, spec["seasons"])
        cols = [spec["outcome"]] + spec["predictors"]
        main_rows[name] = key_coefficient(df, spec["formula"],
                                          spec["key"], cols)
    var = variance_explained(main_table)
    oos = out_of_sample(main_table)
    era = era_interaction(main_table)
    topq = top_quartile_test(main_table)
    adj = top_quartile_adjusted(main_table)
    robust = robustness_table(tables)
    programs = program_residuals(main_table)

    robust.to_csv(os.path.join(res_dir, "robustness_table.csv"),
                  index=False)
    programs.to_csv(os.path.join(res_dir, "program_residuals.csv"))
    write_results(os.path.join(res_dir, "analysis_results.txt"), main_rows,
                  var, oos, era, topq, adj, robust, programs)

    plot_std_effects(main_rows, fig_dir)
    plot_robustness(robust, fig_dir)
    plot_out_of_sample(oos, fig_dir)
    plot_era(main_table, fig_dir)
    plot_top_quartile(topq, fig_dir)
    plot_programs(programs, fig_dir)
    print("Wrote results to " + res_dir)


if __name__ == "__main__":
    main()
