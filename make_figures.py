"""Draw the manuscript's 4 main and 7 supplementary figures from CSV evidence.

Numerical work lives exclusively in src/braidwalk. This renderer never silently
re-enumerates a ball or runs a second Monte Carlo estimator. The output recreates
the quantitative panels of the figures; schematic panels and the final page
layout of the published figures are outside this renderer.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import linregress

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results" / "tables"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from braidwalk.figures import apply_publication_style
from braidwalk.layered_tree import explicit_layered_transition_matrix, layered_stationary_shells
from braidwalk.nc_figures import FIGURE_SPECS

COLORS = {"outward": "#C87962", "critical": "#5E7FA3", "inward": "#719C8A"}
PROFILES = ("regular", "alternating", "period-3", "period-7 motif")
PROFILE_COLORS = ("#5E7FA3", "#C79A5B", "#719C8A", "#9A7E9B")
GROUP_COLORS = {"B3": "#5E7FA3", "B4": "#C87962"}
REGIMES = ("outward", "critical", "inward")


def load(stem: str) -> pd.DataFrame:
    path = TABLES / f"{stem}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run python reproduce.py first")
    return pd.read_csv(path)


def canvas(short: str, rows: int = 1, cols: int = 1):
    _, w, h = FIGURE_SPECS[short]
    fig, axes = plt.subplots(rows, cols, figsize=(w / 25.4, h / 25.4), squeeze=False,
                             layout="constrained")
    for i, ax in enumerate(axes.flat):
        ax.set_title(chr(97 + i), loc="left", fontweight="bold", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axes.ravel()


def points(ax, x, y, label=None, color=None, marker="o", **kwargs):
    return ax.plot(x, y, marker=marker, mfc="white", ms=3.3, lw=1,
                   color=color, label=label, **kwargs)


def main1():
    fig, (a, b, c, d) = canvas("Fig1", 2, 2)
    a.set_axis_off()
    # Positive word paths: their ends are distinct in a prefix tree and equal
    # in B3. This schematic is separate from the signed Artin shell counts.
    for y, word in [(0.7, r"$\sigma_1\sigma_2\sigma_1$"), (0.25, r"$\sigma_2\sigma_1\sigma_2$")]:
        a.plot([0.08, .32, .55, .78], [.48, y, y, y], "o-", color="#5E7FA3", mfc="white")
        a.text(.34, y + .07, word, fontsize=8)
    a.text(.02, .96, "Ordered histories", transform=a.transAxes)
    a.text(.83, .48, "= in $B_3$", va="center", fontsize=8)
    a.set(xlim=(0, 1.18), ylim=(0, 1))
    shells = load("nc_braid_shells")
    for group, g in shells.groupby("group", sort=False):
        color = GROUP_COLORS[group]
        x = g.depth.to_numpy()
        points(b, x, g.shell_count, group, color)
        degree = 2 * (int(g.n_strands.iloc[0]) - 1)
        free = np.r_[1., degree * (degree - 1.) ** np.arange(len(x) - 1)]
        b.plot(x, free, "--", color=color, lw=1)
        points(d, x[1:], g.log_successive_shell_ratio.iloc[1:], group, color)
        centre = float(g.growth_entropy_used.iloc[0])
        d.hlines(centre, 1 if group == "B3" else 5, x[-1], color=color, ls="--", lw=1)
    b.set(xlabel="Geodesic length", ylabel="Shell count", yscale="log")
    b.legend(fontsize=6)
    b.text(.03, .03, "dashed: matched free tree", transform=b.transAxes, fontsize=6)
    g = shells[shells.group == "B3"]
    x = g.depth.to_numpy()
    for regime, offset in [("outward", -.4), ("critical", 0), ("inward", .4)]:
        weights = g.shell_count.to_numpy() * np.exp(-(np.log(2) + offset) * x)
        points(c, x, weights / weights.sum(), regime, COLORS[regime])
    c.set(xlabel="Geodesic length", ylabel="Stationary shell mass")
    c.legend(fontsize=6)
    d.set(xlabel="Geodesic length", ylabel="Local log-growth")
    d.legend(fontsize=6)
    return fig


def main2():
    fig, (a, b, c, d) = canvas("Fig2", 2, 2)
    data = load("nc_layered_tree_scaling")
    regular = data[data.profile == "regular"]
    for regime in REGIMES:
        g = regular[regular.case == regime].sort_values("cap")
        color = COLORS[regime]
        points(a, g.cap, g.full_gap_per_event, regime, color)
        a.fill_between(g.cap, g.hardy_lower_gap_bound, g.hardy_upper_gap_bound, color=color, alpha=.16)
        points(b, g.cap, g.radial_to_full_timescale_ratio, regime, color)
        b.fill_between(g.cap, g.radial_to_full_ratio_lower_bound, g.radial_to_full_ratio_upper_bound,
                       color=color, alpha=.16)
    a.set(xscale="log", yscale="log", xlabel="Depth M", ylabel="Complete gap")
    b.set(xscale="log", yscale="log", xlabel="Depth M", ylabel="Radial / complete gap")
    a.legend(fontsize=6)
    for name, color in zip(PROFILES, PROFILE_COLORS):
        g = data[(data.profile == name) & (data.case == "critical")]
        points(c, g.cap, g.cap**2 * g.full_gap_per_event, name, color)
    c.set(xlabel="Depth M", ylabel=r"$M^2 g_{\rm full}$")
    c.legend(fontsize=5.5)
    mc = load("nc_monte_carlo_validation")
    g = mc[mc.profile == "regular"]
    d.plot(g.scaled_event, g.exact_memory, color=COLORS["outward"], label="exact")
    d.errorbar(g.scaled_event, g.monte_carlo_memory, yerr=1.96*g.standard_error,
                fmt="o", ms=3, mfc="white", color="#343A40", label="MC, 95% pointwise")
    d.set(xlabel=r"$t g_{\rm full}$", ylabel="Root-branch memory")
    d.legend(fontsize=6)
    return fig


def main3():
    fig, (a, b, c, d) = canvas("Fig3", 2, 2)
    data = load("nc_layered_tree_scaling")
    for name, color in zip(PROFILES, PROFILE_COLORS):
        g = data[data.profile == name]
        motif = np.array([int(x) for x in g.interior_motif.iloc[0].split("-")])
        points(a, np.arange(1, 22), np.resize(motif, 21), name, color)
        for regime, marker in zip(REGIMES, ("o", "s", "D")):
            s = g[g.case == regime]
            points(b, s.cap, s.hardy_quantity * s.full_gap_per_event,
                   name if regime == "outward" else None, color, marker)
    a.set(xlabel="Interior level", ylabel="Branching number")
    a.legend(fontsize=5.5)
    b.set(xlabel="Depth M", ylabel=r"$B_M g_{\rm full}$", ylim=(.2, 1.06))
    b.axhline(.25, color="grey", ls="--", lw=.8)
    b.axhline(1, color="grey", ls="--", lw=.8)
    stress = load("nc_disordered_tree_stress")
    for regime in REGIMES:
        x, med, lo, hi = [], [], [], []
        for cap, g in stress[stress.case == regime].groupby("cap", sort=True):
            y = g.hardy_product.dropna()
            if y.empty:
                continue
            x.append(cap); med.append(y.median()); lo.append(y.quantile(.05)); hi.append(y.quantile(.95))
        points(c, x, med, regime, COLORS[regime])
        c.fill_between(x, lo, hi, color=COLORS[regime], alpha=.15)
    c.axhline(.25, color="grey", ls="--", lw=.8)
    c.axhline(1, color="grey", ls="--", lw=.8)
    c.set(xlabel="Depth M (resolved points)", ylabel=r"$B_M g_{\rm full}$", ylim=(.2, 1.06))
    c.legend(fontsize=6)
    slopes = []
    for name in PROFILES:
        values = []
        for regime in ("critical", "outward"):
            g = data[(data.profile == name) & (data.case == regime) & (data.cap >= 16)]
            g = g[g.full_gap_per_event.notna()]
            x = np.log(g.cap) if regime == "critical" else g.cap
            values.append(linregress(x, np.log(g.full_gap_per_event)).slope)
        slopes.append(values)
    slopes = np.asarray(slopes)
    for i, color in enumerate(PROFILE_COLORS):
        d.plot([0, 1], slopes[i], "o", color=color, mfc="white")
    d.plot([0, 1], [-2, -.45], "_", color="black", ms=15)
    d.set_xticks([0, 1], ["Critical exponent", "Outward log-slope"], fontsize=6)
    d.set(ylabel="Fitted slope / prediction")
    return fig


def main4():
    fig, (a, b, c, d) = canvas("Fig4", 2, 2)
    shells = load("nc_braid_shells")
    spectra = load("nc_braid_spectra")
    for group, color in GROUP_COLORS.items():
        g = shells[(shells.group == group) & (shells.depth > 0)]
        points(a, g.depth, g.successive_shell_ratio, group, color)
        g = spectra[(spectra.group == group) & (spectra.case == "outward")]
        points(b, g.cap, g.full_gap_per_event, group + " full", color)
        points(b, g.cap, g.shell_projected_gap_per_event, group + " shell", color, "s", ls="--")
        for regime, marker in zip(REGIMES, ("o", "s", "D")):
            g = spectra[(spectra.group == group) & (spectra.alpha_minus_growth_entropy ==
                        {"outward": -.4, "critical": 0., "inward": .4}[regime])]
            points(c, g.cap, g.shell_to_full_timescale_ratio, group + " " + regime, color, marker)
        g = spectra[(spectra.group == group) & (spectra.case == "outward")]
        # A floor is a display convention, never a certified upper bound.
        points(d, g.cap, np.maximum(g.slow_shell_fraction, 1e-16), group + " length", color)
        points(d, g.cap, np.maximum(g.slow_writhe_fraction, 1e-16), group + " exponent sum", color, "s")
    a.set(xlabel="Geodesic length", ylabel="Successive shell ratio")
    b.set(xlabel="Radius M", ylabel="Spectral gap", yscale="log")
    c.set(xlabel="Radius M", ylabel="Shell / complete gap", yscale="log")
    d.axhspan(1e-18, 1e-16, color="grey", alpha=.15)
    d.set(xlabel="Radius M", ylabel="Squared slow-subspace visibility", yscale="log", ylim=(1e-18, 1.5))
    for ax in (a, b, c, d):
        ax.legend(fontsize=5, ncol=2 if ax == c else 1)
    return fig


def supp1():
    fig, (ax,) = canvas("SuppFig1")
    block = load("nc_sector_spectrum")
    values = np.sort(np.repeat(block.eigenvalue, block.multiplicity))
    p = explicit_layered_transition_matrix((3, 2, 4), .7, laziness=.5)
    counts = np.array([1, 3, 6, 24])
    mass = layered_stationary_shells((3, 2, 4), .7)
    pi = np.repeat(mass / counts, counts)
    s = np.sqrt(pi)[:, None] * p / np.sqrt(pi)[None, :]
    actual = np.linalg.eigvalsh((s + s.T) / 2)
    ax.plot(np.arange(len(actual)), actual, "+", label="explicit 34-state tree", color="#C87962")
    ax.plot(np.arange(len(values)), values, "o", mfc="none", ms=4, label="Jacobi blocks", color="#5E7FA3")
    ax.set(xlabel="Sorted eigenvalue index", ylabel="Eigenvalue")
    ax.legend(fontsize=6)
    return fig


def supp2():
    fig, (ax,) = canvas("SuppFig2")
    g = load("nc_layered_tree_scaling")
    g = g[(g.profile == "regular") & (g.case == "outward")]
    ax.fill_between(g.cap, g.hardy_lower_gap_bound, g.hardy_upper_gap_bound, alpha=.2, color="#5E7FA3", label="Hardy interval")
    points(ax, g.cap, g.full_gap_per_event, "resolved gap", "#5E7FA3")
    ax.plot(g.cap, g.root_contrast_rayleigh_bound, "--", label="root-cut upper bound", color="#C87962")
    ax.set(xscale="log", yscale="log", xlabel="Depth M", ylabel="Complete gap / bound")
    ax.legend(fontsize=5.5)
    return fig


def supp3():
    fig, axes = canvas("SuppFig3", 2, 2)
    data = load("nc_monte_carlo_validation")
    for ax, (_, g) in zip(axes, data.groupby("scenario_index", sort=True)):
        ax.plot(g.scaled_event, g.exact_memory, color="#5E7FA3", label="exact")
        ax.errorbar(g.scaled_event, g.monte_carlo_memory, yerr=g.standard_error, fmt="o",
                    ms=2.5, mfc="white", color="#343A40", label="MC +/- 1 SE")
        ax.text(.97, .95, g.scenario.iloc[0], transform=ax.transAxes, ha="right", va="top", fontsize=6)
        ax.set(xlabel=r"$t g_{\rm full}$", ylabel="Branch memory")
        ins = ax.inset_axes([.54, .36, .42, .28])
        ins.plot(g.scaled_event.iloc[1:], g.z_score.iloc[1:], "o", ms=1.5, color="#C87962")
        for y in (-3.078088, 3.078088):
            ins.axhline(y, color="grey", ls="--", lw=.5)
        ins.tick_params(labelsize=4)
        ins.set_ylabel("z", fontsize=5)
        ins.set_ylim(-3.8, 3.8)
    axes[0].legend(fontsize=5, loc="lower left")
    return fig


def supp4():
    fig, (a, b, c) = canvas("SuppFig4", 1, 3)
    data = load("nc_braid_robustness_shells")
    for (group, kind), g in data.groupby(["group", "generator_system"], sort=False):
        color = GROUP_COLORS[group]
        marker = "o" if kind == "artin" else "s"
        points(a, g.depth, g.shell_count, group + " " + kind, color, marker)
        points(b, g.depth, g.cumulative_state_count, None, color, marker)
    # Primary Artin enumeration extends beyond the comparable budgets above.
    for group, g in load("nc_braid_shells").groupby("group", sort=False):
        points(a, g.depth, g.shell_count, None, GROUP_COLORS[group])
        points(b, g.depth, g.cumulative_state_count, None, GROUP_COLORS[group])
        points(c, g.depth.iloc[1:], g.log_successive_shell_ratio.iloc[1:], group, GROUP_COLORS[group])
        c.hlines(g.growth_entropy_used.iloc[0], 1 if group == "B3" else 5,
                  g.depth.max(), colors=GROUP_COLORS[group], linestyles="--", lw=1)
    a.set(xlabel="Radius", ylabel="Shell count", yscale="log")
    b.set(xlabel="Radius", ylabel="Ball size", yscale="log")
    c.set(xlabel="Length", ylabel="Local log-growth")
    a.legend(fontsize=5)
    return fig


def supp5():
    fig, (a, b) = canvas("SuppFig5", 1, 2)
    data = load("nc_braid_spectra")
    for group, color in GROUP_COLORS.items():
        g = data[data.group == group]
        g = g[g.cap == g.cap.max()]
        for i, (_, row) in enumerate(g.iterrows()):
            x = i + (-.08 if group == "B3" else .08)
            a.plot(x, row.stationary_root_probability, "o", color=color, mfc="white", label=group+" root" if i == 0 else None)
            a.plot(x, row.stationary_boundary_probability, "s", color=color, mfc="white", label=group+" boundary" if i == 0 else None)
            b.plot([x, x], [row.full_gap_per_event, row.shell_projected_gap_per_event], "-", color=color)
            b.plot(x, row.full_gap_per_event, "o", color=color, mfc="white")
            b.plot(x, row.shell_projected_gap_per_event, "s", color=color, mfc="white")
    a.set(ylabel="Stationary shell mass", yscale="log")
    b.set(ylabel="Gap per proposal", yscale="log")
    for ax in (a, b):
        ax.set_xticks([0, 1, 2], ["outward", "centred", "inward"], fontsize=6)
    a.legend(fontsize=5)
    b.legend(handles=[Line2D([], [], marker="o", mfc="white", color="grey", ls="", label="complete"),
                       Line2D([], [], marker="s", mfc="white", color="grey", ls="", label="shell")], fontsize=6)
    return fig


def supp6():
    fig, (a, b) = canvas("SuppFig6", 1, 2)
    data = load("nc_braid_robustness")
    for i, ((group, kind), g) in enumerate(data.groupby(["group", "generator_system"], sort=True)):
        for regime, offset in [("outward", -.4), ("critical", 0.), ("inward", .4)]:
            s = g[g.alpha_minus_growth_entropy == offset]
            for rule, marker, shift in [("generator-reflecting", "o", -.1), ("induced-neighbour", "s", .1)]:
                row = s[s.boundary_rule == rule].iloc[0]
                a.plot(i + shift, row.shell_to_full_timescale_ratio, marker, color=COLORS[regime], mfc="white", ms=4)
            gaps = s.set_index("boundary_rule").full_gap_per_event
            ratio = gaps["induced-neighbour"] / gaps["generator-reflecting"]
            b.plot(i + offset*.35, ratio, "o", color=COLORS[regime], mfc="white", ms=4)
    labels = ["B3 Artin", "B3 BKL", "B4 Artin", "B4 BKL"]
    for ax in (a, b):
        ax.set_xticks(range(4), labels, rotation=20, fontsize=6)
        ax.axhline(1, color="grey", ls="--", lw=.7)
    a.set(ylabel="Shell / complete gap", yscale="log")
    b.set(ylabel="Complete gap: induced / reflecting")
    handles = [Line2D([], [], color=COLORS[r], label=r) for r in REGIMES]
    handles += [Line2D([], [], marker=m, mfc="white", color="grey", ls="", label=label)
                for m, label in [("o", "reflecting"), ("s", "induced")]]
    a.legend(handles=handles, fontsize=5, ncol=2)
    return fig


def supp7():
    fig, (a, b) = canvas("SuppFig7", 1, 2)
    data = load("nc_braid_solver_sensitivity")
    for group, g in data.groupby("group", sort=False):
        color = GROUP_COLORS[group]
        points(a, g.eig_tolerance, np.maximum(g.relative_gap_difference_from_strict, 1e-16), group+" gap change", color)
        points(a, g.eig_tolerance, np.maximum(g.eigen_residual_max, 1e-16), group+" residual", color, "s", ls="--")
        points(b, g.state_count, g.solver_seconds, group, color, ls="")
    a.set(xscale="log", yscale="log", xlabel="ARPACK tolerance", ylabel="Relative change / residual")
    b.set(xscale="log", yscale="log", xlabel="State count (two controls)", ylabel="Recorded solver time (s)")
    a.legend(fontsize=5)
    b.legend(fontsize=6)
    return fig


BUILDERS = dict(Fig1=main1, Fig2=main2, Fig3=main3, Fig4=main4,
                SuppFig1=supp1, SuppFig2=supp2, SuppFig3=supp3, SuppFig4=supp4,
                SuppFig5=supp5, SuppFig6=supp6, SuppFig7=supp7)


def main():
    global TABLES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=ROOT / "figures")
    parser.add_argument("--only", default="all", help="Fig1,Fig2,...,SuppFig7 or all")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--tables-dir", type=Path, default=TABLES)
    parser.add_argument("--level", choices=("paper",), default="paper", help="Compatibility with scripts/run_all.py")
    args = parser.parse_args()
    TABLES = args.tables_dir.resolve()
    apply_publication_style()
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "legend.fontsize": 6, "axes.titlesize": 9})
    names = list(BUILDERS) if args.only == "all" else args.only.split(",")
    invalid = set(names) - BUILDERS.keys()
    if invalid:
        parser.error(f"Unknown figure names: {sorted(invalid)}")
    args.outdir.mkdir(parents=True, exist_ok=True)
    for name in names:
        fig = BUILDERS[name]()
        for suffix in ("pdf", "png"):
            fig.savefig(args.outdir / f"{name}.{suffix}", dpi=args.dpi)
        plt.close(fig)
        print(f"Rendered {name}", flush=True)


if __name__ == "__main__":
    main()
