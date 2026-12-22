"""Draw the manuscript's 6 main and 12 supplementary figures from the tables of results.

Numerical work lives exclusively in src/braidwalk. The main figures share one
style (``MAIN_RC``) and one page width: Fig. 1 shows the solvable mechanism on
trees, Fig. 2 its tests on heterogeneous trees and braid balls, Figs 3 and 4
the learning experiments (tables ``l2_*.csv`` written by
``run_learned_memory.py``). Apart from the 115-element B3 ball drawn in Fig. 2c
and the 43-state chain propagated in Fig. 1d, this renderer never re-enumerates
a ball, runs a second Monte Carlo estimator or trains a learner. Figs 5 and 6
and Supplementary Fig. 12 show the language-model experiments (tables
``l3_*.csv`` written by ``run_agent_memory.py``). The keys of ``BUILDERS`` are
the figure numbers of the manuscript.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import linregress

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results" / "tables"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from braidwalk.figures import apply_publication_style
from braidwalk.braid_group import (braid_stationary_distribution, braid_transition_matrix,
                                   enumerate_braid_ball)
from braidwalk.layered_tree import (explicit_layered_transition_matrix, layered_branch_biased_initial,
                                    layered_branch_contrast, layered_first_branch_transition_matrix,
                                    layered_radial_gap, layered_sector_spectrum, layered_stationary_shells, layered_tree_rates)
from braidwalk.nc_figures import FIGURE_SPECS

COLORS = {"outward": "#C87962", "critical": "#5E7FA3", "inward": "#719C8A"}
PROFILES = ("regular", "alternating", "period-3", "period-7 motif")
PROFILE_COLORS = ("#5E7FA3", "#C79A5B", "#719C8A", "#9A7E9B")
GROUP_COLORS = {"B3": "#5E7FA3", "B4": "#C87962"}
REGIMES = ("outward", "critical", "inward")


def load(stem: str) -> pd.DataFrame:
    path = TABLES / f"{stem}.csv"
    if not path.is_file() and stem.startswith("l2_"):
        path = ROOT / "reference_data" / "learning" / f"{stem}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name}; run python run_learned_memory.py all first")
    if not path.is_file() and stem.startswith("l3_"):
        path = ROOT / "reference_data" / "agents" / f"{stem}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name}; run python run_agent_memory.py run first")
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


# ---------------------------------------------------------------------------
# Main-text figures. Both use MAIN_RC, the same page width, palette and markers.
# ---------------------------------------------------------------------------
INK = "#1F2328"
GREY = "#8A939E"
REGIME_COLORS = {"outward": "#D1495B", "critical": "#3E4C5E", "inward": "#2E78B5"}
REGIME_LABELS = {"outward": "outward", "critical": "balanced", "inward": "inward"}
REGIME_MARKERS = {"outward": "o", "critical": "s", "inward": "D"}
GROUP_STYLE = {"B3": ("#1B9E8A", "o", "$B_3$"), "B4": ("#7B52A6", "s", "$B_4$")}
BRANCH_COLORS = ("#E3A12C", "#3B4A9A")          # root branches: gold, indigo
PROFILE_MARKERS = {"regular": "o", "alternating": "s", "period-3": "^", "period-7 motif": "D"}
PROFILE_LABELS = {"regular": "regular", "alternating": "period 2", "period-3": "period 3",
                  "period-7 motif": "period 7"}
MAIN_WIDTH_MM = 183.0
MAIN_RC = {
    "font.size": 7, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "lines.linewidth": 1.1, "lines.markersize": 3.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK,
    "ytick.color": INK, "pdf.fonttype": 42, "axes.labelpad": 2.5,
    "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
    "mathtext.cal": "sans:italic", "mathtext.default": "it",
}


def main_canvas(rows: int, cols: int, height_mm: float, top: float):
    fig, axes = plt.subplots(rows, cols, figsize=(MAIN_WIDTH_MM / 25.4, height_mm / 25.4), squeeze=False,
                             layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, top), w_pad=0.03, h_pad=0.09, wspace=0.04, hspace=0.12)
    return fig, axes.ravel()


def panel_letters(fig, axes, align=None) -> None:
    """Bold letters at the left edge of each panel (tick labels included), just above the axes.

    ``align`` maps a panel without a y axis to the panel of the same column whose left edge its letter shares.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    for i, ax in enumerate(axes):
        x0 = to_fig.transform(((align or {}).get(ax, ax).get_tightbbox(renderer).x0, 0))[0]
        fig.text(x0, ax.get_position(original=True).y1 + 3.0 / (72 * fig.get_figheight()), chr(97 + i), fontsize=10,
                 fontweight="bold", va="bottom", ha="left")


def resolved(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame.full_gap_status.str.startswith("double")]


def main1():
    """Fig. 1 (R1): root contrast, sector spectrum, gap regimes with bounds, hidden memory."""
    with plt.rc_context(MAIN_RC):
        fig, (a, b, c, d) = main_canvas(1, 4, 50.0, 0.93)

        # a: the root contrast on a small tree; the tree fills the same box as panels b-d and depth is its x axis
        gold, indigo = BRANCH_COLORS
        layers = {1: [1.0], 2: [1.55, 0.55], 3: [1.85, 1.3, 0.8, 0.3]}
        for x in range(4):
            a.axvline(x, ls=(0, (2, 2)), lw=0.5, color=GREY, zorder=0)
        for sign, color in ((1, gold), (-1, indigo)):
            ys = {level: [sign * y for y in values] for level, values in layers.items()}
            a.plot([0, 1], [0, ys[1][0]], color=color, zorder=1)
            for i, y in enumerate(ys[2]):
                a.plot([1, 2], [ys[1][0], y], color=color, zorder=1)
                for y3 in ys[3][2 * i:2 * i + 2]:
                    a.plot([2, 3], [y, y3], color=color, zorder=1)
            for level, values in ys.items():
                a.plot([level] * len(values), values, "o", color=color, ms=3.4, zorder=2, clip_on=False)
            a.text(0.5, sign * 1.72, r"$\chi=%s1$" % ("+" if sign > 0 else "-"), color=color, ha="center", va="center",
                   fontsize=7, bbox=dict(fc="white", ec="none", pad=0.6))
        a.plot([0], [0], "o", mfc="white", mec=INK, ms=4.6, mew=0.8, zorder=3)
        a.text(1.5, -2.52, r"$\chi$ has zero mean in every shell", ha="center", va="center", fontsize=7,
               bbox=dict(fc="white", ec="none", pad=0.6))
        a.set(xlim=(-0.32, 3.32), ylim=(-2.95, 2.1), xlabel=r"Depth $\ell$")
        a.set_xticks(range(4))
        a.set_yticks([])
        a.spines["left"].set_visible(False)

        # b: relaxation rates of the radial block, the root-contrast block and the later contrast blocks
        profile, alpha = [6] + [5] * 7, float(np.log(5) - 0.45)
        rows = pd.DataFrame(layered_sector_spectrum(profile, alpha))
        rows["rate"] = 1.0 - rows.eigenvalue
        radial = rows[(rows.sector == "radial") & (rows.rate > 1e-12)].rate.to_numpy()
        root = rows[(rows.sector == "angular") & (rows.parent_level == 0)].rate.to_numpy()
        later = rows[(rows.sector == "angular") & (rows.parent_level > 0)].rate.to_numpy()
        for x, rates, color in ((0, radial, REGIME_COLORS["critical"]), (1, root, gold), (2, later, "#B9C0C8")):
            b.hlines(rates, x - 0.3, x + 0.3, color=color, lw=0.8, alpha=0.9)
        g_radial, g_full = radial.min(), root.min()
        b.hlines(g_radial, -0.3, 0.3, color=INK, lw=2.0)
        b.hlines(g_full, 0.7, 1.3, color="#B9791A", lw=2.0)
        b.hlines([g_radial, g_full], [0.3, 0.5], [0.5, 0.7], color=INK, lw=0.5, ls=":")
        b.annotate("", xy=(0.5, g_radial), xytext=(0.5, g_full), arrowprops=dict(arrowstyle="<->", lw=0.6, color=INK, shrinkA=0, shrinkB=0))
        b.text(0.4, np.sqrt(g_radial * g_full), r"$\times$%.0f" % (g_radial / g_full), ha="right", va="center", fontsize=7)
        b.text(-0.36, g_radial, r"$g_{\mathrm{radial}}$", ha="right", va="center", fontsize=7)
        b.text(1.36, g_full, r"$g_{\mathrm{full}}$", ha="left", va="center", fontsize=7, color="#B9791A")
        b.set(yscale="log", xlim=(-1.05, 2.45), ylabel=r"Relaxation rate $1-\lambda$")
        b.set_xticks([0, 1, 2], [r"$R_M$", r"$Q_M^{(0)}$", r"$Q_M^{(k\geq 1)}$"])
        b.tick_params(axis="x", length=0)

        # c: spectral gap of the regular profile with the two-sided bound, three regimes
        data = load("nc_layered_tree_scaling")
        regular = data[data.profile == "regular"]
        handles = []
        for regime in REGIMES:
            g = regular[regular.case == regime].sort_values("cap")
            color, marker = REGIME_COLORS[regime], REGIME_MARKERS[regime]
            c.fill_between(g.cap, g.hardy_lower_gap_bound, g.hardy_upper_gap_bound, color=color, alpha=0.2, lw=0)
            r = resolved(g)
            scaling = {"outward": "exponential", "critical": "$M^{-2}$", "inward": "constant"}[regime]
            handles += c.plot(r.cap, r.full_gap_per_event, marker, color=color, label=f"{REGIME_LABELS[regime]}: {scaling}")
        handles.append(Patch(color=GREY, alpha=0.35, lw=0, label="Hardy bound"))
        c.set(xscale="log", yscale="log", xlabel=r"Depth $M$", ylabel=r"Spectral gap $g_{\mathrm{full}}$", ylim=(1e-28, 3))
        c.set_xticks([6, 12, 24, 48, 96], ["6", "12", "24", "48", "96"])
        c.set_xticks([], minor=True)
        c.set_yticks([1e-28, 1e-21, 1e-14, 1e-7, 1])
        c.set_yticks([], minor=True)
        c.legend(handles=handles, loc="lower left", handlelength=1.0, borderaxespad=0.1)

        # d: stationary-depth start; the branch contrast decays at g_full while the depth histogram does not move
        mc = load("nc_monte_carlo_validation")
        mc = mc[mc.scenario == "regular | outward"].sort_values("event")
        tree, alpha7, gap = [6] + [5] * int(mc.cap.iloc[0] - 1), float(mc.alpha.iloc[0]), float(mc.full_gap_per_event.iloc[0])
        transition = layered_first_branch_transition_matrix(tree, alpha7)
        state, contrast = layered_branch_biased_initial(tree, alpha7), layered_branch_contrast(tree)
        depth_of = np.r_[0, np.tile(np.arange(1, len(tree) + 1), tree[0])]
        target = layered_stationary_shells(tree, alpha7)
        stride = max(1, int(round(6.0 / gap / 240)))
        block = np.linalg.matrix_power(transition, stride)
        times, memory, depth_tv = [], [], []
        for k in range(241):
            times.append(k * stride)
            memory.append(state @ contrast)
            depth_tv.append(0.5 * np.abs(np.bincount(depth_of, weights=state) - target).sum())
            state = state @ block
        times, memory = np.asarray(times) * gap, np.asarray(memory) / memory[0]
        radial_gap = layered_radial_gap(tree, alpha7)
        d.axhspan(1e-18, 1e-12, color=GREY, alpha=0.18, lw=0)
        d.plot(times, memory, color=REGIME_COLORS["outward"], lw=1.4)
        d.plot(mc.scaled_event, mc.monte_carlo_memory / mc.exact_memory.iloc[0], "o", mfc="white", mec=INK, ms=3.0, mew=0.6)
        d.plot(times, np.maximum(depth_tv, 2e-18), color=GREY, lw=1.1)
        d.plot(times, (1.0 - radial_gap) ** (times / gap), color=INK, ls="--", lw=1.0)
        d.text(5.9, 2.2, r"branch memory $m(t)/m(0)$", color=REGIME_COLORS["outward"], ha="right", va="bottom", fontsize=7)
        d.text(1.25, 1e-7, "slowest\ndepth mode", ha="left", va="center", fontsize=7, linespacing=0.95)
        d.text(5.9, 4e-12, "depth histogram", color="#5F6873", ha="right", va="bottom", fontsize=7)
        d.text(5.9, 5e-18, "round-off", color=GREY, ha="right", va="bottom", fontsize=6.5)
        d.set(yscale="log", xlim=(0, 6), ylim=(1e-18, 60), xlabel=r"Scaled time $g_{\mathrm{full}}\,t$",
              ylabel="Distance from equilibrium")
        d.set_yticks([1e-18, 1e-12, 1e-6, 1])
        d.set_yticks([], minor=True)
        d.set_xticks([0, 2, 4, 6])
        panel_letters(fig, (a, b, c, d))
    return fig


def main2():
    """Fig. 2 (R2): heterogeneous trees (a, b) and braid balls (c-f)."""
    with plt.rc_context(MAIN_RC):
        fig, (a, b, c, d, e, f) = main_canvas(2, 3, 100.0, 0.965)
        data = load("nc_layered_tree_scaling")

        # a: tightness of the bound, B_M g_full inside [1/4, 1]
        a.axhspan(0.25, 1.0, color=GREY, alpha=0.16, lw=0)
        for regime in REGIMES:
            for name, marker in PROFILE_MARKERS.items():
                g = resolved(data[(data.profile == name) & (data.case == regime)])
                a.plot(g.cap, g.hardy_quantity * g.full_gap_per_event, marker, color=REGIME_COLORS[regime], ms=3.0,
                       label=REGIME_LABELS[regime] if name == "regular" else None)
        a.set(xscale="log", xlabel=r"Depth $M$", ylabel=r"$B_M\,g_{\mathrm{full}}$", ylim=(0, 1.12))
        a.set_xticks([6, 12, 24, 48, 96], ["6", "12", "24", "48", "96"])
        a.set_xticks([], minor=True)
        a.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "1/4", "0.5", "0.75", "1"])
        a.legend(loc="lower left", ncol=3, handlelength=0.8, columnspacing=1.0)

        # b: finite-depth scaling, fitted value divided by the asymptotic prediction
        for i, name in enumerate(PROFILE_MARKERS):
            for regime, predicted, marker in (("critical", -2.0, "s"), ("outward", -0.45, "o")):
                g = resolved(data[(data.profile == name) & (data.case == regime) & (data.cap >= 16)])
                x = np.log(g.cap) if regime == "critical" else g.cap
                ratio = linregress(x, np.log(g.full_gap_per_event)).slope / predicted
                b.plot([ratio, 1.0], [i, i], color=GREY, lw=0.5, zorder=1)
                b.plot(ratio, i, marker, color=REGIME_COLORS[regime], zorder=2,
                       label={"critical": r"balanced exponent $/\,(-2)$", "outward": r"outward slope $/\,(-0.45)$"}[regime] if i == 0 else None)
        b.axvline(1.0, color=INK, ls="--", lw=0.7, zorder=0)
        b.set_yticks(range(4), [PROFILE_LABELS[name] for name in PROFILE_MARKERS])
        b.set(ylim=(3.6, -1.5), xlim=(0.9835, 1.002), xlabel="Fitted / predicted")
        b.set_xticks([0.985, 0.99, 0.995, 1.0], ["0.985", "0.99", "0.995", "1"])
        b.tick_params(axis="y", length=0)
        b.legend(loc="upper left", handlelength=0.8)

        # c: slowest eigenvector of the outward chain on the B3 ball of radius 4
        ball, cap, alpha = enumerate_braid_ball(3, 4, "artin"), 4, float(np.log(2) - 0.4)
        keep = ball.restricted_indices(cap)
        pi = braid_stationary_distribution(ball, cap, alpha)
        transition = braid_transition_matrix(ball, cap, alpha).toarray()
        root = np.sqrt(pi)
        values, vectors = np.linalg.eigh((root[:, None] * transition / root[None, :] + (root[:, None] * transition / root[None, :]).T) / 2)
        v2, v3 = vectors[:, -2] / root, vectors[:, -3] / root
        v2 = v2 / np.abs(v2).max()
        depth = ball.depths[keep]
        xy = np.zeros((len(keep), 2))
        for level in range(1, cap + 1):
            members = np.flatnonzero(depth == level)
            order = members[np.argsort(np.arctan2(v2[members], v3[members] / np.abs(v3).max()))]
            angle = -np.pi + 2 * np.pi * (np.arange(len(order)) + 0.5) / len(order)
            xy[order] = level * np.c_[np.cos(angle), np.sin(angle)]
        position = {int(g): i for i, g in enumerate(keep)}
        c.set_axis_off()
        c.set_aspect("equal", adjustable="box", anchor="W")
        circle = np.linspace(0, 2 * np.pi, 200)
        for level in range(1, cap + 1):
            c.plot(level * np.cos(circle), level * np.sin(circle), color=GREY, lw=0.4, ls=(0, (2, 2)), zorder=0)
        for i, g in enumerate(keep):
            for h in ball.neighbours[g]:
                j = position.get(int(h))
                if j is not None and j > i:
                    c.plot(xy[[i, j], 0], xy[[i, j], 1], color="#AEB6BF", lw=0.35, zorder=1)
        cmap = LinearSegmentedColormap.from_list("branch", [BRANCH_COLORS[1], "#F4F4F2", BRANCH_COLORS[0]])
        nodes = c.scatter(xy[:, 0], xy[:, 1], c=v2, cmap=cmap, vmin=-1, vmax=1, s=13, edgecolors=INK, linewidths=0.35, zorder=2)
        c.scatter([0], [0], s=22, facecolors="white", edgecolors=INK, linewidths=0.9, zorder=3)
        c.text(0.0, -0.42, "$e$", ha="center", va="top", fontsize=7)
        c.text(cap * 0.76, -cap * 0.80, r"$\ell=%d$" % cap, color="#5F6873", fontsize=7, ha="left", va="top")
        c.set(xlim=(-cap - 0.2, cap + 0.2), ylim=(-cap - 0.2, cap + 0.2))

        # d: gap of the full chain and of its projection onto length, outward bias
        spectra = load("nc_braid_spectra")
        for group, (color, marker, label) in GROUP_STYLE.items():
            g = spectra[(spectra.group == group) & (spectra.case == "outward")].sort_values("cap")
            d.plot(g.cap, g.full_gap_per_event, marker + "-", color=color, label=label)
            d.plot(g.cap, g.shell_projected_gap_per_event, marker + "--", color=color, mfc="white")
        d.text(14.2, 0.075, r"$g_{\mathrm{length}}$, projected onto length", fontsize=7, ha="right", va="bottom")
        d.text(14.2, 2.0e-3, r"$g_{\mathrm{full}}$, full chain", fontsize=7, ha="right", va="bottom")
        d.set(yscale="log", xlabel=r"Ball radius $M$", ylabel="Spectral gap per proposal", ylim=(4e-5, 0.4))
        d.set_xticks([4, 8, 12])
        d.legend(loc="lower left", handlelength=1.6)

        # e: factor by which projection onto length underestimates the relaxation time
        offsets = {"outward": -0.4, "critical": 0.0, "inward": 0.4}
        for regime in REGIMES:
            for group, (_, marker, _) in GROUP_STYLE.items():
                g = spectra[(spectra.group == group) & np.isclose(spectra.alpha_minus_growth_entropy, offsets[regime])].sort_values("cap")
                e.plot(g.cap, g.shell_to_full_timescale_ratio, marker + ("-" if group == "B3" else "--"), color=REGIME_COLORS[regime])
            x_text, y_text = {"outward": (10.6, 170.0), "critical": (14.2, 11.5), "inward": (14.2, 1.22)}[regime]
            e.text(x_text, y_text, REGIME_LABELS[regime], color=REGIME_COLORS[regime], ha="right", va="center", fontsize=7)
        e.axhline(1.0, color=GREY, lw=0.5, ls=":")
        e.set(yscale="log", xlabel=r"Ball radius $M$", ylabel=r"$g_{\mathrm{length}}\,/\,g_{\mathrm{full}}$", ylim=(0.8, 400))
        e.set_xticks([4, 8, 12])
        e.legend(handles=[Line2D([], [], color=INK, marker=m, ls=ls, label=lab) for _, (_, m, lab), ls in
                          zip(GROUP_STYLE, GROUP_STYLE.values(), ("-", "--"))], loc="upper left", handlelength=2.0)

        # f: all 24 combinations of four balls, two boundary rules and three values of alpha
        robust = load("nc_braid_robustness")
        columns = [("B3", "artin"), ("B3", "bkl"), ("B4", "artin"), ("B4", "bkl")]
        for x, (group, system) in enumerate(columns):
            for rule, shift, filled in (("generator-reflecting", -0.13, True), ("induced-neighbour", 0.13, False)):
                g = robust[(robust.group == group) & (robust.generator_system == system) & (robust.boundary_rule == rule)]
                for regime in REGIMES:
                    value = g[np.isclose(g.alpha_minus_growth_entropy, offsets[regime])].shell_to_full_timescale_ratio
                    f.plot(x + shift, float(value.iloc[0]), "o", color=REGIME_COLORS[regime], ms=4.2, mew=0.9,
                           mfc=REGIME_COLORS[regime] if filled else "white")
        f.axhline(1.0, color=GREY, lw=0.5, ls=":")
        f.set(yscale="log", xlim=(-0.5, 3.5), ylim=(0.8, 400), ylabel=r"$g_{\mathrm{length}}\,/\,g_{\mathrm{full}}$")
        f.set_xticks(range(4), ["$B_3$\nArtin", "$B_3$\nBKL", "$B_4$\nArtin", "$B_4$\nBKL"])
        f.tick_params(axis="x", length=0)
        f.legend(handles=[Line2D([], [], color=INK, marker="o", ls="", ms=4.2, label="reflecting boundary"),
                          Line2D([], [], color=INK, marker="o", ls="", ms=4.2, mfc="white", mew=0.9, label="induced-neighbour")],
                 loc="upper right", handlelength=0.8)
        # The layout is fixed here, so that panel c can take its box from its neighbours: the height of panel b's
        # box and the left and right edges of panel f's box. The colour bar is then moved until its label ends at
        # the right edge of that box.
        fig.canvas.draw()
        fig.set_layout_engine("none")
        row, column = b.get_position(), f.get_position()
        c.set_position([column.x0, row.y0, column.width, row.height])
        height = 0.56 * row.height
        bar_axes = fig.add_axes([column.x1 - 0.04, row.y0 + (row.height - height) / 2, 1.7 / MAIN_WIDTH_MM, height])
        bar = fig.colorbar(nodes, cax=bar_axes, ticks=[-1, 0, 1])
        bar.ax.set_yticklabels(["$-$", "0", "$+$"])
        bar.set_label("slowest eigenvector $v_2$", fontsize=7, labelpad=1)
        bar.outline.set_linewidth(0.5)
        bar.ax.tick_params(length=2, width=0.5)
        fig.canvas.draw()
        right = fig.transFigure.inverted().transform((bar_axes.get_tightbbox(fig.canvas.get_renderer()).x1, 0))[0]
        box = bar_axes.get_position()
        bar_axes.set_position([box.x0 + column.x1 - right, box.y0, box.width, box.height])
        panel_letters(fig, (a, b, c, d, e, f), align={c: f})
    return fig


# ---------------------------------------------------------------------------
# Figs 3 and 4: learning experiments (tables l2_*.csv written by run_learned_memory.py).
# ---------------------------------------------------------------------------
L2_REGIME = {"outward": "outward", "balanced": "critical", "inward": "inward"}     # names used by the l2 tables
MODEL_STYLE = {"transformer": ("o", "Transformer"), "gru": ("s", "GRU"), "lstm": ("^", "LSTM")}
OBJECTIVE_LABELS = {"progress": "progress only", "joint": "progress and branch"}
THREE_BRANCHES = (BRANCH_COLORS[0], BRANCH_COLORS[1], "#1B9E8A")
SPAN_LEVEL = 0.2
NOT_REACHED = 0.05   # a run further than this from the exact curve is drawn on its own (the rule of run_learned_memory.py)


def l2_color(regime: str) -> str:
    return REGIME_COLORS[L2_REGIME[regime]]


def depth_shades(names, regime: str = "outward") -> dict:
    """One shade of the regime colour per tree, light for the shallowest and full for the deepest."""
    names = sorted(names, key=lambda name: int(name.split("-M")[1]))
    full = np.array(matplotlib.colors.to_rgb(l2_color(regime)))
    weights = [1.0] if len(names) == 1 else np.linspace(0.45, 1.0, len(names))
    return {name: tuple(1.0 - weight * (1.0 - full)) for name, weight in zip(names, weights)}


def objective_handles(color=INK, labels=OBJECTIVE_LABELS, marker="o"):
    return [Line2D([], [], color=color, marker=marker, ls="", mfc="white", mew=0.9, label=labels["progress"]),
            Line2D([], [], color=color, marker=marker, ls="", label=labels["joint"])]


def over_seeds(frame: pd.DataFrame, keys: list[str], value: str) -> pd.DataFrame:
    """Mean, smallest and largest value over the random seeds for every combination of ``keys``."""
    return frame.groupby(keys, sort=False)[value].agg(mean="mean", low="min", high="max", seeds="count").reset_index()


def seed_bars(ax, x, table: pd.DataFrame, marker: str, color, filled: bool = False, **style):
    """Seed means as symbols, with a bar from the smallest to the largest seed value."""
    ax.errorbar(x, table["mean"], yerr=[table["mean"] - table.low, table.high - table["mean"]], fmt=marker, color=color,
                mfc=color if filled else "white", mew=style.pop("mew", 0.7), ms=style.pop("ms", 3.4), elinewidth=0.7, capsize=0,
                ls=style.pop("ls", ""), **style)


def main3():
    """Fig. 3 (R3): the task, error against context length, span against depth, recurrent memory."""
    with plt.rc_context(MAIN_RC):
        fig, (a, b, c, d) = main_canvas(1, 4, 50.0, 0.93)

        # a: one observation stream; the branch is announced only when the walk leaves the root
        stream = load("l2_example_stream")
        steps, depth, branch = stream.step.to_numpy(), stream.depth.to_numpy(), stream.branch.to_numpy()
        now, lag, window = int(steps[-1]), int(stream.lag.iloc[-1]), 32
        a.axvspan(now - window, now, color=GREY, alpha=0.18, lw=0)
        for i in range(len(steps) - 1):
            colour = INK if branch[i + 1] < 0 and branch[i] < 0 else THREE_BRANCHES[max(branch[i], branch[i + 1])]
            a.plot(steps[i:i + 2], depth[i:i + 2], color=colour, lw=1.0, solid_capstyle="round")
        leave = stream[stream.departure]
        a.plot(leave.step, leave.depth, "o", ms=3.2, mfc="white", mec=INK, mew=0.7, zorder=3, label="leaves the root")
        top = depth.max() + 0.55
        a.annotate("", xy=(now - lag, top), xytext=(now, top), arrowprops=dict(arrowstyle="<->", lw=0.6, color=INK, shrinkA=0, shrinkB=0))
        a.text(now - lag / 2, top + 0.12, r"lag $A$", ha="center", va="bottom", fontsize=7)
        a.text(now - window / 2, 0.25, r"last $W$", ha="center", va="bottom", fontsize=7, color="#5F6873")
        a.legend(loc="upper left", handlelength=0.8, borderaxespad=0.0)
        a.set(xlabel=r"Step $t$", ylabel=r"Depth $\ell$", ylim=(-0.25, depth.max() + 1.35), xlim=(steps[0], now + 2))
        a.set_yticks(range(0, depth.max() + 1))

        # b: error on the root branch against context length in units of the relaxation time (seed means)
        errors, exact = load("l2_context_error"), load("l2_exact_window_error")
        chain_table = load("l2_tree_chains").set_index("chain")
        for name, g in exact.groupby("chain"):
            g = g[(g.context <= chain_table.context_length[name]) & (g.exact_error >= 4e-3)]
            b.plot(g.context / g.relaxation_time, g.exact_error, color=l2_color(g.regime.iloc[0]), lw=0.6, alpha=0.6, zorder=1)
        run = ["chain", "model", "seed"] if "seed" in errors else ["chain", "model"]
        furthest = (errors.error - errors.exact_error).abs().groupby([errors[k] for k in run]).transform("max")
        binned = errors[furthest <= NOT_REACHED].groupby(["chain", "regime", "relaxation_time", "model", "context_low"], sort=False).agg(
            context=("context", "mean"), error=("error", "mean"), exact_error=("exact_error", "mean")).reset_index()
        for (name, model), g in binned.groupby(["chain", "model"]):
            g = g[(g.exact_error > 4e-3) & (g.context >= 4)].iloc[::3]
            b.plot(g.context / g.relaxation_time, g.error.clip(lower=4e-3), MODEL_STYLE[model][0], color=l2_color(g.regime.iloc[0]),
                   mfc="white", ms=2.8, mew=0.55, zorder=2)
        apart = errors[furthest > NOT_REACHED]
        for _, g in apart.groupby(run):
            g = g[(g.exact_error > 4e-3) & (g.context >= 4)].iloc[::2]
            b.plot(g.context / g.relaxation_time, g.error, "x", color=l2_color(g.regime.iloc[0]), ms=2.8, mew=0.7, zorder=3)
        b.set(yscale="log", xlabel=r"Context length $W\,/\,t_{\mathrm{rel}}$", ylabel="Error on the root branch", ylim=(3e-3, 1.0),
              xlim=(0, 5.7))
        b.legend(handles=[Line2D([], [], color=INK, marker=m, ls="", mfc="white", mew=0.6, label=lab) for m, lab in MODEL_STYLE.values()]
                 + ([Line2D([], [], color=INK, marker="x", ls="", mew=0.7, label="not converged")] if len(apart) else [])
                 + [Line2D([], [], color=INK, lw=0.7, label="Bayes error")], loc="upper right", handlelength=1.0, labelspacing=0.2,
                 borderaxespad=0.0)

        # c: context needed for a fixed error against depth, three regimes
        spans, measured = load("l2_tree_spans"), load("l2_context_span")
        measured = over_seeds(measured[np.isclose(measured.error_level, SPAN_LEVEL)], ["chain", "regime", "depth", "model"], "measured_span")
        for regime, g in spans.groupby("regime"):
            g = g[g.depth >= 3]
            c.plot(g.depth, g[f"span_{SPAN_LEVEL}"], color=l2_color(regime), lw=0.9)
            c.text(10.5, g[f"span_{SPAN_LEVEL}"].iloc[-1], REGIME_LABELS[L2_REGIME[regime]], color=l2_color(regime), fontsize=7,
                   ha="left", va="center")
        for (model, regime), g in measured.groupby(["model", "regime"]):
            seed_bars(c, g.depth, g, MODEL_STYLE[model][0], l2_color(regime))
        c.set(yscale="log", xlabel=r"Depth $M$", ylabel=r"Context for error %.1f" % SPAN_LEVEL, xlim=(2.5, 13.6))
        c.set_xticks([4, 6, 8, 10])

        # d: recurrent learners trained on segments of L observations, then run with the state carried
        streams = load("l2_stream")
        sweep = streams[streams.experiment == "training"]
        shades = depth_shades(sweep.chain.unique())
        table = over_seeds(sweep, ["chain", "relaxation_time", "model", "train_length"], "stream_error")
        for name, g in table.groupby("chain"):
            e = exact[(exact.chain == name) & (exact.context <= sweep.train_length.max()) & (exact.context >= sweep.train_length.min())]
            d.plot(e.context / e.relaxation_time, e.exact_error, color=shades[name], lw=0.9, ls="--")
            for model, h in g.groupby("model"):
                seed_bars(d, h.train_length / h.relaxation_time, h, MODEL_STYLE[model][0], shades[name])
        d.set(xscale="log", xlabel=r"Training length $L\,/\,t_{\mathrm{rel}}$", ylabel="Error with state carried",
              ylim=(-0.03, 0.72), xlim=(0.6 * (table.train_length / table.relaxation_time).min(), 30))
        models = d.legend(handles=[Line2D([], [], color=INK, lw=0.9, ls="--", label=r"$\varepsilon(L)$"),
                                   Line2D([], [], color=INK, marker="s", ls="", mfc="white", mew=0.6, label="GRU"),
                                   Line2D([], [], color=INK, marker="^", ls="", mfc="white", mew=0.6, label="LSTM")],
                          loc="upper right", handlelength=1.2, borderaxespad=0.0)
        d.add_artist(models)
        d.legend(handles=[Line2D([], [], color=shade, lw=2.0, label=r"$M=%s$" % name.split("-M")[1]) for name, shade in shades.items()],
                 loc="center right", handlelength=1.0, bbox_to_anchor=(1.0, 0.44), borderaxespad=0.0)
        panel_letters(fig, (a, b, c, d))
    return fig


def main4():
    """Fig. 4 (R4): what the memory keeps under a progress-only objective, on trees (a-d) and braid balls (e, f)."""
    with plt.rc_context(MAIN_RC):
        fig, (a, b, c, d, e, f) = main_canvas(2, 3, 100.0, 0.965)
        streams, by_lag = load("l2_stream"), load("l2_stream_by_lag")
        runs = streams[streams.experiment == "objective"].copy()
        runs["excess"] = (runs.progress_loss - runs.progress_optimum) * 1e3
        names = [name for name in load("l2_tree_chains").chain if name in set(runs.chain)]
        order = {name: i for i, name in enumerate(names)}
        fixed = ["chain", "regime", "objective", "relaxation_time", "radial_relaxation_time"]

        # a: loss on the next depth above its exact optimum, two objectives
        table = over_seeds(runs, fixed, "excess")
        for (objective, regime), g in table.groupby(["objective", "regime"]):
            seed_bars(a, [order[n] + (-0.14 if objective == "progress" else 0.14) for n in g.chain], g, "o", l2_color(regime),
                      filled=objective == "joint", ms=3.6, mew=0.9)
        a.axhline(0.0, color=INK, lw=0.6, ls="--", zorder=0)
        a.set_xticks(range(len(order)), [n.split("-M")[1] for n in order])
        limit = max(1.0, 1.25 * max(table.high.abs().max(), table.low.abs().max()))
        a.set(xlabel=r"Depth $M$ (outward, balanced, inward)", ylabel=r"Excess loss ($10^{-3}$ nats)", ylim=(-limit, limit))
        per_regime = len(order) // 3
        for x in (per_regime - 0.5, 2 * per_regime - 0.5):
            a.axvline(x, color=GREY, lw=0.4, ls=":")
        a.legend(handles=objective_handles(), loc="lower center", handlelength=0.8)

        # b: linear probe of the root branch against the lag since the last root departure (seed means)
        lags = by_lag[(by_lag.experiment == "objective") & by_lag.probe_accuracy.notna() & (by_lag.positions >= 2000)]
        lags = over_seeds(lags, ["chain", "regime", "objective", "lag_low", "lag_high"], "probe_accuracy")
        lags = lags[lags.seeds == lags.seeds.max()]
        b.axvspan(runs.relaxation_time.min(), runs.relaxation_time.max(), color=GREY, alpha=0.16, lw=0)
        for (name, objective), g in lags.groupby(["chain", "objective"]):
            b.plot(np.sqrt(np.maximum(g.lag_low, 0.5) * g.lag_high), g["mean"], color=l2_color(g.regime.iloc[0]), lw=0.8,
                   ls="-" if objective == "joint" else (0, (3, 1.5)), alpha=0.9)
        b.axhline(1 / 3, color=INK, lw=0.6, ls=":")
        b.text(0.75, 1 / 3 - 0.03, "chance", fontsize=7, va="top", ha="left")
        b.text(np.sqrt(runs.relaxation_time.min() * runs.relaxation_time.max()), 0.215, r"$t_{\mathrm{rel}}$", fontsize=7, va="bottom",
               ha="center", color="#5F6873")
        b.set(xscale="log", xlabel=r"Lag since root departure $A$ (steps)", ylabel="Probe accuracy (branch)", ylim=(0.2, 1.04),
              xlim=(0.6, 2e4))
        b.legend(handles=[Line2D([], [], color=INK, lw=0.8, ls=(0, (3, 1.5)), label=OBJECTIVE_LABELS["progress"]),
                          Line2D([], [], color=INK, lw=0.8, label=OBJECTIVE_LABELS["joint"])], loc="center right", handlelength=1.8,
                 bbox_to_anchor=(1.0, 0.68))

        # c: predictive timescale of the memory against the two exact relaxation times
        span = np.array([runs.radial_relaxation_time.min() * 0.6, runs.relaxation_time.max() * 1.5])
        c.plot(span, span, color=INK, lw=0.6, ls="--", zorder=0)
        table = over_seeds(runs, fixed, "predictive_timescale")
        for (objective, regime), g in table.groupby(["objective", "regime"]):
            seed_bars(c, g.radial_relaxation_time if objective == "progress" else g.relaxation_time, g, "o", l2_color(regime),
                      filled=objective == "joint", ms=3.6, mew=0.9)
        c.set(xscale="log", yscale="log", xlim=span, ylim=span, xlabel=r"Exact: $t_{\mathrm{radial}}$ (open), $t_{\mathrm{rel}}$ (filled)",
              ylabel="Implied timescale")

        # d: memory that carries d numbers: accuracy of the learner's own branch output (joint) and of the probe (both),
        #    one shade per tree
        sweep = streams[streams.experiment == "dimension"].copy()
        sweep["own_accuracy"] = 1.0 - sweep.stream_error
        tree_shades = depth_shades(sweep.chain.unique(), sweep.regime.iloc[0])
        colour = list(tree_shades.values())[-1]
        for name, tree in sweep.groupby("chain"):
            for objective, g in tree.groupby("objective"):
                table = over_seeds(g, ["hidden"], "probe_accuracy")
                seed_bars(d, table.hidden, table, "o", tree_shades[name], filled=objective == "joint", ms=3.6, mew=0.9, ls="-", lw=0.8)
            table = over_seeds(tree[tree.objective == "joint"], ["hidden"], "own_accuracy")
            d.errorbar(table.hidden, table["mean"], yerr=[table["mean"] - table.low, table.high - table["mean"]], fmt="D", color=INK,
                       mfc=tree_shades[name], mew=0.6, ms=2.8, elinewidth=0.7, capsize=0, ls=":", lw=0.7, zorder=4)
        d.axhline(1 / 3, color=INK, lw=0.6, ls=":")
        d.set(xscale="log", xlabel=r"State dimension $d$", ylabel="Accuracy (branch)", ylim=(0.2, 1.04))
        d.set_xticks(sorted(sweep.hidden.unique()), [str(v) for v in sorted(sweep.hidden.unique())])
        d.set_xticks([], minor=True)
        d.legend(handles=[Line2D([], [], color=INK, marker="D", ls=":", lw=0.7, ms=2.8, mfc=colour, mew=0.6, label="model output (joint)"),
                          Line2D([], [], color=colour, marker="o", ls="-", lw=0.8, label="probe (joint)"),
                          Line2D([], [], color=colour, marker="o", ls="-", lw=0.8, mfc="white", mew=0.9, label="probe (progress only)")]
                 + ([Line2D([], [], color=shade, lw=2.0, label=r"$M=%s$" % name.split("-M")[1]) for name, shade in tree_shades.items()]
                    if len(tree_shades) > 1 else []),
                 loc="center", handlelength=1.6, bbox_to_anchor=(0.56, 0.36), ncol=2, columnspacing=1.0, labelspacing=0.3)

        # e, f: braid balls
        braid = load("l2_braid_representation")
        names = list(dict.fromkeys(braid.chain))
        place = {name: i for i, name in enumerate(names)}
        ticks = [name.split("-M")[1] for name in names]
        groups = [name.split("-M")[0] for name in names]
        boundary = [i - 0.5 for i in range(1, len(names)) if groups[i] != groups[i - 1]]
        for ax, value in ((e, "slow_r2"), (f, "timescale_at_lag")):
            table = over_seeds(braid, ["chain", "group", "objective"], value)
            for (objective, group), h in table.groupby(["objective", "group"]):
                colour, marker, _ = GROUP_STYLE[group]
                x = np.array([place[n] for n in h.chain])
                if objective == "untrained":
                    ax.errorbar(x + 0.22, h["mean"], yerr=[h["mean"] - h.low, h.high - h["mean"]], fmt="_", color=GREY, ms=6, mew=1.0,
                                elinewidth=0.7)
                else:
                    seed_bars(ax, x - (0.12 if objective == "progress" else -0.0), h, marker, colour, filled=objective == "joint",
                              ms=4.0, mew=0.9)
        one = braid.drop_duplicates("chain")
        x = np.array([place[n] for n in one.chain])
        f.hlines(one.relaxation_time, x - 0.34, x + 0.34, color=INK, lw=0.9)
        f.hlines(one.length_timescale_at_lag, x - 0.34, x + 0.34, color=INK, lw=0.9, ls=(0, (2, 1.5)))
        e.axhline(0.0, color=INK, lw=0.6, ls=":")
        e.set(ylabel=r"Share of $v_2$ read out", ylim=(-0.3, 1.5), xlim=(-0.6, len(names) - 0.4))
        e.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        f.set(yscale="log", ylabel="Slowest implied timescale", xlim=(-0.6, len(names) - 0.4), ylim=(8, 3e4))
        for ax in (e, f):
            ax.set_xticks(range(len(names)), ticks)
            ax.tick_params(axis="x", length=0)
            ax.set_xlabel("Radius $M$ (%s)" % ", ".join(GROUP_STYLE[g][2] for g in dict.fromkeys(groups)))
            for x0 in boundary:
                ax.axvline(x0, color=GREY, lw=0.4, ls=":")
        e.legend(handles=[Line2D([], [], color=INK, marker="o", ls="", mfc="white", mew=0.9, label="progress only"),
                          Line2D([], [], color=INK, marker="o", ls="", label=r"progress and $v_2$"),
                          Line2D([], [], color=GREY, marker="_", ls="", ms=7, mew=1.0, label="untrained")],
                 loc="upper center", handlelength=0.8, ncol=2, columnspacing=1.0, borderaxespad=0.0)
        f.legend(handles=[Line2D([], [], color=INK, lw=0.9, label=r"full chain, $t_{\mathrm{rel}}$"),
                          Line2D([], [], color=INK, lw=0.9, ls=(0, (2, 1.5)), label="functions of length")],
                 loc="upper center", handlelength=1.6, ncol=2, columnspacing=1.2)
        panel_letters(fig, (a, b, c, d, e, f))
    return fig


# ---- Supplementary Figs 3, 4, 7 and 8: tree and braid results that the main text does not show ----------------------
PANEL_MM = (61.0, 50.0)          # one panel of a supplementary figure; a figure is one row of one to three panels
PROFILE_SHADES = {"regular": "#151A23", "alternating": "#3E4C5E", "period-3": "#5F7088", "period-7 motif": "#93A1B8"}


def supp_canvas(columns: int, top: float = 0.93):
    """One row of ``columns`` panels of the common size, with room above for the panel letters."""
    fig, axes = plt.subplots(1, columns, figsize=(PANEL_MM[0] * columns / 25.4, PANEL_MM[1] / 25.4), squeeze=False, layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, top if columns > 1 else 1.0), w_pad=0.03, h_pad=0.09, wspace=0.04, hspace=0.12)
    return fig, axes.ravel()


def dots(ax, x, y, color, marker="o", **style):
    """Filled symbols with a white rim, joined by a line unless ``ls`` says otherwise."""
    return ax.plot(x, y, marker=marker, color=color, mec="white", mew=0.5, ms=style.pop("ms", 4.0), lw=style.pop("lw", 1.1), **style)


def supp8():
    """Supplementary Fig. 7: stationary shell laws of B3 under three biases; two words merged by the braid relation."""
    with plt.rc_context(MAIN_RC):
        fig, (a, b) = supp_canvas(2)
        shells = load("nc_braid_shells")
        g = shells[shells.group == "B3"]
        x = g.depth.to_numpy()
        for regime, offset, sign in (("outward", -0.4, r"-0.4"), ("critical", 0.0, ""), ("inward", 0.4, "+0.4")):
            weights = g.shell_count.to_numpy() * np.exp(-(np.log(2) + offset) * x)
            dots(a, x, weights / weights.sum(), REGIME_COLORS[regime], REGIME_MARKERS[regime], label=r"$\alpha=\log 2%s$" % sign)
        a.set(yscale="log", xlabel=r"Geodesic length $\ell$  ($B_3$, $M=%d$)" % x.max(), ylabel=r"Shell mass $\Pi_\ell$", ylim=(1e-4, 2.0))
        a.set_xticks([0, 4, 8, 12])
        a.legend(loc="lower right", handlelength=1.8)

        # b: two orderings of three operations end at two states of a free tree and at one element of B3
        gold, indigo = BRANCH_COLORS
        b.set_axis_off()
        b.set(xlim=(0, 1), ylim=(0, 1))
        for (xs, ys) in (([0.05, 0.13], [0.50, 0.59]), ([0.05, 0.13], [0.50, 0.41])):
            b.plot(xs, ys, color="#D5D9DE", lw=1.0, marker="o", mfc="white", mec="#D5D9DE", ms=3.5, zorder=1)
        for colour, ys in ((gold, [0.50, 0.70, 0.74, 0.74]), (indigo, [0.50, 0.30, 0.26, 0.26])):
            xs = [0.05, 0.18, 0.30, 0.42]
            b.plot(xs, ys, color=colour, lw=1.6, zorder=2)
            b.plot(xs[1:3], ys[1:3], "o", mfc="white", mec=colour, mew=1.0, ms=5.0, zorder=3)
            b.plot(xs[3], ys[3], "o", color=colour, ms=5.5, zorder=3)
        for colour, ys in ((gold, [0.50, 0.70, 0.70, 0.50]), (indigo, [0.50, 0.30, 0.30, 0.50])):
            xs = [0.62, 0.70, 0.82, 0.90]
            b.plot(xs, ys, color=colour, lw=1.6, zorder=2)
            b.plot(xs[1:3], ys[1:3], "o", mfc="white", mec=colour, mew=1.0, ms=5.0, zorder=3)
        b.fill([0.62, 0.70, 0.82, 0.90, 0.82, 0.70], [0.50, 0.70, 0.70, 0.50, 0.30, 0.30], color=GREY, alpha=0.14, lw=0, zorder=0)
        b.plot(0.90, 0.50, "o", fillstyle="left", mfc=gold, markerfacecoloralt=indigo, mec=INK, mew=0.7, ms=6.0, zorder=4)
        for x0 in (0.05, 0.62):
            b.plot(x0, 0.50, "o", mfc="white", mec=INK, mew=0.9, ms=5.0, zorder=4)
            b.text(x0, 0.39, r"$e$", ha="center", va="top", fontsize=7)
        b.annotate("", xy=(0.57, 0.50), xytext=(0.50, 0.50), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=GREY, shrinkA=0, shrinkB=0))
        b.text(0.42, 0.79, r"$\sigma_1\sigma_2\sigma_1$", color=gold, ha="right", va="bottom", fontsize=7)
        b.text(0.42, 0.20, r"$\sigma_2\sigma_1\sigma_2$", color=indigo, ha="right", va="top", fontsize=7)
        b.text(0.76, 0.50, "cycle", color=GREY, ha="center", va="center", fontsize=7, style="italic")
        b.text(0.235, 1.0, "free prefix tree", ha="center", va="top", fontsize=7)
        b.text(0.76, 1.0, r"braid group $B_3$", ha="center", va="top", fontsize=7)
        b.text(0.235, 0.0, "2 words, 2 states", color=GREY, ha="center", va="bottom", fontsize=7)
        b.text(0.76, 0.0, "2 words, 1 element", color=GREY, ha="center", va="bottom", fontsize=7)
        panel_letters(fig, (a, b))
    return fig


def supp9():
    """Supplementary Fig. 3: resistance, stationary mass and their product (the constant of the Hardy bound); separation of the two gaps; balanced rescaling."""
    with plt.rc_context(MAIN_RC):
        fig, (a, b, c) = supp_canvas(3)
        data = load("nc_layered_tree_scaling")
        regular = data[data.profile == "regular"]

        # a: the cut that maximizes resistance times volume, balanced regular tree
        row = regular[(regular.case == "critical") & (regular.cap == 24)].iloc[0]
        depth = int(row.cap)
        profile = [int(row.root_degree)] + [int(row.interior_motif)] * (depth - 1)
        descendants = np.r_[1.0, np.cumprod([1.0] + profile[1:])]            # vertices of one root branch at levels 0..M (level 0 unused)
        levels = np.arange(depth + 1)
        mass = descendants * np.exp(-row.alpha * levels)
        conductance = descendants[1:] * np.exp(-row.alpha * (levels[1:] - 1))  # up to the common outward rate, which cancels below
        volume, resistance = np.cumsum(mass[:0:-1])[::-1], np.cumsum(1.0 / conductance)
        product, cut = volume * resistance, np.arange(1, depth + 1)
        if not np.isclose(product.max() / (volume.max() * resistance.max()), row.hardy_quantity * layered_tree_rates(profile, row.alpha).outward_edge / (volume.max() * resistance.max()), rtol=1e-9):
            raise RuntimeError("the cut-resolved product does not reproduce the tabulated B_M")
        red, blue = REGIME_COLORS["outward"], REGIME_COLORS["inward"]
        a.fill_between(cut, product / product.max(), color=red, alpha=0.10, lw=0)
        a.plot(cut, product / product.max(), color=red, lw=1.6)
        a.plot(cut, resistance / resistance.max(), color=blue, lw=1.3)
        a.plot(cut, volume / volume.max(), color=GREY, lw=1.3, ls="--")
        best = int(np.argmax(product))
        a.plot(cut[best], 1.0, "o", color=red, mec="white", mew=0.6, ms=5.0, zorder=3)
        a.text(cut[best], 1.09, r"$B_M=\mathrm{max}_m\,R_mV_m$", ha="center", va="bottom", fontsize=7)
        a.text(cut[-1] + 0.6, 0.95, r"$R_m$", color=blue, ha="left", va="center", fontsize=7)
        a.text(cut[0] - 0.6, 0.95, r"$V_m$", color=GREY, ha="right", va="center", fontsize=7)
        a.text(cut[best], 0.22, r"$R_mV_m$", color=red, ha="center", va="center", fontsize=7)
        a.set(xlabel=r"Cut depth $m$", ylabel="Normalized value", ylim=(0, 1.24), xlim=(-2.2, depth + 3.2))
        a.set_xticks([1, 6, 12, 18, 24])
        a.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1"])

        # b: relaxation time of the full chain over that of the depth chain, regular profile
        for regime in REGIMES:
            g = regular[regular.case == regime].sort_values("cap")
            colour = REGIME_COLORS[regime]
            b.fill_between(g.cap, g.radial_to_full_ratio_lower_bound, g.radial_to_full_ratio_upper_bound, color=colour, alpha=0.16, lw=0)
            point = resolved(g)
            b.plot(point.cap, point.radial_to_full_timescale_ratio, REGIME_MARKERS[regime], color=colour, mec="white", mew=0.5, ms=4.0,
                   label=REGIME_LABELS[regime])
        b.axhline(1.0, color=INK, lw=0.5, ls=":")
        b.set(xscale="log", yscale="log", xlabel=r"Depth $M$", ylabel=r"$g_{\mathrm{radial}}/g_{\mathrm{full}}$")
        b.set_xticks([6, 12, 24, 48, 96], ["6", "12", "24", "48", "96"])
        b.set_xticks([], minor=True)
        b.legend(loc="upper left", handlelength=0.8)

        # c: balanced regime, gap times depth squared for the four periodic profiles
        for name, marker in PROFILE_MARKERS.items():
            g = data[(data.profile == name) & (data.case == "critical")].sort_values("cap")
            dots(c, g.cap, g.cap ** 2 * g.full_gap_per_event, PROFILE_SHADES[name], marker, ms=3.6)
            c.text(g.cap.iloc[-1] * 1.18, (g.cap ** 2 * g.full_gap_per_event).iloc[-1], PROFILE_LABELS[name], color=PROFILE_SHADES[name],
                   ha="left", va="center", fontsize=7)
        c.set(xscale="log", xlabel=r"Depth $M$ (balanced)", ylabel=r"$M^{2}g_{\mathrm{full}}$", xlim=(5, 420))
        c.set_xticks([6, 12, 24, 48, 96], ["6", "12", "24", "48", "96"])
        c.set_xticks([], minor=True)
        c.spines["bottom"].set_bounds(5, 140)
        panel_letters(fig, (a, b, c))
    return fig


def supp10():
    """Supplementary Fig. 4: the four periodic branching profiles; the Hardy bound on non-periodic profiles."""
    with plt.rc_context(MAIN_RC):
        fig, (a, b) = supp_canvas(2)
        data, stress = load("nc_layered_tree_scaling"), load("nc_disordered_tree_stress")

        # a: branching number against level, one profile per row
        levels = np.arange(0, 15)
        for row, name in enumerate(PROFILE_MARKERS):
            g = data[data.profile == name].iloc[0]
            motif = np.array([int(value) for value in str(g.interior_motif).split("-")])
            branching = np.r_[int(g.root_degree), np.resize(motif, len(levels) - 1)]
            base = -1.25 * row
            a.step(levels, base + (branching - 2) / 7.0 * 0.62, where="post", color=PROFILE_SHADES[name], lw=1.3)
            a.text(levels[-1], base + 0.74, PROFILE_LABELS[name], color=PROFILE_SHADES[name], ha="right", va="bottom", fontsize=7)
        a.set(xlabel=r"Level $\ell$", ylabel=r"Branching $b_\ell$ (2 to 9)", xlim=(-0.5, 14.5), ylim=(-4.0, 1.25))
        a.set_xticks([0, 7, 14])
        a.set_yticks([])
        a.spines["left"].set_visible(False)

        # b: non-periodic profiles, median and 5-95% range of the product inside the guaranteed interval
        b.axhspan(0.25, 1.0, color=GREY, alpha=0.16, lw=0)
        for k, regime in enumerate(REGIMES):
            g = stress[stress.case == regime].dropna(subset=["hardy_product"]).groupby("cap").hardy_product
            table = g.agg(median="median", low=lambda v: v.quantile(0.05), high=lambda v: v.quantile(0.95)).reset_index()
            x = table.cap * (1.0 + 0.10 * (k - 1))
            b.errorbar(x, table["median"], yerr=[table["median"] - table.low, table.high - table["median"]], fmt=REGIME_MARKERS[regime],
                       color=REGIME_COLORS[regime], mec="white", mew=0.5, ms=4.0, elinewidth=1.0, capsize=0, label=REGIME_LABELS[regime])
        b.set(xscale="log", xlabel=r"Depth $M$", ylabel=r"$B_M\,g_{\mathrm{full}}$", ylim=(0, 1.3), xlim=(12.5, 125))
        b.set_xticks([16, 32, 64, 96], ["16", "32", "64", "96"])
        b.set_xticks([], minor=True)
        b.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "1/4", "0.5", "0.75", "1"])
        b.legend(loc="upper center", ncol=3, handlelength=0.8, columnspacing=1.0)
        panel_letters(fig, (a, b))
    return fig


def supp11():
    """Supplementary Fig. 8: projection of the slow eigenvector onto two coarse coordinates; Cheeger interval."""
    with plt.rc_context(MAIN_RC):
        fig, (a, b) = supp_canvas(2)
        spectra = load("nc_braid_spectra")

        # a: squared projections in the outward series; values below 1e-16 are drawn inside the band, and the two groups are
        # set slightly apart in radius so that symbols at the same radius stay visible
        a.axhspan(1e-20, 1e-15, color=GREY, alpha=0.16, lw=0)
        for group, (colour, marker, label) in GROUP_STYLE.items():
            g = spectra[(spectra.group == group) & (spectra.case == "outward")].sort_values("cap")
            for column, filled, null in (("slow_shell_fraction", False, 10 ** -17.4), ("slow_writhe_fraction", True, 10 ** -16.0)):
                value = g[column].to_numpy()
                shown = np.where(value < 1e-16, null, value)
                a.plot(g.cap + (-0.18 if group == "B3" else 0.18), shown, marker, color=colour, mfc=colour if filled else "white", mec=colour if not filled else "white",
                       mew=1.0 if not filled else 0.5, ms=4.2, ls="-" if (value >= 1e-16).all() else "", lw=1.1)
        a.text(14.3, 4e-15, r"numerical null ($<10^{-16}$)", color="#5F6873", ha="right", va="bottom", fontsize=7)
        a.set(yscale="log", ylim=(1e-20, 5.0), xlabel=r"Ball radius $M$ (outward)", ylabel="Squared projection")
        a.set_xticks([4, 8, 12])
        a.set_yticks([1e-20, 1e-16, 1e-12, 1e-8, 1e-4, 1e0])
        a.set_yticks([], minor=True)
        a.legend(handles=[Line2D([], [], color=INK, marker="o", ls="", mfc="white", mew=1.0, label="geodesic length"),
                          Line2D([], [], color=INK, marker="o", ls="", label="exponent sum")] +
                         [Line2D([], [], color=colour, marker=marker, ls="", label=label) for colour, marker, label in GROUP_STYLE.values()],
                 loc="center right", handlelength=0.8, bbox_to_anchor=(1.0, 0.66))

        # b: every primary calculation inside the Cheeger interval of its best sweep cut
        phi = np.logspace(-4, -1, 50)
        b.fill_between(phi, phi ** 2 / 2, 2 * phi, color=GREY, alpha=0.14, lw=0)
        b.plot(phi, 2 * phi, color=GREY, lw=0.8, ls="--")
        b.plot(phi, phi ** 2 / 2, color=GREY, lw=0.8, ls="--")
        for regime, offset in (("outward", -0.4), ("critical", 0.0), ("inward", 0.4)):
            for group, (_, marker, _) in GROUP_STYLE.items():
                g = spectra[(spectra.group == group) & np.isclose(spectra.alpha_minus_growth_entropy, offset)]
                b.plot(g.slow_sweep_conductance, g.full_gap_per_event, marker, color=REGIME_COLORS[regime], mec="white", mew=0.5, ms=4.0,
                       label=REGIME_LABELS[regime] if group == "B3" else None)
        b.text(2.0e-4, 6.5e-4, r"$2\Phi$", color=GREY, ha="left", va="bottom", fontsize=7)
        b.text(3.2e-2, 1.6e-4, r"$\Phi^{2}/2$", color=GREY, ha="left", va="center", fontsize=7)
        b.set(xscale="log", yscale="log", xlim=(1e-4, 1e-1), ylim=(3e-5, 1e-1), xlabel=r"Sweep conductance $\Phi$",
              ylabel=r"Spectral gap $g_{\mathrm{full}}$")
        b.legend(loc="upper left", handlelength=0.8)
        panel_letters(fig, (a, b))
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
    ax.set(xscale="log", yscale="log", xlabel="Depth M", ylabel="Spectral gap / bound")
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
        ax.set_xticks([0, 1, 2], ["outward", "balanced", "inward"], fontsize=6)
    a.legend(fontsize=5)
    b.legend(handles=[Line2D([], [], marker="o", mfc="white", color="grey", ls="", label="full chain"),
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
    a.set(ylabel="Length-projected / full-chain gap", yscale="log")
    b.set(ylabel="Spectral gap: induced / reflecting")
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


# ---- Figs 5 and 6: language-model agents (tables l3_*.csv of run_agent_memory.py) ---------------------------------
AGENT_STYLE = {"gpt": ("o", "GPT-6.3 Astra"), "deepseek": ("s", "DeepSeek-V4.1-Flash"), "qwen": ("^", "Qwen4-35B-A3B"),
               "mock": ("x", "ideal reader")}
POLICY_COLORS = {"window": "#5F6873", "control": "#7B52A6", "rule": "#1B9E8A", "notes": "#E3A12C", "progress": "#3B4A9A"}
POLICY_LABELS = {"window": "recent", "control": "control", "rule": r"$t_\ell>W$", "notes": "state", "progress": "progress"}


def wilson(wrong: float, count: float, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval of a proportion."""
    if count == 0:
        return float("nan"), float("nan")
    share, scale = wrong / count, 1 + z * z / count
    centre, half = (share + z * z / (2 * count)) / scale, z * math.sqrt(share * (1 - share) / count + z * z / (4 * count * count)) / scale
    return max(0.0, centre - half), min(1.0, centre + half)


def error_table(frame: pd.DataFrame, keys: list[str], right: str) -> pd.DataFrame:
    """Error rate of the answers in ``frame`` with its Wilson interval, for every combination of ``keys``.  An
    answer that could not be read counts as wrong."""
    rows = []
    for key, g in frame.groupby(keys, sort=False):
        value = g[right].fillna(False).astype(bool)
        low, high = wilson(float((~value).sum()), len(value))
        rows.append({**dict(zip(keys, key if isinstance(key, tuple) else (key,))), "error": 1 - value.mean(), "low": low, "high": high,
                     "count": len(value)})
    return pd.DataFrame(rows)


def interval(table: pd.DataFrame) -> list:
    """Lengths of the two arms of the interval of each row, for ``errorbar``."""
    return [np.clip(table.error - table.low, 0, None), np.clip(table.high - table.error, 0, None)]


def agent_points(ax, x, table: pd.DataFrame, model: str, color, **style):
    ax.errorbar(x, table.error, yerr=interval(table), fmt=AGENT_STYLE[model][0], color=color,
                mfc="white", mew=0.7, ms=style.pop("ms", 3.4), elinewidth=0.6, capsize=0, ls="", **style)


def crossing(windows, errors, level: float) -> float:
    """Window at which the error falls to ``level``, by interpolation in the logarithm of the window."""
    for (w0, e0), (w1, e1) in zip(zip(windows[:-1], errors[:-1]), zip(windows[1:], errors[1:])):
        if e0 > level >= e1:
            return float(np.exp(np.log(w0) + (e0 - level) / (e0 - e1) * (np.log(w1) - np.log(w0))))
    return float("nan")


def agent_models(answers: pd.DataFrame) -> list[str]:
    return [model for model in AGENT_STYLE if model in set(answers.model)]


def model_handles(models, color=INK):
    return [Line2D([], [], color=color, marker=AGENT_STYLE[m][0], ls="", mfc="white", mew=0.7, ms=3.4, label=AGENT_STYLE[m][1]) for m in models]


def share_table(frame: pd.DataFrame, keys: list[str], column: str = "right") -> pd.DataFrame:
    """Share of rows of ``frame`` with ``column`` true, with its Wilson interval, for every combination of ``keys``
    (columns ``error``, ``low``, ``high`` as in ``error_table``, here holding the share itself)."""
    rows = []
    for key, g in frame.groupby(keys, sort=False):
        value = g[column].fillna(False).astype(bool)
        low, high = wilson(float(value.sum()), len(value))
        rows.append({**dict(zip(keys, key if isinstance(key, tuple) else (key,))), "error": value.mean(), "low": low, "high": high, "count": len(value)})
    return pd.DataFrame(rows)


def job_interval(frame: pd.DataFrame, draws: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Error on the track with a 95% interval from resampling jobs (the checkpoints of one job are not independent)."""
    per = frame.groupby("instance").track_right.agg(["sum", "size"]).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(per), (draws, len(per)))
    values = 1.0 - per[picks, 0].sum(axis=1) / per[picks, 1].sum(axis=1)
    return 1.0 - per[:, 0].sum() / per[:, 1].sum(), float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def main5():
    """Fig. 5: the task; error on the earliest choice against the context length; context needed against depth; the stage and the
    later choices beside the earliest; the error against the share of queries in which the earliest choice precedes the
    context; errors on choices that are in context against the number of events in context."""
    with plt.rc_context(MAIN_RC):
        fig, (a, b, c, d, e, f) = main_canvas(2, 3, 100.0, 0.965)
        answers, exact, choices = load("l3_answers"), load("l3_exact_window_error"), load("l3_choices")
        answers = answers[(answers.kind == "report") & (answers.part == "window")]
        choices = choices[choices.part == "window"]
        models = agent_models(answers)
        shift = {model: 1.0 + 0.09 * (i - (len(models) - 1) / 2) for i, model in enumerate(models)}
        trees = exact.drop_duplicates("chain").set_index("chain")
        outward = depth_shades([name for name in trees.index if name.startswith("outward")])
        colour = {name: outward.get(name, l2_color(trees.regime[name])) for name in trees.index}

        # a: the last steps of one job; the track is stated only where the job left stage 0
        job = load("l3_example_job")
        now, window = int(job.step.iloc[-1]), 60
        a.axvspan(now - window, now, color=GREY, alpha=0.18, lw=0)
        a.step(job.step, job.stage, where="post", color=INK, lw=0.9)
        chosen = job[job.level == 1]
        a.plot(chosen.step, chosen.stage, "o", ms=3.2, mfc="white", mec=INK, mew=0.7, zorder=3, label="earliest choice")
        options = job[job.level >= 2]
        a.plot(options.step, options.stage, "|", ms=3.0, color=REGIME_COLORS["outward"], mew=0.7, zorder=3, label="later choices")
        last, top = int(chosen.step.iloc[-1]), job.stage.max() + 0.5
        a.annotate("", xy=(last, top), xytext=(now, top), arrowprops=dict(arrowstyle="<->", lw=0.6, color=INK, shrinkA=0, shrinkB=0))
        a.text((last + now) / 2, top + 0.1, "since the earliest choice", ha="center", va="bottom", fontsize=7)
        a.text(now - window / 2, 0.25, r"last $W$", ha="center", va="bottom", fontsize=7, color="#5F6873")
        a.legend(loc="upper left", ncol=2, handlelength=0.8, borderaxespad=0.0, columnspacing=0.9, handletextpad=0.3)
        a.set(xlabel="Step", ylabel="Stage", ylim=(-0.25, job.stage.max() + 2.6), xlim=(job.step.iloc[0], now + 2))
        a.set_yticks(range(0, job.stage.max() + 1))

        # b: error on the track against the window in units of the relaxation time
        track = error_table(answers, ["model", "chain", "window"], "track_right")
        for name, g in exact[exact.level == 1].groupby("chain"):
            g = g[(g.window <= 1.15 * track[track.chain == name].window.max()) & (g.window >= 0.75 * track[track.chain == name].window.min())]
            b.plot(g.window / g.relaxation_time, g.error, color=colour[name], lw=0.8, zorder=1)
        for (model, name), g in track.groupby(["model", "chain"]):
            agent_points(b, shift[model] * g.window / trees.relaxation_time[name], g, model, colour[name])
        b.set(xscale="log", xlabel=r"Context $W\,/\,t_{\mathrm{rel}}$", ylabel="Error on the earliest choice", ylim=(-0.03, 0.82), xlim=(0.08, 6))
        b.legend(handles=[Line2D([], [], color=INK, lw=0.8, label=r"Bayes error $\varepsilon(W)$")],
                 loc="lower left", handlelength=1.0, labelspacing=0.2, borderaxespad=0.0)
        b.text(0.99, 0.97, "outward, $M=4,6,8$", transform=b.transAxes, color=REGIME_COLORS["outward"], fontsize=7, ha="right", va="top")
        b.text(0.99, 0.88, "inward, $M=4$", transform=b.transAxes, color=REGIME_COLORS["inward"], fontsize=7, ha="right", va="top")

        # c: window needed for an error of 0.2 against depth
        spans = load("l3_tree_spans")
        for regime, g in spans.groupby("regime"):
            c.plot(g.depth, g[f"span_{SPAN_LEVEL}"], color=l2_color(regime), lw=0.9)
            c.text(g.depth.iloc[-1] + 0.75, g[f"span_{SPAN_LEVEL}"].iloc[-1], REGIME_LABELS[L2_REGIME[regime]], color=l2_color(regime),
                   fontsize=7, ha="left", va="center")
        rng = np.random.default_rng(0)
        for (model, name), g in track.groupby(["model", "chain"]):
            g = g.sort_values("window")
            centre = crossing(g.window.to_numpy(), g.error.to_numpy(), SPAN_LEVEL)
            draws = [crossing(g.window.to_numpy(), rng.binomial(g["count"].astype(int), g.error) / g["count"].to_numpy(), SPAN_LEVEL)
                     for _ in range(2000)]
            low, high = np.nanpercentile(draws, [2.5, 97.5])
            c.errorbar(trees.depth[name] + 0.24 * (models.index(model) - (len(models) - 1) / 2), centre,
                       yerr=[[max(centre - low, 0)], [max(high - centre, 0)]], fmt=AGENT_STYLE[model][0], color=l2_color(trees.regime[name]),
                       mfc="white", mew=0.7, ms=3.4, elinewidth=0.6, capsize=0)
        c.set(yscale="log", xlabel=r"Depth $M$", ylabel=r"Context for error %.1f" % SPAN_LEVEL, xlim=(2.5, 11.0), ylim=(18, 2600))
        c.set_xticks([4, 6, 8])

        # d: what a short window already determines (stage, deep options) and what it does not (shallow options, track)
        name = "outward-M4"
        one = answers[answers.chain == name]
        depth = int(trees.depth[name])
        shades = [tuple(1.0 - w * (1.0 - np.array(matplotlib.colors.to_rgb(REGIME_COLORS["outward"])))) for w in np.linspace(1.0, 0.35, depth)]
        handles = [Line2D([], [], color=GREY, marker="o", ls="", mfc="white", mew=0.7, ms=3.2, label="stage")]
        for model, g in one.groupby("model"):
            agent_points(d, shift[model] * np.sort(g.window.unique()), error_table(g, ["window"], "stage_right").sort_values("window"), model, GREY)
        for level in range(depth, 0, -1):
            g = exact[(exact.chain == name) & (exact.level == level) & (exact.window <= 1.15 * one.window.max()) & (exact.window >= 0.8 * one.window.min())]
            d.plot(g.window, g.error, color=shades[level - 1], lw=0.8)
            column = "track_right" if level == 1 else f"option_{level}_right"
            for model, g in one[one.stage >= level].groupby("model"):
                table = error_table(g, ["window"], column).sort_values("window")
                agent_points(d, shift[model] * table.window, table, model, shades[level - 1])
            handles.append(Line2D([], [], color=shades[level - 1], marker="o", lw=0.8, mfc="white", mew=0.7, ms=3.2,
                                  label="earliest choice" if level == 1 else f"choice of stage {level}"))
        d.set(xscale="log", xlabel=r"Context $W$ (steps)", ylabel="Error", ylim=(-0.03, 0.82))
        d.legend(handles=handles, loc="upper right", handlelength=1.2, labelspacing=0.2, borderaxespad=0.0)

        # e: the error is two thirds of the share of reports whose track line has left the window
        tracks = choices[choices.level == 1]
        left = 1.0 - tracks.groupby(["chain", "window"]).shown.mean()
        e.plot([0, 1], [0, 2 / 3], color=INK, lw=0.8, label="two thirds of the share")
        for (model, chain), g in track.groupby(["model", "chain"]):
            x = np.array([left[(chain, w)] for w in g.window]) + 0.012 * (models.index(model) - (len(models) - 1) / 2)
            e.plot(x, g.error, AGENT_STYLE[model][0], color=colour[chain], mfc="white", mew=0.7, ms=3.4)
        e.set(xlabel="Share of queries in which the earliest\nchoice precedes the context", ylabel="Error on the earliest choice", xlim=(-0.03, 1.0), ylim=(-0.03, 0.82))
        e.legend(loc="upper left", handlelength=1.2, borderaxespad=0.0)

        # f: options whose line is in the window but which are reported wrong, against the length of the log
        shown = choices[(choices.level > 1) & choices.shown]
        for model in models:
            g = shown[shown.model == model].groupby(["chain", "window"]).agg(lines=("lines", "mean"), wrong=("right", lambda v: 1 - v.mean())).reset_index().sort_values("lines")
            f.plot(g.lines, g.wrong, color=GREY, lw=0.5, zorder=1)
            for chain, h in g.groupby("chain"):
                f.plot(h.lines, h.wrong, AGENT_STYLE[model][0], color=colour[chain], mfc="white", mew=0.7, ms=3.4, zorder=2)
        f.set(xscale="log", xlabel="Events in context", ylabel="Later choices wrong (share)", ylim=(-0.012, 0.26))
        f.legend(handles=model_handles(models), loc="upper left", handlelength=1.0, labelspacing=0.2, borderaxespad=0.0)
        panel_letters(fig, (a, b, c, d, e, f))
    return fig


def main6():
    """Fig. 6: context selection at an equal number of events; a state compressed by the model under two requests;
    episodes in which the model acts at every event; whether the earliest choice is right, by when it was made."""
    with plt.rc_context(MAIN_RC):
        fig, (a, b, c, d) = main_canvas(1, 4, 50.0, 0.93)
        answers, best, exact = load("l3_answers"), load("l3_best_reader"), load("l3_exact_window_error")
        models = agent_models(answers)
        offset = {model: 0.22 * (i - (len(models) - 1) / 2) for i, model in enumerate(models)}
        reports = answers[answers.kind.isin(["report", "checkpoint"])].copy()
        reports["track_right"] = reports.track_right.astype(bool)
        curve = exact[(exact.chain == "outward-M4") & (exact.level == 1)].set_index("window").error
        session = float(np.mean([curve[offset_] for offset_ in (80, 160, 240)]))

        # a: the same number of log lines kept in three ways
        kept = pd.concat([reports[(reports.part == "window") & (reports.chain == "outward-M4") & reports.window.isin(best.window.unique())],
                          reports[reports.part == "retention"]])
        table = error_table(kept, ["model", "window", "condition"], "track_right")
        order = [(window, policy) for window in sorted(best.window.unique()) for policy in ("window", "control", "rule")]
        for position, (window, policy) in enumerate(order):
            value = float(best[(best.window == window) & (best.condition == policy)].track.iloc[0])
            a.hlines(value, position - 0.4, position + 0.4, color=INK, lw=0.9)
            for model in models:
                g = table[(table.model == model) & (table.window == window) & (table.condition == policy)]
                agent_points(a, [position + offset[model]], g, model, POLICY_COLORS[policy])
        a.set_xticks(range(len(order)), [POLICY_LABELS[policy] for _, policy in order], rotation=40, ha="right", rotation_mode="anchor")
        a.axvline(len(order) / 2 - 0.5, color=GREY, lw=0.4, ls=":")
        for i, window in enumerate(sorted(best.window.unique())):
            a.text(1 + 3 * i, 0.93, r"$W=%d$" % window, ha="center", va="top", fontsize=7)
        a.set(ylabel="Error on the earliest choice", ylim=(-0.03, 0.95), xlim=(-0.6, len(order) - 0.4))
        a.legend(handles=[Line2D([], [], color=INK, lw=0.9, label="Bayes error")], loc="upper right", handlelength=1.0, borderaxespad=0.0,
                 bbox_to_anchor=(1.0, 0.86))

        # b: a memory rewritten every 60 steps under two instructions
        rolled = error_table(reports[reports.part == "rolling"], ["model", "condition"], "track_right")
        for position, instruction in enumerate(("progress", "rule")):
            for model in models:
                agent_points(b, [position + offset[model]], rolled[(rolled.model == model) & (rolled.condition == instruction)], model,
                             POLICY_COLORS[instruction])
        b.axhline(curve[60], color=INK, lw=0.6, ls="--", label=r"$\varepsilon(60)$: last 60 steps")
        b.axhline(curve[240], color=INK, lw=0.6, ls=":", label=r"$\varepsilon(240)$: whole episode")
        b.set_xticks([0, 1], ["progress", "choices\nin force"])
        b.set(xlabel="State requested as", ylabel="Error on the earliest choice", ylim=(-0.03, 0.95), xlim=(-0.6, 1.6))
        b.legend(loc="upper right", handlelength=1.6, borderaxespad=0.0, labelspacing=0.2)

        # c: the agent acting at every change of stage, with three kinds of memory
        for position, condition in enumerate(("window", "rule", "notes")):
            for k, model in enumerate(models):
                g = reports[(reports.part == "loop") & (reports.model == model) & (reports.condition == condition)]
                value, low, high = job_interval(g, seed=k)
                agent_points(c, [position + offset[model]], pd.DataFrame({"error": [value], "low": [low], "high": [high]}), model,
                             POLICY_COLORS[condition])
        c.axhline(curve[60], color=INK, lw=0.6, ls="--")
        c.axhline(session, color=INK, lw=0.6, ls=":")
        c.text(1.0, curve[60] + 0.015, "last 60 steps", ha="center", va="bottom", fontsize=7)
        c.text(1.0, session + 0.015, "whole episode", ha="center", va="bottom", fontsize=7)
        c.set_xticks([0, 1, 2], [POLICY_LABELS["window"], POLICY_LABELS["rule"], POLICY_LABELS["notes"]])
        c.set(xlabel="Context of the episode", ylabel="Error at the queries", ylim=(-0.03, 0.95), xlim=(-0.6, 2.6))
        c.legend(handles=model_handles(models), loc="upper right", handlelength=1.0, borderaxespad=0.0, labelspacing=0.2)

        # d: is the track right, by where the line that states it lay
        places = ["before the session", "earlier in the session", "in the last steps"]   # values of the column track_line
        series = [("loop", "window", "recent context", POLICY_COLORS["window"]), ("loop", "notes", "carried state", POLICY_COLORS["notes"]),
                  ("rolling", "progress", "state, progress", POLICY_COLORS["progress"]), ("rolling", "rule", "state, choices", POLICY_COLORS["rule"])]
        for k, (part, condition, _, color) in enumerate(series):
            table = share_table(reports[(reports.part == part) & (reports.condition == condition)], ["model", "track_line"], "track_right")
            for position, place in enumerate(places):
                for model in models:
                    g = table[(table.model == model) & (table.track_line == place)]
                    agent_points(d, [position + 0.21 * (k - (len(series) - 1) / 2) + 0.22 * offset[model]], g, model, color, ms=2.9)
        d.axhline(1 / 3, color=INK, lw=0.6, ls=":")
        d.text(2.58, 1 / 3 + 0.015, "chance", ha="right", va="bottom", fontsize=7)
        d.set_xticks(range(len(places)), ["before\nepisode", "earlier in\nepisode", "last 60\nsteps"])
        d.set(xlabel="Earliest choice made", ylabel="Earliest choice right (share)", ylim=(-0.05, 1.9), xlim=(-0.6, 2.6))
        d.set_yticks([0, 0.5, 1.0])
        d.legend(handles=[Line2D([], [], color=color, marker="o", ls="", mfc="white", mew=0.7, ms=3.0, label=label) for _, _, label, color in series],
                 loc="upper left", handlelength=0.8, borderaxespad=0.0, handletextpad=0.2, labelspacing=0.2)
        panel_letters(fig, (a, b, c, d))
    return fig


# ---- Supplementary Fig. 12: additional results of the language-model experiments -----------------------------------
def supp13():
    """Supplementary Fig. 12: error on every choice against the context length on the three other trees of the language-model
    experiments (Fig. 5d shows the outward tree of depth 4)."""
    with plt.rc_context(MAIN_RC):
        fig, axes = supp_canvas(3)
        answers, exact = load("l3_answers"), load("l3_exact_window_error")
        answers = answers[(answers.kind == "report") & (answers.part == "window")]
        trees = exact.drop_duplicates("chain").set_index("chain")
        for ax, name in zip(axes, ("outward-M6", "outward-M8", "inward-M4")):
            one = answers[answers.chain == name]
            depth, regime = int(trees.depth[name]), trees.regime[name]
            full = np.array(matplotlib.colors.to_rgb(l2_color(regime)))
            shades = [tuple(1.0 - w * (1.0 - full)) for w in np.linspace(1.0, 0.3, depth)]
            stage = error_table(one, ["model", "window"], "stage_right").groupby("window").error.agg(["mean", "min", "max"])
            ax.errorbar(stage.index, stage["mean"], yerr=[stage["mean"] - stage["min"], stage["max"] - stage["mean"]], fmt="o", color=GREY, mfc="white",
                        mew=0.7, ms=3.2, elinewidth=0.6, capsize=0)
            for level in range(depth, 0, -1):
                g = exact[(exact.chain == name) & (exact.level == level) & (exact.window <= 1.15 * one.window.max()) & (exact.window >= 0.8 * one.window.min())]
                ax.plot(g.window, g.error, color=shades[level - 1], lw=0.8)
                column = "track_right" if level == 1 else f"option_{level}_right"
                table = error_table(one[one.stage >= level], ["model", "window"], column).groupby("window").error.agg(["mean", "min", "max"])
                ax.errorbar(table.index, table["mean"], yerr=[table["mean"] - table["min"], table["max"] - table["mean"]], fmt="o", color=shades[level - 1],
                            mfc="white", mew=0.7, ms=3.2, elinewidth=0.6, capsize=0)
            ax.set(xscale="log", xlabel=r"Context $W$ (steps)", ylabel="Error", ylim=(-0.03, 0.82))
            ax.text(0.98, 0.97, r"%s, $M=%d$" % (REGIME_LABELS[L2_REGIME[regime]], depth), transform=ax.transAxes, ha="right", va="top", fontsize=7,
                    color=l2_color(regime))
            ax.legend(handles=[Line2D([], [], color=GREY, marker="o", ls="", mfc="white", mew=0.7, ms=3.2, label="stage"),
                               Line2D([], [], color=shades[0], marker="o", lw=0.8, mfc="white", mew=0.7, ms=3.2, label="earliest choice"),
                               Line2D([], [], color=shades[-1], marker="o", lw=0.8, mfc="white", mew=0.7, ms=3.2, label=f"choice of stage {depth}")],
                      loc="upper right", bbox_to_anchor=(1.0, 0.9), handlelength=1.2, labelspacing=0.2, borderaxespad=0.0)
        panel_letters(fig, axes)
    return fig


BUILDERS = dict(Fig1=main1, Fig2=main2,
                SuppFig1=supp1, SuppFig2=supp2, SuppFig3=supp9, SuppFig4=supp10,
                SuppFig5=supp3, SuppFig6=supp4, SuppFig7=supp8, SuppFig8=supp11,
                SuppFig9=supp5, SuppFig10=supp6, SuppFig11=supp7)

# Figs 3 and 4 need the l2_*.csv tables of run_learned_memory.py; ask for them by name (--only Fig3,Fig4).
LEARNING_BUILDERS = dict(Fig3=main3, Fig4=main4)
# Figs 5, 6 and Supplementary Fig. 12 need the l3_*.csv tables of run_agent_memory.py (--only Fig5,Fig6,SuppFig12).
AGENT_BUILDERS = dict(Fig5=main5, Fig6=main6, SuppFig12=supp13)


def main():
    global TABLES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=ROOT / "figures")
    parser.add_argument("--only", default="all", help="Fig1,...,Fig6,SuppFig1,...,SuppFig12 or all (all: the figures that need no l2_ or l3_ tables)")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--tables-dir", type=Path, default=TABLES)
    parser.add_argument("--level", choices=("paper",), default="paper", help="Compatibility with scripts/run_all.py")
    args = parser.parse_args()
    TABLES = args.tables_dir.resolve()
    apply_publication_style()
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "legend.fontsize": 6, "axes.titlesize": 9})
    names = list(BUILDERS) if args.only == "all" else args.only.split(",")
    builders = {**BUILDERS, **LEARNING_BUILDERS, **AGENT_BUILDERS}
    invalid = set(names) - builders.keys()
    if invalid:
        parser.error(f"Unknown figure names: {sorted(invalid)}")
    args.outdir.mkdir(parents=True, exist_ok=True)
    for name in names:
        fig = builders[name]()
        for suffix in ("pdf", "png"):
            fig.savefig(args.outdir / f"{name}.{suffix}", dpi=args.dpi)
        plt.close(fig)
        print(f"Rendered {name}", flush=True)


if __name__ == "__main__":
    main()
