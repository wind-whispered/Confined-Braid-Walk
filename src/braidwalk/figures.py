"""Publication-style figures with centralized dimensions and typography."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import linregress

from configs.analysis_config import ANALYSIS, PATHS, STYLE


MM_PER_INCH = 25.4


def mm_to_inch(value_mm: float) -> float:
    return value_mm / MM_PER_INCH


def apply_publication_style() -> None:
    try:
        arial_path = font_manager.findfont(
            font_manager.FontProperties(family=STYLE.font_family),
            fallback_to_default=False,
        )
    except ValueError as exc:
        raise RuntimeError(
            "Arial is required for publication rendering but was not found. "
            "Install a licensed Arial font on the rendering system before running the pipeline."
        ) from exc
    resolved_family = font_manager.FontProperties(fname=arial_path).get_name()
    if resolved_family.casefold() != STYLE.font_family.casefold():
        raise RuntimeError(
            f"Requested {STYLE.font_family!r} but Matplotlib resolved {resolved_family!r}."
        )
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [STYLE.font_family],
            "font.size": STYLE.font_size,
            "axes.labelsize": STYLE.label_size,
            "axes.titlesize": STYLE.title_size,
            "axes.linewidth": STYLE.axis_line_width,
            "axes.edgecolor": STYLE.charcoal,
            "axes.labelcolor": STYLE.charcoal,
            "axes.titlecolor": STYLE.charcoal,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": STYLE.font_size,
            "ytick.labelsize": STYLE.font_size,
            "xtick.color": STYLE.charcoal,
            "ytick.color": STYLE.charcoal,
            "xtick.major.width": STYLE.tick_width,
            "ytick.major.width": STYLE.tick_width,
            "xtick.major.size": STYLE.tick_length,
            "ytick.major.size": STYLE.tick_length,
            "legend.fontsize": STYLE.legend_size,
            "legend.frameon": False,
            "lines.linewidth": STYLE.line_width,
            "lines.markersize": STYLE.marker_size,
            "savefig.dpi": STYLE.dpi,
            "figure.dpi": 120,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": STYLE.pdf_fonttype,
            "ps.fonttype": STYLE.ps_fonttype,
            "mathtext.fontset": "custom",
            "mathtext.rm": STYLE.font_family,
            "mathtext.it": f"{STYLE.font_family}:italic",
            "mathtext.bf": f"{STYLE.font_family}:bold",
            "axes.unicode_minus": False,
        }
    )


def _new_figure(width_mm: float, height_mm: float, **kwargs: Any) -> plt.Figure:
    return plt.figure(figsize=(mm_to_inch(width_mm), mm_to_inch(height_mm)), **kwargs)


def _panel_label(axis: plt.Axes, label: str, x: float = -0.13, y: float = 1.08) -> None:
    axis.text(
        x,
        y,
        label,
        transform=axis.transAxes,
        fontsize=STYLE.panel_label_size,
        fontweight="bold",
        va="top",
        ha="left",
        color=STYLE.charcoal,
    )


def _save(fig: plt.Figure, stem: str, width_mm: float, height_mm: float) -> dict[str, Any]:
    pdf_path = PATHS.figure_pdf / f"{stem}.pdf"
    png_path = PATHS.figure_png / f"{stem}.png"
    metadata = {
        "Title": stem,
        "Author": "Confined Braid Walk reproducible analysis",
        "Subject": "Exact and coarse-grained statistical-physics analysis",
        "Creator": "Matplotlib",
    }
    fig.savefig(pdf_path, format="pdf", dpi=STYLE.dpi, transparent=STYLE.transparent, metadata=metadata)
    fig.savefig(
        png_path,
        format="png",
        dpi=STYLE.dpi,
        transparent=STYLE.transparent,
        metadata={"Software": "Matplotlib; Confined Braid Walk analysis"},
    )
    plt.close(fig)
    with Image.open(png_path) as image:
        pixel_width, pixel_height = image.size
        dpi_info = image.info.get("dpi", (np.nan, np.nan))
    return {
        "figure": stem,
        "width_mm": width_mm,
        "height_mm": height_mm,
        "requested_dpi": STYLE.dpi,
        "png_pixel_width": pixel_width,
        "png_pixel_height": pixel_height,
        "png_dpi_x": float(dpi_info[0]),
        "png_dpi_y": float(dpi_info[1]),
        "pdf_bytes": pdf_path.stat().st_size,
        "png_bytes": png_path.stat().st_size,
        "pdf_path": str(pdf_path.relative_to(PATHS.root)),
        "png_path": str(png_path.relative_to(PATHS.root)),
    }


def figure_1_word_entropy(results: dict[str, Any]) -> dict[str, Any]:
    width, height = STYLE.width_large_mm, STYLE.height_fig1_mm
    fig = _new_figure(width, height)
    grid = fig.add_gridspec(2, 2, left=0.075, right=0.975, bottom=0.10, top=0.95, wspace=0.32, hspace=0.38)
    axes = np.array([[fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])],
                     [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]])

    # a, exact birth-death structure.
    ax = axes[0, 0]
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    positions = [0.08, 0.29, 0.50, 0.71, 0.92]
    labels = ["0", "1", "2", "…", "$M$"]
    for x, label in zip(positions, labels):
        circle = Circle((x, 0.53), 0.055, facecolor="white", edgecolor=STYLE.navy, linewidth=1.2)
        ax.add_patch(circle)
        ax.text(x, 0.53, label, ha="center", va="center", fontsize=8.5)
    for left, right in zip(positions[:-1], positions[1:]):
        if left == positions[2]:
            continue
        ax.add_patch(FancyArrowPatch((left + 0.058, 0.57), (right - 0.058, 0.57),
                                     arrowstyle="-|>", mutation_scale=8, color=STYLE.orange, linewidth=1.0))
        ax.add_patch(FancyArrowPatch((right - 0.058, 0.49), (left + 0.058, 0.49),
                                     arrowstyle="-|>", mutation_scale=8, color=STYLE.teal, linewidth=1.0))
    ax.plot([positions[2] + 0.06, positions[3] - 0.055], [0.53, 0.53], color=STYLE.light_grey, lw=0.9, ls="--")
    ax.plot([positions[3] + 0.055, positions[4] - 0.06], [0.53, 0.53], color=STYLE.light_grey, lw=0.9, ls="--")
    ax.text(0.39, 0.78, r"growth: $(q-1)e^{-\alpha_{\rm w}}/q$", color=STYLE.orange, ha="center")
    ax.text(0.39, 0.25, r"retraction: $1/q$", color=STYLE.teal, ha="center")
    ax.text(0.92, 0.76, "reflecting cap", ha="center", color=STYLE.mid_grey)
    ax.text(0.50, 0.93, "Freely reduced generator-word surrogate", ha="center", fontweight="bold")
    _panel_label(ax, "a", x=-0.04, y=1.03)

    # b, exact stationary law.
    ax = axes[0, 1]
    stationary = results["word_stationary"]
    palette = {
        "entropy dominated": STYLE.orange,
        "critical": STYLE.purple,
        "penalty dominated": STYLE.teal,
    }
    for case, group in stationary.groupby("case", sort=False):
        delta = float(
            group["alpha_word"].iloc[0] - group["alpha_monotonicity_threshold"].iloc[0]
        )
        ax.semilogy(group["word_length"], group["probability"], marker="o", markevery=3,
                    color=palette[case], label=rf"$\alpha_{{\rm w}}-\alpha_{{\rm crit}}={delta:+.2f}$")
    ax.set_xlabel(r"Reduced word length, $\ell$")
    ax.set_ylabel(r"Stationary probability, $p_\ell$")
    ax.set_title("Exact entropy-weighted stationary law")
    ax.legend(loc="best")
    ax.set_xlim(0, ANALYSIS.word.cap)
    _panel_label(ax, "b")

    # c, cap occupancy phase map.
    ax = axes[1, 0]
    boundary = results["word_boundary"]
    pivot = boundary.pivot(index="n_strands", columns="alpha_word", values="boundary_probability")
    image = ax.imshow(
        np.clip(pivot.to_numpy(), 1e-5, 1.0),
        origin="lower",
        aspect="auto",
        extent=[pivot.columns.min(), pivot.columns.max(), pivot.index.min() - 0.5, pivot.index.max() + 0.5],
        cmap="magma",
        norm=LogNorm(vmin=1e-4, vmax=1.0),
        interpolation="nearest",
    )
    n_curve = np.asarray(ANALYSIS.word.heatmap_strands)
    critical_curve = np.log(2 * (n_curve - 1) - 1)
    ax.plot(critical_curve, n_curve, color="white", lw=1.4, ls="--", label=r"$\alpha_{\rm crit}=\ln(q-1)$")
    ax.set_xlabel(r"Word penalty, $\alpha_{\rm w}$")
    ax.set_ylabel("Effective strand number, $n$")
    ax.set_yticks([2, 4, 6, 8, 10])
    ax.set_title(r"Boundary occupation, $p_{\ell=M}$")
    ax.legend(loc="lower right", labelcolor="white")
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.035)
    cbar.set_label(r"$p_{\ell=M}$")
    cbar.outline.set_linewidth(STYLE.axis_line_width)
    _panel_label(ax, "c")

    # d, collapse about the entropy threshold.
    ax = axes[1, 1]
    for n_strands, colour in zip((2, 3, 4, 6, 8, 10),
                                 (STYLE.charcoal, STYLE.blue, STYLE.cyan, STYLE.teal, STYLE.orange, STYLE.purple)):
        group = boundary[boundary["n_strands"] == n_strands].sort_values("alpha_word_minus_threshold")
        ax.semilogy(group["alpha_word_minus_threshold"], group["boundary_probability"],
                    color=colour, label=f"n={n_strands}")
    ax.axvline(0.0, color=STYLE.mid_grey, lw=0.9, ls="--")
    ax.set_xlabel(r"Distance from entropy threshold, $\alpha_{\rm w}-\alpha_{\rm crit}$")
    ax.set_ylabel(r"Boundary probability, $p_{\ell=M}$")
    ax.set_ylim(1e-5, 1.05)
    ax.set_title("Free-word entropy favours the cap")
    ax.legend(ncol=2, loc="lower left")
    ax.text(0.97, 0.95, "$n=2$–$10$ curves nearly overlap", transform=ax.transAxes,
            ha="right", va="top", color=STYLE.mid_grey, fontsize=STYLE.legend_size)
    _panel_label(ax, "d")
    return _save(fig, "Fig1_word_entropy_competition", width, height)


def figure_2_relaxation(results: dict[str, Any]) -> dict[str, Any]:
    width, height = STYLE.width_medium_mm, STYLE.height_figs5_mm
    fig = _new_figure(width, height)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.19, top=0.88, wspace=0.38)

    relaxation = results["word_relaxation"]
    ax = axes[0]
    for label, group in relaxation.groupby("initial_condition", sort=False):
        colour = STYLE.blue if "empty" in label else STYLE.orange
        ax.plot(group["theta"], group["nonempty_probability"], color=colour, label=label)
    plateau = float(relaxation["stationary_nonempty_probability"].iloc[0])
    ax.axhline(plateau, color=STYLE.charcoal, ls="--", lw=0.9, label="stationary")
    ax.set_xlabel(r"Length equilibration number, $\Theta_\ell=g_\ell N$")
    ax.set_ylabel("Non-empty-word probability")
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="best")
    ax.set_title("Initial-state memory is transient")
    _panel_label(ax, "a")

    ax = axes[1]
    collapse = results["word_collapse"]
    colours = (STYLE.blue, STYLE.teal, STYLE.orange, STYLE.purple)
    for (case, group), colour in zip(collapse.groupby("case", sort=False), colours):
        positive = group["tv_normalized"] > 1e-7
        ax.semilogy(group.loc[positive, "theta"], group.loc[positive, "tv_normalized"], color=colour, label=case)
    x = np.linspace(0, 8, 200)
    ax.semilogy(x, np.exp(-x), color=STYLE.charcoal, ls="--", lw=0.9, label=r"$e^{-\Theta_\ell}$")
    ax.set_xlabel(r"Length equilibration number, $\Theta_\ell=g_\ell N$")
    ax.set_ylabel("Normalized length-space total variation")
    ax.set_xlim(0, 8)
    ax.set_ylim(1e-4, 1.2)
    ax.legend(loc="upper right")
    ax.set_title("Radial gap organizes late relaxation")
    _panel_label(ax, "b")
    return _save(fig, "FigS5_radial_gap_scaled_relaxation", width, height)


def figure_3_knot_ensemble(results: dict[str, Any]) -> dict[str, Any]:
    width, height = STYLE.width_large_mm, STYLE.height_fig3_mm
    fig = _new_figure(width, height)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.10, top=0.95, wspace=0.33, hspace=0.40)

    counts = results["knot_counts"]
    reference = results["knot_reference"]
    sweep = results["knot_sweep"]
    alpha = ANALYSIS.knot.alpha_reference

    ax = axes[0, 0]
    prime = counts[counts["crossing_number"] > 0]
    ax.bar(prime["crossing_number"], prime["multiplicity"], color=STYLE.navy, width=0.72)
    ax.set_yscale("log")
    ax.set_xlabel("Minimum crossing number, $c$")
    ax.set_ylabel("Prime-knot types, $G(c)$")
    ax.set_xticks(range(3, 13))
    ax.set_title("Topological multiplicity grows rapidly")
    _panel_label(ax, "a")

    ax = axes[0, 1]
    relative = reference["per_type_probability"] / float(reference.iloc[0]["per_type_probability"])
    ax.plot(reference["crossing_number"], np.log(relative), "o", color=STYLE.orange, label="conditional model")
    x = np.linspace(0, 12, 120)
    ax.plot(x, -alpha * x, color=STYLE.charcoal, ls="--",
            label=rf"$-\alpha_{{\rm K}}c$, $\alpha_{{\rm K}}={alpha:.2f}$")
    ax.set_xlabel("Minimum crossing number, $c$")
    ax.set_ylabel(r"$\ln[p(K)/p(0_1)]$")
    ax.set_xticks([0, 3, 6, 9, 12])
    ax.legend(loc="lower left")
    ax.set_title("Per-type exponential is a MaxEnt ansatz")
    _panel_label(ax, "b")

    ax = axes[1, 0]
    ax.semilogy(reference["crossing_number"], reference["per_type_probability"], "o-",
                color=STYLE.orange, label="per knot type")
    ax.semilogy(reference["crossing_number"], reference["class_probability"], "s-",
                color=STYLE.navy, label=r"crossing shell $G(c)p_K$")
    ax.set_xlabel("Minimum crossing number, $c$")
    ax.set_ylabel("Probability")
    ax.set_xticks([0, 3, 6, 9, 12])
    ax.legend(loc="upper right")
    ax.set_title("Per-type and shell spectra are not interchangeable")
    _panel_label(ax, "c")

    ax = axes[1, 1]
    for cap, colour in zip(ANALYSIS.knot.crossing_caps, (STYLE.teal, STYLE.orange, STYLE.purple)):
        group = sweep[sweep["crossing_cap"] == cap]
        ax.plot(group["alpha_knot"], group["enumerated_prime_probability"], color=colour,
                label=rf"$c_{{\max}}={cap}$")
    entropy_slope = float(results["knot_entropy_slope_8_12"])
    ax.axvline(entropy_slope, color=STYLE.mid_grey, lw=0.9, ls=":", label=rf"finite-table slope $s={entropy_slope:.2f}$")
    ax.axvline(alpha, color=STYLE.charcoal, lw=0.9, ls="--",
               label=rf"reference $\alpha_{{\rm K}}={alpha:.2f}$")
    ax.set_xlabel(r"Per-type penalty, $\alpha_{\rm K}$")
    ax.set_ylabel("Enumerated prime-label probability")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="center right")
    ax.set_title("Finite-cap normalization is cap dependent")
    _panel_label(ax, "d")
    return _save(fig, "Fig3_conditional_knot_ensemble", width, height)


def _wilson_interval(successes: float, trials: float, z: float = 1.9599639845) -> tuple[float, float]:
    p = successes / trials
    denominator = 1.0 + z * z / trials
    centre = (p + z * z / (2.0 * trials)) / denominator
    half = z * np.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denominator
    return centre - half, centre + half


def figure_4_raymer_reanalysis(results: dict[str, Any]) -> dict[str, Any]:
    width, height = STYLE.width_large_mm, STYLE.height_fig4_mm
    fig = _new_figure(width, height)
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.11, top=0.92, wspace=0.34, hspace=0.42)

    raw = results["raymer_raw"]
    fits = results["raymer_fits"]
    curves = results["raymer_curves"]
    profiles = results["raymer_profiles"]
    widths = sorted(raw["box_width_m"].unique())
    for column, box_width in enumerate(widths):
        ax = axes[0, column]
        group = raw[raw["box_width_m"] == box_width]
        curve_group = curves[curves["box_width_m"] == box_width]
        for model, model_group in curve_group.groupby("model", sort=False):
            is_free = model == "free asymptote"
            ax.plot(model_group["time_s"], model_group["probability"],
                    color=STYLE.navy if is_free else STYLE.orange,
                    ls="-" if is_free else "--",
                    label="free asymptote" if is_free else r"$P_\infty=1$")
        centres, lower, upper = [], [], []
        for _, row in group.iterrows():
            lo, hi = _wilson_interval(row["knotted"], row["trials"])
            centres.append(row["probability"])
            lower.append(row["probability"] - lo)
            upper.append(hi - row["probability"])
        ax.errorbar(group["time_s"], centres, yerr=np.array([lower, upper]), fmt="o",
                    color=STYLE.charcoal, mfc="white", mec=STYLE.charcoal, capsize=STYLE.cap_size,
                    label="PNAS Table 1")
        fit = fits[fits["box_width_m"] == box_width].iloc[0]
        ax.text(0.04, 0.95,
                rf"$\hat P_\infty={fit['plateau']:.2f}$" + "\n" +
                rf"95% PL CI [{fit['plateau_ci_low']:.2f}, {fit['plateau_ci_high']:.2f}]",
                transform=ax.transAxes, va="top", ha="left", fontsize=6.8)
        ax.set_title(f"Box width {box_width:.2f} m")
        ax.set_xlim(0, 40)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Agitation time (s)")
        if column == 0:
            ax.set_ylabel("Knot probability")
        if column == 1:
            ax.legend(loc="lower right")
        _panel_label(ax, chr(ord("a") + column))

        ax = axes[1, column]
        profile = profiles[profiles["box_width_m"] == box_width]
        ax.plot(profile["plateau"], profile["likelihood_ratio"], color=STYLE.navy)
        cutoff = 3.8414588207
        ax.axhline(cutoff, color=STYLE.mid_grey, ls="--", lw=0.9)
        ax.axvline(float(fit["plateau"]), color=STYLE.orange, ls=":", lw=1.0)
        accepted = profile[profile["likelihood_ratio"] <= cutoff]
        if not accepted.empty:
            ax.axvspan(accepted["plateau"].min(), accepted["plateau"].max(), color=STYLE.pale_blue, zorder=-2)
        ax.set_xlim(max(0.2, profile["plateau"].min()), 1.0)
        ax.set_ylim(0, min(20.0, max(6.5, float(profile["likelihood_ratio"].quantile(0.90)))))
        ax.set_xlabel(r"Asymptote, $P_\infty$")
        if column == 0:
            ax.set_ylabel("Profile likelihood ratio")
        ax.text(0.97, 0.93, rf"$\Delta$AIC={fit['delta_aic_plateau_one_minus_free']:.1f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.8)
        _panel_label(ax, chr(ord("d") + column))
    return _save(fig, "Fig4_published_table_reanalysis", width, height)


def figure_2_full_tree_memory(results: dict[str, Any]) -> dict[str, Any]:
    """Main theoretical result: radial stationarity can hide angular memory."""
    width, height = STYLE.width_large_mm, STYLE.height_fig2_mm
    fig = _new_figure(width, height)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.10, top=0.95, wspace=0.34, hspace=0.40)

    # a, rooted-tree mode decomposition.
    ax = axes[0, 0]
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-0.08, 1.05)
    ax.axis("off")
    root = (0.0, 0.94)
    branch_x = np.linspace(-0.90, 0.90, 6)
    ax.add_patch(Circle(root, 0.045, facecolor="white", edgecolor=STYLE.charcoal, lw=1.0))
    for branch, bx in enumerate(branch_x):
        colour = STYLE.orange if branch == 0 else STYLE.purple
        sign = r"$+1$" if branch == 0 else r"$-1/5$"
        first = (float(bx), 0.70)
        ax.plot([root[0], first[0]], [root[1], first[1]], color=colour, lw=0.95, alpha=0.86)
        ax.add_patch(Circle(first, 0.024, facecolor="white", edgecolor=colour, lw=0.85))
        for child_x in np.linspace(bx - 0.105, bx + 0.105, 5):
            child = (float(child_x), 0.43)
            ax.plot([first[0], child[0]], [first[1], child[1]], color=colour, lw=0.72, alpha=0.72)
            ax.add_patch(Circle(child, 0.014, facecolor="white", edgecolor=colour, lw=0.7))
        # Draw the continuation mark as vector points so the PDF remains
        # strictly Arial-only (mathtext's \vdots would embed a STIX glyph).
        ax.scatter(np.full(3, bx), (0.285, 0.31, 0.335), s=2.0,
                   color=colour, edgecolors="none", zorder=3)
        ax.text(bx, 0.19, sign, color=colour, ha="center", va="center", fontsize=7.0)
    ax.text(0.0, 1.02, "Tree automorphisms separate radial and angular modes", ha="center", fontweight="bold")
    ax.text(-1.08, 0.55, "same length\nprofile", color=STYLE.navy, ha="left", va="center")
    ax.text(0.0, 0.06, r"$q=6$: one branch $+1$, five branches $-1/5$; each has $b=5$ descendants",
            color=STYLE.mid_grey, ha="center", va="center", fontsize=6.4)
    _panel_label(ax, "a", x=-0.04, y=1.03)

    # b, radial and full gaps in all three regimes.
    ax = axes[0, 1]
    gaps = results["full_tree_gaps"]
    case_colours = {
        "outward / entropy dominated": STYLE.orange,
        "critical": STYLE.purple,
        "inward / penalty dominated": STYLE.teal,
    }
    for case, group in gaps.groupby("case", sort=False):
        group = group.sort_values("cap")
        colour = case_colours[case]
        ax.semilogy(group["cap"], group["full_gap_per_event"], "o-", color=colour)
        ax.semilogy(group["cap"], group["radial_gap_per_event"], "^--", color=colour,
                    markerfacecolor="white", alpha=0.9)
    case_handles = [Line2D([0], [0], color=colour, lw=1.5, label=case.replace(" / ", "\n"))
                    for case, colour in case_colours.items()]
    style_handles = [
        Line2D([0], [0], color=STYLE.charcoal, marker="o", lw=1.2, label="full-tree gap"),
        Line2D([0], [0], color=STYLE.charcoal, marker="^", markerfacecolor="white",
               ls="--", lw=1.0, label="radial gap"),
    ]
    legend_cases = ax.legend(handles=case_handles, loc="lower left", fontsize=6.3)
    ax.add_artist(legend_cases)
    ax.legend(handles=style_handles, loc="center right", fontsize=6.3)
    ax.set_xlabel("Confinement depth, $M$")
    ax.set_ylabel("Gap per proposal event")
    ax.set_title("The radial projection misses the slow mode")
    _panel_label(ax, "b")

    # c, timescale separation.
    ax = axes[1, 0]
    for case, group in gaps.groupby("case", sort=False):
        group = group.sort_values("cap")
        ax.semilogy(group["cap"], group["radial_to_full_timescale_ratio"], "o-",
                    color=case_colours[case], label=case.replace(" / ", ", "))
    ax.axhline(1.0, color=STYLE.light_grey, lw=0.8)
    outward = gaps[gaps["case"] == "outward / entropy dominated"].sort_values("cap")
    final = outward.iloc[-1]
    ax.annotate(
        rf"${final['radial_to_full_timescale_ratio']:.1e}$ at $M={int(final['cap'])}$",
        xy=(final["cap"], final["radial_to_full_timescale_ratio"]),
        xytext=(18, 2.5e6),
        arrowprops=dict(arrowstyle="->", color=STYLE.mid_grey, lw=0.8),
        color=STYLE.mid_grey,
    )
    ax.set_xlabel("Confinement depth, $M$")
    ax.set_ylabel(r"Timescale separation, $\tau_{\rm prefix}/\tau_{\rm radial}$")
    ax.set_ylim(0.8, 1e9)
    ax.legend(loc="upper left", fontsize=6.3)
    ax.set_title("Outward bias creates exponential hidden memory")
    _panel_label(ax, "c")

    # d, exact memory evolution from a stationary radial marginal.
    ax = axes[1, 1]
    memory = results["hidden_prefix_memory"]
    memory_colours = (STYLE.blue, STYLE.teal, STYLE.orange, STYLE.purple)
    for (cap, group), colour in zip(memory.groupby("cap", sort=True), memory_colours):
        positive = group["normalized_prefix_memory"] > 1e-4
        ax.semilogy(group.loc[positive, "scaled_event"],
                    group.loc[positive, "normalized_prefix_memory"],
                    color=colour, label=rf"$M={cap}$")
    theta = np.linspace(0.0, ANALYSIS.full_tree.memory_scaled_time_max, 200)
    ax.semilogy(theta, np.exp(-theta), color=STYLE.charcoal, ls="--", lw=0.9,
                label=r"small-gap guide $e^{-g_{\rm full}N}$")
    max_radial_tv = float(memory["radial_total_variation"].max())
    ax.text(0.97, 0.95,
            "length marginal stationary at every time\n" + rf"max TV $={max_radial_tv:.1e}$",
            transform=ax.transAxes, ha="right", va="top", color=STYLE.mid_grey, fontsize=6.6)
    ax.set_xlabel(r"Full-tree relaxation coordinate, $g_{\rm full}N$")
    ax.set_ylabel("Normalized first-branch memory")
    ax.set_xlim(0, ANALYSIS.full_tree.memory_scaled_time_max)
    ax.set_ylim(1e-4, 1.2)
    ax.legend(loc="lower left", ncol=2, fontsize=6.3)
    ax.set_title("A stationary length marginal can retain prefix history")
    _panel_label(ax, "d")
    return _save(fig, "Fig2_hidden_prefix_memory", width, height)


def figure_s1_gap_scaling(results: dict[str, Any]) -> dict[str, Any]:
    width, height = STYLE.width_small_mm, STYLE.height_figs1_mm
    fig = _new_figure(width, height)
    ax = fig.subplots(1, 1)
    fig.subplots_adjust(left=0.19, right=0.96, bottom=0.18, top=0.90)
    gaps = results["word_gaps"]
    critical = gaps[np.isclose(gaps["alpha_word_minus_threshold"], 0.0)]
    colours = (STYLE.charcoal, STYLE.blue, STYLE.teal, STYLE.orange, STYLE.purple)
    slopes = []
    for (n_strands, group), colour in zip(critical.groupby("n_strands", sort=True), colours):
        group = group.sort_values("cap")
        fit = linregress(np.log(group["cap"]), np.log(group["radial_gap_per_event"]))
        slopes.append(fit.slope)
        ax.loglog(group["cap"], group["radial_gap_per_event"], "o-", color=colour,
                  label=rf"$n={n_strands}$")
    cap_ref = np.asarray(ANALYSIS.word.gap_caps, dtype=float)
    anchor = float(
        critical[critical["cap"] == min(ANALYSIS.word.gap_caps)]["radial_gap_per_event"].median()
    )
    ax.loglog(cap_ref, anchor * (cap_ref / cap_ref[0]) ** -2, color=STYLE.mid_grey, ls="--", lw=0.9,
              label=r"$M^{-2}$")
    ax.set_xlabel("Hard cap, $M$")
    ax.set_ylabel("Radial gap per event, $g_\\ell$")
    ax.set_title(rf"Threshold radial gap: slope {np.mean(slopes):.2f}")
    ax.legend(ncol=2, loc="lower left")
    _panel_label(ax, "a", x=-0.21, y=1.05)
    return _save(fig, "FigS1_critical_gap_scaling", width, height)


def figure_s2_initial_condition(results: dict[str, Any]) -> dict[str, Any]:
    width, height = STYLE.width_medium_mm, STYLE.height_figs2_mm
    fig = _new_figure(width, height)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.19, top=0.88, wspace=0.38)
    evolution = results["knot_evolution"]
    colours = (STYLE.blue, STYLE.orange, STYLE.purple)
    for (label, group), colour in zip(evolution.groupby("initial_condition", sort=False), colours):
        axes[0].plot(group["theta"], group["positive_label_probability"], color=colour, label=label)
        positive = group["total_variation"] > 1e-7
        axes[1].semilogy(group.loc[positive, "theta"], group.loc[positive, "total_variation"],
                         color=colour, label=label)
    plateau = float(evolution["target_positive_label_probability"].iloc[0])
    axes[0].axhline(plateau, color=STYLE.charcoal, ls="--", lw=0.9)
    axes[0].set_xlabel(r"Class-chain equilibration, $\Theta_{\rm K}=g_{\rm K}N$")
    axes[0].set_ylabel("Positive-label probability")
    axes[0].set_xlim(0, 8)
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(loc="best")
    axes[0].set_title("Pre-tying changes only the transient")
    _panel_label(axes[0], "a")
    axes[1].set_xlabel(r"Class-chain equilibration, $\Theta_{\rm K}=g_{\rm K}N$")
    axes[1].set_ylabel("Total variation to stationarity")
    axes[1].set_xlim(0, 8)
    axes[1].set_ylim(1e-4, 1.1)
    axes[1].set_title("A testable convergence criterion")
    _panel_label(axes[1], "b")
    return _save(fig, "FigS2_pre_tied_memory_loss", width, height)


def figure_s3_chirality(results: dict[str, Any]) -> dict[str, Any]:
    width, height = STYLE.width_small_mm, STYLE.height_figs3_mm
    fig = _new_figure(width, height)
    axes = fig.subplots(2, 1)
    fig.subplots_adjust(left=0.20, right=0.95, bottom=0.12, top=0.94, hspace=0.68)
    chirality = results["chirality"]
    field = chirality[chirality["sweep"] == "conservative field"]
    drive = chirality[chirality["sweep"] == "cycle drive"]
    axes[0].plot(field["field"], field["chiral_imbalance"], color=STYLE.purple)
    axes[0].axhline(0, color=STYLE.light_grey, lw=0.8)
    axes[0].set_xlabel("Conservative chiral field, $h$")
    axes[0].set_ylabel(r"$p_R-p_L$")
    axes[0].set_title("Bias can remain equilibrium")
    _panel_label(axes[0], "a", x=-0.22, y=1.08)
    axes[1].plot(drive["affinity"], drive["cycle_current"], color=STYLE.orange, label="cycle current")
    axes[1].plot(drive["affinity"], drive["entropy_production"], color=STYLE.teal, label="entropy production")
    axes[1].axhline(0, color=STYLE.light_grey, lw=0.8)
    axes[1].set_xlabel(r"Non-conservative cycle affinity, $A_{\rm cyc}$")
    axes[1].set_ylabel("Steady-state diagnostic")
    axes[1].set_title("Non-equilibrium diagnostics")
    axes[1].legend(loc="upper center")
    _panel_label(axes[1], "b", x=-0.22, y=1.08)
    return _save(fig, "FigS3_bias_versus_nonequilibrium", width, height)


def figure_s4_canonical_b3(results: dict[str, Any]) -> dict[str, Any]:
    """Bounded-Delta-exponent B3 shell-growth prototype."""
    width, height = STYLE.width_medium_mm, STYLE.height_figs4_mm
    fig = _new_figure(width, height)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.19, top=0.88, wspace=0.38)
    canonical = results["canonical_b3"]
    reference = canonical[canonical["case"] == "critical"].sort_values("canonical_length")
    lengths = reference["canonical_length"].to_numpy(dtype=int)
    canonical_counts = reference["shell_count"].to_numpy(dtype=float)
    q = 2 * (3 - 1)
    free_counts = np.ones_like(canonical_counts)
    positive = lengths > 0
    free_counts[positive] = q * (q - 1) ** (lengths[positive] - 1)
    delta_cap = int(reference["delta_power_cap"].iloc[0])
    axes[0].semilogy(lengths, canonical_counts, "o-", color=STYLE.teal,
                     label=rf"$B_3$ canonical, $|p|\leq {delta_cap}$")
    axes[0].semilogy(lengths, free_counts, "s--", color=STYLE.orange,
                     markerfacecolor="white", label="free-word shells, $q=4$")
    axes[0].set_xlabel("Algebraic shell length")
    axes[0].set_ylabel("Shell count")
    axes[0].set_title("The growth entropy is representation dependent")
    axes[0].legend(loc="upper left")
    _panel_label(axes[0], "a", x=-0.19, y=1.15)

    colours = {
        "entropy dominated": STYLE.orange,
        "critical": STYLE.purple,
        "penalty dominated": STYLE.teal,
    }
    for case, group in canonical.groupby("case", sort=False):
        group = group.sort_values("canonical_length")
        delta = float(group["alpha"].iloc[0] - group["critical_alpha"].iloc[0])
        axes[1].semilogy(group["canonical_length"], group["probability"], "o-",
                         markevery=3, color=colours[case],
                         label=rf"$\alpha-h={delta:+.2f}$")
    axes[1].set_xlabel(r"Canonical factor length, $\ell_{\rm can}$")
    axes[1].set_ylabel("Stationary shell probability")
    axes[1].set_title(r"Bounded-$\Delta$ prototype has $h=\ln 2$")
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.48, 0.01), fontsize=5.7)
    _panel_label(axes[1], "b", x=-0.19, y=1.15)
    return _save(fig, "FigS4_canonical_B3_entropy", width, height)


def generate_all_figures(results: dict[str, Any]) -> pd.DataFrame:
    apply_publication_style()
    # Remove only the two superseded filenames produced by earlier versions of
    # this repository. No arbitrary or user-named figure is touched.
    for directory, suffix in ((PATHS.figure_pdf, ".pdf"), (PATHS.figure_png, ".png")):
        for legacy_stem in ("Fig2_gap_scaled_relaxation", "Fig5_hidden_prefix_memory"):
            legacy_path = directory / f"{legacy_stem}{suffix}"
            if legacy_path.is_file():
                legacy_path.unlink()
    manifest = pd.DataFrame(
        [
            figure_1_word_entropy(results),
            figure_2_full_tree_memory(results),
            figure_3_knot_ensemble(results),
            figure_4_raymer_reanalysis(results),
            figure_s1_gap_scaling(results),
            figure_s2_initial_condition(results),
            figure_s3_chirality(results),
            figure_s4_canonical_b3(results),
            figure_2_relaxation(results),
        ]
    )
    manifest.to_csv(PATHS.tables / "figure_manifest.csv", index=False, float_format="%.8g")
    return manifest
