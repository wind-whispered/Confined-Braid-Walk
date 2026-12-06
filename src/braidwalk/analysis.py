"""Generate deterministic numerical results used by the manuscript figures."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from itertools import product
from math import log
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import linregress, norm

from configs.analysis_config import ANALYSIS, PATHS
from .model import (
    class_transition_matrix,
    cycle_current_and_entropy,
    detailed_balance_error,
    driven_three_state_generator,
    equilibrium_word_distribution,
    evolve_distribution,
    fit_relaxation_plateau,
    generator_stationary,
    knot_ensemble,
    spectral_gap,
    total_variation,
    word_transition_matrix,
)
from .canonical import b3_growth_rate, b3_weighted_shell_distribution
from .full_tree import (
    evolve_reversible_distribution,
    first_branch_contrast,
    first_branch_length_marginal,
    first_branch_stationary,
    first_branch_transition_matrix,
    full_tree_gap,
    full_tree_gap_asymptotic,
    sector_spectrum,
    stationary_length_branch_biased_initial,
    tree_rates,
)
from .layered_tree import (
    layered_branch_biased_initial,
    layered_branch_contrast,
    layered_first_branch_stationary,
    layered_first_branch_transition_matrix,
    layered_full_gap,
    layered_hardy_bounds,
    layered_radial_gap,
    layered_root_bottleneck_bound,
    layered_sector_spectrum,
    layered_shell_counts,
    layered_stationary_shells,
    layered_tree_rates,
)
from .braid_group import (
    audit_b3_compact_key,
    braid_shell_counts,
    braid_spectral_summary,
    enumerate_braid_ball,
)


def _ensure_output_directories() -> None:
    for path in (PATHS.processed_data, PATHS.tables, PATHS.figure_pdf, PATHS.figure_png):
        path.mkdir(parents=True, exist_ok=True)


def _write_table(frame: pd.DataFrame, stem: str) -> None:
    frame.to_csv(PATHS.tables / f"{stem}.csv", index=False, float_format="%.12g")


def build_word_results() -> dict[str, pd.DataFrame | float]:
    cfg = ANALYSIS.word
    q = 2 * (cfg.n_strands - 1)
    alpha_c = log(q - 1)
    alpha_cases = {
        "entropy dominated": alpha_c - cfg.alpha_offset,
        "critical": alpha_c,
        "penalty dominated": alpha_c + cfg.alpha_offset,
    }

    stationary_rows: list[dict[str, float | str | int]] = []
    for label, alpha in alpha_cases.items():
        distribution = equilibrium_word_distribution(cfg.n_strands, cfg.cap, alpha)
        for length, probability in enumerate(distribution):
            stationary_rows.append(
                {
                    "case": label,
                    "n_strands": cfg.n_strands,
                    "cap": cfg.cap,
                    "alpha_word": alpha,
                    "alpha_monotonicity_threshold": alpha_c,
                    "word_length": length,
                    "probability": probability,
                }
            )
    stationary = pd.DataFrame(stationary_rows)

    alpha_grid = np.linspace(cfg.heatmap_alpha_min, cfg.heatmap_alpha_max, cfg.heatmap_alpha_points)
    boundary_rows: list[dict[str, float | int]] = []
    for n_strands in cfg.heatmap_strands:
        local_critical = log(2 * (n_strands - 1) - 1)
        for alpha in alpha_grid:
            distribution = equilibrium_word_distribution(n_strands, cfg.cap, float(alpha))
            boundary_rows.append(
                {
                    "n_strands": n_strands,
                    "cap": cfg.cap,
                    "alpha_word": alpha,
                    "alpha_word_minus_threshold": alpha - local_critical,
                    "alpha_monotonicity_threshold": local_critical,
                    "boundary_probability": distribution[-1],
                }
            )
    boundary = pd.DataFrame(boundary_rows)

    gap_rows: list[dict[str, float | int]] = []
    for n_strands in cfg.gap_strands:
        local_critical = log(2 * (n_strands - 1) - 1)
        for cap in cfg.gap_caps:
            for offset in (-cfg.alpha_offset, 0.0, cfg.alpha_offset):
                alpha = local_critical + offset
                matrix = word_transition_matrix(n_strands, cap, alpha, cfg.laziness)
                stationary_distribution = equilibrium_word_distribution(n_strands, cap, alpha)
                gap_rows.append(
                    {
                        "n_strands": n_strands,
                        "cap": cap,
                        "alpha_word": alpha,
                        "alpha_word_minus_threshold": offset,
                        "radial_gap_per_event": spectral_gap(matrix),
                        "detailed_balance_error": detailed_balance_error(matrix, stationary_distribution),
                    }
                )
    gaps = pd.DataFrame(gap_rows)

    # Exact relaxation for the main case.
    main_alpha = alpha_c + cfg.alpha_offset
    main_matrix = word_transition_matrix(cfg.n_strands, cfg.cap, main_alpha, cfg.laziness)
    main_stationary = equilibrium_word_distribution(cfg.n_strands, cfg.cap, main_alpha)
    main_gap = spectral_gap(main_matrix)
    max_events = max(cfg.evolution_events, int(np.ceil(8.0 / main_gap)))
    events = np.unique(np.rint(np.linspace(0, max_events, cfg.evolution_points)).astype(int))
    initial_unknot = np.zeros(cfg.cap + 1)
    initial_unknot[0] = 1.0
    initial_cap = np.zeros(cfg.cap + 1)
    initial_cap[-1] = 1.0
    relaxation_rows: list[dict[str, float | int | str]] = []
    for label, initial in (("initially empty", initial_unknot), ("initially cap", initial_cap)):
        distributions = evolve_distribution(main_matrix, initial, events)
        tv = total_variation(distributions, main_stationary)
        for event, distribution, distance in zip(events, distributions, tv):
            relaxation_rows.append(
                {
                    "initial_condition": label,
                    "event": event,
                    "theta": event * main_gap,
                    "nonempty_probability": 1.0 - distribution[0],
                    "total_variation": distance,
                    "stationary_nonempty_probability": 1.0 - main_stationary[0],
                    "radial_gap_per_event": main_gap,
                    "alpha_word": main_alpha,
                    "n_strands": cfg.n_strands,
                    "cap": cfg.cap,
                }
            )
    relaxation = pd.DataFrame(relaxation_rows)

    collapse_cases = (
        (3, 12, 0.45),
        (4, 24, 0.65),
        (6, 32, 0.80),
        (8, 48, 0.95),
    )
    collapse_rows: list[dict[str, float | int | str]] = []
    for n_strands, cap, offset in collapse_cases:
        local_alpha = log(2 * (n_strands - 1) - 1) + offset
        matrix = word_transition_matrix(n_strands, cap, local_alpha, cfg.laziness)
        stationary_distribution = equilibrium_word_distribution(n_strands, cap, local_alpha)
        gap = spectral_gap(matrix)
        local_events = np.unique(np.rint(np.linspace(0, np.ceil(8.0 / gap), 160)).astype(int))
        initial = np.zeros(cap + 1)
        initial[0] = 1.0
        distributions = evolve_distribution(matrix, initial, local_events)
        distance = total_variation(distributions, stationary_distribution)
        distance0 = max(float(distance[0]), np.finfo(float).eps)
        for event, value in zip(local_events, distance):
            collapse_rows.append(
                {
                    "case": f"n={n_strands}, M={cap}",
                    "n_strands": n_strands,
                    "cap": cap,
                    "alpha_word": local_alpha,
                    "radial_gap_per_event": gap,
                    "event": event,
                    "theta": event * gap,
                    "tv_normalized": value / distance0,
                }
            )
    collapse = pd.DataFrame(collapse_rows)

    return {
        "word_stationary": stationary,
        "word_boundary": boundary,
        "word_gaps": gaps,
        "word_relaxation": relaxation,
        "word_collapse": collapse,
        "word_alpha_monotonicity_threshold": alpha_c,
        "word_main_radial_gap": main_gap,
    }


def build_full_tree_results() -> dict[str, pd.DataFrame | float]:
    """Exact full-tree gaps, hidden branch memory and canonical B3 audit."""
    cfg = ANALYSIS.full_tree
    q = 2 * (cfg.n_strands - 1)
    alpha_c = log(q - 1)
    alpha_cases = {
        "outward / entropy dominated": alpha_c - cfg.alpha_offset,
        "critical": alpha_c,
        "inward / penalty dominated": alpha_c + cfg.alpha_offset,
    }

    gap_rows: list[dict[str, float | int | str]] = []
    for case, alpha in alpha_cases.items():
        rates = tree_rates(cfg.n_strands, alpha, cfg.laziness)
        for cap in cfg.caps:
            radial_matrix = word_transition_matrix(
                cfg.n_strands, cap, alpha, cfg.laziness
            )
            radial_gap = spectral_gap(radial_matrix)
            exact_full_gap = full_tree_gap(
                cfg.n_strands, cap, alpha, cfg.laziness
            )
            asymptotic_gap = full_tree_gap_asymptotic(
                cfg.n_strands, cap, alpha, cfg.laziness
            )
            gap_rows.append(
                {
                    "case": case,
                    "n_strands": cfg.n_strands,
                    "cap": cap,
                    "alpha_word": alpha,
                    "alpha_word_minus_threshold": alpha - alpha_c,
                    "outward_to_inward_rate_ratio": rates.ratio,
                    "down_probability": rates.down,
                    "up_probability": rates.up_total,
                    "radial_gap_per_event": radial_gap,
                    "full_gap_per_event": exact_full_gap,
                    "full_gap_asymptotic": asymptotic_gap,
                    "asymptotic_relative_error": abs(asymptotic_gap - exact_full_gap)
                    / exact_full_gap,
                    "radial_to_full_timescale_ratio": radial_gap / exact_full_gap,
                    "radial_relaxation_events": 1.0 / radial_gap,
                    "prefix_relaxation_events": 1.0 / exact_full_gap,
                }
            )
    full_gaps = pd.DataFrame(gap_rows)

    critical_fit_data = full_gaps[
        (full_gaps["case"] == "critical") & (full_gaps["cap"] >= 12)
    ]
    critical_fit = linregress(
        np.log(critical_fit_data["cap"]),
        np.log(critical_fit_data["full_gap_per_event"]),
    )
    outward_fit_data = full_gaps[
        (full_gaps["case"] == "outward / entropy dominated")
        & (full_gaps["cap"] >= 12)
    ]
    outward_fit = linregress(
        outward_fit_data["cap"],
        np.log(outward_fit_data["full_gap_per_event"]),
    )

    memory_rows: list[dict[str, float | int]] = []
    memory_alpha = alpha_c - cfg.alpha_offset
    for cap in cfg.memory_caps:
        matrix = first_branch_transition_matrix(
            cfg.n_strands, cap, memory_alpha, cfg.laziness
        )
        stationary = first_branch_stationary(cfg.n_strands, cap, memory_alpha)
        initial = stationary_length_branch_biased_initial(
            cfg.n_strands, cap, memory_alpha, branch=0
        )
        contrast = first_branch_contrast(cfg.n_strands, cap, branch=0)
        exact_gap = full_tree_gap(
            cfg.n_strands, cap, memory_alpha, cfg.laziness
        )
        final_event = int(np.ceil(cfg.memory_scaled_time_max / exact_gap))
        positive_events = np.unique(
            np.rint(
                np.geomspace(1.0, max(1, final_event), cfg.memory_points - 1)
            ).astype(np.int64)
        )
        events = np.concatenate((np.array([0], dtype=np.int64), positive_events))
        evolved = evolve_reversible_distribution(
            matrix, stationary, initial, events
        )
        radial_target = equilibrium_word_distribution(
            cfg.n_strands, cap, memory_alpha
        )
        initial_memory = float(initial @ contrast)
        for event, distribution in zip(events, evolved):
            radial = first_branch_length_marginal(
                distribution, cfg.n_strands, cap
            )
            memory_rows.append(
                {
                    "n_strands": cfg.n_strands,
                    "cap": cap,
                    "alpha_word": memory_alpha,
                    "outward_to_inward_rate_ratio": float(
                        tree_rates(
                            cfg.n_strands, memory_alpha, cfg.laziness
                        ).ratio
                    ),
                    "event": int(event),
                    "scaled_event": float(event * exact_gap),
                    "normalized_prefix_memory": float(
                        distribution @ contrast / initial_memory
                    ),
                    "radial_total_variation": float(
                        0.5 * np.abs(radial - radial_target).sum()
                    ),
                    "full_total_variation": float(
                        0.5 * np.abs(distribution - stationary).sum()
                    ),
                    "full_gap_per_event": exact_gap,
                }
            )
    hidden_memory = pd.DataFrame(memory_rows)

    spectrum = pd.DataFrame(
        sector_spectrum(
            cfg.n_strands,
            cfg.validation_spectrum_cap,
            alpha_c,
            cfg.laziness,
        )
    )

    canonical_cfg = ANALYSIS.canonical_b3
    canonical_alpha_c = log(b3_growth_rate())
    canonical_frames: list[pd.DataFrame] = []
    for case, alpha in {
        "entropy dominated": canonical_alpha_c - canonical_cfg.alpha_offset,
        "critical": canonical_alpha_c,
        "penalty dominated": canonical_alpha_c + canonical_cfg.alpha_offset,
    }.items():
        frame = b3_weighted_shell_distribution(
            canonical_cfg.max_length,
            alpha,
            canonical_cfg.delta_power_cap,
        )
        frame.insert(0, "case", case)
        canonical_frames.append(frame)
    canonical_b3 = pd.concat(canonical_frames, ignore_index=True)

    evidence_ledger = pd.DataFrame(
        [
            {
                "claim": "Full freely reduced word-tree spectral decomposition",
                "status": "proved and numerically verified",
                "evidence": "Jacobi-sector theorem plus explicit small-tree eigenspectrum",
                "allowed_wording": "exact for the stated free-word surrogate",
            },
            {
                "claim": "Stationary length can coexist with exponentially slow prefix memory",
                "status": "proved and computed in surrogate",
                "evidence": "stationary radial marginal plus first-branch angular sector",
                "allowed_wording": "model prediction requiring physical test",
            },
            {
                "claim": "B3 canonical shell entropy threshold",
                "status": "proved for bounded-Delta-exponent prototype",
                "evidence": "four-state classical Garside factor automaton",
                "allowed_wording": "canonical representatives within one fixed Garside structure",
            },
            {
                "claim": "Physical string reaches a unique topological steady state",
                "status": "not tested",
                "evidence": "requires multi-initial-state physical experiment",
                "allowed_wording": "pre-registered hypothesis only",
            },
            {
                "claim": "Measured string transition rates predict the full knot spectrum",
                "status": "not tested",
                "evidence": "requires non-destructive trajectories and closure pipeline",
                "allowed_wording": "pre-registered hypothesis only",
            },
            {
                "claim": "Cross-material or cross-system universality",
                "status": "not tested",
                "evidence": "no new physical data in repository",
                "allowed_wording": "do not claim",
            },
        ]
    )

    experimental_design = pd.DataFrame(
        [
            {
                "arm": "C0 algebraic-topology backend",
                "unit": "equivalent diagram/braid representation",
                "conditions": ">=30 knot/link/composite labels; >=20 representations each",
                "minimum_per_core_cell": 20,
                "target_per_core_cell": 20,
                "planned_total": 600,
                "status": "planned; not collected",
            },
            {
                "arm": "C0 sealed synthetic vision validation",
                "unit": "independent known-topology configuration",
                "conditions": "six difficulty strata including mirrors, links and occlusion",
                "minimum_per_core_cell": 200,
                "target_per_core_cell": 200,
                "planned_total": 1200,
                "status": "planned; not collected",
            },
            {
                "arm": "C0 static physical phantoms",
                "unit": "independent known-topology physical configuration",
                "conditions": "three crossing tiers by two optical/material conditions; 6 cells",
                "minimum_per_core_cell": 100,
                "target_per_core_cell": 100,
                "planned_total": 600,
                "status": "planned; not collected",
            },
            {
                "arm": "C0 paired computational/physical closure",
                "unit": "independent stratified configuration",
                "conditions": "U/T+/- across early and late anchor conditions",
                "minimum_per_core_cell": 200,
                "target_per_core_cell": 200,
                "planned_total": 200,
                "status": "planned; not collected",
            },
            {
                "arm": "C0 closure repeatability",
                "unit": "blinded closure execution",
                "conditions": "100 stable configurations; three executions each",
                "minimum_per_core_cell": 3,
                "target_per_core_cell": 3,
                "planned_total": 300,
                "status": "planned; not collected",
            },
            {
                "arm": "E1 endpoint kinetics, early",
                "unit": "independent destructive trial",
                "conditions": "U, T+, T- at 0, 10, 30, 60, 120, 240 s; 18 cells",
                "minimum_per_core_cell": 100,
                "target_per_core_cell": 100,
                "planned_total": 1800,
                "status": "planned; not collected",
            },
            {
                "arm": "E1 endpoint kinetics, late",
                "unit": "independent destructive trial",
                "conditions": "U, T+, T- at 420 and 840 s; 6 cells",
                "minimum_per_core_cell": 300,
                "target_per_core_cell": 300,
                "planned_total": 1800,
                "status": "planned; may increase after blinded power re-estimation",
            },
            {
                "arm": "E2 non-destructive dynamics",
                "unit": "independent synchronized multi-view trajectory",
                "conditions": "anchor geometry; 80 trajectories for each of U, T+, T-",
                "minimum_per_core_cell": 80,
                "target_per_core_cell": 80,
                "planned_total": 240,
                "status": "planned; not collected",
            },
            {
                "arm": "E3 frozen held-out transport, early",
                "unit": "independent destructive trial",
                "conditions": "0.30 m box; U and T+ at 0 and 120 s; 4 cells",
                "minimum_per_core_cell": 100,
                "target_per_core_cell": 100,
                "planned_total": 400,
                "status": "planned; not collected",
            },
            {
                "arm": "E3 frozen held-out transport, late",
                "unit": "independent destructive trial",
                "conditions": "0.30 m box; U and T+ at 420 and 840 s; 4 cells",
                "minimum_per_core_cell": 200,
                "target_per_core_cell": 200,
                "planned_total": 800,
                "status": "planned; not collected",
            },
            {
                "arm": "E4 reverse-drive endpoints",
                "unit": "independent destructive trial",
                "conditions": "-1 revolution/s; U, T+, T- at 420 and 840 s; 6 cells",
                "minimum_per_core_cell": 150,
                "target_per_core_cell": 150,
                "planned_total": 900,
                "status": "planned; not collected",
            },
            {
                "arm": "E4 reverse-drive trajectories",
                "unit": "independent synchronized multi-view trajectory",
                "conditions": "-1 revolution/s; 40 trajectories for each of U, T+, T-",
                "minimum_per_core_cell": 40,
                "target_per_core_cell": 40,
                "planned_total": 120,
                "status": "planned; not collected",
            },
        ]
    )

    submission_gates = pd.DataFrame(
        [
            {
                "gate": "T1 complete surrogate spectrum",
                "required": True,
                "status": "pass",
                "evidence_file": "full_tree_gaps.csv; full_tree_sector_spectrum.csv",
            },
            {
                "gate": "C0 sealed topology/closure validation",
                "required": True,
                "status": "not run",
                "evidence_file": "future physical validation results",
            },
            {
                "gate": "E1 multi-initial-state convergence or predicted metastability",
                "required": True,
                "status": "not run",
                "evidence_file": "future endpoint trial results",
            },
            {
                "gate": "E2 predictive transition operator and state-model diagnostics",
                "required": True,
                "status": "not run",
                "evidence_file": "future synchronized trajectory results",
            },
            {
                "gate": "E2 non-radial versus coarse-marginal scaling",
                "required": True,
                "status": "surrogate prediction only",
                "evidence_file": "hidden_prefix_memory.csv; future physical scaling results",
            },
            {
                "gate": "E3 frozen held-out transport prediction",
                "required": True,
                "status": "not run",
                "evidence_file": "future 0.30 m box results",
            },
            {
                "gate": "E4 reverse-drive current symmetry",
                "required": False,
                "status": "not run",
                "evidence_file": "required only for chirality/NESS headline",
            },
        ]
    )

    return {
        "full_tree_gaps": full_gaps,
        "hidden_prefix_memory": hidden_memory,
        "full_tree_sector_spectrum": spectrum,
        "canonical_b3": canonical_b3,
        "evidence_ledger": evidence_ledger,
        "experimental_design": experimental_design,
        "submission_gates": submission_gates,
        "full_tree_critical_exponent": float(critical_fit.slope),
        "full_tree_outward_log_gap_slope": float(outward_fit.slope),
        "full_tree_expected_outward_log_gap_slope": -cfg.alpha_offset,
    }


def build_knot_results() -> dict[str, pd.DataFrame | float]:
    cfg = ANALYSIS.knot
    reference = knot_ensemble(cfg.prime_counts, cfg.alpha_reference, max(cfg.crossing_caps))

    sweep_rows: list[dict[str, float | int]] = []
    for cap in cfg.crossing_caps:
        for alpha in np.linspace(cfg.alpha_min, cfg.alpha_max, cfg.alpha_points):
            ensemble = knot_ensemble(cfg.prime_counts, float(alpha), cap)
            unknot = float(ensemble.loc[ensemble["crossing_number"] == 0, "class_probability"].iloc[0])
            sweep_rows.append(
                {
                    "crossing_cap": cap,
                    "alpha_knot": alpha,
                    "enumerated_prime_probability": 1.0 - unknot,
                    "mean_crossing_number": float(
                        np.sum(ensemble["crossing_number"] * ensemble["class_probability"])
                    ),
                    "boundary_probability": float(ensemble.iloc[-1]["class_probability"]),
                }
            )
    sweep = pd.DataFrame(sweep_rows)

    # High-crossing enumeration entropy is descriptive over the finite table,
    # not asserted as an asymptotic theorem.
    count_frame = pd.DataFrame(
        {
            "crossing_number": list(cfg.prime_counts.keys()),
            "multiplicity": list(cfg.prime_counts.values()),
        }
    )
    high = count_frame[count_frame["crossing_number"].between(8, 12)]
    entropy_fit = linregress(high["crossing_number"], np.log(high["multiplicity"]))
    entropy_slope = float(entropy_fit.slope)

    # Memory loss in the conditional knot-class model.
    target = reference["class_probability"].to_numpy(float)
    matrix = class_transition_matrix(target, cfg.laziness)
    gap = spectral_gap(matrix)
    max_events = int(np.ceil(8.0 / gap))
    events = np.unique(np.rint(np.linspace(0, max_events, 180)).astype(int))
    knot_evolution_rows: list[dict[str, float | int | str]] = []
    initial_conditions = {
        "unknot": 0,
        "pre-tied c=3": 1,
        f"high complexity c={int(reference.iloc[-1]['crossing_number'])}": len(reference) - 1,
    }
    for label, index in initial_conditions.items():
        initial = np.zeros(len(reference))
        initial[index] = 1.0
        distributions = evolve_distribution(matrix, initial, events)
        distances = total_variation(distributions, target)
        for event, distribution, distance in zip(events, distributions, distances):
            knot_evolution_rows.append(
                {
                    "initial_condition": label,
                    "event": event,
                    "theta": event * gap,
                    "positive_label_probability": 1.0 - distribution[0],
                    "total_variation": distance,
                    "target_positive_label_probability": 1.0 - target[0],
                    "gap_per_event": gap,
                }
            )
    evolution = pd.DataFrame(knot_evolution_rows)

    return {
        "knot_reference": reference,
        "knot_sweep": sweep,
        "knot_counts": count_frame,
        "knot_evolution": evolution,
        "knot_entropy_slope_8_12": entropy_slope,
        "knot_gap": gap,
    }


def build_raymer_results() -> dict[str, pd.DataFrame]:
    cfg = ANALYSIS.published
    raw = pd.DataFrame(cfg.raymer_table, columns=["box_width_m", "time_s", "knotted", "trials"])
    raw["probability"] = raw["knotted"] / raw["trials"]
    fit_rows: list[dict[str, float]] = []
    profile_frames: list[pd.DataFrame] = []
    curve_rows: list[dict[str, float | str]] = []
    rounding_rows: list[dict[str, float | int]] = []
    for width, group in raw.groupby("box_width_m", sort=True):
        fit, profile = fit_relaxation_plateau(
            group["time_s"].to_numpy(),
            group["knotted"].to_numpy(),
            group["trials"].to_numpy(),
            profile_points=cfg.profile_points,
            confidence=cfg.profile_confidence,
        )
        fit_row = {"box_width_m": float(width), **asdict(fit)}
        fit_rows.append(fit_row)
        profile.insert(0, "box_width_m", float(width))
        profile_frames.append(profile)
        for time in np.linspace(0.0, 40.0, 241):
            curve_rows.append(
                {
                    "box_width_m": float(width),
                    "time_s": time,
                    "model": "free asymptote",
                    "probability": fit.plateau * (1.0 - np.exp(-fit.rate * time)),
                }
            )
            curve_rows.append(
                {
                    "box_width_m": float(width),
                    "time_s": time,
                    "model": "plateau fixed at 1",
                    "probability": 1.0 - np.exp(-fit.rate_if_plateau_one * time),
                }
            )

        # Conservative sensitivity to the fact that the source reported whole
        # percentages: perturb each reconstructed count by one trial.
        ordered = group.sort_values("time_s")
        base_successes = ordered["knotted"].to_numpy(dtype=int)
        for offsets in product((-1, 0, 1), repeat=len(base_successes)):
            varied = base_successes + np.asarray(offsets, dtype=int)
            sensitivity_fit, _ = fit_relaxation_plateau(
                ordered["time_s"].to_numpy(),
                varied,
                ordered["trials"].to_numpy(),
                profile_points=120,
                confidence=cfg.profile_confidence,
            )
            rounding_rows.append(
                {
                    "box_width_m": float(width),
                    "count_10_s": int(varied[0]),
                    "count_30_s": int(varied[1]),
                    "plateau": sensitivity_fit.plateau,
                    "rate": sensitivity_fit.rate,
                    "delta_aic_plateau_one_minus_free": sensitivity_fit.delta_aic_plateau_one_minus_free,
                }
            )
    return {
        "raymer_raw": raw,
        "raymer_fits": pd.DataFrame(fit_rows),
        "raymer_profiles": pd.concat(profile_frames, ignore_index=True),
        "raymer_curves": pd.DataFrame(curve_rows),
        "raymer_rounding_sensitivity": pd.DataFrame(rounding_rows),
    }


def build_chirality_results() -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for field in np.linspace(-1.5, 1.5, 121):
        generator = driven_three_state_generator(float(field), affinity=0.0)
        stationary = generator_stationary(generator)
        current, entropy = cycle_current_and_entropy(generator, stationary)
        rows.append(
            {
                "sweep": "conservative field",
                "field": field,
                "affinity": 0.0,
                "p_unknot": stationary[0],
                "p_right": stationary[1],
                "p_left": stationary[2],
                "chiral_imbalance": stationary[1] - stationary[2],
                "cycle_current": current,
                "entropy_production": entropy,
            }
        )
    for affinity in np.linspace(-4.0, 4.0, 161):
        generator = driven_three_state_generator(field=0.0, affinity=float(affinity))
        stationary = generator_stationary(generator)
        current, entropy = cycle_current_and_entropy(generator, stationary)
        rows.append(
            {
                "sweep": "cycle drive",
                "field": 0.0,
                "affinity": affinity,
                "p_unknot": stationary[0],
                "p_right": stationary[1],
                "p_left": stationary[2],
                "chiral_imbalance": stationary[1] - stationary[2],
                "cycle_current": current,
                "entropy_production": entropy,
            }
        )
    return pd.DataFrame(rows)


def _periodic_branching(root_degree: int, motif: tuple[int, ...], cap: int) -> tuple[int, ...]:
    if cap < 1:
        raise ValueError("cap must be positive")
    return (root_degree,) + tuple(motif[(level - 1) % len(motif)] for level in range(1, cap))


def _simulate_layered_branch_memory(
    branching: tuple[int, ...],
    alpha: float,
    events: np.ndarray,
    trajectories: int,
    seed: int,
    laziness: float,
) -> pd.DataFrame:
    """Independent Monte Carlo check of the exact branch-memory quotient."""

    matrix = layered_first_branch_transition_matrix(branching, alpha, laziness)
    stationary = layered_first_branch_stationary(branching, alpha)
    initial = layered_branch_biased_initial(branching, alpha, branch=0)
    contrast = layered_branch_contrast(branching, branch=0)
    exact = evolve_reversible_distribution(matrix, stationary, initial, events)
    exact_memory = exact @ contrast
    rng = np.random.default_rng(seed)
    expected_counts = initial * trajectories
    integer_counts = np.floor(expected_counts).astype(int)
    remaining = trajectories - int(integer_counts.sum())
    if remaining:
        remainders = expected_counts - integer_counts
        recipients = np.argsort(remainders, kind="stable")[-remaining:]
        integer_counts[recipients] += 1
    states = np.repeat(np.arange(len(initial), dtype=int), integer_counts)
    # Retain the exact initial stratum associated with every trajectory.  The
    # propagated estimator below weights conditional stratum means by the
    # *theoretical* initial probabilities, avoiding largest-remainder bias.
    strata = states.copy()
    permutation = rng.permutation(trajectories)
    states = states[permutation]
    strata = strata[permutation]
    active_strata = np.flatnonzero(integer_counts)
    q = branching[0]
    depth = len(branching)
    rates = layered_tree_rates(branching, alpha, laziness)
    rows: list[dict[str, float | int]] = []
    previous = 0
    for event, expectation in zip(events, exact_memory):
        for _ in range(int(event - previous)):
            uniforms = rng.random(trajectories)
            root_mask = states == 0
            if np.any(root_mask):
                root_uniforms = uniforms[root_mask]
                moves = root_uniforms < q * rates.outward_edge
                root_indices = np.flatnonzero(root_mask)
                if np.any(moves):
                    branches = np.minimum(
                        (root_uniforms[moves] / rates.outward_edge).astype(int), q - 1
                    )
                    states[root_indices[moves]] = 1 + branches * depth
            nonroot = ~root_mask
            if np.any(nonroot):
                active_indices = np.flatnonzero(nonroot)
                active_states = states[active_indices]
                local = active_states - 1
                branches = local // depth
                levels = local % depth + 1
                draws = uniforms[active_indices]
                down = draws < rates.inward_edge
                if np.any(down):
                    down_levels = levels[down]
                    down_states = np.where(
                        down_levels == 1,
                        0,
                        1 + branches[down] * depth + down_levels - 2,
                    )
                    states[active_indices[down]] = down_states
                up_probability = np.zeros_like(draws)
                interior = levels < depth
                up_probability[interior] = (
                    np.asarray(branching, dtype=float)[levels[interior]]
                    * rates.outward_edge
                )
                up = (~down) & (draws < rates.inward_edge + up_probability)
                if np.any(up):
                    states[active_indices[up]] = (
                        1 + branches[up] * depth + levels[up]
                    )
        samples = contrast[states]
        estimate = 0.0
        estimator_variance = 0.0
        for stratum in active_strata:
            stratum_samples = samples[strata == stratum]
            stratum_weight = float(initial[stratum])
            estimate += stratum_weight * float(np.mean(stratum_samples))
            if len(stratum_samples) > 1:
                estimator_variance += (
                    stratum_weight**2
                    * float(np.var(stratum_samples, ddof=1))
                    / len(stratum_samples)
                )
        standard_error = float(np.sqrt(estimator_variance))
        rows.append(
            {
                "event": int(event),
                "trajectories": trajectories,
                "seed": seed,
                "exact_memory": float(expectation),
                "monte_carlo_memory": estimate,
                "standard_error": standard_error,
                "z_score": (
                    np.nan
                    if standard_error == 0.0
                    else (estimate - expectation) / standard_error
                ),
                "initialization": "largest-remainder allocation; exact-weight stratified estimator",
                "inference_scope": "pointwise stratified sampler check; times share trajectories",
            }
        )
        previous = int(event)
    return pd.DataFrame(rows)


def build_nature_communications_results() -> dict[str, pd.DataFrame | float]:
    """Generality, stochastic validation and exact braid-quotient experiments."""

    layered_cfg = ANALYSIS.layered_tree
    layered_rows: list[dict[str, float | int | str]] = []
    for profile_name, root_degree, motif in layered_cfg.profiles:
        growth_entropy = float(np.mean(np.log(np.asarray(motif, dtype=float))))
        for cap in layered_cfg.caps:
            branching = _periodic_branching(root_degree, motif, cap)
            counts = layered_shell_counts(branching)
            for case, offset in (
                ("outward", -layered_cfg.alpha_offset),
                ("critical", 0.0),
                ("inward", layered_cfg.alpha_offset),
            ):
                alpha = growth_entropy + offset
                stationary_shells = layered_stationary_shells(branching, alpha)
                hardy, hardy_lower, hardy_upper = layered_hardy_bounds(
                    branching, alpha, layered_cfg.laziness
                )
                # Below roughly 1e-13, a double-precision tridiagonal solve no
                # longer resolves 1-lambda with submission-grade relative
                # accuracy.  In that range we report the rigorous Hardy
                # interval instead of a misleading point estimate.
                if hardy_upper >= 1.0e-13:
                    exact_gap = layered_full_gap(
                        branching, alpha, layered_cfg.laziness
                    )
                    gap_status = "double-precision resolved"
                else:
                    exact_gap = np.nan
                    gap_status = "rigorous Hardy interval; point gap below precision policy"
                radial_gap = layered_radial_gap(branching, alpha, layered_cfg.laziness)
                rayleigh_bound = layered_root_bottleneck_bound(
                    branching, alpha, layered_cfg.laziness
                )
                layered_rows.append(
                    {
                        "profile": profile_name,
                        "root_degree": root_degree,
                        "interior_motif": "-".join(str(value) for value in motif),
                        "cap": cap,
                        "case": case,
                        "growth_entropy": growth_entropy,
                        "alpha": alpha,
                        "alpha_minus_growth_entropy": offset,
                        "state_count": int(sum(int(value) for value in counts)),
                        "boundary_shell_count": int(counts[-1]),
                        "stationary_root_probability": float(stationary_shells[0]),
                        "stationary_boundary_probability": float(stationary_shells[-1]),
                        "full_gap_per_event": exact_gap,
                        "full_gap_status": gap_status,
                        "radial_gap_per_event": radial_gap,
                        "radial_to_full_timescale_ratio": radial_gap / exact_gap
                        if np.isfinite(exact_gap)
                        else np.nan,
                        "radial_to_full_ratio_lower_bound": radial_gap / hardy_upper,
                        "radial_to_full_ratio_upper_bound": radial_gap / hardy_lower,
                        "root_contrast_rayleigh_bound": rayleigh_bound,
                        "gap_to_rayleigh_bound": exact_gap / rayleigh_bound
                        if np.isfinite(exact_gap)
                        else np.nan,
                        "hardy_quantity": hardy,
                        "hardy_lower_gap_bound": hardy_lower,
                        "hardy_upper_gap_bound": hardy_upper,
                        "gap_to_hardy_lower": exact_gap / hardy_lower
                        if np.isfinite(exact_gap)
                        else np.nan,
                        "hardy_upper_to_gap": hardy_upper / exact_gap
                        if np.isfinite(exact_gap)
                        else np.nan,
                        "log_boundary_weight_relative_root": float(
                            np.log(float(counts[-1])) - alpha * cap
                        ),
                    }
                )
    layered = pd.DataFrame(layered_rows)

    # Non-periodic finite-M stress test.  These profiles are generated once
    # from a fixed seed and are not used to fit or select the theorem.  The
    # local empirical log-branching mean defines the three penalty offsets at
    # each cap; only the exact factor-four law, not an asymptotic exponent, is
    # tested on this ensemble.
    disordered_rng = np.random.default_rng(layered_cfg.disordered_seed)
    disordered_rows: list[dict[str, float | int | str]] = []
    maximum_disordered_cap = max(layered_cfg.disordered_caps)
    for profile_index in range(layered_cfg.disordered_profile_count):
        interior = disordered_rng.integers(
            layered_cfg.disordered_branch_min,
            layered_cfg.disordered_branch_max + 1,
            size=maximum_disordered_cap - 1,
        )
        full_profile = (6,) + tuple(int(value) for value in interior)
        for cap in layered_cfg.disordered_caps:
            branching = full_profile[:cap]
            growth_entropy = float(
                np.mean(np.log(np.asarray(branching[1:], dtype=float)))
            )
            profile_text = "-".join(str(value) for value in branching)
            for case, offset in (
                ("outward", -layered_cfg.alpha_offset),
                ("critical", 0.0),
                ("inward", layered_cfg.alpha_offset),
            ):
                alpha = growth_entropy + offset
                hardy, hardy_lower, hardy_upper = layered_hardy_bounds(
                    branching,
                    alpha,
                    layered_cfg.laziness,
                )
                exact_gap = (
                    layered_full_gap(branching, alpha, layered_cfg.laziness)
                    if hardy_upper >= 1.0e-13
                    else np.nan
                )
                disordered_rows.append(
                    {
                        "profile_id": profile_index,
                        "generation_seed": layered_cfg.disordered_seed,
                        "cap": cap,
                        "case": case,
                        "branching_profile": profile_text,
                        "growth_entropy": growth_entropy,
                        "alpha": alpha,
                        "alpha_minus_growth_entropy": offset,
                        "full_gap_per_event": exact_gap,
                        "full_gap_status": (
                            "double-precision resolved"
                            if np.isfinite(exact_gap)
                            else "rigorous Hardy interval; point gap below precision policy"
                        ),
                        "hardy_quantity": hardy,
                        "hardy_lower_gap_bound": hardy_lower,
                        "hardy_upper_gap_bound": hardy_upper,
                        "hardy_product": exact_gap * hardy
                        if np.isfinite(exact_gap)
                        else np.nan,
                    }
                )
    disordered = pd.DataFrame(disordered_rows)

    critical_slopes = []
    outward_slopes = []
    for _, group in layered.groupby("profile", sort=False):
        critical = group[(group["case"] == "critical") & (group["cap"] >= 16)]
        critical_slopes.append(
            linregress(np.log(critical["cap"]), np.log(critical["full_gap_per_event"])).slope
        )
        outward = group[
            (group["case"] == "outward")
            & (group["cap"] >= 16)
            & group["full_gap_per_event"].notna()
        ]
        outward_slopes.append(
            linregress(outward["cap"], np.log(outward["full_gap_per_event"])).slope
        )

    replicate_frames: list[pd.DataFrame] = []
    profile_lookup = {
        label: (root_degree, motif)
        for label, root_degree, motif in layered_cfg.profiles
    }
    for scenario_index, (profile_name, case) in enumerate(
        layered_cfg.monte_carlo_scenarios
    ):
        root_degree, motif = profile_lookup[profile_name]
        mc_profile = _periodic_branching(
            root_degree,
            motif,
            layered_cfg.monte_carlo_cap,
        )
        mc_entropy = float(np.mean(np.log(np.asarray(motif, dtype=float))))
        case_offset = {
            "outward": -layered_cfg.alpha_offset,
            "critical": 0.0,
            "inward": layered_cfg.alpha_offset,
        }[case]
        mc_alpha = mc_entropy + case_offset
        mc_gap = layered_full_gap(mc_profile, mc_alpha, layered_cfg.laziness)
        mc_events = np.unique(
            np.rint(
                np.linspace(
                    0.0,
                    layered_cfg.monte_carlo_scaled_time_max / mc_gap,
                    layered_cfg.monte_carlo_points,
                )
            ).astype(np.int64)
        )
        scenario = f"{profile_name} | {case}"
        for replicate_index, seed in enumerate(layered_cfg.monte_carlo_seeds):
            replicate = _simulate_layered_branch_memory(
                mc_profile,
                mc_alpha,
                mc_events,
                layered_cfg.monte_carlo_trajectories,
                seed,
                layered_cfg.laziness,
            )
            replicate.insert(0, "scenario_index", scenario_index)
            replicate.insert(1, "scenario", scenario)
            replicate.insert(2, "profile", profile_name)
            replicate.insert(3, "case", case)
            replicate.insert(4, "replicate", replicate_index)
            replicate["scaled_event"] = replicate["event"] * mc_gap
            replicate["full_gap_per_event"] = mc_gap
            replicate["cap"] = layered_cfg.monte_carlo_cap
            replicate["alpha"] = mc_alpha
            replicate_frames.append(replicate)
    monte_carlo_points = pd.concat(replicate_frames, ignore_index=True)
    aggregate_rows: list[dict[str, float | int | str]] = []
    for (scenario, event), group in monte_carlo_points.groupby(
        ["scenario", "event"], sort=False
    ):
        estimates = group["monte_carlo_memory"].to_numpy(dtype=float)
        standard_errors = group["standard_error"].to_numpy(dtype=float)
        estimate = float(np.mean(estimates))
        standard_error = float(
            np.sqrt(np.sum(standard_errors**2)) / len(standard_errors)
        )
        expectation = float(group["exact_memory"].iloc[0])
        aggregate_rows.append(
            {
                "scenario_index": int(group["scenario_index"].iloc[0]),
                "scenario": scenario,
                "profile": str(group["profile"].iloc[0]),
                "case": str(group["case"].iloc[0]),
                "event": int(event),
                "replicates": len(group),
                "trajectories_per_replicate": layered_cfg.monte_carlo_trajectories,
                "trajectories": len(group) * layered_cfg.monte_carlo_trajectories,
                "seeds": f"{min(layered_cfg.monte_carlo_seeds)}-{max(layered_cfg.monte_carlo_seeds)}",
                "exact_memory": expectation,
                "monte_carlo_memory": estimate,
                "standard_error": standard_error,
                "z_score": (
                    np.nan
                    if standard_error == 0.0
                    else (estimate - expectation) / standard_error
                ),
                "initialization": "largest-remainder allocation; exact-weight stratified estimator",
                "inference_scope": "independent seeds; pointwise aggregate, times share trajectories within seed",
                "scaled_event": float(group["scaled_event"].iloc[0]),
                "full_gap_per_event": float(group["full_gap_per_event"].iloc[0]),
                "cap": int(group["cap"].iloc[0]),
                "alpha": float(group["alpha"].iloc[0]),
            }
        )
    monte_carlo = pd.DataFrame(aggregate_rows)
    replicate_summary_rows: list[dict[str, float | int]] = []
    for (scenario, replicate_index, seed), group in monte_carlo_points.groupby(
        ["scenario", "replicate", "seed"], sort=False
    ):
        residual = (
            group["monte_carlo_memory"].to_numpy(dtype=float)
            - group["exact_memory"].to_numpy(dtype=float)
        )
        z_score = group["z_score"].to_numpy(dtype=float)
        replicate_summary_rows.append(
            {
                "scenario_index": int(group["scenario_index"].iloc[0]),
                "scenario": scenario,
                "profile": str(group["profile"].iloc[0]),
                "case": str(group["case"].iloc[0]),
                "replicate": int(replicate_index),
                "seed": int(seed),
                "trajectories": layered_cfg.monte_carlo_trajectories,
                "mean_signed_error": float(np.mean(residual)),
                "root_mean_square_error": float(np.sqrt(np.mean(residual**2))),
                "positive_residual_fraction": float(np.mean(residual[1:] > 0.0)),
                "max_abs_z": float(np.nanmax(np.abs(z_score))),
            }
        )
    monte_carlo_replicates = pd.DataFrame(replicate_summary_rows)
    global_rows: list[dict[str, float | int | bool | str]] = []
    for scenario, group in monte_carlo.groupby("scenario", sort=False):
        aggregate_residual = (
            group["monte_carlo_memory"].to_numpy(dtype=float)
            - group["exact_memory"].to_numpy(dtype=float)
        )
        aggregate_z = group["z_score"].to_numpy(dtype=float)
        nonzero_points = int(np.count_nonzero(np.isfinite(aggregate_z)))
        bonferroni_critical = float(
            norm.ppf(1.0 - 0.05 / (2.0 * nonzero_points))
        )
        replicate_group = monte_carlo_replicates[
            monte_carlo_replicates["scenario"] == scenario
        ]
        global_rows.append(
            {
                "scenario_index": int(group["scenario_index"].iloc[0]),
                "scenario": scenario,
                "profile": str(group["profile"].iloc[0]),
                "case": str(group["case"].iloc[0]),
                "independent_replicates": len(layered_cfg.monte_carlo_seeds),
                "trajectories_per_replicate": layered_cfg.monte_carlo_trajectories,
                "total_trajectories": (
                    len(layered_cfg.monte_carlo_seeds)
                    * layered_cfg.monte_carlo_trajectories
                ),
                "observation_times": len(group),
                "nonzero_variance_times": nonzero_points,
                "aggregate_mean_signed_error": float(np.mean(aggregate_residual)),
                "aggregate_root_mean_square_error": float(
                    np.sqrt(np.mean(aggregate_residual**2))
                ),
                "aggregate_max_abs_z": float(np.nanmax(np.abs(aggregate_z))),
                "bonferroni_normal_95_critical": bonferroni_critical,
                "aggregate_within_bonferroni_95": bool(
                    np.nanmax(np.abs(aggregate_z)) <= bonferroni_critical
                ),
                "largest_replicate_max_abs_z": float(
                    replicate_group["max_abs_z"].max()
                ),
                "replicate_mean_error_min": float(
                    replicate_group["mean_signed_error"].min()
                ),
                "replicate_mean_error_max": float(
                    replicate_group["mean_signed_error"].max()
                ),
            }
        )
    monte_carlo_global = pd.DataFrame(global_rows)

    braid_cfg = ANALYSIS.braid_group
    braid_shell_rows: list[dict[str, float | int | str]] = []
    braid_spectrum_rows: list[dict[str, float | int | str]] = []
    ball_cache: dict[tuple[int, str], object] = {}

    def entropy_reference(
        n_strands: int,
        generator_system: str,
        shell_counts: np.ndarray,
        cap: int,
    ) -> tuple[float, str]:
        if n_strands == 3 and generator_system == "artin":
            return log(2.0), "exact B3 Artin spherical growth rate"
        fit_levels = np.arange(max(2, cap - 3), cap + 1)
        entropy = float(
            linregress(fit_levels, np.log(shell_counts[fit_levels])).slope
        )
        return entropy, f"finite-size OLS, levels {fit_levels[0]}-{fit_levels[-1]}"

    def summarize_braid_condition(
        *,
        ball: object,
        n_strands: int,
        generator_system: str,
        boundary_rule: str,
        cap: int,
        case: str,
        offset: float,
        growth_entropy: float,
        entropy_method: str,
        local_count: int,
        eig_tolerance: float,
    ) -> dict[str, float | int | str]:
        started = time.perf_counter()
        summary = braid_spectral_summary(
            ball,  # type: ignore[arg-type]
            cap,
            growth_entropy + offset,
            braid_cfg.laziness,
            braid_cfg.eigenpairs,
            boundary_rule=boundary_rule,
            eig_tolerance=eig_tolerance,
        )
        solver_seconds = time.perf_counter() - started
        return {
            "group": f"B{n_strands}",
            "n_strands": n_strands,
            "generator_system": generator_system,
            "boundary_rule": boundary_rule,
            "generator_degree": len(ball.generators),  # type: ignore[attr-defined]
            "cap": cap,
            "state_count": local_count,
            "case": case,
            "growth_entropy_used": growth_entropy,
            "growth_entropy_method": entropy_method,
            "alpha": growth_entropy + offset,
            "alpha_minus_growth_entropy": offset,
            "full_gap_per_event": summary.full_gap,
            "shell_projected_gap_per_event": summary.shell_projected_gap,
            "shell_to_full_timescale_ratio": (
                summary.shell_projected_gap / summary.full_gap
            ),
            "second_eigenvalue": summary.second_eigenvalue,
            "second_to_third_eigengap": summary.second_to_third_eigengap,
            "slow_multiplicity_observed": summary.slow_multiplicity_observed,
            "slow_shell_fraction": summary.slow_shell_fraction,
            "slow_writhe_fraction": summary.slow_writhe_fraction,
            "slow_sweep_conductance": summary.slow_sweep_conductance,
            "detailed_balance_error": summary.detailed_balance_error,
            "eigen_residual_max": summary.eigen_residual_max,
            "eig_tolerance": eig_tolerance,
            "solver_seconds": solver_seconds,
            "matrix_nnz": summary.matrix_nnz,
            "matrix_storage_bytes": summary.matrix_storage_bytes,
            "stationary_root_probability": summary.stationary_root_probability,
            "stationary_boundary_probability": summary.stationary_boundary_probability,
        }

    for n_strands, caps in ((3, braid_cfg.b3_caps), (4, braid_cfg.b4_caps)):
        ball = enumerate_braid_ball(n_strands, max(caps), "artin")
        ball_cache[(n_strands, "artin")] = ball
        shell_counts = braid_shell_counts(ball)
        growth_entropy, entropy_method = entropy_reference(
            n_strands, "artin", shell_counts, max(caps)
        )
        cumulative = 0
        for depth, count in enumerate(shell_counts):
            cumulative += int(count)
            braid_shell_rows.append(
                {
                    "group": f"B{n_strands}",
                    "n_strands": n_strands,
                    "generator_system": "artin",
                    "depth": depth,
                    "shell_count": int(count),
                    "cumulative_state_count": cumulative,
                    "successive_shell_ratio": np.nan if depth == 0 else count / shell_counts[depth - 1],
                    "log_successive_shell_ratio": np.nan
                    if depth == 0
                    else float(np.log(count / shell_counts[depth - 1])),
                    "growth_entropy_used": growth_entropy,
                    "growth_entropy_method": entropy_method,
                }
            )
        for cap in caps:
            for case, offset in (
                ("outward", -braid_cfg.alpha_offset),
                ("critical / finite-size centred", 0.0),
                ("inward", braid_cfg.alpha_offset),
            ):
                alpha = growth_entropy + offset
                local_count = int(np.sum(shell_counts[: cap + 1]))
                braid_spectrum_rows.append(
                    summarize_braid_condition(
                        ball=ball,
                        n_strands=n_strands,
                        generator_system="artin",
                        boundary_rule="generator-reflecting",
                        cap=cap,
                        case=case,
                        offset=offset,
                        growth_entropy=growth_entropy,
                        entropy_method=entropy_method,
                        local_count=local_count,
                        eig_tolerance=braid_cfg.eig_tolerance,
                    )
                )
    braid_shells = pd.DataFrame(braid_shell_rows)
    braid_spectra = pd.DataFrame(braid_spectrum_rows)

    # Generator-set and boundary-rule robustness at a comparable state budget.
    robustness_shell_rows: list[dict[str, float | int | str]] = []
    robustness_rows: list[dict[str, float | int | str]] = []
    for n_strands, generator_system, cap in braid_cfg.robustness_balls:
        cache_key = (n_strands, generator_system)
        ball = ball_cache.get(cache_key)
        if ball is None or ball.cap < cap:  # type: ignore[attr-defined]
            ball = enumerate_braid_ball(n_strands, cap, generator_system)
            ball_cache[cache_key] = ball
        shell_counts = braid_shell_counts(ball, cap)  # type: ignore[arg-type]
        growth_entropy, entropy_method = entropy_reference(
            n_strands, generator_system, shell_counts, cap
        )
        cumulative = 0
        for depth, count in enumerate(shell_counts):
            cumulative += int(count)
            robustness_shell_rows.append(
                {
                    "group": f"B{n_strands}",
                    "n_strands": n_strands,
                    "generator_system": generator_system,
                    "cap": cap,
                    "depth": depth,
                    "shell_count": int(count),
                    "cumulative_state_count": cumulative,
                    "growth_entropy_used": growth_entropy,
                    "growth_entropy_method": entropy_method,
                }
            )
        for boundary_rule in braid_cfg.boundary_rules:
            for case, offset in (
                ("outward", -braid_cfg.alpha_offset),
                ("critical / finite-size centred", 0.0),
                ("inward", braid_cfg.alpha_offset),
            ):
                if generator_system == "artin" and boundary_rule == "generator-reflecting":
                    primary = braid_spectra[
                        (braid_spectra["group"] == f"B{n_strands}")
                        & (braid_spectra["cap"] == cap)
                        & (braid_spectra["case"] == case)
                    ].iloc[0]
                    robustness_rows.append(primary.to_dict())
                else:
                    robustness_rows.append(
                        summarize_braid_condition(
                            ball=ball,
                            n_strands=n_strands,
                            generator_system=generator_system,
                            boundary_rule=boundary_rule,
                            cap=cap,
                            case=case,
                            offset=offset,
                            growth_entropy=growth_entropy,
                            entropy_method=entropy_method,
                            local_count=int(np.sum(shell_counts)),
                            eig_tolerance=braid_cfg.eig_tolerance,
                        )
                    )
    braid_robustness_shells = pd.DataFrame(robustness_shell_rows)
    braid_robustness = pd.DataFrame(robustness_rows)

    # Solver tolerance sensitivity on the two largest moderate-cost Artin
    # conditions.  The cap-14 B3 solve is reserved for the primary spectrum so
    # that the sensitivity study remains reproducible on ordinary workstations.
    sensitivity_rows: list[dict[str, float | int | str]] = []
    for n_strands, cap in ((3, 12), (4, 8)):
        ball = ball_cache[(n_strands, "artin")]
        shell_counts = braid_shell_counts(ball, cap)  # type: ignore[arg-type]
        growth_entropy, entropy_method = entropy_reference(
            n_strands, "artin", shell_counts, cap
        )
        for tolerance in braid_cfg.tolerance_sweep:
            row = summarize_braid_condition(
                ball=ball,
                n_strands=n_strands,
                generator_system="artin",
                boundary_rule="generator-reflecting",
                cap=cap,
                case="outward",
                offset=-braid_cfg.alpha_offset,
                growth_entropy=growth_entropy,
                entropy_method=entropy_method,
                local_count=int(np.sum(shell_counts)),
                eig_tolerance=tolerance,
            )
            sensitivity_rows.append(row)
    braid_solver_sensitivity = pd.DataFrame(sensitivity_rows)
    strict_reference = braid_solver_sensitivity.groupby("group")[
        "full_gap_per_event"
    ].transform("last")
    braid_solver_sensitivity["relative_gap_difference_from_strict"] = np.abs(
        braid_solver_sensitivity["full_gap_per_event"] - strict_reference
    ) / strict_reference

    b3_key_audit = pd.DataFrame(
        [
            audit_b3_compact_key(8, "artin"),
            audit_b3_compact_key(7, "bkl"),
        ]
    )
    sector_validation = pd.DataFrame(
        layered_sector_spectrum((3, 2, 4), alpha=0.7, laziness=0.5)
    )

    disordered_resolved = disordered["hardy_product"].dropna()
    disordered_pass = bool(
        (disordered_resolved >= 0.25 - 5e-11).all()
        and (disordered_resolved <= 1.0 + 5e-11).all()
    )
    monte_carlo_pass = bool(
        monte_carlo_global["aggregate_within_bonferroni_95"].all()
    )
    robustness_pass = bool(
        (braid_robustness["shell_to_full_timescale_ratio"] > 1.0).all()
        and (braid_robustness["eigen_residual_max"] < 1.0e-8).all()
        and (braid_robustness["detailed_balance_error"] < 2.0e-12).all()
    )
    solver_pass = bool(
        (braid_solver_sensitivity["relative_gap_difference_from_strict"] < 2.0e-6).all()
        and (braid_solver_sensitivity["eigen_residual_max"] < 1.0e-8).all()
    )

    nc_evidence = pd.DataFrame(
        [
            {
                "claim": "Haar-Jacobi decomposition for level-dependent spherical trees",
                "status": "proved; explicit-spectrum validation",
                "evidence": "layered_tree.py; nc_layered_tree_scaling.csv; automated test",
                "scope": "finite spherically symmetric trees with symmetric edge proposal",
            },
            {
                "claim": "Three slow-mixing regimes survive bounded branching heterogeneity",
                "status": "proved under periodic uniformly elliptic coefficients; numerically verified",
                "evidence": "Hardy bounds; four periodic profiles through M=128; 32 fixed-seed disordered profiles",
                "scope": "periodic asymptotics plus exact finite-M disordered stress tests; not arbitrary cone-type graphs",
            },
            {
                "claim": "Stationary coarse complexity can hide branch memory",
                "status": "proved and independently sampled",
                "evidence": "exact quotient plus four scenarios, each with eight seeded 8,000-trajectory replicates",
                "scope": "spherical-tree Markov chains",
            },
            {
                "claim": "Braid relations need not remove non-radial slow modes",
                "status": "exact finite-state computational result",
                "evidence": "faithful B3/B4 enumeration; Artin/BKL generators; two reversible cap rules",
                "scope": "reported finite Cayley balls and Metropolis dynamics; no infinite-radius theorem",
            },
            {
                "claim": "The finite-ball conclusion is numerically solver-stable",
                "status": "tolerance and residual stress test",
                "evidence": "nc_braid_solver_sensitivity.csv; deterministic sparse/dense regression tests",
                "scope": "reported SciPy/ARPACK environment and tested tolerances",
            },
            {
                "claim": "Universal physical knot or filament memory",
                "status": "not claimed",
                "evidence": "no closure map or physical transition operator is used",
                "scope": "requires independent physical study",
            },
        ]
    )
    nc_gates = pd.DataFrame(
        [
            {
                "gate": "G1 exact general theorem",
                "status": "pass",
                "criterion": "assumptions, decomposition and Hardy bounds stated and proved",
            },
            {
                "gate": "G2 heterogeneous-profile robustness",
                "status": "pass" if disordered_pass else "fail",
                "criterion": "four periodic profiles plus 32 fixed-seed disordered profiles; all resolved Hardy products in [1/4,1]",
            },
            {
                "gate": "G3 independent stochastic validation",
                "status": "descriptive pass" if monte_carlo_pass else "review required",
                "criterion": "four pre-specified profile/regime scenarios, each with eight independent seeds; times correlated within seed",
            },
            {
                "gate": "G4 true braid-group quotient",
                "status": "pass" if robustness_pass else "fail",
                "criterion": "faithful keys; Artin/BKL generators; reflecting/induced-neighbour boundaries; reversible spectra",
            },
            {
                "gate": "G5 sparse-solver sensitivity",
                "status": "pass" if solver_pass else "fail",
                "criterion": "gap stability across three ARPACK tolerances with residual and matrix-footprint records",
            },
            {
                "gate": "G6 physical universality",
                "status": "out of scope",
                "criterion": "not required for the explicitly algebraic/theoretical claim",
            },
        ]
    )
    return {
        "nc_layered_tree_scaling": layered,
        "nc_disordered_tree_stress": disordered,
        "nc_monte_carlo_validation": monte_carlo,
        "nc_monte_carlo_replicate_points": monte_carlo_points,
        "nc_monte_carlo_replicates": monte_carlo_replicates,
        "nc_monte_carlo_global_summary": monte_carlo_global,
        "nc_braid_shells": braid_shells,
        "nc_braid_spectra": braid_spectra,
        "nc_braid_robustness_shells": braid_robustness_shells,
        "nc_braid_robustness": braid_robustness,
        "nc_braid_solver_sensitivity": braid_solver_sensitivity,
        "nc_b3_key_audit": b3_key_audit,
        "nc_sector_spectrum": sector_validation,
        "nc_evidence_ledger": nc_evidence,
        "nc_submission_gates": nc_gates,
        "nc_critical_gap_exponent_mean": float(np.mean(critical_slopes)),
        "nc_critical_gap_exponent_range_min": float(np.min(critical_slopes)),
        "nc_critical_gap_exponent_range_max": float(np.max(critical_slopes)),
        "nc_outward_log_gap_slope_mean": float(np.mean(outward_slopes)),
        "nc_monte_carlo_max_abs_z": float(np.nanmax(np.abs(monte_carlo["z_score"]))),
        "nc_disordered_hardy_product_min": float(disordered_resolved.min()),
        "nc_disordered_hardy_product_max": float(disordered_resolved.max()),
        "nc_braid_robustness_min_ratio": float(
            braid_robustness["shell_to_full_timescale_ratio"].min()
        ),
        "nc_solver_max_relative_gap_difference": float(
            braid_solver_sensitivity["relative_gap_difference_from_strict"].max()
        ),
    }


def generate_all_results() -> dict[str, pd.DataFrame | float]:
    """Generate only the evidence package used by the current NC manuscript."""

    _ensure_output_directories()
    results = build_nature_communications_results()

    for key, value in results.items():
        if isinstance(value, pd.DataFrame):
            _write_table(value, key)

    braid_spectra = results["nc_braid_spectra"]
    assert isinstance(braid_spectra, pd.DataFrame)
    braid_robustness = results["nc_braid_robustness"]
    assert isinstance(braid_robustness, pd.DataFrame)
    monte_carlo_global = results["nc_monte_carlo_global_summary"]
    assert isinstance(monte_carlo_global, pd.DataFrame)
    metrics = {
        "analysis_type": "exact theory, exact finite-state spectra and seeded computational experiments; no new physical experiment",
        "claim_scope": (
            "finite spherically symmetric trees and finite B3/B4 Cayley-ball walks; "
            "Artin/BKL generators and two reversible cap rules"
        ),
        "physical_experiment_required_for_current_claims": False,
        "monte_carlo_seed_usage": (
            "each pre-specified scenario uses explicit seeds "
            f"{min(ANALYSIS.layered_tree.monte_carlo_seeds)}-"
            f"{max(ANALYSIS.layered_tree.monte_carlo_seeds)}"
        ),
        "monte_carlo_scenarios": len(ANALYSIS.layered_tree.monte_carlo_scenarios),
        "monte_carlo_total_trajectories": int(
            monte_carlo_global["total_trajectories"].sum()
        ),
        "disordered_profile_seed": ANALYSIS.layered_tree.disordered_seed,
        "disordered_profile_count": ANALYSIS.layered_tree.disordered_profile_count,
        "nc_critical_gap_exponent_mean": float(results["nc_critical_gap_exponent_mean"]),
        "nc_critical_gap_exponent_range": [
            float(results["nc_critical_gap_exponent_range_min"]),
            float(results["nc_critical_gap_exponent_range_max"]),
        ],
        "nc_outward_log_gap_slope_mean": float(results["nc_outward_log_gap_slope_mean"]),
        "nc_monte_carlo_max_abs_z": float(results["nc_monte_carlo_max_abs_z"]),
        "nc_disordered_hardy_product_range": [
            float(results["nc_disordered_hardy_product_min"]),
            float(results["nc_disordered_hardy_product_max"]),
        ],
        "nc_braid_max_shell_to_full_timescale_ratio": float(
            braid_spectra["shell_to_full_timescale_ratio"].max()
        ),
        "nc_braid_robustness_min_shell_to_full_ratio": float(
            results["nc_braid_robustness_min_ratio"]
        ),
        "nc_braid_robustness_max_shell_to_full_ratio": float(
            braid_robustness["shell_to_full_timescale_ratio"].max()
        ),
        "nc_braid_min_slow_shell_fraction": float(
            braid_spectra["slow_shell_fraction"].min()
        ),
        "nc_solver_max_relative_gap_difference": float(
            results["nc_solver_max_relative_gap_difference"]
        ),
        "nc_braid_max_eigen_residual": float(
            max(
                braid_spectra["eigen_residual_max"].max(),
                braid_robustness["eigen_residual_max"].max(),
            )
        ),
        "nc_braid_max_detailed_balance_error": float(
            max(
                braid_spectra["detailed_balance_error"].max(),
                braid_robustness["detailed_balance_error"].max(),
            )
        ),
    }
    (PATHS.tables / "summary_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return results


def generate_legacy_results() -> dict[str, pd.DataFrame | float]:
    """Generate historical analyses into ``archive/legacy_tables`` only."""

    archive = PATHS.root / "archive" / "legacy_tables"
    archive.mkdir(parents=True, exist_ok=True)
    results: dict[str, pd.DataFrame | float] = {}
    results.update(build_word_results())
    results.update(build_full_tree_results())
    results.update(build_knot_results())
    results.update(build_raymer_results())
    results["chirality"] = build_chirality_results()
    for key, value in results.items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(
                archive / f"{key}.csv",
                index=False,
                float_format="%.12g",
            )
    return results
