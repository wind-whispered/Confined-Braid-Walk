"""Compare current evidence against frozen reference tables and scientific bounds."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ROWS = {
    "nc_layered_tree_scaling": 120, "nc_disordered_tree_stress": 384,
    "nc_monte_carlo_validation": 100, "nc_monte_carlo_replicate_points": 800,
    "nc_monte_carlo_replicates": 32, "nc_monte_carlo_global_summary": 4,
    "nc_braid_shells": 24, "nc_braid_spectra": 36,
    "nc_braid_robustness_shells": 41, "nc_braid_robustness": 24,
    "nc_braid_solver_sensitivity": 6, "nc_b3_key_audit": 2, "nc_sector_spectrum": 10,
}
VARIABLE_COLUMNS = {"solver_seconds", "matrix_storage_bytes", "relative_gap_difference_from_strict",
                    "eigen_residual_max", "detailed_balance_error", "slow_sweep_conductance"}


def verify(reference_redraw: bool = False) -> dict:
    errors = []
    comparisons = []
    tables = ROOT / "results" / "tables"
    frames = {}
    # Numerical comparisons allow platform rounding. Timings, conductance-cut
    # choices and residuals are not required to match an old machine's digits.
    for stem, expected in EXPECTED_ROWS.items():
        path = tables / f"{stem}.csv"
        if not path.is_file():
            errors.append(f"Missing {path.name}")
            continue
        current = pd.read_csv(path)
        reference = pd.read_csv(ROOT / "reference_data" / "tables" / path.name)
        frames[stem] = current
        if len(current) != expected or list(current.columns) != list(reference.columns):
            errors.append(f"{path.name}: row count or schema differs")
            continue
        failed_columns = []
        for name in reference.columns:
            if name in VARIABLE_COLUMNS:
                continue
            actual, target = current[name], reference[name]
            if pd.api.types.is_numeric_dtype(target) and not pd.api.types.is_bool_dtype(target):
                # Preserve arbitrary-precision integer state counts as strings;
                # pandas reads the >64-bit tree counts as object columns below.
                x, y = actual.to_numpy(dtype=float), target.to_numpy(dtype=float)
                if name in {"slow_shell_fraction", "slow_writhe_fraction"}:
                    x = np.where(x < 1e-16, 0., x)
                    y = np.where(y < 1e-16, 0., y)
                good = np.allclose(x, y, rtol=5e-4, atol=2e-12, equal_nan=True)
            else:
                good = actual.fillna("").astype(str).equals(target.fillna("").astype(str))
            if not good:
                failed_columns.append(name)
        if failed_columns:
            errors.append(f"{path.name}: differing columns {failed_columns}")
        comparisons.append({"file": path.name, "rows": len(current), "failed_columns": failed_columns})

    def require(condition, message):
        if not condition:
            errors.append(message)

    if len(frames) == len(EXPECTED_ROWS):
        for name in ("nc_layered_tree_scaling", "nc_disordered_tree_stress"):
            g = frames[name]
            product = (g.hardy_quantity * g.full_gap_per_event).dropna()
            require(bool(product.between(.25 - 1e-6, 1 + 1e-6).all()), name + ": Hardy inequality violated")
            missing = g.full_gap_per_event.isna()
            require(bool((g.loc[missing, "hardy_upper_gap_bound"] < 1e-13).all()), name + ": point-gap precision policy violated")
        require(frames["nc_layered_tree_scaling"].full_gap_per_event.isna().sum() == 12, "Expected 12 interval-only periodic points")
        require(frames["nc_disordered_tree_stress"].full_gap_per_event.isna().sum() == 64, "Expected 64 interval-only disordered points")
        mc = frames["nc_monte_carlo_global_summary"]
        require(int(mc.total_trajectories.sum()) == 256000, "Incorrect Monte Carlo trajectory total")
        require(bool((mc.aggregate_max_abs_z < mc.bonferroni_normal_95_critical).all()), "Monte Carlo descriptive diagnostic exceeds threshold")
        require(bool((frames["nc_b3_key_audit"].status == "pass").all()), "B3 equality-key audit failed")
        require(frames["nc_braid_robustness"].shell_to_full_timescale_ratio.min() > 2.05, "Robustness minimum <= 2.05")
        for name in ("nc_braid_spectra", "nc_braid_robustness", "nc_braid_solver_sensitivity"):
            g = frames[name]
            require(g.detailed_balance_error.max() < 1e-12, name + ": detailed-balance error")
            require(g.eigen_residual_max.max() < 1e-7, name + ": excessive eigen-residual")
            require(bool((g.shell_projected_gap_per_event >= g.full_gap_per_event - 1e-12).all()), name + ": projection ordering violated")
        require(frames["nc_braid_solver_sensitivity"].relative_gap_difference_from_strict.max() < 1e-6,
                "Sparse-solver tolerance sweep is unstable")
        primary = frames["nc_braid_spectra"]
        for group, cap, count, ratio in [("B3", 14, 188217, 247.2757), ("B4", 8, 50581, 24.4776)]:
            g = primary[(primary.group == group) & (primary.cap == cap) & (primary.case == "outward")].iloc[0]
            require(int(g.state_count) == count, group + ": state count differs")
            require(bool(np.isclose(g.shell_to_full_timescale_ratio, ratio, rtol=5e-4)), group + ": manuscript gap ratio differs")
        max_ratios = {group: float(primary[(primary.group == group) & (primary.case == "outward")].sort_values("cap").iloc[-1].shell_to_full_timescale_ratio)
                      for group in ("B3", "B4")}
    else:
        max_ratios = {}
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass" if not errors else "fail",
        "reference_redraw": reference_redraw,
        "scope": "reference-data consistency" if reference_redraw else "current results versus reference and scientific bounds",
        "comparison_rtol": 5e-4, "comparison_atol": 2e-12,
        "variable_columns_excluded_from_reference_matching": sorted(VARIABLE_COLUMNS),
        "null_visibility_reporting_threshold": 1e-16,
        "table_comparisons": comparisons, "largest_outward_gap_ratios": max_ratios, "errors": errors,
    }
    output = ROOT / "audits" / "result_verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Verification: {report['status']}; {len(comparisons)} tables; {max_ratios}")
    for error in errors:
        print("FAIL:", error)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-redraw", action="store_true")
    args = parser.parse_args()
    result = verify(args.reference_redraw)
    raise SystemExit(0 if result["status"] == "pass" else 1)
