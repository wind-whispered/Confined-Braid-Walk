"""Adapter for the current vector-first publication figure suite.

The canonical renderer lives in ``make_figures.py`` so the submitted plotting
code is a single inspectable file. This module preserves the public
``run_all.py`` API, maps its short output names to the manuscript filenames,
and writes the machine-readable figure manifest used by the provenance manifest.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import pandas as pd
from PIL import Image

from configs.analysis_config import PATHS


# short name: (manuscript stem, width mm, height mm)
FIGURE_SPECS: dict[str, tuple[str, float, float]] = {
    "Fig1": ("Fig1_hidden_memory_mechanism", 183.0, 50.0),
    "Fig2": ("Fig2_heterogeneous_trees_and_braid_balls", 183.0, 100.0),
    "SuppFig1": ("FigS1_sector_decomposition", 135.0, 62.0),
    "SuppFig2": ("FigS2_hardy_bounds", 88.0, 62.0),
    "SuppFig3": ("FigS3_monte_carlo_validation", 135.0, 108.0),
    "SuppFig4": ("FigS4_braid_ball_enumeration", 180.0, 60.0),
    "SuppFig5": ("FigS5_braid_boundary_bottleneck", 135.0, 60.0),
    "SuppFig6": ("FigS6_braid_robustness", 135.0, 62.0),
    "SuppFig7": ("FigS7_solver_tolerance", 135.0, 60.0),
    "SuppFig8": ("FigS8_entropy_geometry", 180.0, 128.0),
    "SuppFig9": ("FigS9_exact_hidden_memory", 180.0, 118.0),
    "SuppFig10": ("FigS10_layered_tree_universality", 180.0, 122.0),
    "SuppFig11": ("FigS11_braid_group_spectra", 180.0, 118.0),
}


def load_figure_results() -> dict[str, pd.DataFrame]:
    """Validate the archived inputs needed by a figures-only run."""

    required = (
        PATHS.tables / "nc_monte_carlo_validation.csv",
        PATHS.tables / "nc_monte_carlo_global_summary.csv",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing figure source tables; run scripts/run_all.py "
            f"--skip-figures first: {missing}"
        )
    return {}


def _manifest_row(
    stem: str,
    width_mm: float,
    height_mm: float,
    pdf_path: Path,
    png_path: Path,
) -> dict[str, Any]:
    with Image.open(png_path) as image:
        dpi_x, dpi_y = image.info.get("dpi", (600.0, 600.0))
        pixel_width, pixel_height = image.size
    return {
        "figure": stem,
        "width_mm": width_mm,
        "height_mm": height_mm,
        "requested_dpi": 600,
        "png_pixel_width": pixel_width,
        "png_pixel_height": pixel_height,
        "png_dpi_x": float(dpi_x),
        "png_dpi_y": float(dpi_y),
        "pdf_bytes": pdf_path.stat().st_size,
        "png_bytes": png_path.stat().st_size,
        "pdf_path": str(pdf_path.relative_to(PATHS.root)),
        "png_path": str(png_path.relative_to(PATHS.root)),
    }


def generate_all_figures(_results: dict[str, Any]) -> pd.DataFrame:
    """Render and install the 13 current PDF/PNG figures."""

    renderer = PATHS.root / "make_figures.py"
    if not renderer.is_file():
        raise FileNotFoundError(f"Missing canonical renderer: {renderer}")

    PATHS.figure_pdf.mkdir(parents=True, exist_ok=True)
    PATHS.figure_png.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="confined_braid_figures_") as temp:
        staging = Path(temp)
        subprocess.run(
            [
                sys.executable,
                str(renderer),
                "--level",
                "paper",
                "--outdir",
                str(staging),
            ],
            cwd=PATHS.root,
            check=True,
        )

        rows: list[dict[str, Any]] = []
        expected_pdf: set[Path] = set()
        expected_png: set[Path] = set()
        for short, (stem, width_mm, height_mm) in FIGURE_SPECS.items():
            source_pdf = staging / f"{short}.pdf"
            source_png = staging / f"{short}.png"
            if not source_pdf.is_file() or not source_png.is_file():
                raise RuntimeError(f"Renderer did not create {short}.pdf/.png")
            target_pdf = PATHS.figure_pdf / f"{stem}.pdf"
            target_png = PATHS.figure_png / f"{stem}.png"
            shutil.copy2(source_pdf, target_pdf)
            shutil.copy2(source_png, target_png)
            expected_pdf.add(target_pdf.resolve())
            expected_png.add(target_png.resolve())
            rows.append(
                _manifest_row(
                    stem, width_mm, height_mm, target_pdf, target_png
                )
            )

    for directory, suffix, expected in (
        (PATHS.figure_pdf, ".pdf", expected_pdf),
        (PATHS.figure_png, ".png", expected_png),
    ):
        for path in directory.glob(f"*{suffix}"):
            if path.resolve() not in expected:
                path.unlink()

    manifest = pd.DataFrame(rows)
    manifest.to_csv(
        PATHS.tables / "figure_manifest.csv", index=False, float_format="%.8g"
    )
    return manifest
