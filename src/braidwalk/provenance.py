"""Machine-readable provenance and stale-output audits for the pipeline."""

from __future__ import annotations

from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import io
import json
from pathlib import Path
import platform
import re
import sys
from typing import Iterable

import matplotlib
from matplotlib import font_manager
import numpy as np

from configs.analysis_config import ANALYSIS, PATHS, STYLE


DOCUMENTS = ("README.md",)
PACKAGE_NAMES = (
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "pillow",
)
MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(paths: Iterable[Path]) -> dict[str, dict[str, int | str]]:
    records: dict[str, dict[str, int | str]] = {}
    for path in sorted({item.resolve() for item in paths}):
        if not path.is_file():
            continue
        relative = path.relative_to(PATHS.root.resolve()).as_posix()
        records[relative] = {"sha256": _sha256(path), "bytes": path.stat().st_size}
    return records


def _source_and_input_paths() -> list[Path]:
    paths: list[Path] = []
    for directory in ("configs", "src", "scripts", "data", "reference_data"):
        paths.extend(
            path
            for path in (PATHS.root / directory).rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and path.suffix != ".pyc"
            and path.name != "run_legacy.py"
        )
    for relative in (
        *DOCUMENTS,
        "environment.yml",
        "pyproject.toml",
        ".gitignore",
        ".gitattributes",
        "LICENSE",
        "CITATION.cff",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "CHANGELOG.md",
        "make_figures.py",
        "reproduce.py",
        "requirements.txt",
    ):
        paths.append(PATHS.root / relative)
    return paths


def _output_paths() -> list[Path]:
    paths = [
        path
        for path in PATHS.tables.glob("*")
        if path.is_file()
        and path.name not in {"provenance_manifest.json", "nc_submission_gates.csv"}
    ]
    for directory in (PATHS.figure_pdf, PATHS.figure_png):
        paths.extend(path for path in directory.glob("*") if path.is_file())
    return paths


def _audit_document_links() -> dict[str, object]:
    checked: list[dict[str, str]] = []
    missing: list[dict[str, str]] = []
    root = PATHS.root.resolve()
    pending_outputs = {(PATHS.tables / "provenance_manifest.json").resolve()}
    for relative_document in DOCUMENTS:
        document = root / relative_document
        text = document.read_text(encoding="utf-8")
        for raw_target in MARKDOWN_LINK.findall(text):
            target = raw_target.strip().strip("<>").split()[0]
            if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            target = target.split("#", 1)[0]
            resolved = (document.parent / target).resolve()
            status = {"document": relative_document, "target": target}
            checked.append(status)
            if (
                resolved not in pending_outputs
                and (not resolved.exists() or (root not in resolved.parents and resolved != root))
            ):
                missing.append(status)
    return {"checked_local_links": checked, "missing_local_links": missing}


def _audit_figure_outputs() -> dict[str, object]:
    manifest_path = PATHS.tables / "figure_manifest.csv"
    expected: set[str] = set()
    if manifest_path.is_file():
        import csv

        with manifest_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                expected.add(Path(row["pdf_path"]).as_posix())
                expected.add(Path(row["png_path"]).as_posix())
    actual = {
        path.relative_to(PATHS.root).as_posix()
        for directory in (PATHS.figure_pdf, PATHS.figure_png)
        for path in directory.glob("*")
        if path.is_file()
    }
    return {
        "expected_figure_files": sorted(expected),
        "missing_figure_files": sorted(expected - actual),
        "unexpected_figure_files": sorted(actual - expected),
    }


def write_provenance_manifest(
    *, figures_regenerated: bool, numerical_tables_recomputed: bool = True
) -> dict[str, object]:
    """Write source, environment and output provenance; fail on broken local links."""

    # The font matters only for rendering. A table-only run on a machine
    # without the font still gets a provenance record.
    try:
        font_path: Path | None = Path(
            font_manager.findfont(
                font_manager.FontProperties(family=STYLE.font_family),
                fallback_to_default=False,
            )
        ).resolve()
    except ValueError:
        if figures_regenerated:
            raise
        font_path = None
    font_family = (
        font_manager.FontProperties(fname=font_path).get_name() if font_path else "not installed"
    )
    if font_path and font_family.casefold() != STYLE.font_family.casefold():
        raise RuntimeError(f"Arial audit resolved an unexpected font family: {font_family}")

    numpy_configuration = io.StringIO()
    with redirect_stdout(numpy_configuration):
        np.show_config()

    packages = {}
    for package in PACKAGE_NAMES:
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = "not installed"

    link_audit = _audit_document_links()
    figure_audit = _audit_figure_outputs()
    if link_audit["missing_local_links"]:
        raise RuntimeError(f"Broken local Markdown links: {link_audit['missing_local_links']}")
    if figure_audit["missing_figure_files"] or figure_audit["unexpected_figure_files"]:
        raise RuntimeError(f"Stale or missing figure outputs: {figure_audit}")

    payload: dict[str, object] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reproduction_command": "python scripts/run_all.py" + (
            " --figures-only" if not numerical_tables_recomputed else
            " --skip-figures" if not figures_regenerated else ""
        ),
        "numerical_tables_recomputed_in_this_run": numerical_tables_recomputed,
        "figures_regenerated_in_this_run": figures_regenerated,
        "analysis_randomness": (
            "exact calculations, one fixed-seed disordered-profile stress test, "
            "and four explicitly seeded Monte Carlo validation scenarios"
        ),
        "reserved_seed": ANALYSIS.seed,
        "disordered_profile_seed": ANALYSIS.layered_tree.disordered_seed,
        "disordered_profile_count": ANALYSIS.layered_tree.disordered_profile_count,
        "monte_carlo_seed": ANALYSIS.layered_tree.monte_carlo_seed,
        "monte_carlo_seeds": list(ANALYSIS.layered_tree.monte_carlo_seeds),
        "monte_carlo_scenarios": [
            {"profile": profile, "case": case}
            for profile, case in ANALYSIS.layered_tree.monte_carlo_scenarios
        ],
        "monte_carlo_trajectories": ANALYSIS.layered_tree.monte_carlo_trajectories,
        "monte_carlo_total_trajectories": (
            ANALYSIS.layered_tree.monte_carlo_trajectories
            * len(ANALYSIS.layered_tree.monte_carlo_seeds)
            * len(ANALYSIS.layered_tree.monte_carlo_scenarios)
        ),
        "environment": {
            "python_version": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "packages": packages,
            "matplotlib_backend": matplotlib.get_backend(),
            "numpy_configuration": numpy_configuration.getvalue(),
            "font": {
                "requested_family": STYLE.font_family,
                "resolved_family": font_family,
                "resolved_file": font_path.name if font_path else None,
                "sha256": _sha256(font_path) if font_path else None,
            },
        },
        "source_and_input_hashes": _record(_source_and_input_paths()),
        "output_hashes": _record(_output_paths()),
        "document_link_audit": link_audit,
        "figure_output_audit": figure_audit,
    }
    output_path = PATHS.tables / "provenance_manifest.json"
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
