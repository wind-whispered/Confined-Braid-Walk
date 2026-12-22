"""Regenerate the numerical tables and figures."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from braidwalk.analysis import generate_all_results  # noqa: E402
from braidwalk.provenance import write_provenance_manifest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-figures", action="store_true", help="write numerical tables only")
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="render from existing tables without recomputing spectra",
    )
    args = parser.parse_args()

    if args.skip_figures and args.figures_only:
        parser.error("--skip-figures and --figures-only are mutually exclusive")

    if args.figures_only:
        from braidwalk.nc_figures import load_figure_results

        results = load_figure_results()
        print("Loaded the current tables from results/tables.")
    else:
        results = generate_all_results()
        print("Numerical tables written to results/tables.")
    if not args.skip_figures:
        # Import lazily so a table-only run does not require a graphics backend.
        from braidwalk.nc_figures import generate_all_figures

        manifest = generate_all_figures(results)
        print(f"Rendered {len(manifest)} figures as PDF and 600-dpi PNG.")
        print(manifest[["figure", "width_mm", "png_pixel_width", "png_dpi_x"]].to_string(index=False))
    provenance = write_provenance_manifest(
        figures_regenerated=not args.skip_figures,
        numerical_tables_recomputed=not args.figures_only,
    )
    print(
        "Provenance manifest written with "
        f"{len(provenance['source_and_input_hashes'])} source/input hashes and "
        f"{len(provenance['output_hashes'])} output hashes."
    )


if __name__ == "__main__":
    main()
