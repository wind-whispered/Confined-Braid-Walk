"""Entry point: full calculation, reference-data plotting, or verification."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(*args: str) -> None:
    subprocess.run([sys.executable, "-u", *args], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("full", "figures", "verify"), default="full")
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    # Avoid severe BLAS oversubscription for these sparse, sequential solves.
    # An explicitly configured user value is retained.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    if args.mode == "full":
        print("Recomputing all tree, Monte Carlo and braid-group evidence from source.", flush=True)
        run("scripts/run_all.py")
        run("scripts/verify_results.py")
    elif args.mode == "figures":
        print("Redrawing from the bundled reference tables; no new simulations.", flush=True)
        tables = ROOT / "results" / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        # Never mix selected reference files with a previous numerical run.
        for path in (ROOT / "reference_data" / "tables").iterdir():
            shutil.copy2(path, tables / path.name)
        run("scripts/run_all.py", "--figures-only")
        run("scripts/verify_results.py", "--reference-redraw")
    else:
        run("scripts/verify_results.py")


if __name__ == "__main__":
    main()
