"""Learning experiments of Results sections R3 and R4: run them and write their tables.

    python run_learned_memory.py chains      exact quantities of the tree chains (no training)
    python run_learned_memory.py context     error on the root branch against context length (R3)
    python run_learned_memory.py training    recurrent learners trained on segments of different lengths (R3)
    python run_learned_memory.py budget      the shortest segments again with four times the observations (R3)
    python run_learned_memory.py objective   progress-only against joint objective: loss, probe, timescale (R4)
    python run_learned_memory.py dimension   memory that carries d numbers, under the two objectives (R4)
    python run_learned_memory.py braid       representations of braid-ball elements (R4)
    python run_learned_memory.py all

Typical use on a machine with a GPU:

    python run_learned_memory.py all --scale tiny --out check_tiny          # a minute: does everything run here?
    python run_learned_memory.py all --scale full --seeds 0 1 2 3 4 --out learning_full

Tables are written to ``--out`` (default ``reference_data/learning``) as ``l2_*.csv``, and everything printed is
also appended to ``run_log.txt`` in that folder, so the same command line works in any shell without redirection;
``make_figures.py`` draws Figs 3 and 4 from the tables.  A run that is stopped can be started again with the same command: finished pieces are
skipped.  Use one ``--out`` folder per process; to use several GPUs, give each seed its own folder
(``--seeds 0 --out learning_full/seed0`` and so on) and keep all the folders.  Every finished piece prints one
line with its training time, and every command prints its total, so the first seed shows how long the rest
will take.

Scales: ``tiny`` only checks that every command runs (results meaningless); ``small`` fits a CPU (trees of depth
3 to 8, the Transformer on depths 3 to 6); ``full`` is meant for a GPU (depths 4, 6, 8, 10; contexts up to 8,192
for the recurrent learners and 4,096 for the Transformer).  If the GPU runs out of memory in the Transformer
runs, lower ``--transformer-cap`` (for example to 2048).

The three kinds of learner: a causal Transformer whose context is the memory; a GRU or LSTM that carries its
whole state; and a fixed-dimensional memory (``bottleneck``) whose update has width 64 and carries only ``d``
numbers from one step to the next.  Braid-ball elements are presented to an encoder as one geodesic word each.

Training budget.  A learner that has not yet reached the exact curve (context experiment) or has not acquired the
branch (joint objective) is trained anew with four times the observations (``full``: once; ``small``: at most
twice); the column ``train_observations`` records what each row used.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import traceback
from pathlib import Path

# On Windows a NumPy built on Intel MKL (the Anaconda one) and PyTorch each bring a copy of Intel's OpenMP runtime,
# and the program stops with "OMP: Error #15" when the second copy starts.  Asking NumPy's MKL for its sequential
# layer keeps that second copy from starting; it must be set before NumPy is imported and changes no result.
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
if "--allow-duplicate-openmp" in sys.argv:      # last resort, Intel's own workaround; recorded in the log
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src")]
from braidwalk import learned_memory as lm  # noqa: E402

SCALES = {
    "tiny": dict(depths=(3,), transformer_depths=(3,), objective_depths=(3,), context_cap=64, transformer_cap=64, segment_cap=64,
                 recurrent_tokens=2e5, transformer_tokens=2e5, tokens_per_step=8192, transformer_tokens_per_step=8192,
                 transformer_eval_tokens=131072, sequences=256, streams=16, stream_length=1024, braid_steps=50,
                 braid_balls=((3, 4), (4, 3)), attempts=1, sweep_chains=(("outward", 4), ("outward", 6)),
                 training_lengths=(4, 8, 16, 32, 64, 128, 256, 512), dimension_chains=(("outward", 4),), dimension_cap=64,
                 dimensions=(1, 2, 4, 8, 16, 64)),
    "small": dict(depths=(3, 4, 5, 6, 7, 8), transformer_depths=(3, 4, 5, 6), objective_depths=(3, 4, 5, 6), context_cap=2048,
                  transformer_cap=512, segment_cap=512, recurrent_tokens=4e6, transformer_tokens=6e6, tokens_per_step=8192,
                  transformer_tokens_per_step=8192, transformer_eval_tokens=131072, sequences=4096, streams=64,
                  stream_length=8192, braid_steps=3000, braid_balls=((3, 6), (3, 8), (3, 10), (4, 4), (4, 5), (4, 6)), attempts=3,
                  sweep_chains=(("outward", 4), ("outward", 6)), training_lengths=(4, 8, 16, 32, 64, 128, 256, 512),
                  dimension_chains=(("outward", 4),), dimension_cap=512, dimensions=(1, 2, 4, 8, 16, 64)),
    "full": dict(depths=(4, 6, 8, 10), transformer_depths=(4, 6, 8, 10), objective_depths=(4, 6, 8, 10), context_cap=8192,
                 transformer_cap=4096, segment_cap=2048, recurrent_tokens=3.2e7, transformer_tokens=6.4e7, tokens_per_step=32768,
                 transformer_tokens_per_step=16384, transformer_eval_tokens=32768, sequences=8192, streams=128,
                 stream_length=32768, braid_steps=10000,
                 braid_balls=((3, 6), (3, 8), (3, 10), (3, 12), (4, 4), (4, 5), (4, 6), (4, 7)), attempts=2,
                 sweep_chains=(("outward", 4), ("outward", 6), ("outward", 8)),
                 training_lengths=(4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048),
                 dimension_chains=(("outward", 4), ("outward", 6)), dimension_cap=256, dimensions=(1, 2, 4, 8, 16, 64)),
}
REGIMES = ("outward", "balanced", "inward")
SPAN_ERRORS = (0.2, 0.1, 0.05)
RUN_KEY = ("experiment", "chain", "model", "objective", "train_length", "hidden", "seed")
NOT_REACHED = 0.05    # a learner further than this from the exact curve, or erring more often than this, is retrained


def context_length(chain: lm.TreeChain, cap: int) -> int:
    """Longest context used for a chain: the power of two at or above 2.5 relaxation times, at most ``cap``."""
    return int(min(cap, 2 ** math.ceil(math.log2(2.5 * chain.relaxation_time))))


def describe(chain: lm.TreeChain) -> dict:
    return {"chain": chain.name, "regime": chain.regime, "depth": chain.depth, "alpha": chain.alpha,
            "relaxation_time": chain.relaxation_time, "radial_relaxation_time": chain.radial_relaxation_time}


def _matching(table: pd.DataFrame, key: dict) -> np.ndarray:
    mask = np.ones(len(table), dtype=bool)
    for column, value in key.items():
        mask &= (table[column] == value).to_numpy() if column in table else False
    return mask


def append(out: Path, name: str, rows: list[dict], key: dict | None = None) -> None:
    """Add rows to a table.  With ``key``, rows of the same run that are already there are replaced, so that a
    run which was interrupted and started again is not counted twice."""
    path, frame = out / name, pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        if key:
            old = old[~_matching(old, key)]
        frame = pd.concat([old, frame], ignore_index=True)
    frame.to_csv(path, index=False)


def discard_earlier_dimension_runs(out: Path) -> None:
    """Runs of the fixed-dimensional memory made before its carried vector was bounded are run again."""
    path = out / "l2_stream.csv"
    if not path.exists():
        return
    table = pd.read_csv(path)
    stale = (table.experiment == "dimension") & (table["memory_finite"].isna() if "memory_finite" in table else True)
    if stale.any():
        table[~stale].to_csv(path, index=False)
        print(f"   {int(stale.sum())} runs of the fixed-dimensional memory from an earlier version are run again", flush=True)


def finished(out: Path, name: str, key: dict) -> bool:
    path = out / name
    return path.exists() and bool(_matching(pd.read_csv(path), key).any())


def run_key(experiment: str, chain, model: str, objective: str, length: int, hidden: int, seed: int) -> dict:
    return dict(zip(RUN_KEY, (experiment, chain.name, model, objective, length, hidden, seed)))


def chains(setup: dict, only: list[str] | None, depths: str = "depths") -> list[lm.TreeChain]:
    found = [lm.TreeChain(depth, regime) for regime in REGIMES for depth in setup[depths]]
    return [chain for chain in found if not only or chain.name in only]


def budgets(setup: dict, tokens: float) -> list[float]:
    return [tokens * 4 ** attempt for attempt in range(setup["attempts"])]


def build(kind: str, chain, length: int, args, hidden: int = 64):
    """A new learner whose initial weights depend only on the seed, not on what was run before."""
    torch.manual_seed(args.seed)
    return lm.build(kind, chain, length, hidden=hidden).to(args.device)


def train(model, chain, setup, args, *, length: int, objective: str, tokens: float, transformer: bool = False) -> dict:
    return lm.train(model, chain, length=length, objective=objective, tokens=tokens, seed=args.seed,
                    tokens_per_step=setup["transformer_tokens_per_step" if transformer else "tokens_per_step"],
                    rate=2e-3 if transformer else 3e-3)


def stream_totals(model, chain, setup, args) -> dict:
    stream = lm.run_stream(model, chain, streams=setup["streams"], length=setup["stream_length"], seed=args.seed + 2)
    return lm.summarise_stream(stream, chain, burn=int(min(4 * chain.relaxation_time, setup["stream_length"] // 2))).totals


def evaluate_stream(model, chain, setup, key: dict, extra: dict, out: Path, probe: bool) -> dict:
    stream = lm.run_stream(model, chain, streams=setup["streams"], length=setup["stream_length"], keep_memory=probe,
                           seed=key["seed"] + 2)
    burn = int(min(4 * chain.relaxation_time, setup["stream_length"] // 2))
    lag = max(1, round(chain.radial_relaxation_time))
    summary = lm.summarise_stream(stream, chain, burn=burn, timescale_lag=lag if probe else None, probe=probe)
    if probe and not summary.totals.get("memory_finite", True):
        print(f"   {key['chain']} {key['objective']} hidden={key['hidden']}: the memory does not stay finite along the"
              " stream; no probe or timescale is reported for this run", flush=True)
    for name in ("probe_accuracy", "predictive_timescale") if probe else ():
        summary.totals.setdefault(name, float("nan"))
    append(out, "l2_stream_by_lag.csv", [{**key, **extra, **row} for row in summary.rows], key)
    append(out, "l2_stream.csv", [{**key, **extra, **summary.totals}], key)     # written last: marks the run as finished
    return summary.totals


# ---- R3 ---------------------------------------------------------------------------------------------------------
def run_chains(setup, out, args):
    """Exact quantities only: no learner is trained here."""
    if (out / "l2_example_stream.csv").exists():
        return
    rows, curves = [], []
    for chain in chains(setup, None):
        length = context_length(chain, setup["context_cap"])
        rows.append({**describe(chain), "states": 1 + chain.root_degree * (chain.branching ** chain.depth - 1),
                     "root_probability": chain.stationary[0], "progress_optimum": chain.progress_optimum(),
                     "context_length": length, "transformer_context_length": context_length(chain, setup["transformer_cap"]),
                     "segment_length": context_length(chain, setup["segment_cap"]),
                     **{f"span_{error}": chain.span(error) for error in SPAN_ERRORS}})
        exact = chain.window_error(max(length, max(setup["training_lengths"])))
        curves += [{**describe(chain), "context": context, "exact_error": exact[context]} for context in range(1, len(exact))]
    spans = []
    for regime in REGIMES:
        for depth in range(2, 11):
            chain = lm.TreeChain(depth, regime)
            spans.append({**describe(chain), **{f"span_{error}": chain.span(error) for error in SPAN_ERRORS}})
    # one stream for the task drawing: the first seed whose stream ends well inside an excursion from the root
    chain = lm.TreeChain(4, "outward")
    for seed in range(1000):
        data = chain.sample(1, 150, np.random.default_rng(seed))
        lag = lm.lag_since_departure(data["departure"])[0]
        if data["departure"][0].sum() >= 3 and 45 <= lag[-1] <= 70 and len(set(data["branch"][0][data["branch"][0] >= 0])) == 3:
            break
    else:
        raise RuntimeError("no example stream found")
    pd.DataFrame(rows).to_csv(out / "l2_tree_chains.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "l2_exact_window_error.csv", index=False)
    pd.DataFrame(spans).to_csv(out / "l2_tree_spans.csv", index=False)
    pd.DataFrame([{"chain": chain.name, "seed": seed, "step": step, "depth": int(data["depth"][0, step]),
                   "branch": int(data["branch"][0, step]), "departure": bool(data["departure"][0, step]),
                   "lag": int(lag[step])} for step in range(150)]).to_csv(out / "l2_example_stream.csv", index=False)


def run_context(setup, out, args):
    """Every learner is trained on stationary segments with an empty memory at the start, so that position k of
    a segment has a context of exactly k observations."""
    for chain in chains(setup, args.only):
        for kind in args.models:
            transformer = kind == "transformer"
            if transformer and chain.depth not in setup["transformer_depths"]:
                continue
            length = context_length(chain, setup["transformer_cap" if transformer else "context_cap"])
            key = run_key("context", chain, kind, "branch", length, 64, args.seed)
            if finished(out, "l2_context_span.csv", key):
                continue
            batch = max(1, min(256, setup["transformer_eval_tokens"] // length)) if transformer else 256
            for tokens in budgets(setup, setup["transformer_tokens" if transformer else "recurrent_tokens"]):
                model = build(kind, chain, length, args)
                info = train(model, chain, setup, args, length=length, objective="branch", tokens=tokens, transformer=transformer)
                wrong, count = lm.error_by_context(model, chain, length, sequences=setup["sequences"], seed=args.seed + 1, batch=batch)
                rows = lm.context_table(wrong, count, chain, sequences=setup["sequences"])
                worst = max(abs(row["error"] - row["exact_error"]) for row in rows)
                if worst <= NOT_REACHED:
                    break
                print(f"{chain.name:13s} {kind:11s} {tokens:.0e} observations: {worst:.3f} from the exact curve", flush=True)
            extra = {**describe(chain), "train_observations": tokens}
            append(out, "l2_context_error.csv", [{**key, **extra, **row} for row in rows], key)
            line = f"{chain.name:13s} {kind:11s} L={length:<5d} seed={args.seed} steps={info['steps']:<5d} {info['train_seconds']:5.0f}s"
            if not transformer:
                totals = evaluate_stream(model, chain, setup, key, extra, out, probe=False)
                line += f"  stream error {totals['stream_error']:.4f}"
            exact_rows = [{**row, "error": row["exact_error"]} for row in rows]
            append(out, "l2_context_span.csv", [{**key, **extra, "error_level": error, "measured_span": lm.measured_span(rows, error),
                                                 "exact_span_binned": lm.measured_span(exact_rows, error),
                                                 "exact_span": chain.span(error)} for error in SPAN_ERRORS], key)
            print(line + f"  largest |error - exact| {worst:.3f}", flush=True)


def run_training(setup, out, args):
    """Recurrent learners trained on segments of length L with the standard number of observations, then run
    along long streams with the state carried."""
    for regime, depth in setup["sweep_chains"]:
        chain = lm.TreeChain(depth, regime)
        if args.only and chain.name not in args.only:
            continue
        for kind in [kind for kind in args.models if kind != "transformer"]:
            for length in setup["training_lengths"]:
                key = run_key("training", chain, kind, "branch", length, 64, args.seed)
                if finished(out, "l2_stream.csv", key):
                    continue
                model = build(kind, chain, length, args)
                info = train(model, chain, setup, args, length=length, objective="branch", tokens=setup["recurrent_tokens"])
                extra = {**describe(chain), "train_observations": setup["recurrent_tokens"]}
                totals = evaluate_stream(model, chain, setup, key, extra, out, probe=False)
                print(f"{chain.name:13s} {kind:5s} L={length:<4d} seed={args.seed} {info['train_seconds']:4.0f}s"
                      f"  stream error {totals['stream_error']:.4f}", flush=True)


def run_budget(setup, out, args):
    """The shortest training segments again, with the standard number of observations and with four times as many."""
    regime, depth = setup["sweep_chains"][0]
    chain = lm.TreeChain(depth, regime)
    for length in setup["training_lengths"][:3]:
        for tokens in (setup["recurrent_tokens"], 4 * setup["recurrent_tokens"]):
            key = {"chain": chain.name, "model": "gru", "train_length": length, "seed": args.seed, "train_observations": tokens}
            if finished(out, "l2_training_budget.csv", key):
                continue
            model = build("gru", chain, length, args)
            train(model, chain, setup, args, length=length, objective="branch", tokens=tokens)
            totals = stream_totals(model, chain, setup, args)
            append(out, "l2_training_budget.csv", [{**describe(chain), **key, "positions": totals["positions"],
                                                    "stream_error": totals["stream_error"]}], key)
            print(f"{chain.name:13s} gru   L={length:<4d} seed={args.seed} {tokens:.0e} observations"
                  f"  stream error {totals['stream_error']:.4f}", flush=True)


# ---- R4 ---------------------------------------------------------------------------------------------------------
def run_objective(setup, out, args):
    """A GRU trained to predict the next depth only, or the next depth and the root branch."""
    for chain in chains(setup, args.only, "objective_depths"):
        length = context_length(chain, setup["segment_cap"])
        for objective in ("progress", "joint"):
            key = run_key("objective", chain, "gru", objective, length, 64, args.seed)
            if finished(out, "l2_stream.csv", key):
                continue
            for tokens in budgets(setup, setup["recurrent_tokens"]):
                model = build("gru", chain, length, args)
                info = train(model, chain, setup, args, length=length, objective=objective, tokens=tokens)
                if objective == "progress" or stream_totals(model, chain, setup, args)["stream_error"] <= NOT_REACHED:
                    break
                print(f"{chain.name:13s} joint: branch not acquired with {tokens:.0e} observations", flush=True)
            extra = {**describe(chain), "train_observations": tokens}
            totals = evaluate_stream(model, chain, setup, key, extra, out, probe=True)
            print(f"{chain.name:13s} {objective:8s} seed={args.seed} {info['train_seconds']:4.0f}s"
                  f"  excess loss {totals['progress_loss'] - totals['progress_optimum']:+.4f}"
                  f"  probe {totals['probe_accuracy']:.3f}  timescale {totals['predictive_timescale']:.1f}"
                  f" (radial {chain.radial_relaxation_time:.1f}, full {chain.relaxation_time:.1f})", flush=True)


def run_dimension(setup, out, args):
    """Fixed-dimensional memory: the update has width 64 and carries d numbers from one step to the next."""
    discard_earlier_dimension_runs(out)
    for regime, depth in setup["dimension_chains"]:
        chain = lm.TreeChain(depth, regime)
        if args.only and chain.name not in args.only:
            continue
        length = context_length(chain, setup["dimension_cap"])
        for objective in ("progress", "joint"):
            for hidden in setup["dimensions"]:
                key = run_key("dimension", chain, "bottleneck", objective, length, hidden, args.seed)
                if finished(out, "l2_stream.csv", key):
                    continue
                model = build("bottleneck", chain, length, args, hidden=hidden)
                info = train(model, chain, setup, args, length=length, objective=objective, tokens=setup["recurrent_tokens"])
                if info.get("diverged"):
                    print(f"{chain.name:13s} {objective:8s} d={hidden:<3d} seed={args.seed}: the training loss did not stay finite", flush=True)
                extra = {**describe(chain), "train_observations": setup["recurrent_tokens"]}
                totals = evaluate_stream(model, chain, setup, key, extra, out, probe=True)
                print(f"{chain.name:13s} {objective:8s} d={hidden:<3d} seed={args.seed} {info['train_seconds']:4.0f}s"
                      f"  stream error {totals['stream_error']:.4f}  probe {totals['probe_accuracy']:.3f}"
                      f"  excess loss {totals['progress_loss'] - totals['progress_optimum']:+.4f}", flush=True)


def run_braid(setup, out, args):
    """Encoders of braid-ball elements trained on exact targets: future lengths only, or also the slowest mode."""
    spectra = pd.read_csv(ROOT / "reference_data" / "tables" / "nc_braid_spectra.csv")
    for strands, radius in setup["braid_balls"]:
        name = f"B{strands}-M{radius}"
        if finished(out, "l2_braid_representation.csv", {"chain": name, "objective": "joint", "seed": args.seed}):
            continue
        row = spectra[(spectra.group == f"B{strands}") & (spectra.cap == radius) & (spectra.case == "outward")].iloc[0]
        start = time.time()
        chain = lm.braid_chain(strands, radius, float(row.alpha))
        if abs(chain.full_gap / row.full_gap_per_event - 1) > 1e-6 or abs(chain.length_gap / row.shell_projected_gap_per_event - 1) > 1e-6:
            raise RuntimeError("gaps disagree with the level-1 table")
        lag = max(1, round(1.0 / chain.length_gap))
        shells = np.eye(radius + 1)[chain.length]
        reference = {"chain": chain.name, "group": f"B{strands}", "radius": radius, "elements": len(chain.length),
                     "alpha": chain.alpha, "relaxation_time": 1 / chain.full_gap, "length_relaxation_time": 1 / chain.length_gap,
                     "timescale_lag": lag, "length_timescale_at_lag": lm.representation_timescale(chain, shells, lag),
                     "slow_timescale_at_lag": lm.representation_timescale(chain, chain.slow[:, None], lag), "seed": args.seed}
        for objective, steps in (("untrained", 0), ("progress", setup["braid_steps"]), ("joint", setup["braid_steps"])):
            result = lm.train_word_encoder(chain, objective, steps=steps, seed=args.seed, device=args.device)
            z = result["representation"]
            measured = {"objective": objective, "dimension": z.shape[1], "progress_excess": result["progress_excess"],
                        "slow_error": result["slow_error"], "slow_r2": lm.slow_mode_r2(chain, z, seed=args.seed),
                        "timescale_lag1": lm.representation_timescale(chain, z, 1),
                        "timescale_at_lag": lm.representation_timescale(chain, z, lag)}
            append(out, "l2_braid_representation.csv", [{**reference, **measured}],
                   {"chain": name, "objective": objective, "seed": args.seed})
            print(f"{chain.name:7s} {objective:9s} seed={args.seed} R2 of v2 {measured['slow_r2']:+.3f}"
                  f"  timescale {measured['timescale_at_lag']:8.1f}"
                  f"  (length {reference['length_timescale_at_lag']:.1f}, full {reference['relaxation_time']:.1f})"
                  f"  progress excess {measured['progress_excess']:.2e}", flush=True)
        print(f"   {chain.name}: {len(chain.length)} elements, {time.time() - start:.0f}s", flush=True)


class _Tee:
    """Write everything that is printed to the console and to a log file as well."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()


COMMANDS = {"chains": run_chains, "context": run_context, "training": run_training, "budget": run_budget,
            "objective": run_objective, "dimension": run_dimension, "braid": run_braid}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=[*COMMANDS, "all"])
    parser.add_argument("--out", type=Path, default=ROOT / "reference_data" / "learning")
    parser.add_argument("--scale", choices=list(SCALES), default="small")
    parser.add_argument("--seeds", type=int, nargs="+", help="random seeds, run one after another (default: --seed)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0: its default)")
    parser.add_argument("--allow-duplicate-openmp", action="store_true",
                        help="only if the run still stops with 'OMP: Error #15': sets KMP_DUPLICATE_LIB_OK=TRUE")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="cpu, cuda, or one GPU of several: cuda:0, cuda:1, ...")
    parser.add_argument("--only", nargs="*", help="chain names, e.g. outward-M4")
    parser.add_argument("--models", nargs="*", default=["transformer", "gru", "lstm"])
    parser.add_argument("--transformer-cap", type=int, help="longest context of the Transformer (lower it if memory runs out)")
    parser.add_argument("--context-cap", type=int, help="longest context of the recurrent learners")
    args = parser.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    setup = dict(SCALES[args.scale])
    for name in ("transformer_cap", "context_cap"):
        if getattr(args, name):
            setup[name] = getattr(args, name)
    args.out.mkdir(parents=True, exist_ok=True)
    console = sys.stdout, sys.stderr
    with open(args.out / "run_log.txt", "a", encoding="utf-8") as log:       # the same on every shell: no redirection needed
        sys.stdout, sys.stderr = _Tee(console[0], log), _Tee(console[1], log)
        try:
            device = torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else "CPU"
            print(f"{time.strftime('%Y-%m-%d %H:%M')}  scale {args.scale}, device {args.device} ({device}), "
                  f"PyTorch {torch.__version__}, NumPy {np.__version__}, tables in {args.out}"
                  + (", KMP_DUPLICATE_LIB_OK=TRUE" if args.allow_duplicate_openmp else ""), flush=True)
            for seed in args.seeds or [args.seed]:
                args.seed = seed
                for name in COMMANDS if args.command == "all" else [args.command]:
                    start = time.time()
                    COMMANDS[name](setup, args.out, args)
                    print(f"[{name}, seed {seed}: {(time.time() - start) / 60:.1f} min]", flush=True)
            print("all finished", flush=True)
        except BaseException:
            traceback.print_exc()
            raise
        finally:
            sys.stdout, sys.stderr = console


if __name__ == "__main__":
    main()
