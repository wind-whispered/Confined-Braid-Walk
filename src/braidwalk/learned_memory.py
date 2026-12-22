"""Learning experiments on the exactly solvable chains (Results sections R3 and R4).

The tree walk is observed as a stream of tokens, one per step, that give the current depth and the move just
made.  The root branch is announced only by the move that leaves the root.  Learners are trained on this stream:

* ``WindowTransformer``: a causal Transformer whose context holds the last ``W`` observations;
* ``RecurrentMemory``: a GRU or LSTM that carries its whole state from step to step;
* ``BottleneckMemory``: a gated update of fixed width that carries only ``d`` numbers from step to step.

Everything the learners are compared with is computed exactly from the transition matrix of the chain
(:class:`TreeChain`): the error of the best predictor that sees ``W`` observations, the relaxation times of the
full chain and of its depth projection, and the optimal loss of a predictor of the next depth.

The module needs PyTorch (``pip install torch``); the rest of the package does not.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from scipy import sparse
from scipy.sparse.linalg import eigsh

from .braid_group import (
    BraidBall,
    braid_shell_projection,
    braid_stationary_distribution,
    braid_transition_matrix,
    enumerate_braid_ball,
)
from .layered_tree import (
    layered_first_branch_stationary,
    layered_first_branch_transition_matrix,
    layered_full_gap,
    layered_radial_gap,
)

REGIME_OFFSETS = {"outward": -0.4, "balanced": 0.0, "inward": 0.4}
MOVE_STAY, MOVE_INWARD, MOVE_OUTWARD = 0, 1, 2


# --------------------------------------------------------------------------------------------------------------
# The chain and its exact predictions
# --------------------------------------------------------------------------------------------------------------
class TreeChain:
    """Lazy Metropolis walk on a spherically symmetric tree, in its exact (root branch, depth) quotient."""

    def __init__(self, depth: int, regime: str, root_degree: int = 3, branching: int = 2):
        self.depth, self.regime, self.root_degree, self.branching = depth, regime, root_degree, branching
        self.profile = [root_degree] + [branching] * (depth - 1)
        self.alpha = math.log(branching) + REGIME_OFFSETS[regime]
        self.transition = layered_first_branch_transition_matrix(self.profile, self.alpha)
        self.stationary = np.asarray(layered_first_branch_stationary(self.profile, self.alpha), dtype=float)
        if np.abs(self.stationary @ self.transition - self.stationary).max() > 1e-12:
            raise RuntimeError("stationary law and transition matrix disagree")
        # 64-bit integers stated explicitly: the default integer of NumPy 1 on Windows has 32 bits, which PyTorch
        # does not accept as class labels
        self.state_depth = np.r_[0, np.tile(np.arange(1, depth + 1), root_degree)].astype(np.int64)
        self.state_branch = np.r_[-1, np.repeat(np.arange(root_degree), depth)].astype(np.int64)
        self._cdf = np.cumsum(self.transition, axis=1)
        self._cdf[:, -1] = 1.0
        self.full_gap = float(layered_full_gap(self.profile, self.alpha))
        self.radial_gap = float(layered_radial_gap(self.profile, self.alpha))
        self.moves = MOVE_OUTWARD + max(root_degree, branching)
        self.vocabulary = (depth + 1) * self.moves

    @property
    def name(self) -> str:
        return f"{self.regime}-M{self.depth}"

    @property
    def relaxation_time(self) -> float:
        return 1.0 / self.full_gap

    @property
    def radial_relaxation_time(self) -> float:
        return 1.0 / self.radial_gap

    # ---- exact predictions ----------------------------------------------------------------------------------
    def window_error(self, max_context: int) -> np.ndarray:
        """Smallest error on the root branch of any predictor that sees the last ``W`` observations.

        Entry ``W`` (``0 <= W <= max_context``) is ``(1 - 1/b0) P(no root visit in the last W steps | not at the
        root now)`` under the stationary law: without a root departure among the last ``W`` observations the
        branch is undetermined and every guess is right with probability ``1/b0``.
        """
        inside = self.transition[1:, 1:]
        weight = self.stationary[1:] / self.stationary[1:].sum()
        vector, values = np.ones(len(weight)), np.empty(max_context + 1)
        for context in range(max_context + 1):
            values[context] = weight @ vector
            vector = inside @ vector
        return (1.0 - 1.0 / self.root_degree) * values

    def span(self, error: float, limit: int = 1_000_000) -> int:
        """Smallest context length whose best predictor errs at most ``error``."""
        inside = self.transition[1:, 1:]
        weight = self.stationary[1:] / self.stationary[1:].sum()
        vector, scale = np.ones(len(weight)), 1.0 - 1.0 / self.root_degree
        for context in range(limit):
            if scale * (weight @ vector) <= error:
                return context
            vector = inside @ vector
        raise RuntimeError("span not reached")

    def depth_chain(self) -> tuple[np.ndarray, np.ndarray]:
        """Transition matrix and stationary law of the depth process (the walk is lumpable onto depth)."""
        rows = [0] + list(range(1, self.depth + 1))  # the root and branch 0
        matrix = np.zeros((self.depth + 1, self.depth + 1))
        for level, state in enumerate(rows):
            np.add.at(matrix[level], self.state_depth, self.transition[state])
        return matrix, np.bincount(self.state_depth, weights=self.stationary)

    def progress_optimum(self) -> float:
        """Smallest expected log loss (nats) of any predictor of the next depth: the entropy rate of depth."""
        matrix, law = self.depth_chain()
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(matrix > 0, matrix * np.log(matrix), 0.0)
        return float(-(law[:, None] * terms).sum())

    # ---- sampling -------------------------------------------------------------------------------------------
    def sample(self, batch: int, length: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Stationary trajectories as observation streams.

        Token ``t`` encodes the depth after move ``t`` and the move itself: stay, inward, or outward to child
        ``j``.  Leaving the root, ``j`` is the root branch; deeper in the tree it is a uniformly drawn child
        index, which says nothing about the root branch.
        """
        states = np.empty((batch, length + 2), dtype=np.int64)
        states[:, 0] = rng.choice(len(self.stationary), size=batch, p=self.stationary)
        for step in range(1, length + 2):
            draws = rng.random(batch)
            states[:, step] = (draws[:, None] > self._cdf[states[:, step - 1]]).sum(axis=1)
        before, now, after = states[:, :-2], states[:, 1:-1], states[:, 2:]
        change = self.state_depth[now] - self.state_depth[before]
        child = np.where(before == 0, self.state_branch[now], rng.integers(0, self.branching, size=now.shape, dtype=np.int64))
        move = np.where(change == 0, MOVE_STAY, np.where(change < 0, MOVE_INWARD, MOVE_OUTWARD + child)).astype(np.int64)
        integer = np.int64                    # class labels for PyTorch must have 64 bits on every platform
        return {
            "tokens": (self.state_depth[now] * self.moves + move).astype(integer),
            "state": now,
            "branch": self.state_branch[now].astype(integer),
            "depth": self.state_depth[now].astype(integer),
            "next_depth": self.state_depth[after].astype(integer),
            "departure": (before == 0) & (now != 0),
        }


def lag_since_departure(departure: np.ndarray) -> np.ndarray:
    """Steps since the walk last left the root, per position; ``-1`` before the first departure in the stream."""
    index = np.arange(departure.shape[1])
    last = np.maximum.accumulate(np.where(departure, index, -1), axis=1)
    return np.where(last >= 0, index - last, -1)


# --------------------------------------------------------------------------------------------------------------
# Learners
# --------------------------------------------------------------------------------------------------------------
class _Block(nn.Module):
    """Pre-norm block.  Attention scores are content scores times a learned temperature per head, minus a fixed
    slope per head times the distance to the attended position (a recency bias; the last head has none)."""

    GAIN = 8.0   # the temperature is exp(GAIN * parameter), so that it can change by orders of magnitude in training

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.project = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.temperature = nn.Parameter(torch.zeros(heads))

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(batch, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        q = q * (self.GAIN * self.temperature).exp()[:, None, None]
        # one call per head: a two-dimensional mask takes PyTorch's fast path, a per-head mask does not
        attended = torch.cat([F.scaled_dot_product_attention(q[:, h:h + 1], k[:, h:h + 1], v[:, h:h + 1], attn_mask=bias[h])
                              for h in range(self.heads)], dim=1)
        x = x + self.project(attended.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.norm2(x))


class WindowTransformer(nn.Module):
    """Causal Transformer; position ``k`` of a sequence sees exactly the ``k + 1`` most recent observations.

    Positions enter only through the recency bias of the attention heads, so the model has no maximal length.
    """

    def __init__(self, chain: TreeChain, max_context: int = 0, width: int = 64, layers: int = 2, heads: int = 4):
        super().__init__()
        self.token = nn.Embedding(chain.vocabulary, width)
        self.blocks = nn.ModuleList(_Block(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.branch, self.next_depth = nn.Linear(width, chain.root_degree), nn.Linear(width, chain.depth + 1)
        slopes = 0.5 ** torch.arange(1.0, heads + 1.0)
        slopes[-1] = 0.0
        self.register_buffer("slopes", slopes, persistent=False)

    def forward(self, tokens: torch.Tensor, carry=None) -> dict[str, torch.Tensor]:
        index = torch.arange(tokens.shape[1], device=tokens.device, dtype=torch.float32)
        distance = index[:, None] - index[None, :]
        bias = torch.where(distance >= 0, -self.slopes[:, None, None] * distance, torch.full_like(distance, float("-inf")))
        x = self.token(tokens)
        for block in self.blocks:
            x = block(x, bias)
        x = self.norm(x)
        return {"branch": self.branch(x), "next_depth": self.next_depth(x), "memory": x, "carry": None}


class RecurrentMemory(nn.Module):
    """GRU or LSTM; the state carried between steps has ``hidden`` dimensions (the memory dimension d)."""

    def __init__(self, chain: TreeChain, cell: str = "gru", hidden: int = 64, embed: int = 32, readout: int = 64):
        super().__init__()
        self.token = nn.Embedding(chain.vocabulary, embed)
        self.cell = {"gru": nn.GRU, "lstm": nn.LSTM}[cell](embed, hidden, batch_first=True)
        self.branch = nn.Sequential(nn.Linear(hidden, readout), nn.Tanh(), nn.Linear(readout, chain.root_degree))
        self.next_depth = nn.Sequential(nn.Linear(hidden, readout), nn.Tanh(), nn.Linear(readout, chain.depth + 1))

    def forward(self, tokens: torch.Tensor, carry=None) -> dict[str, torch.Tensor]:
        memory, carry = self.cell(self.token(tokens), carry)
        return {"branch": self.branch(memory), "next_depth": self.next_depth(memory), "memory": memory, "carry": carry}


class BottleneckMemory(nn.Module):
    """Fixed-dimensional memory: a GRU update of fixed ``width`` that carries only ``dimension`` numbers.

    At each step the carried vector ``z`` is expanded to the width of the update, combined with the new
    observation by a GRU cell, and compressed again to ``dimension`` numbers.  The memory dimension can thus be
    changed without changing the width of the computation.  Each carried number is clipped to ``[-bound, bound]``,
    far outside the range used by trained memories, so that the carried vector stays finite on streams of any
    length.
    """

    bound = 32.0

    def __init__(self, chain: TreeChain, dimension: int, width: int = 64, embed: int = 32, readout: int = 64):
        super().__init__()
        self.dimension = dimension
        self.token = nn.Embedding(chain.vocabulary, embed)
        self.expand, self.cell, self.compress = nn.Linear(dimension, width), nn.GRUCell(embed, width), nn.Linear(width, dimension)
        self.branch = nn.Sequential(nn.Linear(width, readout), nn.Tanh(), nn.Linear(readout, chain.root_degree))
        self.next_depth = nn.Sequential(nn.Linear(width, readout), nn.Tanh(), nn.Linear(readout, chain.depth + 1))

    def forward(self, tokens: torch.Tensor, carry=None) -> dict[str, torch.Tensor]:
        inputs = self.token(tokens)
        z = inputs.new_zeros(tokens.shape[0], self.dimension) if carry is None else carry
        states, carried = [], []
        for step in range(tokens.shape[1]):
            state = self.cell(inputs[:, step], self.expand(z))
            z = self.compress(state).clamp(-self.bound, self.bound)
            states.append(state)
            carried.append(z)
        states = torch.stack(states, dim=1)
        return {"branch": self.branch(states), "next_depth": self.next_depth(states), "memory": torch.stack(carried, dim=1),
                "carry": z}


def build(kind: str, chain: TreeChain, max_context: int, hidden: int = 64) -> nn.Module:
    """``hidden`` is the width of a Transformer, the state size of a GRU or LSTM, or the carried dimension of a
    bottleneck memory."""
    if kind == "transformer":
        return WindowTransformer(chain, max_context, width=hidden)
    if kind == "bottleneck":
        return BottleneckMemory(chain, dimension=hidden)
    return RecurrentMemory(chain, cell=kind, hidden=hidden)


# --------------------------------------------------------------------------------------------------------------
# Training and evaluation
# --------------------------------------------------------------------------------------------------------------
def _device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def _loss(output: dict[str, torch.Tensor], data: dict[str, np.ndarray], objective: str) -> torch.Tensor:
    device, total = output["branch"].device, 0.0
    if objective in ("branch", "joint"):
        total = total + F.cross_entropy(output["branch"].flatten(0, 1),
                                        torch.from_numpy(data["branch"]).flatten().to(device), ignore_index=-1)
    if objective in ("progress", "joint"):
        total = total + F.cross_entropy(output["next_depth"].flatten(0, 1),
                                        torch.from_numpy(data["next_depth"]).flatten().to(device))
    return total


def train(model: nn.Module, chain: TreeChain, *, length: int, objective: str = "branch", tokens: float = 4e6,
          tokens_per_step: int = 8192, rate: float = 3e-3, seed: int = 0) -> dict[str, float]:
    """Train on fresh stationary segments of ``length`` observations; the memory starts empty in every segment.

    ``objective`` is ``"branch"`` (output the current root branch), ``"progress"`` (predict the next depth) or
    ``"joint"`` (both).
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    batch = max(4, tokens_per_step // length)
    steps = max(1, int(tokens // (batch * length)))
    optimiser = torch.optim.Adam(model.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=rate, total_steps=steps, pct_start=0.1)
    start, last = time.time(), float("nan")
    model.train()
    for _ in range(steps):
        data = chain.sample(batch, length, rng)
        loss = _loss(model(torch.from_numpy(data["tokens"]).to(_device(model))), data, objective)
        if not bool(torch.isfinite(loss)):
            return {"steps": steps, "batch": batch, "final_loss": float("nan"), "train_seconds": time.time() - start,
                    "diverged": True}
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        last = float(loss.detach())
    return {"steps": steps, "batch": batch, "final_loss": last, "train_seconds": time.time() - start}


@torch.no_grad()
def error_by_context(model: nn.Module, chain: TreeChain, length: int, sequences: int = 4096, seed: int = 1,
                     batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Errors on the root branch and numbers of non-root positions, by context length ``1..length``."""
    rng = np.random.default_rng(seed)
    wrong, count = np.zeros(length), np.zeros(length)
    model.eval()
    for _ in range(math.ceil(sequences / batch)):
        data = chain.sample(batch, length, rng)
        guess = model(torch.from_numpy(data["tokens"]).to(_device(model)))["branch"].argmax(-1).cpu().numpy()
        valid = data["branch"] >= 0
        wrong += ((guess != data["branch"]) & valid).sum(axis=0)
        count += valid.sum(axis=0)
    return wrong, count


@torch.no_grad()
def run_stream(model: nn.Module, chain: TreeChain, streams: int = 64, length: int = 8192, seed: int = 2,
               chunk: int = 1024, keep_memory: bool = False) -> dict[str, np.ndarray]:
    """Run a recurrent learner along long stationary streams, carrying its state throughout."""
    data = chain.sample(streams, length, np.random.default_rng(seed))
    tokens, carry = torch.from_numpy(data["tokens"]).to(_device(model)), None
    guess, loss, memory = np.empty((streams, length), dtype=np.int64), np.empty((streams, length), dtype=np.float32), None
    model.eval()
    for begin in range(0, length, chunk):
        output = model(tokens[:, begin:begin + chunk], carry)
        carry = output["carry"]
        guess[:, begin:begin + chunk] = output["branch"].argmax(-1).cpu().numpy()
        target = torch.from_numpy(data["next_depth"][:, begin:begin + chunk]).to(tokens.device)
        loss[:, begin:begin + chunk] = F.cross_entropy(output["next_depth"].flatten(0, 1), target.flatten(),
                                                       reduction="none").view(target.shape).cpu().numpy()
        if keep_memory:
            if memory is None:
                memory = np.empty((streams, length, output["memory"].shape[-1]), dtype=np.float32)
            memory[:, begin:begin + chunk] = output["memory"].float().cpu().numpy()
    result = dict(data, guess=guess, progress_loss=loss, lag=lag_since_departure(data["departure"]))
    if keep_memory:
        result["memory"] = memory
    return result


def lag_bins(largest: int) -> np.ndarray:
    """Edges 0, 1, 2, 4, 8, ... for grouping positions by the lag since the last root departure."""
    return np.r_[0, 2 ** np.arange(0, int(np.ceil(np.log2(max(largest, 2)))) + 1)]


def linear_probe(memory: np.ndarray, labels: np.ndarray, known: np.ndarray, classes: int, fit: np.ndarray,
                 ridge: float = 1e-3) -> np.ndarray:
    """Least-squares linear read-out of a class label from the memory.

    ``memory`` has shape (streams, time, dimension); ``labels`` and ``known`` (streams, time).  The read-out is
    fitted on the known positions of the streams flagged in ``fit`` and applied to every stream; the returned
    guesses are ``-1`` where the label is not known.  Sums are accumulated stream by stream to bound memory use.
    """
    dimension = memory.shape[-1]
    count, total, squares = 0, np.zeros(dimension), np.zeros(dimension)
    for i in np.flatnonzero(fit):
        x = memory[i][known[i]].astype(np.float64)
        count, total, squares = count + len(x), total + x.sum(0), squares + (x ** 2).sum(0)
    mean = total / count
    scale = np.sqrt(np.maximum(squares / count - mean ** 2, 0.0)) + 1e-8
    gram, cross = np.zeros((dimension + 1, dimension + 1)), np.zeros((classes, dimension + 1))
    for i in np.flatnonzero(fit):
        design = np.c_[(memory[i][known[i]].astype(np.float64) - mean) / scale, np.ones(int(known[i].sum()))]
        gram += design.T @ design
        np.add.at(cross, labels[i][known[i]], design)
    weights = np.linalg.solve(gram / count + ridge * np.eye(dimension + 1), cross.T / count)
    guess = np.full(labels.shape, -1, dtype=np.int64)
    for i in range(len(memory)):
        design = np.c_[(memory[i][known[i]].astype(np.float64) - mean) / scale, np.ones(int(known[i].sum()))]
        guess[i][known[i]] = (design @ weights).argmax(1)
    return guess


def _whiten(covariance: np.ndarray, tolerance: float = 1e-8) -> np.ndarray:
    """Columns that turn a variable with this covariance into uncorrelated coordinates of unit variance."""
    if not np.isfinite(covariance).all():
        raise FloatingPointError("the covariance holds values that are not finite")
    covariance = (covariance + covariance.T) / 2
    scale = float(np.trace(covariance)) / len(covariance)
    if scale <= 0:
        raise FloatingPointError("the variable is constant")
    try:
        values, vectors = np.linalg.eigh(covariance / scale)
    except np.linalg.LinAlgError:       # for a symmetric non-negative matrix the singular vectors are the eigenvectors
        vectors, values, _ = np.linalg.svd(covariance / scale)
    keep = values > tolerance * values.max()
    return vectors[:, keep] / np.sqrt(values[keep] * scale)


def predictive_correlation(memory: np.ndarray, state: np.ndarray, states: int, lag: int) -> float:
    """Largest correlation between a linear function of the memory now and a function of the walk ``lag`` steps
    later.

    ``memory`` has shape (streams, time, dimension) and ``state`` (streams, time).  The pair of functions is
    found on the first half of the streams (canonical correlation analysis between the memory and the indicator
    functions of the later state) and its correlation is measured on the second half.  Sums are accumulated
    stream by stream to bound memory use.
    """
    half, dimension = memory.shape[0] // 2, memory.shape[-1]
    count, total, visits = 0, np.zeros(dimension), np.zeros(states)
    for i in range(half):
        count += memory.shape[1] - lag
        total += memory[i, :-lag].sum(0, dtype=np.float64)
        visits += np.bincount(state[i, lag:], minlength=states)
    mean_early, mean_late = total / count, visits / count
    within, across = np.zeros((dimension, dimension)), np.zeros((states, dimension))
    for i in range(half):
        early = memory[i, :-lag].astype(np.float64) - mean_early
        within += early.T @ early
        np.add.at(across, state[i, lag:], early)
    whiten_early = _whiten(within / count)
    whiten_late = _whiten(np.diag(mean_late) - np.outer(mean_late, mean_late))
    left, _, right = np.linalg.svd(whiten_early.T @ (across.T / count) @ whiten_late)
    project_early, project_late = whiten_early @ left[:, 0], whiten_late @ right[0]
    late_values = project_late - mean_late @ project_late          # value of the later function in each state
    sums = np.zeros(6)
    for i in range(half, memory.shape[0]):
        u = (memory[i, :-lag].astype(np.float64) - mean_early) @ project_early
        v = late_values[state[i, lag:]]
        sums += (len(u), u.sum(), v.sum(), (u * u).sum(), (v * v).sum(), (u * v).sum())
    n, su, sv, suu, svv, suv = sums
    return float((suv / n - su * sv / n ** 2) / math.sqrt((suu / n - (su / n) ** 2) * (svv / n - (sv / n) ** 2)))


def predictive_timescale(memory: np.ndarray, state: np.ndarray, states: int, lag: int) -> dict[str, float]:
    """Relaxation time of what the memory predicts about the walk, from the correlations at ``lag`` and ``2 lag``.

    For a memory that holds the full state of a reversible chain the correlation at lag ``k`` is the ``k``-th
    power of the second eigenvalue, and the timescale returned is the relaxation time of the chain; for a memory
    that holds only the depth it is the relaxation time of the depth process.
    """
    near, far = (predictive_correlation(memory, state, states, k) for k in (lag, 2 * lag))
    timescale = lag / math.log(near / far) if 0 < far < near else float("nan")
    return {"timescale_lag": lag, "predictive_correlation": near, "predictive_correlation_far": far,
            "predictive_timescale": timescale}


@dataclass
class StreamSummary:
    rows: list[dict]          # one row per lag bin
    totals: dict[str, float]  # one row for the whole stream


def summarise_stream(stream: dict[str, np.ndarray], chain: TreeChain, burn: int, timescale_lag: int | None = None,
                     probe: bool = False) -> StreamSummary:
    """Errors, loss on the next depth, linear probe of the root branch and predictive timescale of the memory."""
    lag, branch = stream["lag"][:, burn:], stream["branch"][:, burn:]
    known = (branch >= 0) & (lag >= 0)
    wrong = (stream["guess"][:, burn:] != branch) & known
    totals = {
        "positions": int(known.sum()),
        "stream_error": float(wrong.sum() / known.sum()),
        "progress_loss": float(stream["progress_loss"][:, burn:].mean()),
        "progress_optimum": chain.progress_optimum(),
    }
    half = stream["tokens"].shape[0] // 2
    probe_wrong = None
    if probe and "memory" in stream:
        memory = stream["memory"][:, burn:]
        totals["memory_finite"] = bool(all(np.isfinite(row).all() for row in memory))
        totals["memory_largest"] = float(max(np.abs(row).max() for row in memory)) if totals["memory_finite"] else float("inf")
    if probe and "memory" in stream and totals["memory_finite"]:
        read = linear_probe(memory, branch, known, chain.root_degree, fit=np.arange(len(memory)) < half)
        probe_wrong = (read != branch) & known
        probe_wrong[:half] = False                                   # scored on the streams not used for the fit
        totals["probe_accuracy"] = float(1.0 - probe_wrong[half:].sum() / known[half:].sum())
        if timescale_lag:
            totals.update(predictive_timescale(memory, stream["state"][:, burn:], len(chain.stationary), timescale_lag))
    edges, rows = lag_bins(int(lag.max())), []
    for low, high in zip(edges[:-1], edges[1:]):
        inside = known & (lag >= low) & (lag < high)
        if inside.sum() == 0:
            continue
        row = {"lag_low": int(low), "lag_high": int(high), "positions": int(inside.sum()),
               "error": float(wrong[inside].sum() / inside.sum())}
        if probe_wrong is not None and inside[half:].sum():
            row["probe_accuracy"] = float(1.0 - probe_wrong[half:][inside[half:]].sum() / inside[half:].sum())
        rows.append(row)
    return StreamSummary(rows, totals)


def context_table(wrong: np.ndarray, count: np.ndarray, chain: TreeChain, bins_per_octave: int = 2,
                  sequences: int = 4096) -> list[dict]:
    """Measured and exact error in logarithmic bins of the context length.

    Positions of one test sequence that fall in the same bin are strongly correlated, so the standard error
    counts each of the ``sequences`` test sequences once.
    """
    length = len(wrong)
    exact = chain.window_error(length)[1:]
    edges = np.unique(np.round(2 ** np.arange(0, math.log2(length) + 1e-9, 1 / bins_per_octave)).astype(int))
    edges = np.r_[edges, length + 1]
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        chosen = slice(low - 1, high - 1)
        n = count[chosen].sum()
        if n == 0:
            continue
        error = wrong[chosen].sum() / n
        rows.append({"context_low": int(low), "context_high": int(high - 1),
                     "context": float(np.exp((np.log(np.arange(low, high)) * count[chosen]).sum() / n)),
                     "positions": int(n), "error": float(error),
                     "error_se": float(math.sqrt(max(error * (1 - error), 1e-12) / sequences)),
                     "exact_error": float((exact[chosen] * count[chosen]).sum() / n)})
    return rows


def measured_span(rows: list[dict], error: float) -> float:
    """Context length at which the binned error first falls to ``error`` (log-linear interpolation)."""
    for before, after in zip(rows[:-1], rows[1:]):
        if before["error"] > error >= after["error"]:
            share = (before["error"] - error) / (before["error"] - after["error"])
            return float(math.exp(math.log(before["context"]) + share * (math.log(after["context"]) - math.log(before["context"]))))
    return float("nan")


# --------------------------------------------------------------------------------------------------------------
# Braid balls: what a representation trained on progress keeps
# --------------------------------------------------------------------------------------------------------------
@dataclass
class BraidChain:
    """Metropolis walk on a geodesic ball of a braid group, with the exact quantities the experiment uses."""

    strands: int
    radius: int
    alpha: float
    transition: sparse.csr_matrix
    stationary: np.ndarray
    length: np.ndarray        # geodesic length of every element
    slow: np.ndarray          # slowest eigenvector v2, zero mean and unit variance under the stationary law
    full_gap: float
    length_gap: float         # gap of the chain projected onto geodesic length
    words: np.ndarray         # one geodesic word per element, padded with the number of generators

    @property
    def name(self) -> str:
        return f"B{self.strands}-M{self.radius}"


def geodesic_words(ball: BraidBall, radius: int) -> np.ndarray:
    """One geodesic word per element: the word of the first shorter neighbour, then the generator back."""
    size, count = len(ball.restricted_indices(radius)), len(ball.generators)
    neighbours = ball.neighbours[:size]
    words = np.full((size, radius), count, dtype=np.int64)
    for element in range(1, size):
        level = int(ball.depths[element])
        for generator in range(count):
            parent = int(neighbours[element, generator])
            if 0 <= parent < size and ball.depths[parent] == level - 1:
                back = int(np.flatnonzero(neighbours[parent] == element)[0])
                words[element, :level - 1] = words[parent, :level - 1]
                words[element, level - 1] = back
                break
        else:
            raise RuntimeError("element without a shorter neighbour")
    return words


def braid_chain(strands: int, radius: int, alpha: float) -> BraidChain:
    ball = enumerate_braid_ball(strands, radius, "artin")
    transition = braid_transition_matrix(ball, radius, alpha).tocsr()
    stationary = braid_stationary_distribution(ball, radius, alpha)
    length = ball.depths[ball.restricted_indices(radius)].astype(np.int64)
    root = np.sqrt(stationary)
    symmetric = sparse.diags(root) @ transition @ sparse.diags(1.0 / root)
    values, vectors = eigsh((symmetric + symmetric.T) / 2, k=3, which="LA")
    order = np.argsort(values)
    slow = vectors[:, order[-2]] / root
    slow = slow / math.sqrt(float(stationary @ slow ** 2))
    projected, _ = braid_shell_projection(transition, stationary, length, radius)
    projected_values = np.sort(np.linalg.eigvals(projected).real)
    return BraidChain(strands, radius, alpha, transition, stationary, length, slow, float(1.0 - values[order[-2]]),
                      float(1.0 - projected_values[-2]), geodesic_words(ball, radius))


def representation_timescale(chain: BraidChain, features: np.ndarray, lag: int, tolerance: float = 1e-8) -> float:
    """Slowest relaxation time carried by linear functions of ``features`` (one row per element), exactly.

    The largest eigenvalue ``rho`` of the time-lagged covariance at ``lag`` under the stationary law, after
    whitening, gives ``-lag / log(rho)``.  For the slowest eigenvector itself this is the relaxation time of the
    chain; for functions of length at lag one it is the relaxation time of the chain projected onto length.
    """
    centred = features - chain.stationary @ features
    moved = centred.copy()
    for _ in range(lag):
        moved = chain.transition @ moved
    instant = centred.T @ (chain.stationary[:, None] * centred)
    lagged = centred.T @ (chain.stationary[:, None] * moved)
    values, vectors = np.linalg.eigh(instant)
    keep = values > tolerance * values.max()
    whiten = vectors[:, keep] / np.sqrt(values[keep])
    rho = float(np.linalg.eigvalsh(whiten.T @ ((lagged + lagged.T) / 2) @ whiten)[-1])
    return -lag / math.log(rho) if 0 < rho < 1 else float("nan")


def slow_mode_r2(chain: BraidChain, features: np.ndarray, seed: int = 0, ridge: float = 1e-6) -> float:
    """Share of the variance of v2 read linearly from ``features`` on elements held out of the fit."""
    held = np.random.default_rng(seed).random(len(chain.slow)) < 0.5
    mean, scale = features[~held].mean(0), features[~held].std(0) + 1e-8
    design = np.c_[(features - mean) / scale, np.ones(len(features))]
    weight = chain.stationary[~held, None]
    gram = design[~held].T @ (weight * design[~held]) / weight.sum() + ridge * np.eye(design.shape[1])
    fitted = design @ np.linalg.solve(gram, design[~held].T @ (weight[:, 0] * chain.slow[~held]) / weight.sum())
    weight = chain.stationary[held]
    centre = (weight @ chain.slow[held]) / weight.sum()
    return float(1.0 - (weight @ (chain.slow[held] - fitted[held]) ** 2) / (weight @ (chain.slow[held] - centre) ** 2))


class WordEncoder(nn.Module):
    """Maps the geodesic word of an element to a d-dimensional representation, with read-outs for the objectives."""

    def __init__(self, chain: BraidChain, horizons: tuple[int, ...], dimension: int = 16, width: int = 256):
        super().__init__()
        letters = int(chain.words.max()) + 1
        self.letters = letters
        self.encoder = nn.Sequential(nn.Linear(chain.radius * letters, width), nn.ReLU(), nn.Linear(width, width),
                                     nn.ReLU(), nn.Linear(width, dimension))
        self.progress = nn.ModuleList(nn.Sequential(nn.Linear(dimension, 64), nn.Tanh(), nn.Linear(64, chain.radius + 1))
                                      for _ in horizons)
        self.slow = nn.Sequential(nn.Linear(dimension, 64), nn.Tanh(), nn.Linear(64, 1))

    def represent(self, words: torch.Tensor) -> torch.Tensor:
        return self.encoder(F.one_hot(words, self.letters).flatten(1).float())


def train_word_encoder(chain: BraidChain, objective: str, *, horizons: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
                       dimension: int = 16, steps: int = 3000, rate: float = 2e-3, seed: int = 0,
                       device: str = "cpu") -> dict:
    """Train on every element at once, weighted by the stationary law, with exact targets.

    ``"progress"``: predict the distribution of the length ``k`` steps ahead for every ``k`` in ``horizons``.
    ``"joint"``: the same, and regress the slowest eigenvector.  ``steps=0`` returns the untrained encoder.
    """
    torch.manual_seed(seed)
    model = WordEncoder(chain, horizons, dimension).to(device)
    words = torch.from_numpy(chain.words).to(device)
    weight = torch.from_numpy(chain.stationary).float().to(device)
    slow = torch.from_numpy(chain.slow).float().to(device)
    targets, current, step_count = [], np.eye(chain.radius + 1)[chain.length], 0
    for horizon in horizons:
        while step_count < horizon:
            current, step_count = chain.transition @ current, step_count + 1
        targets.append(torch.from_numpy(np.clip(current, 0, None)).float().to(device))

    def losses():
        z = model.represent(words)
        excess = sum((weight[:, None] * (torch.xlogy(target, target) - target * F.log_softmax(head(z), -1))).sum()
                     for head, target in zip(model.progress, targets)) / len(horizons)
        return excess, (weight * (model.slow(z)[:, 0] - slow) ** 2).sum(), z

    if steps:
        optimiser = torch.optim.Adam(model.parameters(), lr=rate)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=rate, total_steps=steps, pct_start=0.1)
        for _ in range(steps):
            excess, slow_error, _ = losses()
            loss = excess + (slow_error if objective == "joint" else 0.0)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
    with torch.no_grad():
        excess, slow_error, z = losses()
    return {"representation": z.cpu().numpy().astype(np.float64), "progress_excess": float(excess), "slow_error": float(slow_error)}
