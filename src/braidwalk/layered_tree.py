"""Exact spectra for finite spherically symmetric rooted trees.

The regular freely reduced word tree is only one member of this class.  Here a
tree of depth ``M`` is specified by ``branching[l]``, the number of children of
every vertex at level ``l``.  A symmetric edge proposal followed by a
Metropolis acceptance targeting ``exp(-alpha * level)`` gives a reversible
walk.  Spherical symmetry yields one radial Jacobi block and a nested family of
sibling-contrast blocks.  Consequently the complete spectral gap is obtained
from an ``M`` by ``M`` tridiagonal matrix even when the explicit tree contains
exponentially many vertices.

The module is deliberately algebraic: it proves a statement about a class of
finite Markov chains, not about a physical filament or a knot invariant.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, sqrt
from typing import Iterable

import numpy as np
from scipy.linalg import eigvalsh_tridiagonal


@dataclass(frozen=True)
class LayeredTreeRates:
    branching: tuple[int, ...]
    alpha: float
    laziness: float
    edge_proposal: float
    outward_edge: float
    inward_edge: float

    @property
    def depth(self) -> int:
        return len(self.branching)


def validate_branching(branching: Iterable[int]) -> tuple[int, ...]:
    values = tuple(int(value) for value in branching)
    if not values:
        raise ValueError("branching must contain at least the root degree")
    if any(value < 2 for value in values):
        raise ValueError("every branching number must be at least two")
    return values


def layered_tree_rates(
    branching: Iterable[int],
    alpha: float,
    laziness: float = 0.5,
) -> LayeredTreeRates:
    """Accepted per-edge probabilities for a symmetric Metropolis proposal.

    The proposal probability on every undirected edge is
    ``(1-laziness)/(1+max(branching))``.  Unused proposal mass is assigned to a
    self-loop.  This convention keeps all rows stochastic for arbitrary level
    profiles while preserving a symmetric proposal kernel.
    """

    profile = validate_branching(branching)
    if not 0.0 <= laziness < 1.0:
        raise ValueError("laziness must lie in [0, 1)")
    proposal = (1.0 - laziness) / (1.0 + max(profile))
    outward = proposal * min(1.0, exp(-float(alpha)))
    inward = proposal * min(1.0, exp(float(alpha)))
    return LayeredTreeRates(
        branching=profile,
        alpha=float(alpha),
        laziness=float(laziness),
        edge_proposal=float(proposal),
        outward_edge=float(outward),
        inward_edge=float(inward),
    )


def layered_shell_counts(branching: Iterable[int]) -> np.ndarray:
    """Number of vertices at levels ``0..M`` as Python integers."""

    profile = validate_branching(branching)
    counts = np.empty(len(profile) + 1, dtype=object)
    counts[0] = 1
    for level, children in enumerate(profile, start=1):
        counts[level] = int(counts[level - 1]) * children
    return counts


def layered_stationary_shells(branching: Iterable[int], alpha: float) -> np.ndarray:
    """Normalized stationary probability of each level."""

    counts = layered_shell_counts(branching)
    levels = np.arange(len(counts), dtype=float)
    log_weights = np.log(np.asarray(counts, dtype=float)) - float(alpha) * levels
    log_weights -= np.max(log_weights)
    weights = np.exp(log_weights)
    return weights / weights.sum()


def layered_radial_tridiagonal(
    branching: Iterable[int],
    alpha: float,
    laziness: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric Jacobi data for the exact level projection."""

    rates = layered_tree_rates(branching, alpha, laziness)
    profile = rates.branching
    depth = rates.depth
    diagonal = np.empty(depth + 1, dtype=float)
    diagonal[0] = 1.0 - profile[0] * rates.outward_edge
    for level in range(1, depth):
        diagonal[level] = (
            1.0 - rates.inward_edge - profile[level] * rates.outward_edge
        )
    diagonal[depth] = 1.0 - rates.inward_edge
    off_diagonal = np.array(
        [
            sqrt(profile[level] * rates.outward_edge * rates.inward_edge)
            for level in range(depth)
        ],
        dtype=float,
    )
    return diagonal, off_diagonal


def layered_root_angular_tridiagonal(
    branching: Iterable[int],
    alpha: float,
    laziness: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Jacobi data for contrasts among the root's child subtrees."""

    radial_diagonal, radial_off = layered_radial_tridiagonal(
        branching, alpha, laziness
    )
    return radial_diagonal[1:].copy(), radial_off[1:].copy()


def layered_full_gap(
    branching: Iterable[int],
    alpha: float,
    laziness: float = 0.5,
) -> float:
    """Exact complete-tree gap from the longest sibling-contrast block."""

    diagonal, off_diagonal = layered_root_angular_tridiagonal(
        branching, alpha, laziness
    )
    # Diagonalize I-Q directly.  Subtracting the principal eigenvalue from one
    # loses all relative precision in the exponentially slow outward regime.
    gap_diagonal = 1.0 - diagonal
    gap_off_diagonal = -off_diagonal
    if len(diagonal) == 1:
        gap = gap_diagonal[0]
    else:
        gap = eigvalsh_tridiagonal(
            gap_diagonal,
            gap_off_diagonal,
            select="i",
            select_range=(0, 0),
        )[0]
    return float(gap)


def layered_radial_gap(
    branching: Iterable[int],
    alpha: float,
    laziness: float = 0.5,
) -> float:
    """Exact gap of the lumped level process."""

    diagonal, off_diagonal = layered_radial_tridiagonal(branching, alpha, laziness)
    values = eigvalsh_tridiagonal(
        1.0 - diagonal,
        -off_diagonal,
        select="i",
        select_range=(0, 1),
    )
    return float(values[-1])


def layered_root_bottleneck_bound(
    branching: Iterable[int],
    alpha: float,
    laziness: float = 0.5,
) -> float:
    """Rayleigh upper bound obtained from a root-branch contrast.

    If ``pi_0`` is the stationary root mass and ``u_0`` the total accepted
    probability from the root to its children, the test function that is
    constant on each root branch gives

    ``gap <= pi_0 * u_0 / (1 - pi_0)``.
    """

    profile = validate_branching(branching)
    rates = layered_tree_rates(profile, alpha, laziness)
    root_mass = float(layered_stationary_shells(profile, alpha)[0])
    root_out = profile[0] * rates.outward_edge
    return float(root_mass * root_out / (1.0 - root_mass))


def layered_hardy_bounds(
    branching: Iterable[int],
    alpha: float,
    laziness: float = 0.5,
) -> tuple[float, float, float]:
    """One-dimensional Hardy control of the root angular eigenvalue deficit.

    For the Dirichlet birth--death block on levels ``1..M``, let ``nu_j`` be
    its unnormalised reversible mass and ``c_{j-1}`` the conductance of the cut
    between levels ``j-1`` and ``j`` inside one root branch.  The standard
    discrete Hardy inequality gives ``1/(4B) <= gap <= 1/B`` with

    ``B=max_m sum_{j=m}^M nu_j * sum_{j=1}^m 1/c_{j-1}``.

    The returned tuple is ``(B, lower_bound, upper_bound)``.
    """

    profile = validate_branching(branching)
    rates = layered_tree_rates(profile, alpha, laziness)
    depth = len(profile)
    descendants = np.ones(depth + 1, dtype=float)
    # Counts within one selected root branch: one vertex at level one.
    for level in range(2, depth + 1):
        descendants[level] = descendants[level - 1] * profile[level - 1]
    levels = np.arange(depth + 1, dtype=float)
    mass = descendants * np.exp(-float(alpha) * levels)
    conductance = np.empty(depth, dtype=float)
    for level in range(1, depth + 1):
        conductance[level - 1] = (
            descendants[level]
            * np.exp(-float(alpha) * (level - 1))
            * rates.outward_edge
        )
    tail_mass = np.cumsum(mass[:0:-1])[::-1]
    resistance = np.cumsum(1.0 / conductance)
    hardy = float(np.max(tail_mass * resistance))
    return hardy, float(1.0 / (4.0 * hardy)), float(1.0 / hardy)


def layered_sector_spectrum(
    branching: Iterable[int],
    alpha: float,
    laziness: float = 0.5,
) -> list[dict[str, float | int | str]]:
    """All block eigenvalues and exact multiplicities."""

    profile = validate_branching(branching)
    depth = len(profile)
    counts = layered_shell_counts(profile)
    radial_diagonal, radial_off = layered_radial_tridiagonal(
        profile, alpha, laziness
    )
    rows: list[dict[str, float | int | str]] = []
    for rank, value in enumerate(eigvalsh_tridiagonal(radial_diagonal, radial_off)):
        rows.append(
            {
                "sector": "radial",
                "parent_level": -1,
                "block_depth": depth + 1,
                "eigen_rank": rank,
                "eigenvalue": float(value),
                "multiplicity": 1,
            }
        )
    root_diagonal, root_off = layered_root_angular_tridiagonal(
        profile, alpha, laziness
    )
    for parent_level in range(depth):
        diagonal = root_diagonal[parent_level:]
        off_diagonal = root_off[parent_level:]
        values = eigvalsh_tridiagonal(diagonal, off_diagonal)
        multiplicity = int(counts[parent_level]) * (profile[parent_level] - 1)
        for rank, value in enumerate(values):
            rows.append(
                {
                    "sector": "angular",
                    "parent_level": parent_level,
                    "block_depth": depth - parent_level,
                    "eigen_rank": rank,
                    "eigenvalue": float(value),
                    "multiplicity": multiplicity,
                }
            )
    return rows


def explicit_layered_transition_matrix(
    branching: Iterable[int],
    alpha: float,
    laziness: float = 0.5,
) -> np.ndarray:
    """Construct a small explicit tree for validation tests."""

    profile = validate_branching(branching)
    rates = layered_tree_rates(profile, alpha, laziness)
    level_sizes = [int(value) for value in layered_shell_counts(profile)]
    offsets = np.cumsum([0] + level_sizes[:-1]).tolist()
    matrix = np.zeros((sum(level_sizes), sum(level_sizes)), dtype=float)
    for level in range(1, len(level_sizes)):
        children_per_parent = profile[level - 1]
        for local_index in range(level_sizes[level]):
            child = offsets[level] + local_index
            parent = offsets[level - 1] + local_index // children_per_parent
            matrix[parent, child] = rates.outward_edge
            matrix[child, parent] = rates.inward_edge
    np.fill_diagonal(matrix, 1.0 - matrix.sum(axis=1))
    return matrix


def layered_first_branch_transition_matrix(
    branching: Iterable[int],
    alpha: float,
    laziness: float = 0.5,
) -> np.ndarray:
    """Exact quotient retaining level and the root-child branch."""

    profile = validate_branching(branching)
    rates = layered_tree_rates(profile, alpha, laziness)
    q = profile[0]
    depth = len(profile)
    size = 1 + q * depth
    matrix = np.zeros((size, size), dtype=float)

    def index(branch: int, level: int) -> int:
        return 1 + branch * depth + level - 1

    for branch in range(q):
        matrix[0, index(branch, 1)] = rates.outward_edge
        for level in range(1, depth + 1):
            here = index(branch, level)
            matrix[here, 0 if level == 1 else index(branch, level - 1)] = (
                rates.inward_edge
            )
            if level < depth:
                matrix[here, index(branch, level + 1)] = (
                    profile[level] * rates.outward_edge
                )
    np.fill_diagonal(matrix, 1.0 - matrix.sum(axis=1))
    return matrix


def layered_first_branch_stationary(
    branching: Iterable[int], alpha: float
) -> np.ndarray:
    profile = validate_branching(branching)
    q = profile[0]
    depth = len(profile)
    shells = layered_stationary_shells(profile, alpha)
    stationary = np.zeros(1 + q * depth, dtype=float)
    stationary[0] = shells[0]
    for branch in range(q):
        stationary[1 + branch * depth : 1 + (branch + 1) * depth] = shells[1:] / q
    return stationary


def layered_branch_biased_initial(
    branching: Iterable[int], alpha: float, branch: int = 0
) -> np.ndarray:
    profile = validate_branching(branching)
    q = profile[0]
    depth = len(profile)
    if not 0 <= branch < q:
        raise ValueError("branch index out of range")
    shells = layered_stationary_shells(profile, alpha)
    initial = np.zeros(1 + q * depth, dtype=float)
    initial[0] = shells[0]
    initial[1 + branch * depth : 1 + (branch + 1) * depth] = shells[1:]
    return initial


def layered_branch_contrast(
    branching: Iterable[int], branch: int = 0
) -> np.ndarray:
    profile = validate_branching(branching)
    q = profile[0]
    depth = len(profile)
    contrast = np.zeros(1 + q * depth, dtype=float)
    for local_branch in range(q):
        value = 1.0 if local_branch == branch else -1.0 / (q - 1)
        contrast[
            1 + local_branch * depth : 1 + (local_branch + 1) * depth
        ] = value
    return contrast
