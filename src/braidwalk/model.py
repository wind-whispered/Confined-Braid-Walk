"""Mathematical models for a confined generator-word surrogate and knot ensemble.

The generator-word walk is deliberately labelled a *surrogate*: free reduction
does not impose braid relations, and word length is not a knot invariant.  Its
The implemented dynamics are the exact *length projection* of a symmetric
Metropolis walk on freely reduced words.  Stationary length laws and all
reported relaxation results are therefore exact for this radial birth-death
chain; they are not the full mixing spectrum of the exponentially large word
tree.  This makes the model a useful null test for claims that are supposed to
follow from finiteness and reversibility alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lgamma
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.linalg import eigvals
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logsumexp
from scipy.stats import chi2


def signed_generator_count(n_strands: int) -> int:
    """Number q=2(n-1) of signed Artin-generator symbols."""
    if n_strands < 2:
        raise ValueError("n_strands must be at least 2")
    return 2 * (n_strands - 1)


def word_log_degeneracy(n_strands: int, cap: int) -> np.ndarray:
    """log number of freely reduced words at each length 0..cap."""
    if cap < 1:
        raise ValueError("cap must be positive")
    q = signed_generator_count(n_strands)
    out = np.zeros(cap + 1, dtype=float)
    lengths = np.arange(1, cap + 1, dtype=float)
    out[1:] = np.log(q) + (lengths - 1.0) * np.log(q - 1.0)
    return out


def equilibrium_word_distribution(
    n_strands: int,
    cap: int,
    alpha: float,
) -> np.ndarray:
    """Stationary length law p_l proportional to Omega_l exp(-alpha*l)."""
    lengths = np.arange(cap + 1, dtype=float)
    log_weight = word_log_degeneracy(n_strands, cap) - alpha * lengths
    return np.exp(log_weight - logsumexp(log_weight))


def word_transition_matrix(
    n_strands: int,
    cap: int,
    alpha: float,
    laziness: float = 0.5,
) -> np.ndarray:
    """Lazy Metropolis chain for the freely reduced word length.

    A signed symbol is proposed uniformly.  The inverse of the current final
    symbol shortens the word; any of the other q-1 symbols lengthens it.  A hard
    cap reflects outward proposals.  Metropolis acceptance targets exp(-alpha*l)
    per word. Aggregating exactly by length gives this radial birth-death
    chain. Its eigenspectrum governs length observables, not angular modes on
    the full word tree.
    """
    if not 0.0 <= laziness < 1.0:
        raise ValueError("laziness must lie in [0, 1)")
    q = signed_generator_count(n_strands)
    up_accept = min(1.0, float(np.exp(-alpha)))
    down_accept = min(1.0, float(np.exp(alpha)))

    base = np.zeros((cap + 1, cap + 1), dtype=float)
    base[0, 1] = up_accept
    base[0, 0] = 1.0 - up_accept

    for length in range(1, cap):
        p_down = down_accept / q
        p_up = (q - 1.0) * up_accept / q
        base[length, length - 1] = p_down
        base[length, length + 1] = p_up
        base[length, length] = 1.0 - p_down - p_up

    base[cap, cap - 1] = down_accept / q
    base[cap, cap] = 1.0 - base[cap, cap - 1]

    matrix = laziness * np.eye(cap + 1) + (1.0 - laziness) * base
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-12):
        raise RuntimeError("transition matrix is not stochastic")
    return matrix


def detailed_balance_error(matrix: np.ndarray, stationary: np.ndarray) -> float:
    flux = stationary[:, None] * matrix
    return float(np.max(np.abs(flux - flux.T)))


def stationary_from_matrix(matrix: np.ndarray) -> np.ndarray:
    """Compute the normalized left eigenvector at eigenvalue one."""
    values, vectors = np.linalg.eig(matrix.T)
    index = int(np.argmin(np.abs(values - 1.0)))
    vector = np.real(vectors[:, index])
    if vector.sum() < 0:
        vector *= -1.0
    vector = np.maximum(vector, 0.0)
    return vector / vector.sum()


def spectral_gap(matrix: np.ndarray) -> float:
    """Return 1-lambda_2 for a finite lazy reversible transition matrix."""
    values = np.real_if_close(eigvals(matrix), tol=1000).real
    values = np.sort(values)[::-1]
    if not np.isclose(values[0], 1.0, atol=1e-9):
        raise ValueError("largest eigenvalue is not one")
    return float(1.0 - values[1])


def evolve_distribution(
    matrix: np.ndarray,
    initial: np.ndarray,
    events: Iterable[int],
) -> np.ndarray:
    """Exact discrete-time evolution p_t=p_0 P^t at requested integer times."""
    requested = np.asarray(list(events), dtype=int)
    if requested.ndim != 1 or np.any(requested < 0):
        raise ValueError("events must be a one-dimensional non-negative sequence")
    order = np.argsort(requested)
    sorted_events = requested[order]
    result_sorted = np.empty((len(sorted_events), matrix.shape[0]), dtype=float)
    state = np.asarray(initial, dtype=float).copy()
    previous = 0
    for row, event in enumerate(sorted_events):
        for _ in range(int(event - previous)):
            state = state @ matrix
        result_sorted[row] = state
        previous = int(event)
    result = np.empty_like(result_sorted)
    result[order] = result_sorted
    return result


def total_variation(distributions: np.ndarray, stationary: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(distributions - stationary[None, :]).sum(axis=1)


def knot_ensemble(
    prime_counts: dict[int, int],
    alpha: float,
    crossing_cap: int,
) -> pd.DataFrame:
    """Maximum-entropy knot ensemble, uniform within crossing-number class.

    This is a conditional statistical model, not a consequence of confinement.
    It maximizes Shannon entropy over knot labels at fixed mean crossing number.
    """
    levels = np.array(sorted(c for c in prime_counts if c <= crossing_cap), dtype=int)
    multiplicity = np.array([prime_counts[int(c)] for c in levels], dtype=float)
    log_per_type_unnormalized = -alpha * levels.astype(float)
    log_partition = logsumexp(np.log(multiplicity) + log_per_type_unnormalized)
    per_type = np.exp(log_per_type_unnormalized - log_partition)
    class_probability = multiplicity * per_type
    return pd.DataFrame(
        {
            "crossing_number": levels,
            "multiplicity": multiplicity.astype(int),
            "per_type_probability": per_type,
            "class_probability": class_probability,
            "log_partition": log_partition,
        }
    )


def class_transition_matrix(target: np.ndarray, laziness: float = 0.5) -> np.ndarray:
    """Nearest-neighbour Metropolis chain with an explicitly supplied target."""
    target = np.asarray(target, dtype=float)
    target = target / target.sum()
    size = target.size
    base = np.zeros((size, size), dtype=float)
    for i in range(size - 1):
        # Symmetric edge proposal rate 1/2; unused endpoint proposals hold.
        base[i, i + 1] = 0.5 * min(1.0, target[i + 1] / target[i])
        base[i + 1, i] = 0.5 * min(1.0, target[i] / target[i + 1])
    np.fill_diagonal(base, 1.0 - base.sum(axis=1))
    return laziness * np.eye(size) + (1.0 - laziness) * base


def _binomial_log_likelihood(x: np.ndarray, n: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    constant = np.array(
        [lgamma(int(nn) + 1) - lgamma(int(xx) + 1) - lgamma(int(nn - xx) + 1) for xx, nn in zip(x, n)]
    )
    return float(np.sum(constant + x * np.log(p) + (n - x) * np.log1p(-p)))


def relaxation_probability(times: np.ndarray, plateau: float, rate: float) -> np.ndarray:
    return plateau * (1.0 - np.exp(-rate * np.asarray(times, dtype=float)))


@dataclass(frozen=True)
class PlateauFit:
    plateau: float
    rate: float
    log_likelihood: float
    plateau_ci_low: float
    plateau_ci_high: float
    rate_if_plateau_one: float
    log_likelihood_plateau_one: float
    delta_aic_plateau_one_minus_free: float


def fit_relaxation_plateau(
    times: np.ndarray,
    successes: np.ndarray,
    trials: np.ndarray,
    profile_points: int = 500,
    confidence: float = 0.95,
) -> tuple[PlateauFit, pd.DataFrame]:
    """Binomial MLE and profile-likelihood interval for a finite plateau."""
    times = np.asarray(times, dtype=float)
    successes = np.asarray(successes, dtype=float)
    trials = np.asarray(trials, dtype=float)

    def unpack(theta: np.ndarray) -> tuple[float, float]:
        plateau = float(expit(theta[0]))
        rate = float(np.exp(theta[1]))
        return plateau, rate

    def objective(theta: np.ndarray) -> float:
        plateau, rate = unpack(theta)
        probs = relaxation_probability(times, plateau, rate)
        return -_binomial_log_likelihood(successes, trials, probs)

    observed_max = float(np.max(successes / trials))
    initial_plateau = min(0.98, max(observed_max + 0.05, 0.55))
    initial = np.array([np.log(initial_plateau / (1.0 - initial_plateau)), np.log(0.08)])
    optimum = minimize(objective, initial, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-12})
    if not optimum.success:
        raise RuntimeError(f"plateau fit failed: {optimum.message}")
    plateau_hat, rate_hat = unpack(optimum.x)
    log_like_hat = -float(optimum.fun)

    # Do not truncate the lower profile at the largest observed proportion:
    # binomial sampling can put an observation above the latent plateau.
    plateau_grid = np.linspace(0.05, 0.999999, profile_points)
    profile_log_like = np.empty_like(plateau_grid)
    profile_rate = np.empty_like(plateau_grid)
    for i, plateau in enumerate(plateau_grid):
        def one_dim(log_rate: float) -> float:
            rate = float(np.exp(log_rate))
            probs = relaxation_probability(times, plateau, rate)
            return -_binomial_log_likelihood(successes, trials, probs)

        result = minimize_scalar(one_dim, bounds=(-12.0, 2.5), method="bounded")
        profile_log_like[i] = -float(result.fun)
        profile_rate[i] = float(np.exp(result.x))

    cutoff = float(chi2.ppf(confidence, df=1))
    lr = 2.0 * (log_like_hat - profile_log_like)
    accepted = plateau_grid[lr <= cutoff + 1e-9]
    ci_low = float(accepted.min()) if accepted.size else float("nan")
    ci_high = float(accepted.max()) if accepted.size else float("nan")

    def constrained_objective(log_rate: float) -> float:
        rate = float(np.exp(log_rate))
        probs = relaxation_probability(times, 1.0, rate)
        return -_binomial_log_likelihood(successes, trials, probs)

    constrained = minimize_scalar(constrained_objective, bounds=(-12.0, 2.5), method="bounded")
    rate_one = float(np.exp(constrained.x))
    log_like_one = -float(constrained.fun)
    # AIC_one - AIC_free; positive favours the free-asymptote model.
    delta_aic = float((-2.0 * log_like_one + 2.0) - (-2.0 * log_like_hat + 4.0))

    fit = PlateauFit(
        plateau=plateau_hat,
        rate=rate_hat,
        log_likelihood=log_like_hat,
        plateau_ci_low=ci_low,
        plateau_ci_high=ci_high,
        rate_if_plateau_one=rate_one,
        log_likelihood_plateau_one=log_like_one,
        delta_aic_plateau_one_minus_free=delta_aic,
    )
    profile = pd.DataFrame(
        {
            "plateau": plateau_grid,
            "profile_rate": profile_rate,
            "profile_log_likelihood": profile_log_like,
            "likelihood_ratio": lr,
        }
    )
    return fit, profile


def driven_three_state_generator(field: float, affinity: float) -> np.ndarray:
    """Three-state local-detailed-balance ring used to separate bias from drive.

    States are U, R and L with energies (0, 1-field, 1+field).  The oriented
    cycle U->R->L->U has total thermodynamic affinity ``affinity``.
    """
    energies = np.array([0.0, 1.0 - field, 1.0 + field], dtype=float)
    generator = np.zeros((3, 3), dtype=float)
    oriented_edges = {(0, 1), (1, 2), (2, 0)}
    for i in range(3):
        for j in range(i + 1, 3):
            sign = 1.0 if (i, j) in oriented_edges else -1.0
            generator[i, j] = np.exp(-0.5 * (energies[j] - energies[i]) + sign * affinity / 6.0)
            generator[j, i] = np.exp(-0.5 * (energies[i] - energies[j]) - sign * affinity / 6.0)
    np.fill_diagonal(generator, -generator.sum(axis=1))
    return generator


def generator_stationary(generator: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eig(generator.T)
    index = int(np.argmin(np.abs(values)))
    vector = np.real(vectors[:, index])
    if vector.sum() < 0:
        vector *= -1.0
    vector = np.maximum(vector, 0.0)
    return vector / vector.sum()


def cycle_current_and_entropy(generator: np.ndarray, stationary: np.ndarray) -> tuple[float, float]:
    edges = ((0, 1), (1, 2), (2, 0))
    currents = []
    entropy = 0.0
    for i, j in edges:
        forward = stationary[i] * generator[i, j]
        backward = stationary[j] * generator[j, i]
        current = forward - backward
        currents.append(current)
        entropy += current * np.log(forward / backward)
    return float(np.mean(currents)), float(entropy)
