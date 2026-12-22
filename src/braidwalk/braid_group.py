"""Exact finite Cayley-ball walks on the algebraic braid groups B3 and B4.

For B3 a compact faithful key combines the standard homomorphism to
``SL(2, Z)`` with the exponent sum.  The matrix representation alone has a
central kernel; the exponent sum separates that kernel.  For B4 we use Artin's
faithful action on a free group.  Breadth-first search therefore identifies
braid-group elements exactly rather than comparing unreduced generator words.

The resulting Markov chain is a symmetric-generator Metropolis walk reflected
at a geodesic Cayley-ball boundary.  It is an algebraic braid-group model, not
a closure-defined knot or physical-filament dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from typing import Hashable, Iterable

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh


B3Key = tuple[int, int, int, int, int]
FreeWord = tuple[int, ...]
ArtinKey = tuple[FreeWord, ...]
GeneratorWord = tuple[int, ...]


def _matrix2_multiply(
    left: tuple[int, int, int, int], right: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    a, b, c, d = left
    e, f, g, h = right
    return (a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h)


_B3_MATRICES: dict[int, tuple[int, int, int, int]] = {
    1: (1, 1, 0, 1),
    -1: (1, -1, 0, 1),
    2: (1, 0, -1, 1),
    -2: (1, 0, 1, 1),
}


def b3_identity_key() -> B3Key:
    return (1, 0, 0, 1, 0)


def b3_multiply_generator(key: B3Key, generator: int) -> B3Key:
    if generator not in _B3_MATRICES:
        raise ValueError("a B3 generator must be one of -2, -1, 1, 2")
    matrix = _matrix2_multiply(key[:4], _B3_MATRICES[generator])
    exponent = key[4] + (1 if generator > 0 else -1)
    return (*matrix, exponent)


def reduce_free_word(symbols: Iterable[int]) -> FreeWord:
    output: list[int] = []
    for raw_symbol in symbols:
        symbol = int(raw_symbol)
        if symbol == 0:
            raise ValueError("free-group symbols cannot be zero")
        if output and output[-1] == -symbol:
            output.pop()
        else:
            output.append(symbol)
    return tuple(output)


def invert_free_word(word: FreeWord) -> FreeWord:
    return tuple(-symbol for symbol in reversed(word))


def artin_identity_key(n_strands: int) -> ArtinKey:
    if n_strands < 2:
        raise ValueError("n_strands must be at least two")
    return tuple((index + 1,) for index in range(n_strands))


def artin_generator_key(n_strands: int, generator: int) -> ArtinKey:
    index = abs(int(generator)) - 1
    if index < 0 or index >= n_strands - 1:
        raise ValueError("generator index is outside the braid group")
    images: list[FreeWord] = [(local + 1,) for local in range(n_strands)]
    x_i, x_next = index + 1, index + 2
    if generator > 0:
        images[index] = (x_i, x_next, -x_i)
        images[index + 1] = (x_i,)
    else:
        images[index] = (x_next,)
        images[index + 1] = (-x_next, x_i, x_next)
    return tuple(images)


def apply_artin_key(word: FreeWord, automorphism: ArtinKey) -> FreeWord:
    output: list[int] = []
    for symbol in word:
        image = automorphism[abs(symbol) - 1]
        if symbol < 0:
            image = invert_free_word(image)
        for mapped in image:
            if output and output[-1] == -mapped:
                output.pop()
            else:
                output.append(mapped)
    return tuple(output)


def compose_artin_keys(left: ArtinKey, right: ArtinKey) -> ArtinKey:
    """Return ``left`` after ``right``; this appends a braid generator."""

    if len(left) != len(right):
        raise ValueError("Artin automorphisms act on different free groups")
    return tuple(apply_artin_key(word, left) for word in right)


def artin_multiply_generator(key: ArtinKey, generator: int) -> ArtinKey:
    return compose_artin_keys(key, artin_generator_key(len(key), generator))


def signed_artin_generator_words(n_strands: int) -> tuple[GeneratorWord, ...]:
    """Standard symmetric Artin generating set as atomic braid words."""

    if n_strands < 2:
        raise ValueError("n_strands must be at least two")
    return tuple(
        (signed,)
        for index in range(1, n_strands)
        for signed in (index, -index)
    )


def bkl_generator_words(n_strands: int) -> tuple[GeneratorWord, ...]:
    """Symmetric Birman--Ko--Lee band-generator set.

    For ``1 <= i < j <= n``, the positive band generator is represented in
    Artin generators by

    ``sigma_{j-1} ... sigma_{i+1} sigma_i sigma_{i+1}^{-1} ... sigma_{j-1}^{-1}``.

    Both this word and its inverse are included.  Equality is still tested by
    the same faithful B3/B4 keys, so the construction changes only Cayley
    geometry, not the represented group.
    """

    if n_strands < 2:
        raise ValueError("n_strands must be at least two")
    words: list[GeneratorWord] = []
    for left in range(1, n_strands):
        for right in range(left + 1, n_strands + 1):
            conjugator = tuple(range(right - 1, left, -1))
            positive = conjugator + (left,) + invert_free_word(conjugator)
            words.extend((positive, invert_free_word(positive)))
    return tuple(words)


def braid_generator_words(
    n_strands: int, generator_system: str
) -> tuple[GeneratorWord, ...]:
    normalized = generator_system.strip().casefold()
    if normalized == "artin":
        return signed_artin_generator_words(n_strands)
    if normalized in {"bkl", "birman-ko-lee", "band"}:
        return bkl_generator_words(n_strands)
    raise ValueError(f"unsupported braid generator system: {generator_system}")


@dataclass(frozen=True)
class BraidBall:
    n_strands: int
    cap: int
    generator_system: str
    generators: tuple[GeneratorWord, ...]
    keys: tuple[Hashable, ...]
    depths: np.ndarray
    exponent_sums: np.ndarray
    neighbours: np.ndarray

    @property
    def size(self) -> int:
        return len(self.keys)

    def restricted_indices(self, cap: int) -> np.ndarray:
        if cap < 1 or cap > self.cap:
            raise ValueError("restricted cap must lie between one and the enumerated cap")
        return np.flatnonzero(self.depths <= cap)


def enumerate_braid_ball(
    n_strands: int,
    cap: int,
    generator_system: str = "artin",
) -> BraidBall:
    """Enumerate a geodesic Cayley ball by exact group-element keys."""

    if n_strands not in (3, 4):
        raise ValueError("the validated implementation currently supports B3 and B4")
    if cap < 1:
        raise ValueError("cap must be positive")
    generators = braid_generator_words(n_strands, generator_system)
    if n_strands == 3:
        identity: Hashable = b3_identity_key()

        def multiply(key: Hashable, generator: GeneratorWord) -> Hashable:
            output = key
            for letter in generator:
                output = b3_multiply_generator(output, letter)  # type: ignore[arg-type]
            return output

    else:
        identity = artin_identity_key(n_strands)

        def multiply(key: Hashable, generator: GeneratorWord) -> Hashable:
            output = key
            for letter in generator:
                output = artin_multiply_generator(output, letter)  # type: ignore[arg-type]
            return output

    keys: list[Hashable] = [identity]
    depths: list[int] = [0]
    exponent_sums: list[int] = [0]
    index_by_key: dict[Hashable, int] = {identity: 0}
    frontier: deque[int] = deque([0])
    while frontier:
        source = frontier.popleft()
        depth = depths[source]
        if depth == cap:
            continue
        for generator in generators:
            target_key = multiply(keys[source], generator)
            if target_key not in index_by_key:
                index_by_key[target_key] = len(keys)
                keys.append(target_key)
                depths.append(depth + 1)
                exponent_sums.append(
                    exponent_sums[source]
                    + sum(1 if letter > 0 else -1 for letter in generator)
                )
                frontier.append(len(keys) - 1)

    neighbours = np.full((len(keys), len(generators)), -1, dtype=np.int64)
    for source, key in enumerate(keys):
        for column, generator in enumerate(generators):
            neighbours[source, column] = index_by_key.get(multiply(key, generator), -1)
    return BraidBall(
        n_strands=n_strands,
        cap=cap,
        generator_system=generator_system,
        generators=generators,
        keys=tuple(keys),
        depths=np.asarray(depths, dtype=np.int16),
        exponent_sums=np.asarray(exponent_sums, dtype=np.int16),
        neighbours=neighbours,
    )


def check_b3_compact_key(
    cap: int,
    generator_system: str = "artin",
) -> dict[str, int | str]:
    """Cross-check the compact B3 key against Artin's faithful free action.

    The check performs an independent breadth-first traversal while carrying
    both representations.  Every compact-key collision must have the same
    free-group automorphism, and every automorphism collision must have the
    same compact key.  This is a finite computational check supplementing the
    mathematical injectivity argument for matrix-plus-exponent keys.
    """

    if cap < 1:
        raise ValueError("cap must be positive")
    generators = braid_generator_words(3, generator_system)
    compact_identity = b3_identity_key()
    artin_identity = artin_identity_key(3)
    compact_to_artin: dict[B3Key, ArtinKey] = {compact_identity: artin_identity}
    artin_to_compact: dict[ArtinKey, B3Key] = {artin_identity: compact_identity}
    depths: dict[B3Key, int] = {compact_identity: 0}
    frontier: deque[B3Key] = deque([compact_identity])
    transitions_checked = 0
    max_image_length = 1
    while frontier:
        source = frontier.popleft()
        depth = depths[source]
        if depth == cap:
            continue
        source_artin = compact_to_artin[source]
        for word in generators:
            compact_target = source
            artin_target = source_artin
            for letter in word:
                compact_target = b3_multiply_generator(compact_target, letter)
                artin_target = artin_multiply_generator(artin_target, letter)
            transitions_checked += 1
            max_image_length = max(
                max_image_length,
                *(len(image) for image in artin_target),
            )
            previous_artin = compact_to_artin.get(compact_target)
            if previous_artin is not None and previous_artin != artin_target:
                raise RuntimeError("compact B3 key collision failed the faithful-action check")
            previous_compact = artin_to_compact.get(artin_target)
            if previous_compact is not None and previous_compact != compact_target:
                raise RuntimeError("faithful B3 action collision failed the compact-key check")
            if previous_artin is None:
                compact_to_artin[compact_target] = artin_target
                artin_to_compact[artin_target] = compact_target
                depths[compact_target] = depth + 1
                frontier.append(compact_target)
    return {
        "generator_system": generator_system,
        "cap": cap,
        "states_checked": len(compact_to_artin),
        "transitions_checked": transitions_checked,
        "max_free_image_length": max_image_length,
        "status": "pass",
    }


def braid_shell_counts(ball: BraidBall, cap: int | None = None) -> np.ndarray:
    local_cap = ball.cap if cap is None else int(cap)
    if not 0 <= local_cap <= ball.cap:
        raise ValueError("cap is outside the enumerated ball")
    return np.bincount(
        ball.depths[ball.depths <= local_cap], minlength=local_cap + 1
    ).astype(np.int64)


def braid_stationary_distribution(
    ball: BraidBall, cap: int, alpha: float
) -> np.ndarray:
    indices = ball.restricted_indices(cap)
    log_weights = -float(alpha) * ball.depths[indices].astype(float)
    log_weights -= np.max(log_weights)
    weights = np.exp(log_weights)
    return weights / weights.sum()


def braid_transition_matrix(
    ball: BraidBall,
    cap: int,
    alpha: float,
    laziness: float = 0.5,
    boundary_rule: str = "generator-reflecting",
) -> sparse.csr_matrix:
    """Sparse reversible Metropolis matrix on a geodesic ball.

    ``generator-reflecting`` proposes uniformly from the full symmetric
    generator set and turns proposals outside the cap into self-loops.
    ``induced-neighbour`` instead proposes uniformly from in-ball generator
    edges and applies the Metropolis--Hastings degree correction.  Both rules
    target exactly ``exp(-alpha * geodesic_depth)`` on the same finite ball.
    """

    if not 0.0 <= laziness < 1.0:
        raise ValueError("laziness must lie in [0, 1)")
    if boundary_rule not in {"generator-reflecting", "induced-neighbour"}:
        raise ValueError(f"unsupported boundary rule: {boundary_rule}")
    indices = ball.restricted_indices(cap)
    size = len(indices)
    if not np.array_equal(indices, np.arange(size)):
        raise RuntimeError("breadth-first ordering invariant was violated")
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    diagonal = np.full(size, laziness, dtype=float)
    if boundary_rule == "generator-reflecting":
        proposal = (1.0 - laziness) / len(ball.generators)
        for source in range(size):
            source_depth = int(ball.depths[source])
            for target in ball.neighbours[source]:
                if target < 0 or target >= size:
                    diagonal[source] += proposal
                    continue
                delta = int(ball.depths[target]) - source_depth
                acceptance = min(1.0, float(np.exp(-float(alpha) * delta)))
                probability = proposal * acceptance
                rows.append(source)
                columns.append(int(target))
                values.append(probability)
                diagonal[source] += proposal - probability
    else:
        inside = (ball.neighbours[:size] >= 0) & (ball.neighbours[:size] < size)
        degrees = inside.sum(axis=1).astype(float)
        if np.any(degrees == 0):
            raise RuntimeError("the induced Cayley ball contains an isolated state")
        for source in range(size):
            source_depth = int(ball.depths[source])
            proposal = (1.0 - laziness) / degrees[source]
            for target in ball.neighbours[source, inside[source]]:
                target = int(target)
                delta = int(ball.depths[target]) - source_depth
                hastings = degrees[source] / degrees[target]
                acceptance = min(
                    1.0,
                    float(np.exp(-float(alpha) * delta) * hastings),
                )
                probability = proposal * acceptance
                rows.append(source)
                columns.append(target)
                values.append(probability)
                diagonal[source] += proposal - probability
    rows.extend(range(size))
    columns.extend(range(size))
    values.extend(diagonal.tolist())
    matrix = sparse.csr_matrix((values, (rows, columns)), shape=(size, size))
    matrix.sum_duplicates()
    return matrix


def reversible_symmetric_matrix(
    matrix: sparse.csr_matrix, stationary: np.ndarray
) -> sparse.csr_matrix:
    root = np.sqrt(np.asarray(stationary, dtype=float))
    symmetric = sparse.diags(root) @ matrix @ sparse.diags(1.0 / root)
    residual = symmetric - symmetric.T
    error = 0.0 if residual.nnz == 0 else float(np.max(np.abs(residual.data)))
    if error > 2e-11:
        raise RuntimeError(f"detailed-balance transform is not symmetric: {error}")
    return ((symmetric + symmetric.T) * 0.5).tocsr()


def braid_shell_projection(
    matrix: sparse.csr_matrix, stationary: np.ndarray, depths: np.ndarray, cap: int
) -> tuple[np.ndarray, np.ndarray]:
    """Equilibrium one-step projection onto geodesic length."""

    shell_mass = np.bincount(depths, weights=stationary, minlength=cap + 1)
    flux = np.zeros((cap + 1, cap + 1), dtype=float)
    coo = matrix.tocoo()
    np.add.at(
        flux,
        (depths[coo.row].astype(int), depths[coo.col].astype(int)),
        stationary[coo.row] * coo.data,
    )
    projected = flux / shell_mass[:, None]
    return projected, shell_mass


@dataclass(frozen=True)
class BraidSpectrum:
    full_gap: float
    shell_projected_gap: float
    second_eigenvalue: float
    second_to_third_eigengap: float
    slow_multiplicity_observed: int
    slow_shell_fraction: float
    slow_writhe_fraction: float
    detailed_balance_error: float
    eigen_residual_max: float
    stationary_root_probability: float
    stationary_boundary_probability: float
    slow_sweep_conductance: float
    matrix_nnz: int
    matrix_storage_bytes: int


def _worst_subspace_visibility(
    slow_basis: np.ndarray,
    observable_basis: np.ndarray,
) -> float:
    """Return the least projection retained over a slow subspace.

    Both arguments use Euclidean-orthonormal columns in the symmetrized
    representation of ``L2(pi)``.  The eigenvalue formula is invariant under
    rotations within either basis and reduces to a squared projection for a
    one-dimensional slow space.
    """

    overlap = observable_basis.T @ slow_basis
    gram = overlap.T @ overlap
    visibility = float(np.linalg.eigvalsh((gram + gram.T) / 2.0)[0])
    return float(np.clip(visibility, 0.0, 1.0))


def braid_spectral_summary(
    ball: BraidBall,
    cap: int,
    alpha: float,
    laziness: float = 0.5,
    eigenpairs: int = 10,
    boundary_rule: str = "generator-reflecting",
    eig_tolerance: float = 2e-10,
) -> BraidSpectrum:
    """Full and projected gaps plus invariant slow-mode diagnostics."""

    matrix = braid_transition_matrix(
        ball,
        cap,
        alpha,
        laziness,
        boundary_rule=boundary_rule,
    )
    stationary = braid_stationary_distribution(ball, cap, alpha)
    depths = ball.depths[: matrix.shape[0]].astype(int)
    symmetric = reversible_symmetric_matrix(matrix, stationary)
    k = min(max(3, eigenpairs), symmetric.shape[0] - 1)
    if symmetric.shape[0] <= 80:
        dense_values, dense_vectors = np.linalg.eigh(symmetric.toarray())
        order = np.argsort(dense_values)[::-1]
        values = dense_values[order[:k]]
        vectors = dense_vectors[:, order[:k]]
    else:
        indices = np.arange(symmetric.shape[0], dtype=float) + 1.0
        deterministic_start = (
            np.sin(np.sqrt(2.0) * indices)
            + 0.5 * np.cos(np.sqrt(3.0) * indices)
        )
        deterministic_start /= np.linalg.norm(deterministic_start)
        values, vectors = eigsh(
            symmetric,
            k=k,
            which="LA",
            tol=eig_tolerance,
            maxiter=max(20000, 20 * symmetric.shape[0]),
            v0=deterministic_start,
        )
        order = np.argsort(values)[::-1]
        values = values[order]
        vectors = vectors[:, order]
    second = float(values[1])
    second_to_third_eigengap = (
        float(second - values[2]) if len(values) > 2 else float("nan")
    )
    eigen_residual_max = float(
        max(
            np.linalg.norm(symmetric @ vectors[:, column] - values[column] * vectors[:, column])
            for column in range(len(values))
        )
    )
    tolerance = max(2e-8, 2e-6 * (1.0 - second))
    slow_columns = np.flatnonzero(np.abs(values - second) <= tolerance)
    slow_columns = slow_columns[slow_columns > 0]
    if slow_columns.size == 0:
        slow_columns = np.array([1], dtype=int)

    shell_indicator = np.zeros((matrix.shape[0], cap + 1), dtype=float)
    for level in range(cap + 1):
        mask = depths == level
        mass = float(stationary[mask].sum())
        shell_indicator[mask, level] = np.sqrt(stationary[mask] / mass)
    writhe = ball.exponent_sums[: matrix.shape[0]].astype(float)
    writhe -= float(stationary @ writhe)
    weighted_writhe = np.sqrt(stationary) * writhe
    writhe_norm = float(np.linalg.norm(weighted_writhe))
    slow_basis = vectors[:, slow_columns]

    # Worst-retained visibility of the whole slow eigenspace.  In the
    # symmetrized Euclidean coordinates, shell_indicator has orthonormal
    # columns and represents the L2(pi) projection onto shell-constant
    # functions.  Taking the smallest eigenvalue makes the value invariant to
    # rotations of a numerically degenerate slow basis; averaging the diagonal
    # would instead report a basis-dependent/trace diagnostic.
    shell_visibility = _worst_subspace_visibility(slow_basis, shell_indicator)

    if writhe_norm == 0.0:
        writhe_visibility = 0.0
    else:
        writhe_direction = weighted_writhe / writhe_norm
        writhe_visibility = _worst_subspace_visibility(
            slow_basis, writhe_direction[:, None]
        )

    projected, shell_mass = braid_shell_projection(
        matrix, stationary, depths, cap
    )
    projected_values = np.linalg.eigvalsh(
        np.sqrt(shell_mass)[:, None]
        * projected
        / np.sqrt(shell_mass)[None, :]
    )
    shell_gap = float(1.0 - projected_values[-2])
    flux = sparse.diags(stationary) @ matrix
    balance_residual = flux - flux.T
    balance_error = (
        0.0
        if balance_residual.nnz == 0
        else float(np.max(np.abs(balance_residual.data)))
    )
    sweep_conductances: list[float] = []
    for column in slow_columns:
        function = vectors[:, column] / np.sqrt(stationary)
        order = np.argsort(function, kind="stable")
        selected = np.zeros(matrix.shape[0], dtype=bool)
        selected_mass = 0.0
        cut_flux = 0.0
        best = np.inf
        for source in order[:-1]:
            row_start, row_stop = flux.indptr[source], flux.indptr[source + 1]
            for target, weight in zip(
                flux.indices[row_start:row_stop],
                flux.data[row_start:row_stop],
            ):
                if target == source:
                    continue
                cut_flux += -float(weight) if selected[target] else float(weight)
            selected[source] = True
            selected_mass += float(stationary[source])
            denominator = min(selected_mass, 1.0 - selected_mass)
            if denominator > 1e-15:
                best = min(best, max(0.0, cut_flux) / denominator)
        sweep_conductances.append(float(best))
    matrix_storage_bytes = int(
        matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    )
    return BraidSpectrum(
        full_gap=float(1.0 - second),
        shell_projected_gap=shell_gap,
        second_eigenvalue=second,
        second_to_third_eigengap=second_to_third_eigengap,
        slow_multiplicity_observed=int(slow_columns.size),
        slow_shell_fraction=shell_visibility,
        slow_writhe_fraction=writhe_visibility,
        detailed_balance_error=float(balance_error),
        eigen_residual_max=eigen_residual_max,
        stationary_root_probability=float(stationary[0]),
        stationary_boundary_probability=float(shell_mass[-1]),
        slow_sweep_conductance=float(min(sweep_conductances)),
        matrix_nnz=int(matrix.nnz),
        matrix_storage_bytes=matrix_storage_bytes,
    )
