#!/usr/bin/env python3

"""
Brute-force NumPy oracle of the soft-core pair energy of Kim and Torquato.

u(r) = eps_0 (1 - r / sigma)^2 for r < sigma and 0 beyond (J. Chem. Phys.
163, 024902 (2025), Eq. (18)). The periodic energy sums u over every pair
i < j and every lattice image of j, plus half the sum over the images of
each particle with itself:

    E = sum_{i<j} sum_n u(|r_j - r_i + n B|) + (1/2) sum_i sum_{n != 0} u(|n B|).

Images are enumerated explicitly over an integer range wide enough for the
cutoff; nothing here uses the minimum-image shortcut or imports xla_cco.

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import itertools
import math
from typing import List, Tuple

# ----- numerics -----
import numpy as np

# ============================================================
# IMAGES
# ============================================================


def image_shifts(basis: np.ndarray, cutoff: float) -> np.ndarray:
    """Return every integer shift n whose images can lie within ``cutoff``.

    For s in [0, 1)^d a vector (ds + n) B shorter than the cutoff has
    fractional components |ds_a + n_a| <= cutoff |g_a|, g_a the rows of
    inv(B)^T, so |n_a| <= cutoff |g_a| + 1 covers every such image.
    """
    basis = np.asarray(basis, dtype=np.float64)
    assert basis.ndim == 2 and basis.shape[0] == basis.shape[1], "square basis"
    assert cutoff >= 0.0 and math.isfinite(cutoff), "finite cutoff >= 0"
    g = np.linalg.inv(basis).T
    bounds = [int(math.ceil(cutoff * float(np.linalg.norm(row)))) + 1 for row in g]
    axes = [range(-b, b + 1) for b in bounds]
    return np.array(list(itertools.product(*axes)), dtype=np.float64)


def _wrapped(s: np.ndarray) -> np.ndarray:
    """Return s mod 1 (the energy is periodic, so wrapping changes nothing)."""
    s = np.asarray(s, dtype=np.float64)
    assert s.ndim == 2, "s must have shape (n, d)"
    return s - np.floor(s)


# ============================================================
# ENERGY AND GRADIENT
# ============================================================


def pair_potential(r: float, sigma: float, epsilon: float) -> float:
    """Return u(r) = epsilon (1 - r / sigma)^2 for r < sigma, else 0."""
    assert sigma > 0.0 and epsilon > 0.0, "need sigma, epsilon > 0"
    if r >= sigma:
        return 0.0
    return epsilon * (1.0 - r / sigma) ** 2


def soft_core_energy(
    s: np.ndarray, basis: np.ndarray, sigma: float, epsilon: float
) -> float:
    """Return the periodic soft-core energy by explicit image enumeration.

    Parameters
    ----------
    s : np.ndarray
        Fractional positions (n, d).
    basis : np.ndarray
        Cell basis (d, d), rows are lattice vectors.
    sigma, epsilon : float
        Range and strength of u(r).
    """
    s = _wrapped(s)
    basis = np.asarray(basis, dtype=np.float64)
    assert s.shape[1] == basis.shape[0], "dimension mismatch"
    shifts = image_shifts(basis, sigma)
    n = s.shape[0]
    total = 0.0
    for i in range(n):
        for j in range(i, n):
            dist = np.linalg.norm((s[j] - s[i] + shifts) @ basis, axis=1)
            for n_vec, r in zip(shifts, dist, strict=True):
                if i == j and not np.any(n_vec):
                    continue
                weight = 0.5 if i == j else 1.0
                total += weight * pair_potential(float(r), sigma, epsilon)
    return total


def soft_core_gradient(
    s: np.ndarray, basis: np.ndarray, sigma: float, epsilon: float
) -> np.ndarray:
    """Return dE/ds (n, d) by explicit image enumeration.

    Every image pair at 0 < r < sigma adds 2 eps (1 - r/sigma) / (sigma r)
    (r_i - r_j') to dE/dr_i and the opposite to dE/dr_j; coincident pairs
    (r = 0) add nothing. dE/ds = dE/dr B^T.
    """
    s = _wrapped(s)
    basis = np.asarray(basis, dtype=np.float64)
    assert s.shape[1] == basis.shape[0], "dimension mismatch"
    shifts = image_shifts(basis, sigma)
    n = s.shape[0]
    grad_r = np.zeros_like(s)
    for i in range(n):
        for j in range(i + 1, n):
            vecs = (s[j] - s[i] + shifts) @ basis  # r_j' - r_i
            for v in vecs:
                r = float(np.linalg.norm(v))
                if r <= 0.0 or r >= sigma:
                    continue
                coef = 2.0 * epsilon * (1.0 - r / sigma) / (sigma * r)
                grad_r[i] += coef * v
                grad_r[j] -= coef * v
    out: np.ndarray = grad_r @ basis.T
    return out


# ============================================================
# DISTANCES
# ============================================================


def _cell_reach(basis: np.ndarray) -> float:
    """A distance within which every point has its nearest distinct point.

    Half the summed basis lengths holds the minimum image of every pair; the
    shortest basis vector bounds the nearest own image (a lattice vector).
    """
    lengths = np.linalg.norm(basis, axis=1)
    return max(0.5 * float(np.sum(lengths)), float(np.min(lengths)))


def pair_image_distances(
    s: np.ndarray, basis: np.ndarray, cutoff: float
) -> List[Tuple[int, int, float]]:
    """Return (i, j, r) for every pair i < j and image of j with r < cutoff.

    Self-images (i = j, n != 0) are listed as (i, i, r).
    """
    s = _wrapped(s)
    basis = np.asarray(basis, dtype=np.float64)
    shifts = image_shifts(basis, cutoff)
    out: List[Tuple[int, int, float]] = []
    for i in range(s.shape[0]):
        for j in range(i, s.shape[0]):
            dist = np.linalg.norm((s[j] - s[i] + shifts) @ basis, axis=1)
            for n_vec, r in zip(shifts, dist, strict=True):
                if (i == j and not np.any(n_vec)) or r >= cutoff:
                    continue
                out.append((i, j, float(r)))
    return out


def cone_neighbours(
    s: np.ndarray, basis: np.ndarray, sigma: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return, per particle, (pairs at 0 < r < sigma, their smallest r, sum of
    their force magnitudes per unit epsilon, sum_j (2 / sigma)(1 - r_j / sigma)).

    Images of other particles count (own images are beyond sigma). The
    smallest r is inf for a particle with no such pair.
    """
    s = _wrapped(s)
    basis = np.asarray(basis, dtype=np.float64)
    assert sigma > 0.0, "need sigma > 0"
    n = s.shape[0]
    count = np.zeros(n, dtype=np.int64)
    r_min = np.full(n, math.inf)
    force = np.zeros(n)
    for i, j, r in pair_image_distances(s, basis, sigma):
        if i == j or r <= 0.0:
            continue
        for k in (i, j):
            count[k] += 1
            r_min[k] = min(r_min[k], r)
            force[k] += 2.0 / sigma * (1.0 - r / sigma)
    return count, r_min, force


def near_contact_pairs(
    s: np.ndarray, basis: np.ndarray, sigma: float, band: float
) -> np.ndarray:
    """Return, per particle, the pairs with |r - sigma| <= band sigma.

    Pairs this close to contact may fall on either side of sigma in two
    programs that round r differently (D-182). Own images are ignored.
    """
    assert sigma > 0.0 and 0.0 <= band < 0.5, "sigma > 0, 0 <= band < 1/2"
    count = np.zeros(s.shape[0], dtype=np.int64)
    for i, j, r in pair_image_distances(s, basis, sigma * (1.0 + 2.0 * band)):
        if i != j and abs(r - sigma) <= band * sigma:
            count[i] += 1
            count[j] += 1
    return count


def near_coincident_rows(s: np.ndarray, basis: np.ndarray, band: float) -> np.ndarray:
    """Return, per particle, whether some other particle is at 0 < r < ``band``.

    Images of distinct particles are enumerated; own images (r >= the
    shortest lattice vector) are ignored.
    """
    s = _wrapped(s)
    basis = np.asarray(basis, dtype=np.float64)
    assert band > 0.0, "need band > 0"
    out = np.zeros(s.shape[0], dtype=bool)
    for i, j, r in pair_image_distances(s, basis, band):
        if i != j and r > 0.0:
            out[i] = out[j] = True
    return out


def min_pair_distance(s: np.ndarray, basis: np.ndarray) -> float:
    """Return the smallest distance between two distinct points of the pattern.

    The periodic point pattern holds every image of every particle, so a
    particle's own images at non-zero lattice shift count (D-164); for N = 1
    the answer is the length of the shortest lattice vector. Images out to
    ``_cell_reach`` are enumerated, which holds the nearest distinct point.
    """
    s = _wrapped(s)
    basis = np.asarray(basis, dtype=np.float64)
    assert s.shape[0] >= 1, "need a particle"
    reach = _cell_reach(basis) * (1.0 + 1e-12)
    best = min(r for _, _, r in pair_image_distances(s, basis, reach))
    assert math.isfinite(best), "some image lies within the reach"
    return best


def contact_numbers(s: np.ndarray, basis: np.ndarray, cutoff: float) -> np.ndarray:
    """Return, per particle, the number of distinct pattern points within cutoff.

    Every image closer than ``cutoff`` counts: images of other particles and
    the particle's own images at non-zero shift (D-164), as in
    ``min_pair_distance``.
    """
    s = _wrapped(s)
    basis = np.asarray(basis, dtype=np.float64)
    out = np.zeros(s.shape[0], dtype=np.int64)
    for i, j, r in pair_image_distances(s, basis, max(cutoff, 1e-300)):
        assert r < cutoff, "pair_image_distances keeps r < cutoff"
        if i == j:
            out[i] += 1  # own image at shift n (-n is listed separately)
        else:
            out[i] += 1  # image of j seen from i ...
            out[j] += 1  # ... and the matching image of i seen from j
    return out
