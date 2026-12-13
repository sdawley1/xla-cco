#!/usr/bin/env python3

"""
Growing sets of stealthy constraints: shells, schedules, the energy of the
first m wavevectors of a k-set, and the cell that realises them at a fixed
exclusion radius.

Host-side (NumPy) helpers of ``xla_cco.minimize.sequential``. A k-set is
sorted by |k|^2 (``enumerate_kvectors``), so "the first m wavevectors" is the
constraint set after m additions in order of |k|.

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import dataclasses
import math
from typing import NamedTuple, Optional

# ----- numerics -----
import numpy as np

# ----- project -----
from xla_cco.box import Box
from xla_cco.energy import StealthyEnergy, make_stealthy_energy
from xla_cco.kvectors import (
    KSet,
    chi_from_count,
    enumerate_kvectors,
    k_outer_from_ka,
    ka_from_chi,
)

# ============================================================
# CONSTANTS
# ============================================================

SCHEDULE_MODES = ("vector", "shell", "stride")
SHELL_RTOL = 1e-12  # relative gap in |k|^2 that separates two shells
CAPACITY_BASE = 64  # first padded length of a truncated energy
CAPACITY_GROWTH = 1.25  # ratio of successive padded lengths

# ============================================================
# SHELLS AND SCHEDULES
# ============================================================


def shell_ends(kset: KSet, rtol: float = SHELL_RTOL) -> np.ndarray:
    """Return the counts m at which a shell of equal |k| is complete.

    A count m (1 <= m <= M) is a shell end iff m == M or
    ``k_sq[m] > k_sq[m - 1] * (1 + rtol)``. The result is int64, strictly
    increasing and ends with M; it is empty for an empty k-set.

    Raises
    ------
    ValueError
        If ``rtol`` is negative or ``kset.k_sq`` is not non-decreasing.
    """
    if not rtol >= 0.0:
        raise ValueError(f"rtol must be non-negative, got {rtol}")
    k_sq = np.asarray(kset.k_sq, dtype=np.float64)
    assert k_sq.ndim == 1, "k_sq must be one-dimensional"
    if np.any(k_sq[1:] < k_sq[:-1]):
        raise ValueError("kset.k_sq must be non-decreasing")
    m_total = k_sq.shape[0]
    # m (1 <= m < M) ends a shell iff k_sq[m] > k_sq[m - 1] (1 + rtol)
    gaps = np.nonzero(k_sq[1:] > k_sq[:-1] * (1.0 + rtol))[0] + 1
    tail = [m_total] if m_total > 0 else []
    ends = np.concatenate([gaps, tail]).astype(np.int64)
    assert np.all(np.diff(ends) > 0), "shell ends must be strictly increasing"
    return ends


def count_at_chi(box: Box, kset: KSet, chi: float, n_particles: int) -> int:
    """Return the number of wavevectors of ``kset`` with |k| < K(chi).

    K(chi) = ``k_outer_from_ka(ka_from_chi(chi, density, d), density, d)``
    at the density ``n_particles / box.volume``, the exclusion radius of a
    direct quench at chi. The comparison is the strict ``k_sq < K^2`` of
    ``enumerate_kvectors``, so the result equals
    ``enumerate_kvectors(box.basis, 0.0, K).n.shape[0]`` for a k-set of
    ``box``. This is the one rule that maps chi to a constraint count, for
    the target of a sequential run and for its checkpoints alike. The result
    is 0 (no wavevector below K) or a shell end (``shell_ends``) below M.

    Raises
    ------
    ValueError
        If chi <= 0 (or nan), n_particles < 2, ``kset.k_inner != 0``, or the
        k-set does not extend beyond K(chi) (its largest |k| is not >=
        K(chi), so the count cannot be certified).
    """
    if not chi > 0.0:
        raise ValueError(f"chi must be positive, got {chi}")
    if n_particles < 2:
        raise ValueError(f"n_particles must be >= 2, got {n_particles}")
    if kset.k_inner != 0.0:
        raise ValueError(f"kset.k_inner must be 0, got {kset.k_inner}")
    d = box.dim
    density = float(n_particles / float(box.volume))
    k_chi = k_outer_from_ka(ka_from_chi(chi, density, d), density, d)
    k_sq = np.asarray(kset.k_sq, dtype=np.float64)
    if not (k_sq.size >= 1 and k_sq[-1] >= k_chi * k_chi):
        last = math.sqrt(float(k_sq[-1])) if k_sq.size else 0.0
        raise ValueError(
            f"the k-set ends at |k| = {last} below K(chi = {chi}) = {k_chi}: "
            "the count cannot be certified"
        )
    count = int(np.sum(k_sq < k_chi * k_chi))
    assert count < k_sq.size, "the k-set holds a wavevector at or beyond K"
    assert count == 0 or count in shell_ends(kset), "a count ends a shell"
    return count


def constraint_schedule(
    kset: KSet,
    mode: str = "vector",
    stride: int = 1,
    m_start: int = 0,
    m_stop: Optional[int] = None,
) -> np.ndarray:
    """Return the constraint counts after each step of a sequential run.

    The result is int64, strictly increasing, every entry lies in
    (m_start, m_stop] and the last entry is m_stop; it is empty when
    m_start == m_stop.

    Parameters
    ----------
    kset : KSet
        Half-space k-set sorted by |k|^2 (M wavevectors).
    mode : str
        ``"vector"``: m_start + 1, m_start + 2, ..., m_stop. ``"shell"``: the
        shell ends (``shell_ends``) inside (m_start, m_stop], followed by
        m_stop if it is not one of them. ``"stride"``: m_start + stride,
        m_start + 2 stride, ..., followed by m_stop if it is not one of them.
    stride : int
        Step of the ``"stride"`` mode; the other modes do not use it, but it
        is validated (>= 1) in every mode.
    m_start, m_stop : int
        Counts before the first and after the last step; ``m_stop=None``
        means M.

    Raises
    ------
    ValueError
        Unless 0 <= m_start <= m_stop <= M, ``mode`` is one of
        ``SCHEDULE_MODES`` and stride >= 1.
    """
    m_total = int(kset.n.shape[0])
    stop = m_total if m_stop is None else m_stop
    if not 0 <= m_start <= stop <= m_total:
        raise ValueError(
            f"need 0 <= m_start <= m_stop <= M = {m_total}, got {m_start}, {stop}"
        )
    if mode not in SCHEDULE_MODES:
        raise ValueError(f"mode must be one of {SCHEDULE_MODES}, got {mode!r}")
    if not stride >= 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if mode == "vector":
        steps = np.arange(m_start + 1, stop + 1, dtype=np.int64)
    elif mode == "shell":
        ends = shell_ends(kset)
        steps = ends[(ends > m_start) & (ends <= stop)]
    else:
        steps = np.arange(m_start + stride, stop + 1, stride, dtype=np.int64)
    if m_start < stop and (steps.size == 0 or steps[-1] != stop):
        steps = np.append(steps, stop)
    out = np.asarray(steps, dtype=np.int64)
    assert np.all(np.diff(out) > 0), "schedule must be strictly increasing"
    assert out.size == 0 or (out[0] > m_start and out[-1] == stop), "bad bounds"
    return out


def capacity_for(
    m: int, growth: float = CAPACITY_GROWTH, base: int = CAPACITY_BASE
) -> int:
    """Return the padded length used for m constraints.

    The smallest term >= m of c_0 = base, c_{j+1} = ceil(growth * c_j), so
    that the array shapes of ``truncated_energy`` change O(log m) times as m
    grows and at most a fraction 1 - 1 / growth of the rows is padding
    (beyond ``base``).

    Raises
    ------
    ValueError
        If m < 0, growth <= 1 or base < 1.
    """
    if m < 0:
        raise ValueError(f"m must be non-negative, got {m}")
    if not growth > 1.0:
        raise ValueError(f"growth must be > 1, got {growth}")
    if base < 1:
        raise ValueError(f"base must be >= 1, got {base}")
    capacity = int(base)
    # each term exceeds the previous by >= 1, so m iterations always suffice
    for _ in range(m + 1):
        if capacity >= m:
            break
        capacity = int(math.ceil(growth * capacity))
    assert capacity >= m, "capacity sequence must reach m"
    return capacity


# ============================================================
# ENERGY OF THE FIRST m WAVEVECTORS
# ============================================================


def truncated_energy(
    box: Box,
    kset: KSet,
    m: int,
    capacity: Optional[int] = None,
    chunk_size: Optional[int] = None,
) -> StealthyEnergy:
    """Build the stealthy energy of the first m wavevectors of ``kset``.

    ``n_vectors`` has shape (capacity, d): rows below m are ``kset.n[:m]``,
    the rest are zero; ``weights`` is ``kset.weights[:m]`` followed by zeros;
    ``volume`` is the box volume; ``n_max`` is None (trig kernel).
    ``capacity=None`` means ``capacity_for(m)``. Value and gradient equal
    those of ``make_stealthy_energy`` for the k-set cut to its first m rows.
    Two calls with the same capacity and chunk size return energies of the
    same PyTree structure and array shapes, so jitted code that takes the
    energy as an argument is not recompiled.

    Raises
    ------
    ValueError
        Unless 1 <= m <= M and capacity >= m.
    """
    m_total = int(kset.n.shape[0])
    if not 1 <= m <= m_total:
        raise ValueError(f"need 1 <= m <= M = {m_total}, got m = {m}")
    cap = capacity_for(m) if capacity is None else capacity
    if cap < m:
        raise ValueError(f"capacity must be >= m = {m}, got {cap}")
    first = dataclasses.replace(
        kset,
        n=kset.n[:m],
        k=kset.k[:m],
        k_sq=kset.k_sq[:m],
        weights=kset.weights[:m],
    )
    # m <= cap, so padding to a multiple of cap gives exactly cap rows
    energy = make_stealthy_energy(box, first, chunk_size=chunk_size, pad_to=cap)
    assert energy.n_vectors.shape == (cap, kset.n.shape[1]), "bad padded shape"
    assert energy.weights.shape == (cap,), "bad padded weights"
    return energy


# ============================================================
# FIXED EXCLUSION RADIUS
# ============================================================


class FixedK(NamedTuple):
    """Cell that realises a constraint count at a fixed exclusion radius.

    Attributes
    ----------
    basis : np.ndarray
        (d, d) float64 lattice basis, rows = lattice vectors.
    density : float
        Number density n_particles / |det basis|.
    chi : float
        ``chi_from_count(m, n_particles, d)``.
    k_unit : float
        Exclusion radius of the same constraint set in the input box.
    """

    basis: np.ndarray
    density: float
    chi: float
    k_unit: float


def fixed_k_basis(
    box: Box, kset: KSet, m: int, k_fixed: float, n_particles: int
) -> FixedK:
    """Return the cell in which the first m wavevectors are those below K.

    Fractional coordinates are unchanged by the change of cell: the
    constraint set depends only on the integer vectors n. ``m`` must be a
    shell end below M (the first unconstrained shell must be in ``kset``).
    With ``k_unit = sqrt((k_sq[m - 1] + k_sq[m]) / 2)``, the basis is
    ``box.basis * (k_unit / k_fixed)``. Postcondition:
    ``enumerate_kvectors(basis, 0.0, k_fixed).n`` holds exactly the rows
    ``kset.n[:m]`` (as a set of rows; ties inside a shell may be ordered
    differently).

    Raises
    ------
    ValueError
        If m is not a shell end, m < 1, m == M, k_fixed <= 0,
        n_particles < 2 or ``kset.k_inner != 0``.
    """
    m_total = int(kset.n.shape[0])
    if kset.k_inner != 0.0:
        raise ValueError(f"kset.k_inner must be 0, got {kset.k_inner}")
    if n_particles < 2:
        raise ValueError(f"n_particles must be >= 2, got {n_particles}")
    if not k_fixed > 0.0:
        raise ValueError(f"k_fixed must be positive, got {k_fixed}")
    if not 1 <= m < m_total:
        raise ValueError(f"need 1 <= m < M = {m_total}, got m = {m}")
    if m not in shell_ends(kset):
        raise ValueError(f"m = {m} lies inside a shell of equal |k|")
    k_unit = math.sqrt((float(kset.k_sq[m - 1]) + float(kset.k_sq[m])) / 2.0)
    basis = np.asarray(box.basis, dtype=np.float64) * (k_unit / k_fixed)
    dim = basis.shape[0]
    density = float(n_particles / abs(np.linalg.det(basis)))
    assert math.isfinite(density) and density > 0.0, "degenerate scaled basis"
    count = enumerate_kvectors(basis, 0.0, k_fixed).n.shape[0]
    assert count == m, f"re-enumeration found {count} vectors, expected {m}"
    return FixedK(
        basis=basis,
        density=density,
        chi=chi_from_count(m, n_particles, dim),
        k_unit=k_unit,
    )
