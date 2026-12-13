#!/usr/bin/env python3

"""
Property tests of the growing constraint sets over random cubic and sheared
cells: shell ends, schedules, padded capacities, the energy of the first m
wavevectors against the NumPy oracle, and the fixed-K cell.

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
from typing import Any, Optional, Tuple

# ----- numerics -----
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

# ----- project -----
import oracle
from strategies import boxes, chunk_sizes, dims, fractional_configs
from tolerances import RTOL_KERNEL_E, RTOL_KERNEL_F
from xla_cco.box import Box, cubic_box
from xla_cco.kvectors import KSet, enumerate_kvectors, k_outer_from_ka, ka_from_chi
from xla_cco.minimize.constraints import (
    SCHEDULE_MODES,
    SHELL_RTOL,
    capacity_for,
    constraint_schedule,
    count_at_chi,
    fixed_k_basis,
    shell_ends,
    truncated_energy,
)

# ============================================================
# STRATEGIES
# ============================================================

EPS = float(np.finfo(np.float64).eps)


@st.composite
def cubic_bases(draw: Any) -> np.ndarray:
    """Draw the basis of ``cubic_box(N, d)`` for d in {1, 2, 3}."""
    n = draw(st.sampled_from((2, 7, 16, 40, 64)))
    return np.asarray(cubic_box(n, draw(dims())).basis)


@st.composite
def ksets(
    draw: Any, cubic_only: bool = False, factor: Tuple[float, float] = (0.3, 4.0)
) -> Tuple[np.ndarray, KSet]:
    """Draw (basis, k-set): a cubic or sheared cell, K = f 2 pi / |det|^(1/d)."""
    cubic = cubic_only or draw(st.booleans())
    basis = draw(cubic_bases()) if cubic else draw(boxes())
    scale = abs(float(np.linalg.det(basis))) ** (1.0 / basis.shape[0])
    f = draw(st.floats(factor[0], factor[1], allow_nan=False))
    return basis, enumerate_kvectors(basis, 0.0, f * 2.0 * math.pi / scale)


def _rows(n: np.ndarray) -> set:
    """Return the rows of an integer array as a set of tuples."""
    return {tuple(int(c) for c in row) for row in n}


# ============================================================
# SHELL ENDS
# ============================================================


@pytest.mark.high
@settings(deadline=None)
@given(ksets(), st.sampled_from((0.0, SHELL_RTOL, 1e-6)))
def test_shell_ends_partition_into_equal_shells(
    case: Tuple[np.ndarray, KSet], rtol: float
) -> None:
    _, kset = case
    k_sq, m_total = kset.k_sq, kset.n.shape[0]
    ends = shell_ends(kset, rtol=rtol)
    assert ends.dtype == np.int64
    if m_total == 0:
        assert ends.shape == (0,)
        return
    assert np.all(np.diff(ends) > 0) and ends[0] >= 1 and ends[-1] == m_total
    starts = np.concatenate([[0], ends[:-1]])
    for lo, hi in zip(starts, ends, strict=True):
        shell = k_sq[lo:hi]
        # inside: neighbours within rtol; across the end: a gap above rtol
        assert np.all(shell[1:] <= shell[:-1] * (1.0 + rtol))
        if hi < m_total:
            assert k_sq[hi] > k_sq[hi - 1] * (1.0 + rtol)
        if rtol == SHELL_RTOL:
            assert shell.max() <= shell.min() * (1.0 + rtol)


@pytest.mark.high
@settings(deadline=None)
@given(ksets(cubic_only=True))
def test_shell_ends_cubic_cell_group_integer_norms(
    case: Tuple[np.ndarray, KSet],
) -> None:
    # in a cubic cell |k|^2 = (2 pi / L)^2 n . n: shells are the integer norms,
    # even where n . n has several decompositions (rounded |k|^2 differ by ulps)
    _, kset = case
    norms = np.sum(kset.n * kset.n, axis=1)
    _, counts = np.unique(norms, return_counts=True)
    np.testing.assert_array_equal(shell_ends(kset), np.cumsum(counts))


# ============================================================
# SCHEDULES
# ============================================================


@pytest.mark.high
@settings(deadline=None)
@given(ksets(), st.sampled_from(SCHEDULE_MODES), st.integers(1, 20), st.data())
def test_constraint_schedule_bounds_and_modes(
    case: Tuple[np.ndarray, KSet], mode: str, stride: int, data: st.DataObject
) -> None:
    _, kset = case
    m_total = kset.n.shape[0]
    m_stop = data.draw(st.integers(0, m_total))
    m_start = data.draw(st.integers(0, m_stop))
    stop_arg: Optional[int] = m_stop
    if m_stop == m_total and data.draw(st.booleans()):
        stop_arg = None
    out = constraint_schedule(kset, mode, stride, m_start, stop_arg)
    assert out.dtype == np.int64 and out.ndim == 1
    if m_start == m_stop:
        assert out.size == 0
        return
    assert np.all(np.diff(out) > 0)
    assert out[0] > m_start and out[-1] == m_stop
    if mode == "vector":
        assert out.size == m_stop - m_start
    elif mode == "shell":
        ends = shell_ends(kset)
        inside = ends[(ends > m_start) & (ends <= m_stop)]
        assert set(out[:-1].tolist()) <= set(ends.tolist())
        assert set(inside.tolist()) <= set(out.tolist())  # no shell end skipped
    else:
        steps = np.diff(np.concatenate([[m_start], out]))
        assert np.all(steps[:-1] == stride) and 1 <= steps[-1] <= stride


# ============================================================
# CAPACITY
# ============================================================

GROWTHS = st.floats(1.1, 3.0, allow_nan=False)
BASES = st.integers(1, 100)


@pytest.mark.medium
@settings(deadline=None)
@given(st.integers(0, 20_000), GROWTHS, BASES)
def test_capacity_for_bounds_monotone_fixed_point(
    m: int, growth: float, base: int
) -> None:
    cap = capacity_for(m, growth, base)
    assert isinstance(cap, int) and cap >= m and cap >= base
    assert capacity_for(m + 1, growth, base) >= cap
    assert capacity_for(cap, growth, base) == cap
    if m > base:  # padding beyond base stays below 1 - 1 / growth of the rows
        assert (cap - m) / cap <= 1.0 - 1.0 / growth


@pytest.mark.medium
@settings(deadline=None)
@given(st.integers(1, 1000), GROWTHS, BASES)
def test_capacity_for_logarithmic_count(m_max: int, growth: float, base: int) -> None:
    caps = {capacity_for(m, growth, base) for m in range(1, m_max + 1)}
    if m_max <= base:
        assert caps == {base}
    else:
        assert len(caps) <= math.log(m_max / base) / math.log(growth) + 2


# ============================================================
# TRUNCATED ENERGY
# ============================================================


@pytest.mark.critical
@settings(deadline=None)
@given(st.data())
def test_truncated_energy_matches_oracle_first_m(data: st.DataObject) -> None:
    basis = data.draw(boxes())
    d = basis.shape[0]
    s = data.draw(fractional_configs(n_grid=(1, 2, 7, 16), dim=d))
    vol = abs(float(np.linalg.det(basis)))
    f = data.draw(st.floats(0.6, 2.5, allow_nan=False))
    kset = enumerate_kvectors(basis, 0.0, f * 2.0 * math.pi / vol ** (1.0 / d))
    m_total = kset.n.shape[0]
    assume(m_total >= 1)
    m = data.draw(st.integers(1, m_total))
    capacity = data.draw(st.one_of(st.none(), st.integers(m, m + 40)))
    chunk = data.draw(chunk_sizes())
    box = Box(jnp.asarray(basis))
    energy = truncated_energy(box, kset, m, capacity=capacity, chunk_size=chunk)
    cap = capacity_for(m) if capacity is None else capacity
    assert energy.n_vectors.shape == (cap, d)
    val, grad = energy.value_and_grad(jnp.asarray(s))
    n_first = kset.n[:m].astype(np.float64)
    ref = oracle.energy(s, n_first, kset.weights[:m], vol)
    # E ~ m N / V for random s: an absolute floor at that scale covers cancellation
    floor = RTOL_KERNEL_E * m * s.shape[0] / vol
    np.testing.assert_allclose(float(val), ref, rtol=RTOL_KERNEL_E, atol=floor)
    ref_f = oracle.cartesian_forces(s, n_first, kset.weights[:m], basis, vol)
    got_f = np.asarray(box.cartesian_forces(grad))
    np.testing.assert_allclose(
        got_f,
        ref_f,
        rtol=RTOL_KERNEL_F,
        atol=RTOL_KERNEL_F * max(1.0, np.abs(ref_f).max()),
    )


# ============================================================
# FIXED EXCLUSION RADIUS
# ============================================================


@pytest.mark.critical
@settings(deadline=None)
@given(
    ksets(factor=(1.5, 3.5)),
    st.floats(0.3, 30.0, allow_nan=False),
    st.integers(2, 500),
    st.data(),
)
def test_fixed_k_basis_reenumeration_and_scaling(
    case: Tuple[np.ndarray, KSet],
    k_fixed: float,
    n_particles: int,
    data: st.DataObject,
) -> None:
    basis, kset = case
    ends = shell_ends(kset)
    assume(ends.size >= 2)
    m = data.draw(st.sampled_from(ends[:-1].tolist()))
    fk = fixed_k_basis(Box(jnp.asarray(basis)), kset, m, k_fixed, n_particles)
    again = enumerate_kvectors(fk.basis, 0.0, k_fixed)
    assert again.n.shape[0] == m and _rows(again.n) == _rows(kset.n[:m])
    # k_unit separates the last constrained shell from the first free one
    assert math.sqrt(kset.k_sq[m - 1]) < fk.k_unit < math.sqrt(kset.k_sq[m])
    np.testing.assert_allclose(
        fk.basis, basis * fk.k_unit / k_fixed, rtol=4 * EPS, atol=0
    )
    det = abs(float(np.linalg.det(fk.basis)))
    assert det * fk.density == pytest.approx(n_particles, rel=1e-13)
    assert fk.chi == pytest.approx(m / (basis.shape[0] * (n_particles - 1)), rel=1e-15)


# ============================================================
# COUNT AT A CHI
# ============================================================


@st.composite
def populated_boxes(draw: Any) -> Tuple[Box, int]:
    """Draw (box, N): a cubic or sheared cell scaled to density in [0.5, 2]."""
    d = draw(dims())
    n = draw(st.integers(2, 150))
    basis = np.asarray(cubic_box(n, d).basis) if draw(st.booleans()) else draw(boxes(d))
    rho = draw(st.floats(0.5, 2.0, allow_nan=False))
    vol = abs(float(np.linalg.det(basis)))
    return Box(jnp.asarray(basis * (n / (rho * vol)) ** (1.0 / d))), n


def _k_of(box: Box, chi: float, n: int) -> float:
    """K(chi) of the package at the density n / V of the box."""
    density, d = n / float(box.volume), box.dim
    return k_outer_from_ka(ka_from_chi(chi, density, d), density, d)


@pytest.mark.critical
@settings(deadline=None, max_examples=60)
@given(
    populated_boxes(),
    st.floats(0.0, 0.9, exclude_min=True, allow_nan=False),
    st.floats(0.5, 2.0, allow_nan=False),
    st.floats(1e-6, 1.0, allow_nan=False),  # frac * chi > 0: no underflow (D-130)
)
@example((Box(jnp.asarray([[2.0]])), 2), 0.5, 2.0, 1e-6)  # D-130 repro, smallest frac
def test_count_at_chi_equals_direct_enumeration(
    case: Tuple[Box, int], chi: float, reach: float, frac: float
) -> None:
    """The count of |k| < K(chi), a shell end, rising in chi; refused when the
    k-set ends below K(chi)."""
    box, n = case
    basis = np.asarray(box.basis)
    k_chi = _k_of(box, chi, n)
    kset = enumerate_kvectors(basis, 0.0, reach * k_chi)
    if kset.n.shape[0] == 0 or kset.k_sq[-1] < k_chi * k_chi:
        with pytest.raises(ValueError, match="certif"):
            count_at_chi(box, kset, chi, n)
        return
    got = count_at_chi(box, kset, chi, n)
    want = enumerate_kvectors(basis, 0.0, k_chi).n.shape[0]
    assert isinstance(got, int) and got == want
    assert got == 0 or got in shell_ends(kset).tolist()
    assert got < kset.n.shape[0]  # the k-set holds the first |k| >= K(chi)
    assert count_at_chi(box, kset, frac * chi, n) <= got  # non-decreasing in chi
