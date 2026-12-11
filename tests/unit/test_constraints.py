#!/usr/bin/env python3

"""
Example tests of the growing constraint sets: shell ends, schedules, padded
capacities, the energy of the first m wavevectors and the fixed-K cell.

Reference values are hand-counted on the square cell N = 16, d = 2 (side 4,
k = (pi / 2) n), whose k-set below |n| = 3 holds the half-space shells
|n|^2 = 1, 2, 4, 5, 8, 9 with 2, 2, 2, 4, 2, 2 vectors (M = 14).

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import dataclasses
import logging
import math
from typing import Dict, List, Tuple

# ----- numerics -----
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

# ----- project -----
from tolerances import RTOL_KERNEL_E, RTOL_KERNEL_F
from xla_cco.box import Box, cubic_box
from xla_cco.energy import StealthyEnergy, make_stealthy_energy
from xla_cco.kvectors import (
    KSet,
    chi_from_count,
    enumerate_kvectors,
    k_outer_from_ka,
    ka_from_chi,
)
from xla_cco.minimize.constraints import (
    capacity_for,
    constraint_schedule,
    count_at_chi,
    fixed_k_basis,
    shell_ends,
    truncated_energy,
)

# ============================================================
# HELPERS
# ============================================================

N_SQ = 16  # square cell: side 4, reciprocal spacing pi / 2
B_SQ = math.pi / 2.0
# hand count of the half-space shells |n|^2 -> number of vectors (|n| <= 3)
SHELLS_SQ: Dict[int, int] = {1: 2, 2: 2, 4: 2, 5: 4, 8: 2, 9: 2}
ENDS_SQ = [2, 4, 6, 10, 12, 14]


def _square() -> Tuple[Box, KSet]:
    """Return the square cell N = 16 and its k-set to |n| <= 3 (M = 14)."""
    box = cubic_box(N_SQ, 2)
    kset = enumerate_kvectors(np.asarray(box.basis), 0.0, B_SQ * math.sqrt(9.5))
    assert kset.n.shape == (14, 2), "hand count of the square k-set"
    return box, kset


def _rows(n: np.ndarray) -> set:
    """Return the rows of an integer array as a set of tuples."""
    return {tuple(int(c) for c in row) for row in n}


def _first_rows(kset: KSet, m: int) -> KSet:
    """Return the k-set cut to its first m rows."""
    return dataclasses.replace(
        kset,
        n=kset.n[:m],
        k=kset.k[:m],
        k_sq=kset.k_sq[:m],
        weights=kset.weights[:m],
    )


def _empty_kset(d: int) -> KSet:
    """Return a k-set with no rows."""
    return KSet(
        n=np.zeros((0, d), dtype=np.int64),
        k=np.zeros((0, d)),
        k_sq=np.zeros(0),
        weights=np.zeros(0),
        k_inner=0.0,
        k_outer=1.0,
    )


# ============================================================
# SHELL ENDS
# ============================================================


@pytest.mark.high
def test_shell_ends_square_cell_groups_by_integer_norm() -> None:
    _, kset = _square()
    norms = np.sum(kset.n * kset.n, axis=1)
    _, counts = np.unique(norms, return_counts=True)  # norms are sorted
    expected = np.cumsum(counts)
    ends = shell_ends(kset)
    assert ends.dtype == np.int64
    np.testing.assert_array_equal(ends, expected)
    np.testing.assert_array_equal(ends, ENDS_SQ)  # hand count
    assert ends[-1] == kset.n.shape[0]


@pytest.mark.high
def test_shell_ends_smallest_ksets() -> None:
    # 1D: one vector below 1.5 (2 pi / L); 2D square: one shell of two vectors
    one = enumerate_kvectors(
        np.asarray(cubic_box(5, 1).basis), 0.0, 1.5 * 2 * np.pi / 5
    )
    np.testing.assert_array_equal(shell_ends(one), [1])
    two = enumerate_kvectors(np.asarray(cubic_box(N_SQ, 2).basis), 0.0, B_SQ * 1.2)
    np.testing.assert_array_equal(shell_ends(two), [2])
    empty = shell_ends(_empty_kset(2))
    assert empty.shape == (0,) and empty.dtype == np.int64


@pytest.mark.high
def test_shell_ends_rtol_merges_near_equal_shells() -> None:
    kset = dataclasses.replace(
        _empty_kset(1),
        n=np.array([[1], [2], [3]], dtype=np.int64),
        k=np.zeros((3, 1)),
        k_sq=np.array([1.0, 1.0 + 1e-14, 2.0]),
        weights=np.ones(3),
    )
    np.testing.assert_array_equal(shell_ends(kset), [2, 3])
    np.testing.assert_array_equal(shell_ends(kset, rtol=0.0), [1, 2, 3])


@pytest.mark.medium
def test_shell_ends_errors() -> None:
    _, kset = _square()
    with pytest.raises(ValueError):
        shell_ends(kset, rtol=-1e-12)
    unsorted = dataclasses.replace(kset, k_sq=kset.k_sq[::-1].copy())
    with pytest.raises(ValueError):
        shell_ends(unsorted)


# ============================================================
# SCHEDULES
# ============================================================


@pytest.mark.high
def test_constraint_schedule_hand_checked_values() -> None:
    _, kset = _square()
    cases: List[Tuple[Dict[str, object], List[int]]] = [
        ({}, list(range(1, 15))),
        ({"mode": "vector", "m_start": 9, "m_stop": 12}, [10, 11, 12]),
        ({"mode": "shell"}, ENDS_SQ),
        ({"mode": "shell", "m_start": 3, "m_stop": 11}, [4, 6, 10, 11]),
        ({"mode": "shell", "m_start": 4, "m_stop": 6}, [6]),
        ({"mode": "shell", "m_start": 10, "m_stop": 11}, [11]),
        ({"mode": "stride", "stride": 4}, [4, 8, 12, 14]),
        ({"mode": "stride", "stride": 3, "m_start": 2, "m_stop": 10}, [5, 8, 10]),
        ({"mode": "stride", "stride": 4, "m_start": 2, "m_stop": 10}, [6, 10]),
        ({"mode": "stride", "stride": 20}, [14]),
    ]
    for kwargs, expected in cases:
        got = constraint_schedule(kset, **kwargs)  # type: ignore[arg-type]
        assert got.dtype == np.int64, kwargs
        np.testing.assert_array_equal(got, expected, err_msg=str(kwargs))


@pytest.mark.high
def test_constraint_schedule_empty_when_start_equals_stop() -> None:
    _, kset = _square()
    for mode in ("vector", "shell", "stride"):
        for m in (0, 3, 14):
            got = constraint_schedule(kset, mode=mode, stride=2, m_start=m, m_stop=m)
            assert got.shape == (0,) and got.dtype == np.int64
    got = constraint_schedule(kset, mode="shell", m_start=14)
    assert got.shape == (0,)


@pytest.mark.medium
def test_constraint_schedule_errors() -> None:
    _, kset = _square()
    bad: List[Dict[str, object]] = [
        {"m_start": -1},
        {"m_start": 5, "m_stop": 4},
        {"m_stop": 15},
        {"m_start": 15},
        {"mode": "shells"},
        {"mode": "stride", "stride": 0},
        {"mode": "stride", "stride": -2},
    ]
    for kwargs in bad:
        with pytest.raises(ValueError):
            constraint_schedule(kset, **kwargs)  # type: ignore[arg-type]


# ============================================================
# CAPACITY
# ============================================================


@pytest.mark.medium
def test_capacity_for_default_values() -> None:
    for m, expected in [(0, 64), (1, 64), (64, 64), (65, 80), (80, 80), (81, 100)]:
        got = capacity_for(m)
        assert got == expected and isinstance(got, int), m
    # c = 64, 80, 100, 125, ceil(156.25) = 157
    assert capacity_for(126) == 157
    assert capacity_for(5, growth=2.0, base=1) == 8


@pytest.mark.medium
def test_capacity_for_errors() -> None:
    for kwargs in (
        {"m": -1},
        {"m": 3, "growth": 1.0},
        {"m": 3, "growth": 0.5},
        {"m": 3, "growth": float("nan")},
        {"m": 3, "base": 0},
    ):
        with pytest.raises(ValueError):
            capacity_for(**kwargs)  # type: ignore[arg-type]


# ============================================================
# TRUNCATED ENERGY
# ============================================================


@pytest.mark.critical
def test_truncated_energy_matches_factory_on_first_rows() -> None:
    box, kset = _square()
    rng = np.random.default_rng(7)
    s = jnp.asarray(rng.uniform(size=(N_SQ, 2)))
    cases = [(m, None, None) for m in range(1, 15)]
    cases += [(5, 48, None), (14, 14, None), (6, 64, 4), (13, 100, 7)]
    for m, capacity, chunk in cases:
        # reference: shell ends re-enumerated below the next shell (independent
        # of slicing); other counts by cutting the k-set to its first m rows
        if m in ENDS_SQ:
            q = sorted(SHELLS_SQ)[ENDS_SQ.index(m)]
            cut = B_SQ * math.sqrt(q + 0.5)
            ref_set = enumerate_kvectors(np.asarray(box.basis), 0.0, cut)
            assert ref_set.n.shape[0] == m
        else:
            ref_set = _first_rows(kset, m)
        ref = make_stealthy_energy(box, ref_set, chunk_size=chunk)
        energy = truncated_energy(box, kset, m, capacity=capacity, chunk_size=chunk)
        cap = capacity_for(m) if capacity is None else capacity
        assert isinstance(energy, StealthyEnergy)
        assert energy.n_vectors.shape == (cap, 2) and energy.weights.shape == (cap,)
        assert energy.n_max is None and energy.chunk_size == chunk
        np.testing.assert_array_equal(np.asarray(energy.n_vectors)[:m], kset.n[:m])
        np.testing.assert_array_equal(np.asarray(energy.n_vectors)[m:], 0.0)
        np.testing.assert_array_equal(np.asarray(energy.weights)[:m], 1.0)
        np.testing.assert_array_equal(np.asarray(energy.weights)[m:], 0.0)
        assert float(energy.volume) == pytest.approx(16.0, rel=1e-15)
        val, grad = energy.value_and_grad(s)
        rval, rgrad = ref.value_and_grad(s)
        np.testing.assert_allclose(float(val), float(rval), rtol=RTOL_KERNEL_E)
        scale = float(np.abs(np.asarray(rgrad)).max())
        np.testing.assert_allclose(
            np.asarray(grad), np.asarray(rgrad), rtol=0, atol=RTOL_KERNEL_F * scale
        )


@pytest.mark.medium
def test_truncated_energy_errors() -> None:
    box, kset = _square()
    for m, capacity in [(0, None), (-1, None), (15, None), (5, 4), (14, 13)]:
        with pytest.raises(ValueError):
            truncated_energy(box, kset, m, capacity=capacity)


def _compiles(caplog: pytest.LogCaptureFixture, name: str) -> int:
    msgs = [r.getMessage() for r in caplog.records]
    return sum(1 for m in msgs if "Compiling" in m and name in m)


def _truncated_probe(energy: StealthyEnergy, s: jax.Array) -> Tuple[jax.Array, ...]:
    """Jitted (Phi, dPhi/ds) with the energy as an argument (name is unique)."""
    return tuple(energy.value_and_grad(s))


@pytest.mark.medium
def test_truncated_energy_same_capacity_compiles_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    box, kset = _square()
    probe = eqx.filter_jit(_truncated_probe)
    s = jnp.asarray(np.random.default_rng(3).uniform(size=(N_SQ, 2)))
    values = []
    with jax.log_compiles(), caplog.at_level(logging.WARNING):
        for m in (3, 4, 5):
            values.append(
                float(probe(truncated_energy(box, kset, m, capacity=24), s)[0])
            )
        n_compiles = _compiles(caplog, "_truncated_probe")
        probe(truncated_energy(box, kset, 5, capacity=32), s)  # new shape
        n_after = _compiles(caplog, "_truncated_probe")
    assert n_compiles == 1, "same capacity must compile once"
    assert n_after == 2, "the log filter must see a new capacity compile"
    # the three energies differ, so the cached executable saw the new rows
    assert values[0] <= values[1] <= values[2] and values[0] < values[2]


# ============================================================
# FIXED EXCLUSION RADIUS
# ============================================================


@pytest.mark.critical
def test_fixed_k_basis_reenumerates_first_rows_square_cell() -> None:
    box, kset = _square()
    norms = sorted(SHELLS_SQ)
    k_fixed = 1.7
    for idx, m in enumerate(ENDS_SQ[:-1]):
        fk = fixed_k_basis(box, kset, m, k_fixed, N_SQ)
        assert fk.basis.dtype == np.float64 and isinstance(fk.basis, np.ndarray)
        # hand values: k_unit between the shells |n|^2 = q_idx and q_{idx + 1}
        k_unit = B_SQ * math.sqrt((norms[idx] + norms[idx + 1]) / 2.0)
        assert fk.k_unit == pytest.approx(k_unit, rel=1e-14)
        side = 4.0 * k_unit / k_fixed
        np.testing.assert_allclose(fk.basis, side * np.eye(2), rtol=1e-14, atol=0)
        assert fk.density == pytest.approx(N_SQ / side**2, rel=1e-14)
        assert fk.density == pytest.approx(
            N_SQ / abs(np.linalg.det(fk.basis)), rel=1e-14
        )
        assert fk.chi == pytest.approx(m / (2 * (N_SQ - 1)), rel=1e-15)
        assert fk.chi == chi_from_count(m, N_SQ, 2)
        again = enumerate_kvectors(fk.basis, 0.0, k_fixed)
        assert again.n.shape == (m, 2)
        assert _rows(again.n) == _rows(kset.n[:m])


@pytest.mark.medium
def test_fixed_k_basis_errors() -> None:
    box, kset = _square()
    for m, k_fixed, n_part in [
        (3, 1.0, 16),  # inside the shell |n|^2 = 2
        (5, 1.0, 16),  # inside the shell |n|^2 = 5
        (14, 1.0, 16),  # m == M
        (15, 1.0, 16),  # beyond M
        (0, 1.0, 16),  # m < 1
        (2, 0.0, 16),  # k_fixed <= 0
        (2, -1.0, 16),
        (2, 1.0, 1),  # n_particles < 2
    ]:
        with pytest.raises(ValueError):
            fixed_k_basis(box, kset, m, k_fixed, n_part)
    shifted = dataclasses.replace(kset, k_inner=0.1)
    with pytest.raises(ValueError):
        fixed_k_basis(box, shifted, 2, 1.0, 16)


# ============================================================
# COUNT AT A CHI
# ============================================================


@pytest.mark.critical
def test_count_at_chi_square_cell_hand_values() -> None:
    # d = 2: K(chi)^2 = 16 pi chi; in units of (pi / 2)^2 the bound on |n|^2 is
    # 64 chi / pi: chi = 0.01 -> 0.20, 0.1 -> 2.04, 0.2 -> 4.07, 1/3 -> 6.79,
    # 0.4 -> 8.15 (the k-set holds |n|^2 <= 9)
    box, kset = _square()
    for chi, want in [(0.01, 0), (0.1, 4), (0.2, 6), (1.0 / 3.0, 10), (0.4, 12)]:
        assert 64.0 * chi / math.pi < 9.0, "the k-set reaches beyond K(chi)"
        got = count_at_chi(box, kset, chi, N_SQ)
        assert isinstance(got, int) and got == want, chi
        k_chi = math.sqrt(16.0 * math.pi * chi)
        direct = enumerate_kvectors(np.asarray(box.basis), 0.0, k_chi)
        assert direct.n.shape[0] == want, chi
        assert want == 0 or want in ENDS_SQ


@pytest.mark.high
def test_count_at_chi_at_another_density() -> None:
    # 64 particles in the side-4 cell (density 4): K(chi) of the package at
    # density 4, enumerated directly; Ka / a does not depend on the density,
    # so the count is that of 16 particles, 16 pi chi in d = 2
    box, kset = _square()
    for chi in (0.05, 0.1, 0.2, 0.3):
        k_chi = k_outer_from_ka(ka_from_chi(chi, 4.0, 2), 4.0, 2)
        assert k_chi == pytest.approx(math.sqrt(16.0 * math.pi * chi), rel=1e-14)
        want = enumerate_kvectors(np.asarray(box.basis), 0.0, k_chi).n.shape[0]
        assert count_at_chi(box, kset, chi, 64) == want
        assert count_at_chi(box, kset, chi, N_SQ) == want


@pytest.mark.medium
def test_count_at_chi_errors() -> None:
    box, kset = _square()
    for chi in (0.0, -0.1, float("nan")):
        with pytest.raises(ValueError, match="chi"):
            count_at_chi(box, kset, chi, N_SQ)
    with pytest.raises(ValueError, match="k_inner"):
        count_at_chi(box, dataclasses.replace(kset, k_inner=0.1), 0.1, N_SQ)
    # chi = 0.5: |n|^2 < 10.19 needs the shell |n|^2 = 10, beyond the k-set
    for chi in (0.5, 2.0, float("inf")):
        with pytest.raises(ValueError, match="certif"):
            count_at_chi(box, kset, chi, N_SQ)
    with pytest.raises(ValueError, match="certif"):
        count_at_chi(box, _empty_kset(2), 0.1, N_SQ)
    with pytest.raises(ValueError, match="n_particles"):
        count_at_chi(box, kset, 0.1, 1)
