#!/usr/bin/env python3

"""
End-to-end tests of sequential constraint addition with the real minimizer:
the square lattice above chi = 1/2, a mixed lattice / Poisson batch, the
start precondition, reproducibility and compile counts.

Every run uses the default ``energy_fn`` (``truncated_energy``) and
``capacity_for``; expected values come from the NumPy oracle.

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
from typing import List, Tuple

# ----- numerics -----
import jax
import numpy as np
import pytest

# ----- project -----
from oracle import energy as oracle_energy
from oracle import structure_factor
from systems import square_lattice
from xla_cco.box import Box, cubic_box
from xla_cco.kvectors import KSet, chi_from_count, enumerate_kvectors
from xla_cco.minimize.constraints import constraint_schedule
from xla_cco.minimize.lbfgs import LBFGSSettings
from xla_cco.minimize.sequential import (
    STATUS_NOT_ATTEMPTED,
    SequentialResult,
    SequentialSettings,
    sequential_relax,
)

# ============================================================
# CONSTANTS
# ============================================================

N_LAT, D_LAT, SIDE = 16, 2, 4  # 4 x 4 square lattice in cubic_box(16, 2), L = 4
K_UNIT = 2.0 * math.pi / SIDE  # |k| of n = (1, 0)
K_WITH_BRAGG = K_UNIT * 4.05  # includes the Bragg shell |n| = 4, not |n|^2 = 17
K_BELOW_BRAGG = K_UNIT * 3.95  # stops at |n|^2 = 15, below the Bragg shell
M_BELOW = 22  # half-space vectors with 0 < |n|^2 < 16
BRAGG_ROWS = {(0, 4), (4, 0)}  # the Bragg shell, in k-set order (0, 4) first
ENERGY_TOL = 1e-20
S_TOL = 1e-18  # oracle bound on S(k) of a ground state
RTOL_ORACLE = 1e-12  # oracle sums of 16 unit phases, relative
CFG = SequentialSettings(
    lbfgs=LBFGSSettings(energy_tol=ENERGY_TOL, max_evals_per_pass=5000), retries=2
)
# Freeze path: no kick is ever drawn, and max_evals_per_pass = 1 ends each of the
# 3 passes (rescales) after its first L-BFGS iteration, so the whole relaxation at
# the Bragg count is at most 3 line searches from the lattice, where the gradient
# is rounding noise. Phi < 1e-20 needs every |rho_k| below 4e-10, i.e. landing on
# the ground-state manifold to ~1e-10, out of reach of 3 quasi-Newton steps from
# Phi = N whatever the rounding (scratch scan: budgets 1 to 10 and four rigid shifts
# of the lattice all end frozen at m = 22, Phi in [10.7, 14.9]).
CFG_FREEZE = SequentialSettings(
    lbfgs=LBFGSSettings(energy_tol=ENERGY_TOL, max_evals_per_pass=1), retries=0
)
RTOL_DESCENT = 1e-9  # the minimizer never raises Phi (relative rounding margin)
N_COMPILE, D_COMPILE, K_COMPILE = 10, 2, 3.5  # size used by no other test here

Record = List[Tuple[int, int, np.ndarray, np.ndarray]]

# ============================================================
# HELPERS
# ============================================================


def _lattice_system(k_outer: float) -> Tuple[Box, KSet, np.ndarray]:
    """Return (box, k-set below k_outer, (16, 2) square lattice)."""
    box = cubic_box(N_LAT, D_LAT)
    assert np.allclose(np.asarray(box.basis), SIDE * np.eye(D_LAT)), "L must be 4"
    kset = enumerate_kvectors(np.asarray(box.basis), 0.0, k_outer)
    lattice = square_lattice(SIDE)
    assert lattice.shape == (N_LAT, D_LAT), "4 x 4 lattice expected"
    return box, kset, lattice


def _run(
    box: Box,
    kset: KSet,
    s0: np.ndarray,
    schedule: np.ndarray,
) -> Tuple[SequentialResult, Record]:
    """Run ``sequential_relax`` with CFG; return (result, on_step record)."""
    record: Record = []

    def hook(step: int, m: int, s: np.ndarray, advanced: np.ndarray) -> None:
        record.append((step, m, s.copy(), advanced.copy()))

    res = sequential_relax(box, kset, s0, CFG, schedule, on_step=hook)
    assert len(record) <= schedule.size, "at most one hook call per step"
    return res, record


def _mod1_dist(a: np.ndarray, b: np.ndarray) -> float:
    """Largest |a - b| modulo 1."""
    assert a.shape == b.shape, "shapes must agree"
    delta = np.asarray(a) - np.asarray(b)
    return float(np.max(np.abs(delta - np.round(delta))))


def _max_s(s: np.ndarray, n_vectors: np.ndarray) -> float:
    """Largest oracle S(k) of ``s`` over the rows of ``n_vectors``."""
    assert n_vectors.shape[0] >= 1, "need wavevectors"
    return float(structure_factor(np.asarray(s, dtype=np.float64), n_vectors).max())


def _oracle_phi(s: np.ndarray, kset: KSet, m: int) -> float:
    """Oracle Phi = sum_k w_k |rho_k|^2 / V over the first m wavevectors (V = N)."""
    assert 1 <= m <= kset.n.shape[0], "bad count"
    return float(oracle_energy(s, kset.n[:m], kset.weights[:m], float(s.shape[0])))


# ============================================================
# SQUARE LATTICE ABOVE CHI = 1/2
# ============================================================


@pytest.mark.critical
def test_square_lattice_through_the_bragg_shell() -> None:
    """Lattice start: trivial steps below the Bragg shell, either outcome at it.

    Below |n| = 4 the lattice is an exact ground state, so every step succeeds
    at once without moving. At the first Bragg vector (0, 4), S = N gives
    Phi = N^2 / V = N on the lattice, but that count is satisfiable: shifting
    whole columns by y offsets d_a with sum_a exp(8 pi i d_a) = 0 cancels
    rho(0, 4) and keeps rho = 0 below |n| = 4. The lattice is a saddle point
    of the energy with the Bragg vector, so the unkicked try (through rounding
    noise in the gradient) or a kicked retry may escape to such a ground
    state; the test accepts either outcome and checks each with the oracle.
    The deterministic unkicked failure is the subject of the freeze test.
    """
    box, kset, lattice = _lattice_system(K_WITH_BRAGG)
    m_total = int(kset.n.shape[0])
    assert m_total == M_BELOW + 2
    assert {tuple(r) for r in kset.n[M_BELOW:].tolist()} == BRAGG_ROWS
    assert chi_from_count(M_BELOW, N_LAT, D_LAT) > 0.5
    assert _max_s(lattice, kset.n[:M_BELOW]) < S_TOL
    phi_bragg = _oracle_phi(lattice, kset, M_BELOW + 1)
    assert math.isclose(phi_bragg, N_LAT**2 / N_LAT, rel_tol=RTOL_ORACLE)
    res, record = _run(box, kset, lattice[None], constraint_schedule(kset, "vector"))
    below = slice(0, M_BELOW)
    assert np.all(res.attempts[below, 0] == 1)
    assert np.all(res.displacement[below, 0] == 0.0)
    assert np.all(res.energy[below, 0] < ENERGY_TOL)
    for _, m, s, advanced in record[:M_BELOW]:
        assert advanced[0] and _mod1_dist(s[0], lattice) == 0.0, m
    tries = int(res.attempts[M_BELOW, 0])
    assert 1 <= tries <= 1 + CFG.retries
    if not record[M_BELOW][3][0]:  # frozen at the first Bragg vector
        assert tries == 1 + CFG.retries and not res.energy[M_BELOW, 0] < ENERGY_TOL
        assert res.m_reached[0] == M_BELOW and not res.alive[0]
        assert np.isnan(res.displacement[M_BELOW, 0])
        assert _mod1_dist(res.s[0], lattice) == 0.0, "frozen on the lattice"
        return
    escaped = record[M_BELOW][2][0]
    assert _max_s(escaped, kset.n[: M_BELOW + 1]) < S_TOL
    disp = float(res.displacement[M_BELOW, 0])
    assert math.isfinite(disp) and disp > 0.0, "it left the lattice"
    last = [m for _, m, _, adv in record if adv[0]][-1]
    assert res.m_reached[0] == last and res.alive[0] == (last == m_total)
    assert _max_s(res.s[0], kset.n[:last]) < S_TOL


@pytest.mark.critical
def test_square_lattice_freezes_at_the_bragg_vector_without_retries() -> None:
    """retries = 0, tiny budget: the lattice freezes at m = 22, exactly unchanged.

    Every count below the Bragg shell succeeds at once without moving; the
    single try at (0, 4) starts on a stationary point with Phi = N and cannot
    reach Phi < 1e-20 within the budget (see CFG_FREEZE), so the member is
    frozen on the lattice and the last count is never attempted.
    """
    box, kset, lattice = _lattice_system(K_WITH_BRAGG)
    m_total = int(kset.n.shape[0])
    assert m_total == M_BELOW + 2
    e_lattice = _oracle_phi(lattice, kset, M_BELOW + 1)
    assert math.isclose(e_lattice, float(N_LAT), rel_tol=RTOL_ORACLE)
    sched = constraint_schedule(kset, "vector")
    res = sequential_relax(box, kset, lattice[None], CFG_FREEZE, sched)
    below, bragg, later = slice(0, M_BELOW), M_BELOW, slice(M_BELOW + 1, None)
    assert np.all(res.attempts[below, 0] == 1)
    assert np.all(res.displacement[below, 0] == 0.0)
    assert np.all(res.energy[below, 0] < ENERGY_TOL)
    assert res.m_reached[0] == M_BELOW and not res.alive[0]
    assert chi_from_count(int(res.m_reached[0]), N_LAT, D_LAT) > 0.5
    assert res.attempts[bragg, 0] == 1
    energy = float(res.energy[bragg, 0])
    assert ENERGY_TOL < energy <= e_lattice * (1.0 + RTOL_DESCENT)
    assert np.isnan(res.displacement[bragg, 0])
    assert np.array_equal(res.s[0], lattice), "frozen exactly on the lattice"
    assert np.all(res.status[later, 0] == STATUS_NOT_ATTEMPTED)
    assert np.all(res.attempts[later, 0] == 0) and np.all(res.n_evals[later, 0] == 0)
    assert np.all(np.isnan(res.energy[later, 0]))
    assert np.all(np.isnan(res.displacement[later, 0]))


@pytest.mark.high
def test_mixed_lattice_and_poisson_batch_below_bragg() -> None:
    """Lattice and Poisson members both reach M = 22 (chi > 1/2)."""
    box, kset, lattice = _lattice_system(K_BELOW_BRAGG)
    assert kset.n.shape[0] == M_BELOW
    poisson = np.random.default_rng(1).uniform(size=(N_LAT, D_LAT))
    sched = constraint_schedule(kset, "vector")
    res, _ = _run(box, kset, np.stack([lattice, poisson]), sched)
    assert np.all(res.alive) and np.all(res.m_reached == M_BELOW)
    assert np.all(res.attempts[:, 0] == 1) and np.all(res.displacement[:, 0] == 0.0)
    assert _mod1_dist(res.s[0], lattice) == 0.0
    assert _max_s(res.s[1], kset.n) < S_TOL
    assert _oracle_phi(res.s[1], kset, M_BELOW) < ENERGY_TOL


# ============================================================
# PRECONDITION, REPRODUCIBILITY, COMPILATION
# ============================================================


@pytest.mark.medium
def test_starts_off_the_ground_state_raise_naming_members() -> None:
    """m_start > 0 with non-ground starts raises ValueError naming those rows."""
    box, kset, lattice = _lattice_system(K_BELOW_BRAGG)
    poisson = np.random.default_rng(2).uniform(size=(2, N_LAT, D_LAT))
    assert _oracle_phi(poisson[0], kset, 5) > 1e-3, "Poisson start is no ground state"
    sched = constraint_schedule(kset, "vector", m_start=5)
    with pytest.raises(ValueError, match=r"members \[1\]"):
        sequential_relax(
            box, kset, np.stack([lattice, poisson[0], lattice]), CFG, sched, 5
        )
    with pytest.raises(ValueError, match=r"members \[1, 2\]"):
        sequential_relax(box, kset, np.stack([lattice, *poisson]), CFG, sched, 5)
    empty = np.zeros(0, dtype=np.int64)
    ok = sequential_relax(box, kset, np.stack([lattice, lattice]), CFG, empty, M_BELOW)
    assert np.all(ok.alive) and np.all(ok.m_reached == M_BELOW)


@pytest.mark.medium
def test_recorded_run_reproduces_exactly() -> None:
    """Two calls with the same inputs and seed agree bit for bit (retries included)."""
    box, kset, lattice = _lattice_system(K_WITH_BRAGG)
    poisson = np.random.default_rng(1).uniform(size=(N_LAT, D_LAT))
    s0 = np.stack([lattice, poisson])
    sched = constraint_schedule(kset, "vector")
    first, rec_1 = _run(box, kset, s0, sched)
    second, rec_2 = _run(box, kset, s0, sched)
    assert np.any(first.attempts > 1), "the run must exercise the seeded retries"
    for field in dataclasses.fields(SequentialResult):
        a, b = getattr(first, field.name), getattr(second, field.name)
        assert a.dtype == b.dtype and a.shape == b.shape, field.name
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), field.name
    assert len(rec_1) == len(rec_2)
    for a, b in zip(rec_1, rec_2, strict=True):
        assert (
            a[:2] == b[:2] and np.array_equal(a[2], b[2]) and np.array_equal(a[3], b[3])
        )


def _chunk_compiles(caplog: pytest.LogCaptureFixture) -> int:
    """Number of logged compilations of the L-BFGS chunk."""
    msgs = [r.getMessage() for r in caplog.records]
    return sum(1 for m in msgs if "Compiling" in m and "chunk_one" in m)


@pytest.mark.medium
def test_steps_at_one_capacity_compile_the_chunk_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Four or more counts sharing one capacity compile the L-BFGS chunk once."""
    box = cubic_box(N_COMPILE, D_COMPILE)
    kset = enumerate_kvectors(np.asarray(box.basis), 0.0, K_COMPILE)
    sched = constraint_schedule(kset, "vector")
    assert sched.size >= 4
    s0 = np.random.default_rng(7).uniform(size=(2, N_COMPILE, D_COMPILE))
    with jax.log_compiles(), caplog.at_level(logging.WARNING):
        res = sequential_relax(box, kset, s0, CFG, sched)
        compiles = _chunk_compiles(caplog)
    assert np.all(res.alive), "every step must have run"
    assert compiles == 1, f"chunk compiled {compiles} times over {sched.size} steps"
