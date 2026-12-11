#!/usr/bin/env python3

"""
Property tests of sequential constraint addition with the real minimizer.

Every run uses the default ``energy_fn`` (``truncated_energy``) and
``capacity_for``; ground states are checked with the NumPy oracle or with an
energy built independently by ``make_stealthy_energy``. Systems are the
cubic boxes (8, 1), (8, 2), (12, 2), (12, 3) at chi <= 0.3, so jitted code is
compiled a handful of times only.

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import dataclasses
import functools
from typing import Dict, List, Optional, Tuple

# ----- numerics -----
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

# ----- project -----
from oracle import structure_factor
from tolerances import ATOL_VMAP_S, RTOL_VMAP_E
from xla_cco.box import Box, cubic_box
from xla_cco.energy import make_stealthy_energy
from xla_cco.kvectors import KSet, chi_from_count, enumerate_kvectors
from xla_cco.minimize.constraints import (
    constraint_schedule,
    fixed_k_basis,
    shell_ends,
)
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

# (N, d) -> K: cubic box of side N^(1/d), shells |n|^2 <= 4, 2, 4, 2 (M = 2, 4, 6, 9)
K_OUTER: Dict[Tuple[int, int], float] = {
    (8, 1): 2.0,
    (8, 2): 4.0,
    (12, 2): 3.8,
    (12, 3): 4.3,
}
CHI_MAX = 0.3  # the brief's bound on chi = M / (d (N - 1))
ENERGY_TOL = 1e-20  # ground-state criterion Phi < ENERGY_TOL
S_TOL = 1e-18  # oracle bound on S(k) of a ground state (Phi < 1e-20 gives S < 1e-20)
CFG = SequentialSettings(lbfgs=LBFGSSettings(energy_tol=ENERGY_TOL))
# a small L-BFGS budget makes some relaxations fail: retries, kicks and freezes
CFG_TIGHT = SequentialSettings(
    lbfgs=LBFGSSettings(energy_tol=ENERGY_TOL, max_evals_per_pass=20), retries=1
)
ATOL_DISP = 1e-10  # displacements of states equal to ATOL_VMAP_S, in spacings

Record = List[Tuple[int, int, np.ndarray, np.ndarray]]

# ============================================================
# STRATEGIES AND HELPERS
# ============================================================

SYSTEMS = st.sampled_from(sorted(K_OUTER))
SEEDS = st.integers(0, 2**31 - 1)
CONFIGS = st.sampled_from([CFG, CFG_TIGHT])


@functools.cache
def _system(n: int, d: int) -> Tuple[Box, KSet]:
    """Return (cubic box, k-set below K_OUTER[(n, d)]); chi <= CHI_MAX."""
    box = cubic_box(n, d)
    kset = enumerate_kvectors(np.asarray(box.basis), 0.0, K_OUTER[(n, d)])
    m_total = int(kset.n.shape[0])
    assert 2 <= m_total <= 9, f"unexpected M = {m_total}"
    assert chi_from_count(m_total, n, d) <= CHI_MAX, "chi above the brief's bound"
    return box, kset


def _poisson(seed: int, b: int, n: int, d: int) -> np.ndarray:
    """Return (b, n, d) uniform fractional starts from a seeded generator."""
    assert b >= 1 and n >= 1, "need b, n >= 1"
    out = np.random.default_rng(seed).uniform(size=(b, n, d))
    assert out.dtype == np.float64, "starts must be float64"
    return out


def _run(
    shape: Tuple[int, int],
    s0: np.ndarray,
    schedule: np.ndarray,
    cfg: SequentialSettings = CFG,
    m_start: int = 0,
    member_ids: Optional[np.ndarray] = None,
) -> Tuple[SequentialResult, Record]:
    """Run ``sequential_relax`` with defaults; return (result, on_step record)."""
    box, kset = _system(*shape)
    record: Record = []

    def hook(step: int, m: int, s: np.ndarray, advanced: np.ndarray) -> None:
        record.append((step, m, s.copy(), advanced.copy()))

    res = sequential_relax(
        box, kset, s0, cfg, schedule, m_start, hook, member_ids=member_ids
    )
    assert len(record) <= schedule.size, "on_step is called once per step at most"
    return res, record


def _max_s(s: np.ndarray, n_vectors: np.ndarray) -> float:
    """Largest oracle S(k) of ``s`` (n, d) over the rows of ``n_vectors``."""
    assert n_vectors.ndim == 2 and n_vectors.shape[0] >= 1, "need wavevectors"
    values = structure_factor(np.asarray(s, dtype=np.float64), n_vectors)
    assert np.all(np.isfinite(values)), "oracle S must be finite"
    return float(values.max())


def _mod1_dist(a: np.ndarray, b: np.ndarray) -> float:
    """Largest |a - b| modulo 1 (fractional coordinates on the torus)."""
    assert a.shape == b.shape, "shapes must agree"
    delta = np.asarray(a) - np.asarray(b)
    return float(np.max(np.abs(delta - np.round(delta))))


# ============================================================
# GROUND STATES
# ============================================================


@pytest.mark.critical
@settings(deadline=None, max_examples=12)
@given(shape=SYSTEMS, seed=SEEDS)
@example(shape=(12, 3), seed=0)
def test_on_step_states_are_oracle_ground_states(
    shape: Tuple[int, int], seed: int
) -> None:
    """Every advanced state at count m has oracle S(k) < 1e-18 on kset.n[:m]."""
    n, d = shape
    _, kset = _system(n, d)
    sched = constraint_schedule(kset, "vector")
    res, record = _run(shape, _poisson(seed, 2, n, d), sched)
    assert [m for _, m, _, _ in record] == sched.tolist()
    for step, m, s, advanced in record:
        assert np.array_equal(advanced, res.energy[step] < ENERGY_TOL)
        for i in np.flatnonzero(advanced):
            assert _max_s(s[i], kset.n[:m]) < S_TOL, (step, m, i)
    assert np.any([adv.any() for _, _, _, adv in record]), "nothing was checked"


@pytest.mark.critical
@settings(deadline=None, max_examples=12)
@given(shape=SYSTEMS, seed=SEEDS, data=st.data())
@example(shape=(12, 2), seed=1, data=None)
def test_alive_final_states_are_ground_states_of_independent_energy(
    shape: Tuple[int, int], seed: int, data: Optional[st.DataObject]
) -> None:
    """Alive members end with Phi < 1e-20 under make_stealthy_energy(kset[:m_stop])."""
    n, d = shape
    box, kset = _system(n, d)
    m_total = int(kset.n.shape[0])
    m_stop = m_total if data is None else data.draw(st.integers(1, m_total))
    sched = constraint_schedule(kset, "vector", m_stop=m_stop)
    res, _ = _run(shape, _poisson(seed, 2, n, d), sched)
    cut = dataclasses.replace(
        kset,
        n=kset.n[:m_stop],
        k=kset.k[:m_stop],
        k_sq=kset.k_sq[:m_stop],
        weights=kset.weights[:m_stop],
    )
    energy = make_stealthy_energy(box, cut)
    assert np.any(res.alive), "a run at chi <= 0.3 must keep a member alive"
    for i in np.flatnonzero(res.alive):
        assert res.m_reached[i] == m_stop
        assert float(energy(jnp.asarray(res.s[i]))) < ENERGY_TOL
        assert np.all((res.s[i] >= 0.0) & (res.s[i] < 1.0)), "s must be wrapped"


# ============================================================
# COMPOSITION
# ============================================================


@pytest.mark.high
@settings(deadline=None, max_examples=10)
@given(shape=SYSTEMS, seed=SEEDS, member=st.integers(0, 2), cfg=CONFIGS)
@example(shape=(8, 2), seed=0, member=2, cfg=CFG_TIGHT)
def test_member_alone_equals_member_in_batch(
    shape: Tuple[int, int], seed: int, member: int, cfg: SequentialSettings
) -> None:
    """Row i of a batch of 3 equals a run of row i alone with member_ids=[i]."""
    n, d = shape
    _, kset = _system(n, d)
    sched = constraint_schedule(kset, "vector")
    s0 = _poisson(seed, 3, n, d)
    batch, rec_b = _run(shape, s0, sched, cfg)
    alone, rec_a = _run(
        shape, s0[member : member + 1], sched, cfg, member_ids=np.array([member])
    )
    assert _mod1_dist(alone.s[0], batch.s[member]) <= ATOL_VMAP_S
    assert alone.m_reached[0] == batch.m_reached[member]
    assert alone.alive[0] == batch.alive[member]
    for name in ("attempts", "status", "n_evals"):  # (t, b) with t = schedule size
        a, b = getattr(alone, name)[:, 0], getattr(batch, name)[:, member]
        assert np.array_equal(a, b), name
    da, db = alone.displacement[:, 0], batch.displacement[:, member]
    assert np.array_equal(np.isnan(da), np.isnan(db))
    np.testing.assert_allclose(da, db, atol=ATOL_DISP)
    ea, eb = alone.energy[:, 0], batch.energy[:, member]
    assert np.array_equal(ea < ENERGY_TOL, eb < ENERGY_TOL)
    failed = ea >= ENERGY_TOL  # energy of the last (kicked) try: seed-dependent
    np.testing.assert_allclose(ea[failed], eb[failed], rtol=RTOL_VMAP_E)
    for (_, m_a, s_a, adv_a), (_, m_b, s_b, adv_b) in zip(rec_a, rec_b, strict=False):
        assert m_a == m_b and adv_a[0] == adv_b[member]
        assert _mod1_dist(s_a[0], s_b[member]) <= ATOL_VMAP_S


@pytest.mark.high
@settings(deadline=None, max_examples=10)
@given(shape=SYSTEMS, seed=SEEDS, data=st.data())
@example(shape=(12, 3), seed=4, data=None)
def test_split_run_equals_single_run(
    shape: Tuple[int, int], seed: int, data: Optional[st.DataObject]
) -> None:
    """0 -> m_1 then m_1 -> M (starts = first result) equals 0 -> M exactly."""
    n, d = shape
    _, kset = _system(n, d)
    m_total = int(kset.n.shape[0])
    m_1 = 1 if data is None else data.draw(st.integers(1, m_total - 1))
    s0 = _poisson(seed, 2, n, d)
    whole, rec_w = _run(shape, s0, constraint_schedule(kset, "vector"))
    first, rec_1 = _run(shape, s0, constraint_schedule(kset, "vector", m_stop=m_1))
    assume(bool(np.all(first.alive)))  # a frozen member is no ground state at m_1
    sched_2 = constraint_schedule(kset, "vector", m_start=m_1)
    second, rec_2 = _run(shape, first.s, sched_2, m_start=m_1)
    assert np.array_equal(second.s, whole.s)
    assert np.array_equal(second.m_reached, whole.m_reached)
    assert np.array_equal(second.alive, whole.alive)
    assert np.array_equal(np.concatenate([first.counts, second.counts]), whole.counts)
    for name in ("energy", "status", "n_evals", "attempts", "displacement"):
        joined = np.concatenate([getattr(first, name), getattr(second, name)])
        assert np.array_equal(joined, getattr(whole, name), equal_nan=True), name
    assert len(rec_1) + len(rec_2) == len(rec_w)
    for (_, m_a, s_a, adv_a), (_, m_b, s_b, adv_b) in zip(
        rec_1 + rec_2, rec_w, strict=True
    ):
        assert m_a == m_b and np.array_equal(adv_a, adv_b)
        assert np.array_equal(s_a, s_b)


@pytest.mark.high
@settings(deadline=None, max_examples=10)
@given(
    shape=SYSTEMS,
    seed=SEEDS,
    mode=st.sampled_from(["shell", "stride"]),
    stride=st.integers(2, 4),
)
@example(shape=(12, 3), seed=2, mode="shell", stride=2)
def test_shell_and_stride_schedules_reach_ground_states(
    shape: Tuple[int, int], seed: int, mode: str, stride: int
) -> None:
    """Coarse schedules end in ground states at every count and reach M like vector."""
    n, d = shape
    _, kset = _system(n, d)
    sched = constraint_schedule(kset, mode, stride=stride)
    s0 = _poisson(seed, 2, n, d)
    res, record = _run(shape, s0, sched)
    vec, _ = _run(shape, s0, constraint_schedule(kset, "vector"))
    assert np.array_equal(res.m_reached, vec.m_reached)
    assert np.all(res.alive) and np.all(res.m_reached == kset.n.shape[0])
    assert [m for _, m, _, _ in record] == sched.tolist()
    for _, m, s, advanced in record:
        assert np.all(advanced)
        for i in range(s.shape[0]):
            assert _max_s(s[i], kset.n[:m]) < S_TOL, (mode, m, i)


# ============================================================
# BOOKKEEPING
# ============================================================


def _check_bookkeeping(
    res: SequentialResult, record: Record, cfg: SequentialSettings, m_start: int
) -> None:
    """Assert the documented invariants of the per-member and per-step fields."""
    counts = res.counts
    t, b = res.attempts.shape
    assert t == counts.size and res.energy.shape == res.status.shape == (t, b)
    assert np.all(np.isin(res.m_reached, np.append(counts, m_start)))
    assert np.array_equal(res.alive, res.m_reached == counts[-1])
    assert np.all((res.attempts >= 0) & (res.attempts <= 1 + cfg.retries))
    advanced = np.zeros((t, b), dtype=bool)
    for step, _, _, adv in record:
        advanced[step] = adv
    assert np.array_equal(res.energy < cfg.lbfgs.energy_tol, advanced)
    assert np.array_equal(np.isfinite(res.displacement), advanced)
    assert np.all(res.displacement[advanced] >= 0.0)
    tried = res.attempts > 0
    assert np.array_equal(tried, res.status != STATUS_NOT_ATTEMPTED)
    assert np.array_equal(tried, ~np.isnan(res.energy))
    assert np.all(res.n_evals[~tried] == 0) and np.all(res.n_evals >= res.attempts)
    assert np.all(res.attempts[tried & ~advanced] == 1 + cfg.retries)
    for i in range(b):
        steps = np.flatnonzero(advanced[:, i])
        last = counts[steps[-1]] if steps.size else m_start
        assert res.m_reached[i] == last
        # a member is tried at a step iff it advanced at every earlier step
        alive_before = np.concatenate([[True], np.cumprod(advanced[:-1, i]) > 0])
        assert np.array_equal(tried[:, i], alive_before)
    assert len(record) == int(np.sum(tried.any(axis=1))), "one hook call per step run"


@pytest.mark.high
@settings(deadline=None, max_examples=15)
@given(
    shape=SYSTEMS,
    seed=SEEDS,
    cfg=CONFIGS,
    mode=st.sampled_from(["vector", "shell", "stride"]),
    stop=st.integers(0, 8),
    start=st.integers(0, 8),
)
@example(shape=(12, 3), seed=0, cfg=CFG_TIGHT, mode="vector", stop=8, start=0)
# m_start = 6 with a first-step failure: member 0 fails at m = 7 and keeps
# m_reached = 6, member 1 advances to 7. Found by a scan of seeds 0-7: two
# uniform starts of 12 points in d = 3 (_poisson) relaxed to m = 6 with CFG,
# then run on from m_start = 6 with CFG_TIGHT, as this test does; seed 3
# gives both outcomes
@example(shape=(12, 3), seed=3, cfg=CFG_TIGHT, mode="vector", stop=8, start=6)
def test_bookkeeping_invariants(
    shape: Tuple[int, int],
    seed: int,
    cfg: SequentialSettings,
    mode: str,
    stop: int,
    start: int,
) -> None:
    """m_reached, alive, attempts, energy and displacement agree with on_step.

    ``stop`` and ``start`` pick m_stop = 1 + stop mod M and m_start = start
    mod m_stop, so every pair 0 <= m_start < m_stop <= M can be drawn.
    """
    n, d = shape
    _, kset = _system(n, d)
    m_total = int(kset.n.shape[0])
    m_stop = 1 + stop % m_total
    m_start = start % m_stop
    s0 = _poisson(seed, 2, n, d)
    if m_start > 0:  # ground-state starts at m_start from a first run
        pre, _ = _run(shape, s0, constraint_schedule(kset, m_stop=m_start))
        assume(bool(np.all(pre.alive)))
        s0 = pre.s
    sched = constraint_schedule(kset, mode, stride=2, m_start=m_start, m_stop=m_stop)
    res, record = _run(shape, s0, sched, cfg, m_start=m_start)
    assert np.array_equal(res.counts, sched)
    _check_bookkeeping(res, record, cfg, m_start)
    assert [m for _, m, _, _ in record] == sched[: len(record)].tolist()
    assert record, "a non-empty schedule runs its first step"
    assert np.array_equal(record[-1][2], res.s), "last hook state is the final state"
    for (_, _, s_prev, _), (_, _, s, adv) in zip(record, record[1:], strict=False):
        assert np.array_equal(s[~adv], s_prev[~adv]), "frozen members do not move"


# ============================================================
# FIXED EXCLUSION RADIUS
# ============================================================


@pytest.mark.critical
@settings(deadline=None, max_examples=10)
@given(
    shape=SYSTEMS,
    seed=SEEDS,
    k_fixed=st.floats(0.5, 20.0, allow_nan=False),
    data=st.data(),
)
@example(shape=(12, 2), seed=0, k_fixed=1.0, data=None)
def test_fixed_k_cell_constraints_vanish_at_shell_end(
    shape: Tuple[int, int], seed: int, k_fixed: float, data: Optional[st.DataObject]
) -> None:
    """At a shell end m < M, S(k) < 1e-18 on the k-set below k_fixed of the new cell."""
    n, d = shape
    box, kset = _system(n, d)
    ends = shell_ends(kset)[:-1]
    assert ends.size >= 1, "every system has a shell end below M"
    m_e = int(ends[0] if data is None else data.draw(st.sampled_from(ends.tolist())))
    res, _ = _run(
        shape, _poisson(seed, 1, n, d), constraint_schedule(kset, "shell", m_stop=m_e)
    )
    assert res.alive[0] and res.m_reached[0] == m_e
    fixed = fixed_k_basis(box, kset, m_e, k_fixed, n)
    there = enumerate_kvectors(fixed.basis, 0.0, k_fixed)
    assert there.n.shape[0] == m_e
    assert _max_s(res.s[0], there.n) < S_TOL
