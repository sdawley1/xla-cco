#!/usr/bin/env python3

"""
Tests of the sequential-constraint driver: retry and freeze policy with an
injected (scripted) minimizer, the displacement and kick helpers, and short
runs with the real minimizer.

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import dataclasses
import math
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Tuple

# ----- numerics -----
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

# ----- project -----
from strategies import boxes, dims, fractional_configs
from systems import small_system
from tolerances import ATOL_VMAP_S
from xla_cco.box import Box, cubic_box
from xla_cco.energy import StealthyEnergy, make_stealthy_energy
from xla_cco.kvectors import KSet
from xla_cco.minimize import sequential
from xla_cco.minimize.lbfgs import LBFGSSettings
from xla_cco.minimize.result import STATUS_ENERGY_TOL, STATUS_STAGNATED
from xla_cco.minimize.sequential import (
    STATUS_NOT_ATTEMPTED,
    SequentialResult,
    SequentialSettings,
    displacements,
    kicked,
    sequential_relax,
)

# ============================================================
# CONSTANTS
# ============================================================

CAPACITY = 64  # stand-in for capacity_for (owned by another module)
N_FAKE, D_FAKE, B_FAKE = 5, 2, 3  # scripted runs: cubic box of 5 particles
SHIFT = 0.01  # the scripted minimizer moves every coordinate by SHIFT * m
ROUND_TRIP = 1e-12  # wrap / shift round trips of O(1) values (a few ulp)
N_REAL, D_REAL, K_REAL = 12, 2, 4.5  # real runs: 10 wavevectors (|n|^2 <= 5)

Hook = List[Tuple[int, int, np.ndarray, np.ndarray]]

# ============================================================
# FIXTURES AND FAKES
# ============================================================


def _capacity(m: int, growth: float = 1.25, base: int = 64) -> int:
    """Fixed padded length (stand-in for ``constraints.capacity_for``)."""
    return CAPACITY


@pytest.fixture(scope="module", autouse=True)
def _fixed_capacity() -> Iterator[None]:
    """Replace ``capacity_for`` in the driver for every test of the module."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sequential, "capacity_for", _capacity)
        yield


class _Marker:
    """Stand-in energy of count m, callable with a scripted value."""

    def __init__(
        self, m: int, capacity: int, value: Callable[[np.ndarray], float]
    ) -> None:
        self.m = m
        self.capacity = capacity
        self.value = value

    def __call__(self, s: Any) -> float:
        return self.value(np.asarray(s))


class _EnergyFn:
    """``energy_fn`` stand-in recording (box, kset, m, capacity) per call."""

    def __init__(self, value: Callable[[np.ndarray], float] = lambda s: 0.0) -> None:
        self.value = value
        self.calls: List[Tuple[Any, Any, int, int]] = []

    def __call__(self, box: Box, kset: KSet, m: int, capacity: int) -> _Marker:
        self.calls.append((box, kset, m, capacity))
        return _Marker(m, capacity, self.value)


class _Out(NamedTuple):
    s: np.ndarray
    energy: np.ndarray
    status: np.ndarray
    n_evals: np.ndarray


class _Call(NamedTuple):
    m: int
    tries: int  # relaxations at this count before this one
    starts: Any
    lbfgs: Any
    chunk_iters: int


class _FakeRelax:
    """``relax`` stand-in.

    Every lane ends at start + SHIFT * m (unwrapped). Row i fails its first
    ``plan[(m, i)]`` tries at count m with energy 1 + try and
    STATUS_STAGNATED; try j at a count reports 10**j evaluations per lane.
    """

    def __init__(self, plan: Optional[Dict[Tuple[int, int], int]] = None) -> None:
        self.plan = {} if plan is None else plan
        self.calls: List[_Call] = []

    def __call__(
        self, energy: _Marker, starts: Any, lbfgs: Any, chunk_iters: int
    ) -> _Out:
        j = sum(1 for c in self.calls if c.m == energy.m)
        self.calls.append(_Call(energy.m, j, starts, lbfgs, chunk_iters))
        s = np.asarray(starts)
        b = s.shape[0]
        fail = np.array([self.plan.get((energy.m, i), 0) > j for i in range(b)])
        return _Out(
            s=s + SHIFT * energy.m,
            energy=np.where(fail, 1.0 + j, 0.0),
            status=np.where(fail, STATUS_STAGNATED, STATUS_ENERGY_TOL),
            n_evals=np.full(b, 10**j, dtype=np.int64),
        )


def _fake_system(b: int = B_FAKE, seed: int = 0) -> Tuple[Box, KSet, np.ndarray]:
    """Box, 6-vector k-set and starts; particle 0 sits next to the x = 1 face."""
    box, kset, _ = small_system(N_FAKE, D_FAKE, 6.0)
    assert kset.n.shape[0] == 6
    s0 = np.random.default_rng(seed).uniform(size=(b, N_FAKE, D_FAKE))
    s0[:, 0, 0] = 0.995  # crosses the face at the first step: result must wrap
    return box, kset, s0


def _recorder(hook: Hook, scribble: bool = False) -> Callable[..., None]:
    """``on_step`` that stores copies; optionally overwrites what it got."""

    def on_step(step: int, m: int, s: np.ndarray, advanced: np.ndarray) -> None:
        hook.append((step, m, s.copy(), advanced.copy()))
        if scribble:
            s[...] = -1.0
            advanced[...] = ~advanced

    return on_step


def _mod1_close(a: np.ndarray, b: np.ndarray, atol: float = ROUND_TRIP) -> bool:
    """True when a and b agree modulo 1 to ``atol``."""
    diff = np.asarray(a) - np.asarray(b)
    return bool(np.max(np.abs(diff - np.round(diff))) <= atol)


def _run(
    plan: Optional[Dict[Tuple[int, int], int]] = None,
    cfg: Optional[SequentialSettings] = None,
    schedule: Tuple[int, ...] = (1, 2, 3),
    b: int = B_FAKE,
    value: Callable[[np.ndarray], float] = lambda s: 0.0,
    **kw: Any,
) -> Tuple[SequentialResult, _FakeRelax, _EnergyFn, Hook, np.ndarray, Box]:
    """Scripted run; returns (result, relax fake, energy fake, hook, s0, box)."""
    box, kset, s0 = _fake_system(b)
    relax_fn, energy_fn = _FakeRelax(plan), _EnergyFn(value)
    hook: Hook = []
    res = sequential_relax(
        box,
        kset,
        s0,
        SequentialSettings() if cfg is None else cfg,
        np.asarray(schedule, dtype=np.int64),
        on_step=_recorder(hook),
        relax_fn=relax_fn,
        energy_fn=energy_fn,
        **kw,
    )
    return res, relax_fn, energy_fn, hook, s0, box


# ============================================================
# DRIVER WITH A SCRIPTED MINIMIZER
# ============================================================


@pytest.mark.high
def test_success_path_advances_every_member() -> None:
    """Every member advances at every step; fields, hook and calls are as documented."""
    box, kset, s0 = _fake_system()
    relax_fn, energy_fn = _FakeRelax(), _EnergyFn()
    hook: Hook = []
    cfg = SequentialSettings(chunk_iters=17)
    sched = np.array([1, 2, 3], dtype=np.int64)
    b, t = B_FAKE, sched.size
    res = sequential_relax(
        box,
        kset,
        s0,
        cfg,
        sched,
        on_step=_recorder(hook, scribble=True),
        relax_fn=relax_fn,
        energy_fn=energy_fn,
    )
    layout = {
        "s": ((b, N_FAKE, D_FAKE), np.float64),
        "m_reached": ((b,), np.int64),
        "alive": ((b,), np.bool_),
        "counts": ((t,), np.int64),
        "energy": ((t, b), np.float64),
        "status": ((t, b), np.int64),
        "n_evals": ((t, b), np.int64),
        "attempts": ((t, b), np.int64),
        "displacement": ((t, b), np.float64),
    }
    for name, (shape, dtype) in layout.items():
        arr = getattr(res, name)
        assert isinstance(arr, np.ndarray), name
        assert arr.shape == shape and arr.dtype == dtype, name
    assert np.array_equal(res.counts, sched) and np.all(res.alive)
    assert np.all(res.m_reached == 3) and np.all(res.attempts == 1)
    assert np.all(res.status == STATUS_ENERGY_TOL) and np.all(res.energy == 0.0)
    assert np.all(res.n_evals == 1)
    # uniform shift SHIFT m per axis, box side sqrt(5), spacing (V / N)^(1/2) = 1
    disp = SHIFT * sched * math.sqrt(D_FAKE) * math.sqrt(N_FAKE)
    np.testing.assert_allclose(
        res.displacement, np.repeat(disp[:, None], b, axis=1), rtol=ROUND_TRIP
    )
    cum = SHIFT * np.cumsum(sched)
    assert res.s.min() >= 0.0 and res.s.max() < 1.0, "states must be wrapped"
    assert _mod1_close(res.s, s0 + cum[-1])
    # hook: once per step, copies (scribbling on them changed nothing above)
    assert [h[0] for h in hook] == [0, 1, 2] and [h[1] for h in hook] == [1, 2, 3]
    for (step, m, s_h, adv), c in zip(hook, cum, strict=True):
        assert isinstance(step, int) and isinstance(m, int)
        assert s_h.shape == (b, N_FAKE, D_FAKE) and _mod1_close(s_h, s0 + c)
        assert adv.dtype == np.bool_ and adv.shape == (b,) and np.all(adv)
    # calls: energy per count, relax with the settings, first starts = s0
    assert [c[2:] for c in energy_fn.calls] == [(m, CAPACITY) for m in (1, 2, 3)]
    assert all(c[0] is box and c[1] is kset for c in energy_fn.calls)
    assert len(relax_fn.calls) == 3
    assert all(c.lbfgs is cfg.lbfgs and c.chunk_iters == 17 for c in relax_fn.calls)
    assert np.array_equal(np.asarray(relax_fn.calls[0].starts), s0)


@pytest.mark.high
def test_capacity_uses_settings_growth() -> None:
    """The energy at count m is built with capacity_for(m, capacity_growth)."""
    seen: List[Tuple[int, float]] = []

    def capacity(m: int, growth: float = 1.25, base: int = 64) -> int:
        seen.append((m, growth))
        return 70 + m

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sequential, "capacity_for", capacity)
        _, _, energy_fn, _, _, _ = _run(cfg=SequentialSettings(capacity_growth=1.5))
    assert seen == [(1, 1.5), (2, 1.5), (3, 1.5)]
    assert [c[2:] for c in energy_fn.calls] == [(1, 71), (2, 72), (3, 73)]


@pytest.mark.high
@settings(deadline=None, max_examples=40)
@given(
    retries=st.integers(0, 3),
    member=st.integers(0, B_FAKE - 1),
    fail_step=st.integers(0, 3),
    m_start=st.integers(0, 2),
)
def test_failed_member_is_retried_then_frozen(
    retries: int, member: int, fail_step: int, m_start: int
) -> None:
    """A member failing every try is retried `retries` times, then frozen."""
    sched = m_start + np.arange(1, 5)
    m_fail = int(sched[fail_step])
    res, relax_fn, _, hook, s0, _ = _run(
        {(m_fail, member): 99},
        SequentialSettings(retries=retries),
        tuple(sched.tolist()),
        m_start=m_start,
    )
    tries = 1 + retries
    assert sum(1 for c in relax_fn.calls if c.m == m_fail) == tries
    assert len(relax_fn.calls) == 3 + tries
    at = (fail_step, member)
    assert res.attempts[at] == tries and res.n_evals[at] == sum(
        10**j for j in range(tries)
    )
    assert res.energy[at] == 1.0 + retries and res.status[at] == STATUS_STAGNATED
    assert np.isnan(res.displacement[at])
    later = slice(fail_step + 1, None)
    assert np.all(np.isnan(res.energy[later, member]))
    assert np.all(res.status[later, member] == STATUS_NOT_ATTEMPTED)
    assert np.all(res.n_evals[later, member] == 0)
    assert np.all(res.attempts[later, member] == 0)
    assert np.all(np.isnan(res.displacement[later, member]))
    assert np.all(res.attempts[:fail_step, member] == 1)
    assert np.all(res.status[:fail_step, member] == STATUS_ENERGY_TOL)
    reached = m_start if fail_step == 0 else int(sched[fail_step - 1])
    assert res.m_reached[member] == reached and not res.alive[member]
    assert _mod1_close(res.s[member], s0[member] + SHIFT * np.sum(sched[:fail_step]))
    others = np.arange(B_FAKE) != member
    assert np.all(res.alive[others]) and np.all(res.m_reached[others] == sched[-1])
    assert np.all(res.attempts[:, others] == 1) and np.all(res.n_evals[:, others] == 1)
    assert _mod1_close(res.s[others], s0[others] + SHIFT * np.sum(sched))
    advanced = np.array([h[3][member] for h in hook])
    assert np.array_equal(advanced, np.arange(4) < fail_step)
    first_other = 0 if member != 0 else 1
    for c in relax_fn.calls:
        if c.m > m_fail:  # frozen row: a copy of the first relaxed row
            rows = np.asarray(c.starts)
            assert np.array_equal(rows[member], rows[first_other])


@pytest.mark.high
def test_retry_that_succeeds_advances_member() -> None:
    """A member failing once and passing on the first retry advances (2 attempts)."""
    res, relax_fn, _, hook, _, box = _run({(2, 0): 1})
    assert res.attempts[1].tolist() == [2, 1, 1]
    assert res.n_evals[1, 0] == 11 and res.energy[1, 0] == 0.0
    assert res.status[1, 0] == STATUS_ENERGY_TOL
    assert np.all(res.alive) and np.all(res.m_reached == 3) and bool(hook[1][3][0])
    retry = [c for c in relax_fn.calls if c.m == 2][1]
    prev, new = hook[0][2][0], hook[1][2][0]
    assert _mod1_close(new, np.asarray(retry.starts)[0] + SHIFT * 2)
    # median minimum-image distance in the cubic box (side sqrt 5, spacing 1)
    delta = new - prev
    delta = delta - np.round(delta)
    dist = np.sqrt(np.sum((delta * math.sqrt(N_FAKE)) ** 2, axis=1))
    np.testing.assert_allclose(res.displacement[1, 0], np.median(dist), rtol=1e-12)
    assert abs(res.displacement[1, 0] - res.displacement[1, 1]) > 1e-6, "kicked"


@pytest.mark.high
def test_retry_starts_are_seeded_kicks() -> None:
    """Retry starts are the documented kicks; idle rows copy the first relaxed row."""
    cfg = SequentialSettings(retries=3, kick=2e-2, kick_growth=2.0, seed=7)
    res, relax_fn, _, hook, _, box = _run({(2, 1): 1, (2, 2): 99}, cfg)
    for c in relax_fn.calls:
        assert isinstance(c.starts, jax.Array) and c.starts.dtype == jnp.float64
        assert c.starts.shape == (B_FAKE, N_FAKE, D_FAKE)
    last = hook[0][2]
    at2 = [c for c in relax_fn.calls if c.m == 2]
    assert [c.tries for c in at2] == [0, 1, 2, 3]
    assert np.array_equal(np.asarray(at2[0].starts), last)
    relaxed = {1: [1, 2], 2: [2], 3: [2]}
    for c in at2[1:]:
        a, rows = c.tries, np.asarray(c.starts)
        rms = cfg.kick * cfg.kick_growth ** (a - 1)
        for i in relaxed[a]:
            rng = np.random.default_rng([7, i, 2, a])
            assert np.array_equal(rows[i], kicked(last[i], box, rms, rng))
        for i in set(range(B_FAKE)) - set(relaxed[a]):
            assert np.array_equal(rows[i], rows[relaxed[a][0]])
    at3 = np.asarray(relax_fn.calls[-1].starts)
    assert relax_fn.calls[-1].m == 3 and np.array_equal(at3[:2], hook[1][2][:2])
    assert np.array_equal(at3[2], at3[0])
    assert res.attempts[1].tolist() == [1, 2, 4] and res.alive.tolist() == [1, 1, 0]


@pytest.mark.high
def test_member_ids_seed_the_retries() -> None:
    """With member_ids, the retry generator of row i uses member_ids[i]."""
    cfg = SequentialSettings(retries=2, kick=3e-2, seed=5)
    ids = np.array([7, 3])
    _, relax_fn, _, hook, _, box = _run({(2, 0): 99}, cfg, b=2, member_ids=ids)
    last = hook[0][2]
    retries = [c for c in relax_fn.calls if c.m == 2][1:]
    assert len(retries) == 2
    for c in retries:
        rms = cfg.kick * cfg.kick_growth ** (c.tries - 1)
        want = kicked(last[0], box, rms, np.random.default_rng([5, 7, 2, c.tries]))
        assert np.array_equal(np.asarray(c.starts)[0], want)
        index_seeded = kicked(last[0], box, rms, np.random.default_rng([5, 0, 2, 1]))
        assert not np.array_equal(np.asarray(c.starts)[0], index_seeded)


@pytest.mark.high
def test_member_alone_with_its_id_gets_the_same_retries() -> None:
    """Row 1 of a batch run alone with member_ids=[1] gets the same retry starts."""
    cfg = SequentialSettings(retries=2, seed=11)
    box, kset, s0 = _fake_system()
    plan = {(2, 1): 99, (2, 0): 1}
    starts = []
    for rows, ids, row in (([0, 1, 2], None, 1), ([1], np.array([1]), 0)):
        relax_fn = _FakeRelax(
            {(m, rows.index(i)): k for (m, i), k in plan.items() if i in rows}
        )
        sequential_relax(
            box,
            kset,
            s0[rows],
            cfg,
            np.array([1, 2, 3]),
            relax_fn=relax_fn,
            energy_fn=_EnergyFn(),
            member_ids=ids,
        )
        retry = [np.asarray(c.starts)[row] for c in relax_fn.calls if c.m == 2][1:]
        starts.append(retry)
    assert len(starts[0]) == len(starts[1]) == 2
    for a, b in zip(starts[0], starts[1], strict=True):
        assert np.array_equal(a, b)


@pytest.mark.medium
def test_all_members_frozen_stops_the_loop() -> None:
    """Once no member is alive, neither relax_fn nor energy_fn is called again."""
    plan = {(2, 0): 99, (2, 1): 99}
    res, relax_fn, energy_fn, hook, _, _ = _run(
        plan, SequentialSettings(retries=1), (1, 2, 3, 4), b=2
    )
    assert len(relax_fn.calls) == 3 and [c[2] for c in energy_fn.calls] == [1, 2]
    assert len(hook) == 2 and not np.any(hook[1][3])
    assert not np.any(res.alive) and np.all(res.m_reached == 1)
    assert np.all(res.status[2:] == STATUS_NOT_ATTEMPTED)
    assert np.all(np.isnan(res.energy[2:])) and np.all(np.isnan(res.displacement[2:]))
    assert np.all(res.attempts[2:] == 0) and np.all(res.n_evals[2:] == 0)


@pytest.mark.medium
def test_empty_schedule() -> None:
    """An empty schedule relaxes nothing: all alive at m_start, (0, b) logs."""
    for m_start, n_energy in ((0, 0), (2, 1)):
        res, relax_fn, energy_fn, hook, s0, _ = _run(schedule=(), m_start=m_start)
        assert relax_fn.calls == [] and hook == []
        assert len(energy_fn.calls) == n_energy  # the m_start precondition only
        assert np.all(res.alive) and np.all(res.m_reached == m_start)
        assert res.counts.shape == (0,) and res.counts.dtype == np.int64
        for name in ("energy", "status", "n_evals", "attempts", "displacement"):
            assert getattr(res, name).shape == (0, B_FAKE), name
        assert np.array_equal(res.s, s0)


def _expect_error(
    exc: type,
    cfg: Optional[SequentialSettings] = None,
    schedule: Any = (1, 2),
    m_start: int = 0,
    s0: Optional[np.ndarray] = None,
    value: Callable[[np.ndarray], float] = lambda s: 0.0,
    match: Optional[str] = None,
    member_ids: Any = None,
) -> None:
    """Assert that one call raises ``exc`` before any relaxation."""
    box, kset, start = _fake_system()
    relax_fn = _FakeRelax()
    with pytest.raises(exc, match=match):
        sequential_relax(
            box,
            kset,
            start if s0 is None else s0,
            SequentialSettings() if cfg is None else cfg,
            np.asarray(schedule),
            m_start=m_start,
            relax_fn=relax_fn,
            energy_fn=_EnergyFn(value),
            member_ids=member_ids,
        )
    assert relax_fn.calls == []


@pytest.mark.medium
def test_input_errors() -> None:
    """Every documented ValueError / TypeError, raised before any relaxation."""
    lbfgs = LBFGSSettings
    for cfg in (
        SequentialSettings(lbfgs=lbfgs(energy_tol=0.0)),
        SequentialSettings(lbfgs=lbfgs(energy_tol=-1e-20)),
        SequentialSettings(retries=-1),
        SequentialSettings(kick=0.0),
        SequentialSettings(kick=-1e-3),
        SequentialSettings(kick_growth=0.5),
    ):
        _expect_error(ValueError, cfg=cfg)
    m_all = 6
    for sched, m_start in (
        ((1, 1), 0),
        ((2, 1), 0),
        ((0, 1), 0),
        ((2, 3), 2),
        ((m_all + 1,), 0),
        (((1, 2),), 0),
        ((1.0, 2.0), 0),
        ((1,), -1),
    ):
        _expect_error(ValueError, schedule=sched, m_start=m_start)
    shape = (B_FAKE, N_FAKE, D_FAKE)
    for bad in (
        np.zeros(shape[1:]),
        np.zeros((0,) + shape[1:]),
        np.zeros(shape[:2] + (3,)),
    ):
        _expect_error(ValueError, s0=bad)
    _expect_error(TypeError, s0=np.zeros(shape, dtype=np.float32))
    for ids in ([0, 1], [0, 1, 1], [0, -1, 2], [[0, 1, 2]], [0.0, 1.0, 2.0]):
        _expect_error(ValueError, member_ids=np.asarray(ids))


@pytest.mark.medium
def test_start_precondition_names_failing_members() -> None:
    """m_start > 0: starts above energy_tol under the first m_start vectors raise."""
    _, _, s0 = _fake_system(b=4)
    s0[:, 0, 1] = [0.1, 0.9, 0.2, 0.7]
    calls: List[float] = []

    def value(s: np.ndarray) -> float:
        calls.append(float(s[0, 1]))
        return 1.0 if s[0, 1] > 0.5 else 0.0

    _expect_error(
        ValueError, schedule=(3,), m_start=2, s0=s0, value=value, match=r"\[1, 3\]"
    )
    assert calls == [0.1, 0.9, 0.2, 0.7]
    # the threshold is START_SLACK * energy_tol (D-122): 0.5 of it passes
    limit = sequential.START_SLACK * SequentialSettings().lbfgs.energy_tol
    _expect_error(
        ValueError,
        schedule=(3,),
        m_start=2,
        s0=s0,
        value=lambda s: limit if s[0, 1] > 0.5 else 0.5 * limit,
        match=r"\[1, 3\]",
    )


# ============================================================
# REGRESSIONS: D-122 (start slack) AND D-123 (settings ranges)
# ============================================================

TOL = SequentialSettings().lbfgs.energy_tol


@pytest.mark.high
def test_regression_D122_start_within_rounding_of_tol_is_accepted() -> None:
    """D-122: a stored ground state re-evaluated just above tol is accepted.

    Re-evaluation at another capacity or batch shape moves Phi by rounding
    (measured up to 4.4e-5 relative at tol = 1e-20); such a start is a ground
    state the driver itself accepted and must not raise.
    """
    cfg = SequentialSettings(retries=0)
    res, relax_fn, energy_fn, _, _, _ = _run(
        {(3, 1): 99},
        cfg,
        schedule=(3, 4),
        m_start=2,
        value=lambda s: TOL * (1.0 + 4.4e-5),
    )
    assert energy_fn.calls[0][2:] == (2, CAPACITY)
    assert [c.m for c in relax_fn.calls] == [3, 4]
    assert res.m_reached.tolist() == [4, 2, 4]  # row 1 frozen at m_start
    assert res.alive.tolist() == [True, False, True]


_FACTORS = st.one_of(
    st.floats(0.0, 1e3), st.sampled_from([math.nan, math.inf, -math.inf])
)


@pytest.mark.medium
@settings(deadline=None, max_examples=60)
@given(f=_FACTORS)
@example(f=1.0 + 4.4e-5)
@example(f=0.9926)
@example(f=10.0)  # START_SLACK (asserted below)
@example(f=math.nan)
@example(f=math.inf)
def test_start_slack_property(f: float) -> None:
    """Starts with energy f tol are accepted iff f tol < START_SLACK tol."""
    assert sequential.START_SLACK == 10.0
    value = f * TOL
    if value < sequential.START_SLACK * TOL:  # False for nan and inf
        res, relax_fn, _, _, _, _ = _run(
            schedule=(3,), m_start=2, value=lambda s: value
        )
        assert len(relax_fn.calls) == 1 and np.all(res.m_reached == 3)
    else:
        _expect_error(
            ValueError,
            schedule=(3,),
            m_start=2,
            value=lambda s: value,
            match=r"members \[0, 1, 2\]",
        )


_BAD_SETTINGS = {
    "seed_negative": dict(seed=-1),
    "seed_float": dict(seed=1.5),
    "seed_bool": dict(seed=True),
    "retries_negative": dict(retries=-1),
    "retries_float": dict(retries=1.5),
    "retries_bool": dict(retries=True),
    "kick_zero": dict(kick=0.0),
    "kick_negative": dict(kick=-1e-3),
    "kick_inf": dict(kick=math.inf),
    "kick_nan": dict(kick=math.nan),
    "kick_growth_below_one": dict(kick_growth=0.5),
    "kick_growth_inf": dict(kick_growth=math.inf),
    "kick_growth_nan": dict(kick_growth=math.nan),
    "energy_tol_zero": dict(lbfgs=LBFGSSettings(energy_tol=0.0)),
    "energy_tol_inf": dict(lbfgs=LBFGSSettings(energy_tol=math.inf)),
    "energy_tol_nan": dict(lbfgs=LBFGSSettings(energy_tol=math.nan)),
}


@pytest.mark.medium
@pytest.mark.parametrize("bad", list(_BAD_SETTINGS.values()), ids=list(_BAD_SETTINGS))
def test_regression_D123_bad_settings_are_rejected_before_the_first_step(
    bad: Dict[str, Any],
) -> None:
    """D-123: invalid settings raise ValueError before any energy or relaxation."""
    box, kset, s0 = _fake_system()
    relax_fn, energy_fn = _FakeRelax({(3, 0): 99}), _EnergyFn()
    with pytest.raises(ValueError):
        sequential_relax(
            box,
            kset,
            s0,
            SequentialSettings(**bad),
            np.array([3, 4]),
            m_start=2,
            relax_fn=relax_fn,
            energy_fn=energy_fn,
        )
    assert energy_fn.calls == [] and relax_fn.calls == []


# ============================================================
# DISPLACEMENTS AND KICKS
# ============================================================


@st.composite
def _pair(draw: Any, diagonal: bool = False) -> Tuple[np.ndarray, ...]:
    """Draw (a, c, ia, ic, basis): two (b, n, d) batches, integer shifts, a cell."""
    d = draw(dims())
    b, n = draw(st.integers(1, 3)), draw(st.integers(1, 6))
    coord = st.floats(0.0, 1.0, exclude_max=True, allow_nan=False)
    a = draw(hnp.arrays(np.float64, (b, n, d), elements=coord))
    c = draw(hnp.arrays(np.float64, (b, n, d), elements=coord))
    ints = st.integers(-3, 3)
    ia = draw(hnp.arrays(np.int64, (b, n, d), elements=ints))
    ic = draw(hnp.arrays(np.int64, (b, n, d), elements=ints))
    if diagonal:
        side = st.floats(0.5, 2.0, allow_nan=False)
        basis = np.diag(draw(hnp.arrays(np.float64, d, elements=side)))
    else:
        basis = draw(boxes(dim=d))
    return a, c, ia, ic, basis


def _box(basis: np.ndarray) -> Box:
    return Box(basis=jnp.asarray(basis, dtype=jnp.float64))


@pytest.mark.high
@settings(deadline=None)
@given(data=_pair())
def test_displacements_zero_for_identical_inputs(data: Tuple[np.ndarray, ...]) -> None:
    """displacements(a, a) is exactly zero, shape (b,)."""
    a, _, _, _, basis = data
    out = displacements(a, a.copy(), _box(basis))
    assert out.shape == (a.shape[0],) and out.dtype == np.float64
    assert np.all(out == 0.0)


@pytest.mark.high
@settings(deadline=None)
@given(data=_pair(diagonal=True))
def test_displacements_invariant_under_integer_shifts(
    data: Tuple[np.ndarray, ...],
) -> None:
    """Adding integers to either input changes nothing (up to rounding)."""
    a, c, ia, ic, basis = data
    box = _box(basis)
    ref = displacements(a, c, box)
    assert ref.shape == (a.shape[0],)
    # a + ia rounds to the float grid of |x| <= 4: <= 4.4e-16 per coordinate
    for x, y in ((a + ia, c), (a, c + ic), (a + ia, c + ic)):
        np.testing.assert_allclose(displacements(x, y, box), ref, rtol=0, atol=1e-12)


@pytest.mark.high
@settings(deadline=None)
@given(
    d=dims(),
    n=st.integers(1, 8),
    n_box=st.integers(1, 50),
    b=st.integers(1, 3),
    seed=st.integers(0, 2**32 - 1),
    shift=hnp.arrays(np.float64, 3, elements=st.floats(-0.45, 0.45)),
)
def test_displacements_uniform_shift(
    d: int, n: int, n_box: int, b: int, seed: int, shift: np.ndarray
) -> None:
    """A uniform shift c (|c_a| < 1/2) in a cubic box of n_box: |c| n^(1/d).

    Cartesian length |c| L with L = n_box^(1/d), spacing (n_box / n)^(1/d).
    """
    c = shift[:d]
    base = np.random.default_rng(seed).uniform(size=(b, n, d))
    moved = (base + c) % 1.0
    out = displacements(moved, base, cubic_box(n_box, d))
    want = float(np.linalg.norm(c)) * n ** (1.0 / d)
    assert out.shape == (b,)
    np.testing.assert_allclose(out, want, rtol=ROUND_TRIP, atol=ROUND_TRIP)


@pytest.mark.high
@settings(deadline=None)
@given(
    s=dims().flatmap(lambda d: fractional_configs(n_grid=(1, 2, 7, 16), dim=d)),
    data=st.data(),
    rms=st.floats(0.0, 2.0),
    seed=st.integers(0, 2**32 - 1),
)
def test_kicked_range_shape_determinism(
    s: np.ndarray, data: Any, rms: float, seed: int
) -> None:
    """Output in [0, 1), shape kept, a function of the generator seed."""
    box = _box(data.draw(boxes(dim=s.shape[1])))
    out = kicked(s, box, rms, np.random.default_rng(seed))
    again = kicked(s, box, rms, np.random.default_rng(seed))
    assert out.shape == s.shape and out.dtype == np.float64
    assert np.all(out >= 0.0) and np.all(out < 1.0)
    assert np.array_equal(out, again)
    if rms == 0.0:
        assert np.array_equal(out, s)


@pytest.mark.high
@settings(deadline=None, max_examples=30)
@given(
    basis=dims().flatmap(lambda d: boxes(dim=d)),
    rms=st.floats(1e-3, 0.1),
    seed=st.integers(0, 2**32 - 1),
)
def test_kicked_rms_displacement(basis: np.ndarray, rms: float, seed: int) -> None:
    """Mean squared Cartesian move is (rms (V / N)^(1/d))^2 within 5 standard errors.

    |dr|^2 = sigma^2 chi^2_d with sigma^2 = target / d, so the mean of n draws
    has standard error target sqrt(2 / d) / sqrt(n).
    """
    n, d = 3000, basis.shape[0]
    s = np.random.default_rng([seed, 1]).uniform(size=(n, d))
    out = kicked(s, _box(basis), rms, np.random.default_rng(seed))
    delta = out - s
    delta = delta - np.round(delta)
    msd = float(np.mean(np.sum((delta @ basis) ** 2, axis=1)))
    spacing = (abs(np.linalg.det(basis)) / n) ** (1.0 / d)
    target = (rms * spacing) ** 2
    se = target * math.sqrt(2.0 / d) / math.sqrt(n)
    assert abs(msd - target) <= 5.0 * se


# ============================================================
# DRIVER WITH THE REAL MINIMIZER
# ============================================================


def _cut_energy(box: Box, kset: KSet, m: int, capacity: int) -> StealthyEnergy:
    """Stealthy energy of the first m wavevectors, padded to ``capacity``."""
    cut = dataclasses.replace(
        kset,
        n=kset.n[:m],
        k=kset.k[:m],
        k_sq=kset.k_sq[:m],
        weights=kset.weights[:m],
    )
    return make_stealthy_energy(box, cut, pad_to=capacity)


def _real_run(s0: np.ndarray) -> Tuple[SequentialResult, Box, KSet]:
    box, kset, _ = small_system(N_REAL, D_REAL, K_REAL)
    n_k = int(kset.n.shape[0])
    assert 6 <= n_k <= 10
    cfg = SequentialSettings(lbfgs=LBFGSSettings(energy_tol=1e-20))
    sched = np.arange(1, n_k + 1, dtype=np.int64)
    return sequential_relax(box, kset, s0, cfg, sched, energy_fn=_cut_energy), box, kset


@pytest.mark.critical
def test_real_run_reaches_ground_states_of_full_kset() -> None:
    """Poisson starts, one vector at a time: Phi < 1e-20 under the full k-set."""
    s0 = np.random.default_rng(3).uniform(size=(2, N_REAL, D_REAL))
    res, box, kset = _real_run(s0)
    n_k = int(kset.n.shape[0])
    assert np.all(res.alive) and np.all(res.m_reached == n_k)
    full = make_stealthy_energy(box, kset)
    for s in res.s:
        assert float(full(jnp.asarray(s))) < 1e-20
    assert np.all(res.energy < 1e-20) and np.all(np.isfinite(res.displacement))


@pytest.mark.high
def test_real_member_same_alone_and_in_batch() -> None:
    """Member 0 run alone equals member 0 in a batch of 3 (vmap tolerance)."""
    s0 = np.random.default_rng(5).uniform(size=(3, N_REAL, D_REAL))
    batch, _, _ = _real_run(s0)
    alone, _, _ = _real_run(s0[:1])
    assert _mod1_close(alone.s[0], batch.s[0], ATOL_VMAP_S)
    assert alone.m_reached[0] == batch.m_reached[0]
    assert alone.alive[0] == batch.alive[0]
    assert np.array_equal(alone.attempts[:, 0], batch.attempts[:, 0])
    assert np.array_equal(alone.status[:, 0], batch.status[:, 0])
    assert np.array_equal(alone.n_evals[:, 0], batch.n_evals[:, 0])
