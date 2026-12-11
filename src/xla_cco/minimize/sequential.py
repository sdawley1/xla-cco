#!/usr/bin/env python3

"""
Sequential constraint addition: stealthy ground states built one wavevector
at a time.

The wavevectors of a k-set are imposed in order of |k|. After each addition
every member of a batch is relaxed (``xla_cco.minimize.relax``) from its last
ground state to a ground state of the enlarged constraint set. A member whose
relaxation ends above the energy tolerance is retried from its last ground
state with a random displacement; a member that still fails is frozen at its
last ground state while the others go on. Host-side driver with NumPy
bookkeeping and no file I/O (callers store states through ``on_step``).

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import dataclasses
import math
from typing import Any, Callable, NamedTuple, Optional, Tuple

# ----- numerics -----
import jax.numpy as jnp
import numpy as np

# ----- project -----
from xla_cco._types import require_float64
from xla_cco.box import Box
from xla_cco.kvectors import KSet
from xla_cco.minimize import relax
from xla_cco.minimize.constraints import (
    CAPACITY_GROWTH,
    capacity_for,
    truncated_energy,
)
from xla_cco.minimize.lbfgs import LBFGSSettings

# ============================================================
# CONSTANTS
# ============================================================

STATUS_NOT_ATTEMPTED: int = -1  # per-step status of a member frozen earlier
# Starts at m_start > 0 are accepted below START_SLACK * energy_tol (D-122). The
# minimizer stops as soon as Phi < tol, so stored ground states sit just below tol
# (measured up to 0.9926 tol, 3.7 % above 0.9 tol), and re-evaluating one at
# another padded capacity or batch shape moves Phi by rounding (up to 4.4e-5
# relative over 784 re-checks at tol = 1e-20, more at larger N). Without slack a
# resumed run could reject a state the driver itself accepted, on every restart.
# The guard only rejects starts that are not ground states (Phi orders of
# magnitude above tol); the advance criterion stays Phi < tol.
START_SLACK: float = 10.0
StepHook = Callable[[int, int, np.ndarray, np.ndarray], None]

# ============================================================
# CONTAINERS
# ============================================================


@dataclasses.dataclass(frozen=True)
class SequentialSettings:
    """Settings of ``sequential_relax``.

    Attributes
    ----------
    lbfgs : LBFGSSettings
        Minimizer settings of every relaxation; ``lbfgs.energy_tol``
        (finite, > 0) is the ground-state criterion Phi < energy_tol.
    retries : int
        Relaxations tried again (integer >= 0), per step and member, after a
        failure.
    kick : float
        Root-mean-square displacement (finite, > 0) of a particle in the
        first retry, in units of the mean spacing (V / N)^(1/d).
    kick_growth : float
        Factor (finite, >= 1) by which the displacement grows from one retry
        to the next.
    seed : int
        Seed (integer >= 0) of the retries; the generator of one retry is
        ``np.random.default_rng([seed, member, m, attempt])`` with attempt
        = 1, 2, ... and ``member`` the member's identifier (``member_ids`` of
        ``sequential_relax``, by default its index in the batch), so a
        member's path does not depend on the batch it is in.
    capacity_growth : float
        ``growth`` of ``capacity_for`` (padded length of the energies).
    chunk_iters : int
        ``chunk_iters`` of ``relax``.
    """

    lbfgs: LBFGSSettings = LBFGSSettings(energy_tol=1e-20)
    retries: int = 3
    kick: float = 1e-3
    kick_growth: float = 3.0
    seed: int = 0
    capacity_growth: float = CAPACITY_GROWTH
    chunk_iters: int = 2_000


@dataclasses.dataclass(frozen=True)
class SequentialResult:
    """Outcome of ``sequential_relax`` for b members and t steps (NumPy).

    Attributes
    ----------
    s : np.ndarray
        (b, n, d) float64 last ground state of every member, wrapped to
        [0, 1).
    m_reached : np.ndarray
        (b,) int64 constraint count of that ground state (m_start if the
        first step failed).
    alive : np.ndarray
        (b,) bool, True where the member reached the last count of the
        schedule (all True for an empty schedule).
    counts : np.ndarray
        (t,) int64 the schedule.
    energy : np.ndarray
        (t, b) float64 energy after the last relaxation tried at that step
        (nan where the member was frozen earlier).
    status : np.ndarray
        (t, b) int64 minimizer status of that relaxation
        (``STATUS_NOT_ATTEMPTED`` where frozen earlier).
    n_evals : np.ndarray
        (t, b) int64 energy evaluations summed over the relaxations tried.
    attempts : np.ndarray
        (t, b) int64 relaxations tried (0 where frozen earlier, 1 without
        a retry, at most 1 + retries).
    displacement : np.ndarray
        (t, b) float64 median distance a particle moved from the previous
        ground state to the new one (minimum image, units of
        (V / N)^(1/d)); nan where the step failed or was not attempted.
    """

    s: np.ndarray
    m_reached: np.ndarray
    alive: np.ndarray
    counts: np.ndarray
    energy: np.ndarray
    status: np.ndarray
    n_evals: np.ndarray
    attempts: np.ndarray
    displacement: np.ndarray


# ============================================================
# HELPERS
# ============================================================


def displacements(a: np.ndarray, b: np.ndarray, box: Box) -> np.ndarray:
    """Return the median particle displacement between two batches.

    ``a`` and ``b`` are (b, n, d) fractional positions. The displacement of a
    particle is the Cartesian length of ``delta - round(delta)``, delta = a -
    b, in units of the mean spacing (V / N)^(1/d); the result is its median
    over the particles, shape (b,).
    """
    a, b = np.asarray(a), np.asarray(b)
    basis = np.asarray(box.basis, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 3, "a and b must be (b, n, d) alike"
    assert a.shape[1] >= 1 and a.shape[2] == basis.shape[0], "bad (n, d)"
    delta = a - b
    delta = delta - np.round(delta)
    dist = np.sqrt(np.sum((delta @ basis) ** 2, axis=-1))  # (b, n)
    out: np.ndarray = np.median(dist, axis=1) / _spacing(basis, a.shape[1])
    return out


def kicked(s: np.ndarray, box: Box, rms: float, rng: np.random.Generator) -> np.ndarray:
    """Return ``s`` (n, d) after an isotropic Gaussian displacement.

    Every Cartesian component of every particle moves by a normal deviate of
    standard deviation ``rms * (V / N)^(1/d) / sqrt(d)`` (so the
    root-mean-square displacement of a particle is ``rms`` mean spacings);
    the result is fractional and wrapped to [0, 1).
    """
    s = np.asarray(s, dtype=np.float64)
    basis = np.asarray(box.basis, dtype=np.float64)
    assert s.ndim == 2 and s.shape[1] == basis.shape[0], "s must be (n, d)"
    assert math.isfinite(rms) and rms >= 0.0, "rms must be finite and >= 0"
    n, d = s.shape
    sigma = rms * _spacing(basis, n) / math.sqrt(d)
    dr = sigma * rng.standard_normal(size=(n, d))
    return _wrap(s + dr @ np.linalg.inv(basis))


def _wrap(s: np.ndarray) -> np.ndarray:
    """Wrap fractional coordinates into [0, 1) (NumPy ``wrap_fractional``)."""
    assert s.dtype == np.float64, "s must be float64"
    wrapped = s - np.floor(s)
    # s - floor(s) rounds to exactly 1.0 for tiny negative s; keep strictly < 1
    out: np.ndarray = np.minimum(wrapped, np.nextafter(1.0, 0.0))
    assert out.shape == s.shape, "shape must be kept"
    return out


def _spacing(basis: np.ndarray, n: int) -> float:
    """Mean spacing (V / N)^(1/d) of n particles in the cell ``basis``."""
    assert basis.ndim == 2 and basis.shape[0] == basis.shape[1], "basis is (d, d)"
    assert n >= 1, "need at least one particle"
    volume = abs(float(np.linalg.det(basis)))
    return float((volume / n) ** (1.0 / basis.shape[0]))


# ============================================================
# VALIDATION
# ============================================================


def _is_count(x: Any) -> bool:
    """True for a non-negative integer (bool excluded)."""
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
        return False
    return bool(x >= 0)


def _check_settings(settings: SequentialSettings) -> None:
    """Raise ``ValueError`` unless every field lies in its documented range."""
    tol = settings.lbfgs.energy_tol
    if not (math.isfinite(tol) and tol > 0.0):
        raise ValueError(f"lbfgs.energy_tol must be finite and > 0, got {tol}")
    if not _is_count(settings.retries):
        raise ValueError(f"retries must be an integer >= 0, got {settings.retries!r}")
    if not _is_count(settings.seed):
        raise ValueError(f"seed must be an integer >= 0, got {settings.seed!r}")
    if not (math.isfinite(settings.kick) and settings.kick > 0.0):
        raise ValueError(f"kick must be finite and > 0, got {settings.kick}")
    growth = settings.kick_growth
    if not (math.isfinite(growth) and growth >= 1.0):
        raise ValueError(f"kick_growth must be finite and >= 1, got {growth}")


def _check_schedule(schedule: np.ndarray, m_start: int, n_k: int) -> np.ndarray:
    """Return the schedule as int64; raise ``ValueError`` unless it is valid.

    Valid: 1-D, integer (any dtype when empty), strictly increasing, inside
    (m_start, M] with 0 <= m_start <= M.
    """
    sched = np.asarray(schedule)
    if sched.ndim != 1:
        raise ValueError(f"schedule must be 1-D, got shape {sched.shape}")
    if sched.size and not np.issubdtype(sched.dtype, np.integer):
        raise ValueError(f"schedule must hold integers, got dtype {sched.dtype}")
    if not 0 <= m_start <= n_k:
        raise ValueError(f"need 0 <= m_start <= M = {n_k}, got {m_start}")
    sched = sched.astype(np.int64)
    if sched.size and (
        np.any(np.diff(sched) <= 0) or sched[0] <= m_start or sched[-1] > n_k
    ):
        raise ValueError(
            f"schedule must be strictly increasing inside (m_start, M] = "
            f"({m_start}, {n_k}], got {sched.tolist()}"
        )
    return sched


def _check_ids(member_ids: Optional[np.ndarray], b: int) -> np.ndarray:
    """Return the member identifiers (``np.arange(b)`` for None) as int64."""
    assert b >= 1, "need at least one member"
    if member_ids is None:
        return np.arange(b, dtype=np.int64)
    ids = np.asarray(member_ids)
    if ids.ndim != 1 or ids.shape[0] != b or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError(
            f"member_ids must be a 1-D integer array of length {b}, "
            f"got shape {ids.shape} and dtype {ids.dtype}"
        )
    if np.any(ids < 0) or np.unique(ids).size != b:
        raise ValueError(f"member_ids must be distinct and >= 0, got {ids.tolist()}")
    return ids.astype(np.int64)


def _check_starts(box: Box, s0: Any) -> np.ndarray:
    """Return the wrapped (b, n, d) starts; ``TypeError`` / ``ValueError``."""
    require_float64(s0, "s0")
    s = np.asarray(s0)
    if s.ndim != 3 or s.shape[0] < 1 or s.shape[1] < 1 or s.shape[2] != box.dim:
        raise ValueError(
            f"s0 must have shape (b, n, {box.dim}) with b, n >= 1, got {s.shape}"
        )
    return _wrap(s.copy())


def _check_ground(
    box: Box,
    kset: KSet,
    s: np.ndarray,
    settings: SequentialSettings,
    m_start: int,
    energy_fn: Callable[..., Any],
) -> None:
    """Raise ``ValueError`` unless every start has Phi < START_SLACK * tol.

    A guard against starts that are not ground states of the first m_start
    wavevectors, not the convergence criterion (see ``START_SLACK``).
    """
    assert s.ndim == 3, "s must be (b, n, d)"
    assert m_start >= 1, "only meaningful for m_start >= 1"
    energy = energy_fn(
        box, kset, m_start, capacity_for(m_start, settings.capacity_growth)
    )
    values = np.array([float(energy(jnp.asarray(row))) for row in s])
    limit = START_SLACK * settings.lbfgs.energy_tol
    bad = np.flatnonzero(~(values < limit))  # nan and inf are rejected
    if bad.size:
        raise ValueError(
            f"starts of members {bad.tolist()} are not ground states of the "
            f"first {m_start} wavevectors (energies {values[bad].tolist()}, "
            f"limit START_SLACK * energy_tol = {limit})"
        )


# ============================================================
# ONE STEP
# ============================================================


class _Log(NamedTuple):
    """Per-step (t, b) arrays of ``SequentialResult``, filled in place."""

    energy: np.ndarray
    status: np.ndarray
    n_evals: np.ndarray
    attempts: np.ndarray
    displacement: np.ndarray


def _new_log(t: int, b: int) -> _Log:
    """Return a log holding the not-attempted values everywhere."""
    assert t >= 0 and b >= 1, "bad log shape"
    return _Log(
        energy=np.full((t, b), np.nan),
        status=np.full((t, b), STATUS_NOT_ATTEMPTED, dtype=np.int64),
        n_evals=np.zeros((t, b), dtype=np.int64),
        attempts=np.zeros((t, b), dtype=np.int64),
        displacement=np.full((t, b), np.nan),
    )


class _Step(NamedTuple):
    """What one step needs besides the states and the log."""

    box: Box
    energy: Any
    m: int
    step: int
    settings: SequentialSettings
    relax_fn: Callable[..., Any]
    ids: np.ndarray


def _relax_rows(
    ctx: _Step, starts: np.ndarray, rows: np.ndarray, b: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Relax ``starts`` in rows ``rows`` of a full (b, n, d) batch.

    The other rows hold a copy of the first relaxed row; returns (wrapped s,
    energy, status, n_evals) of the relaxed rows.
    """
    assert starts.ndim == 3 and starts.shape[0] == rows.size >= 1, "bad starts"
    assert np.all(np.diff(rows) > 0), "rows must be increasing"
    full = np.broadcast_to(starts[0], (b,) + starts.shape[1:]).copy()
    full[rows] = starts
    res = ctx.relax_fn(
        ctx.energy,
        jnp.asarray(full, dtype=jnp.float64),
        ctx.settings.lbfgs,
        chunk_iters=ctx.settings.chunk_iters,
    )
    out_s = np.asarray(res.s, dtype=np.float64)
    assert out_s.shape == full.shape, "relax_fn must keep the batch shape"
    return (
        _wrap(out_s[rows]),
        np.asarray(res.energy, dtype=np.float64)[rows],
        np.asarray(res.status).astype(np.int64)[rows],
        np.asarray(res.n_evals).astype(np.int64)[rows],
    )


def _retry_starts(
    ctx: _Step, s: np.ndarray, rows: np.ndarray, attempt: int
) -> np.ndarray:
    """Kicked last ground states of ``rows`` for retry ``attempt`` (>= 1)."""
    assert attempt >= 1 and rows.size >= 1, "retries start at attempt 1"
    cfg = ctx.settings
    rms = cfg.kick * cfg.kick_growth ** (attempt - 1)
    return np.stack(
        [
            kicked(
                s[i],
                ctx.box,
                rms,
                np.random.default_rng([cfg.seed, int(ctx.ids[i]), ctx.m, attempt]),
            )
            for i in rows
        ]
    )


def _step(ctx: _Step, s: np.ndarray, alive: np.ndarray, log: _Log) -> np.ndarray:
    """Relax the alive members at count m with retries; update s and log.

    Returns the (b,) mask of the members that advanced.
    """
    b = s.shape[0]
    todo = np.flatnonzero(alive)
    assert todo.size >= 1, "need an alive member"
    new = s.copy()
    advanced = np.zeros(b, dtype=bool)
    for attempt in range(ctx.settings.retries + 1):
        starts = s[todo] if attempt == 0 else _retry_starts(ctx, s, todo, attempt)
        out_s, energy, status, n_evals = _relax_rows(ctx, starts, todo, b)
        log.energy[ctx.step, todo] = energy
        log.status[ctx.step, todo] = status
        log.n_evals[ctx.step, todo] += n_evals
        log.attempts[ctx.step, todo] += 1
        ok = energy < ctx.settings.lbfgs.energy_tol  # nan fails
        new[todo[ok]] = out_s[ok]
        advanced[todo[ok]] = True
        todo = todo[~ok]
        if todo.size == 0:
            break
    moved = np.flatnonzero(advanced)
    if moved.size:
        log.displacement[ctx.step, moved] = displacements(new[moved], s[moved], ctx.box)
    s[moved] = new[moved]
    assert not np.any(advanced & ~alive), "only alive members advance"
    return advanced


# ============================================================
# DRIVER
# ============================================================


def sequential_relax(
    box: Box,
    kset: KSet,
    s0: np.ndarray,
    settings: SequentialSettings,
    schedule: np.ndarray,
    m_start: int = 0,
    on_step: Optional[StepHook] = None,
    relax_fn: Callable[..., Any] = relax,
    energy_fn: Callable[..., Any] = truncated_energy,
    member_ids: Optional[np.ndarray] = None,
) -> SequentialResult:
    """Add the constraints of ``kset`` step by step, relaxing after each.

    For every count m of ``schedule``, in order:

    1. ``energy = energy_fn(box, kset, m, capacity_for(m,
       settings.capacity_growth))``.
    2. The members still alive are relaxed from their last ground states:
       ``relax_fn(energy, starts, settings.lbfgs,
       chunk_iters=settings.chunk_iters)`` on a batch of the full shape
       (b, n, d), in which the rows of members that are not being relaxed
       hold a copy of the first row that is (their results are discarded),
       so the compiled code is reused.
    3. A member with energy < ``settings.lbfgs.energy_tol`` advances: its
       last ground state becomes the wrapped result and its count m.
    4. The others are retried up to ``settings.retries`` times, each time
       from ``kicked(last ground state, box, kick * kick_growth**(attempt -
       1), default_rng([seed, member_ids[i], m, attempt]))`` for row i,
       attempt = 1, 2, ...
       A member that still fails is frozen: it keeps its last ground state
       and count and is not relaxed again.
    5. ``on_step(step, m, s, advanced)`` is called with the step index, the
       count, a copy of the (b, n, d) last ground states and the (b,) bool
       mask of the members that advanced at this step.

    The loop ends early when no member is alive; the remaining rows of the
    per-step arrays then hold the not-attempted values. A member's result
    run alone (with its ``member_ids`` entry) and inside a batch agree up to
    rounding, not bitwise: the tests find the same advances, statuses,
    attempts and evaluation counts, states within 1e-12 (modulo 1) and
    energies of failed steps within a relative 1e-9 (``ATOL_VMAP_S``,
    ``RTOL_VMAP_E`` of ``tests/tolerances.py``). An energy within rounding
    of ``energy_tol`` could advance in one and fail in the other.

    Parameters
    ----------
    box : Box
        Periodic box of the k-set.
    kset : KSet
        Half-space k-set sorted by |k|^2.
    s0 : np.ndarray
        (b, n, d) float64 fractional starts: ground states of the first
        ``m_start`` wavevectors (any configurations if ``m_start == 0``).
    settings : SequentialSettings
        Retry policy and minimizer settings.
    schedule : np.ndarray
        Strictly increasing integer counts in (m_start, M]
        (``constraint_schedule``).
    m_start : int
        Constraints the starts already satisfy. For m_start > 0 every start
        is checked first: its energy under the first m_start wavevectors
        must be below ``START_SLACK * settings.lbfgs.energy_tol`` (finite).
        This guard rejects starts that are not ground states of the first
        m_start wavevectors, whose energy exceeds the tolerance by orders of
        magnitude; it is not the convergence criterion (a member advances
        only with energy < energy_tol), and the slack lets a stored ground
        state pass after rounding moved it just above the tolerance.
    on_step : Optional[StepHook]
        Called after every step (see above).
    relax_fn, energy_fn : Callable
        Replacements of ``relax`` and ``truncated_energy`` (tests).
    member_ids : Optional[np.ndarray]
        (b,) integer identifiers of the members, used only in the seeds of
        the retries: the generator of a retry of row i is
        ``np.random.default_rng([settings.seed, member_ids[i], m,
        attempt])``. ``None`` means ``np.arange(b)``. Passing a subset of a
        batch with the identifiers it had in the batch reproduces those
        members' paths. Everything else (per-step arrays, ``on_step``,
        result fields) is indexed by the row in the batch.

    Raises
    ------
    ValueError
        Before any energy is built, if a field of ``settings`` is outside
        its documented range (``lbfgs.energy_tol`` not finite and > 0,
        retries or seed not an integer >= 0, kick not finite and > 0,
        kick_growth not finite and >= 1), the schedule is not strictly
        increasing inside (m_start, M], ``s0`` is not (b, n, d) with b >= 1,
        or ``member_ids`` is not a 1-D integer array of length b with
        non-negative, distinct entries; and if m_start > 0 and a start has
        energy >= ``START_SLACK * energy_tol`` (or a non-finite energy)
        under the first m_start wavevectors, i.e. is not a ground state of
        them (the message names the members).
    TypeError
        If ``s0`` is not float64.
    """
    _check_settings(settings)
    s = _check_starts(box, s0)
    sched = _check_schedule(schedule, m_start, int(kset.n.shape[0]))
    b = s.shape[0]
    ids = _check_ids(member_ids, b)
    if m_start > 0:
        _check_ground(box, kset, s, settings, m_start, energy_fn)
    log = _new_log(sched.size, b)
    m_reached = np.full(b, m_start, dtype=np.int64)
    alive = np.ones(b, dtype=bool)
    for step, m in enumerate(sched.tolist()):
        if not alive.any():
            break
        energy = energy_fn(box, kset, m, capacity_for(m, settings.capacity_growth))
        ctx = _Step(box, energy, m, step, settings, relax_fn, ids)
        advanced = _step(ctx, s, alive, log)
        m_reached[advanced] = m
        alive = advanced
        if on_step is not None:
            on_step(step, m, s.copy(), advanced.copy())
    return SequentialResult(
        s=s,
        m_reached=m_reached,
        alive=alive,
        counts=sched,
        energy=log.energy,
        status=log.status,
        n_evals=log.n_evals,
        attempts=log.attempts,
        displacement=log.displacement,
    )
