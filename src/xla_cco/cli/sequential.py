#!/usr/bin/env python3

"""
Command line: python -m xla_cco.cli.sequential (sequential constraint addition).

Imposes the wavevectors of a stealthy k-set one at a time in order of |k|
(``xla_cco.minimize.sequential.sequential_relax``) on a batch of starts
(``--load`` ConfigPack or ``--poisson`` uniform random), from m_start to
m_stop constraints, in the box of density 1, and writes, for prefix ``SAVE``:

- ``SAVE.ConfigPack``: the last ground state of every member, in the cell
  ``xla_cco.cli.relax`` writes (basis = unit basis * N^(1/d));
- ``SAVE_Success.ConfigPack``: the members that reached m_stop;
- ``SAVE_chi<chi>.ConfigPack`` per ``--checkpoint-chi C``: the members that
  reached the count of C, right after its step (every checkpoint count is
  added to the schedule, so each pack holds states at exactly its count);
  the tag is ``chi_from_count`` of that count;
- ``SAVE_path<i>`` (``TrajectoryWriter``) per ``--full-path`` member: the
  start and the ground state after every step at which the member advanced;
- ``SAVE_steps.npz`` (per-step arrays), ``SAVE_state.npz`` (restart state of
  ``--resume``) and ``SAVE_log.json``.

Every chi (``--chi``, ``--chi-start``, ``--checkpoint-chi``) maps to the
number of wavevectors with |k| < K(chi) (``count_at_chi``), the count of a
direct quench at chi, so a checkpoint at C holds the count of a run whose
target is C. A fresh run refuses a prefix that already holds
``SAVE_state.npz`` or ``SAVE_log.json``: continue it with ``--resume`` or
choose another prefix.

With ``--k-fixed K`` the Success and checkpoint packs are written in the cell
of ``fixed_k_basis`` (fractional coordinates unchanged), in which the
constraint set is the set of wavevectors with |k| < K; they are not inputs
for ``--load``.

The schedule runs in segments of ``--save-every`` steps; a segment relaxes the
members still alive under their original indices (``member_ids``) and on a
batch padded to the full batch shape, so a resumed run repeats the
computations of an uninterrupted one.

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import dataclasses
import functools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

# ----- numerics -----
import jax
import jax.numpy as jnp
import numpy as np

# ----- project -----
from xla_cco.box import Box, cubic_box
from xla_cco.cli.relax import (
    STATUS_NAMES,
    _jsonable,
    load_input,
    pack_configs,
    select_device,
)
from xla_cco.io.configpack import PackedConfig, write_configpack
from xla_cco.io.trajstore import FRAME_DTYPE, TrajectoryWriter
from xla_cco.kvectors import (
    KSet,
    chi_from_count,
    enumerate_kvectors,
    k_outer_from_ka,
    ka_from_chi,
    unit_ball_volume,
)
from xla_cco.minimize import relax
from xla_cco.minimize.constraints import (
    SCHEDULE_MODES,
    capacity_for,
    constraint_schedule,
    count_at_chi,
    fixed_k_basis,
    shell_ends,
    truncated_energy,
)
from xla_cco.minimize.lbfgs import LBFGSSettings
from xla_cco.minimize.sequential import (
    START_SLACK,
    STATUS_NOT_ATTEMPTED,
    SequentialSettings,
    sequential_relax,
)

# ============================================================
# CONSTANTS
# ============================================================

NAME_TAG: bytes = b"a\x00\x00\x00"  # particle name of --poisson records
EXEC_ARGS: Tuple[str, ...] = (  # may change between a run and its --resume
    "save", "resume", "stop_after", "save_every", "device", "chunk_size",
)  # fmt: skip
STEP_FIELDS: Tuple[str, ...] = (
    "energy", "status", "n_evals", "attempts", "displacement",
)  # fmt: skip
KSET_GROWTH: float = 1.25  # growth of the trial cutoff of build_kset
KSET_MAX_TRIES: int = 200
STATUS_LABELS: Dict[int, str] = {
    **STATUS_NAMES,
    STATUS_NOT_ATTEMPTED: "STATUS_NOT_ATTEMPTED",
}
INT_MINIMA: Dict[str, int] = {
    "m_stop": 1, "m_start": 0, "max_evals": 1, "retries": 0, "chunk_iters": 1,
    "stride": 1, "save_every": 1, "stop_after": 1, "chunk_size": 1, "seed": 0,
    "seed_starts": 0,
}  # fmt: skip
POSITIVE_FLOATS: Tuple[str, ...] = ("chi", "chi_start", "k_fixed", "tol", "kick")

# ============================================================
# ARGUMENTS
# ============================================================


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the sequential driver."""
    p = argparse.ArgumentParser(
        prog="python -m xla_cco.cli.sequential",
        description=(
            "Add stealthy constraints one at a time in order of |k| and relax "
            "every member after each addition (failed members are retried with "
            "a random displacement, then frozen). Box of density 1; every chi "
            "(--chi, --chi-start, --checkpoint-chi) maps to the count of "
            "wavevectors with |k| < K(chi), K = k_outer_from_ka(ka_from_chi(chi)). "
            "A new run needs a new --save prefix; continue a run with --resume."
        ),
    )
    # ----- system and starts -----
    p.add_argument("--dim", type=int, required=True, help="dimension d (1-3)")
    p.add_argument("--load", type=Path, default=None, help="input pack prefix")
    p.add_argument(
        "--input-basis",
        choices=("auto", "unit", "scaled"),
        default="auto",
        help="cell convention of --load, as in xla_cco.cli.relax",
    )
    p.add_argument("--poisson", type=int, nargs=2, metavar=("N", "COUNT"),
                   help="COUNT uniform random starts of N points")  # fmt: skip
    p.add_argument("--seed-starts", type=int, default=0, help="seed of --poisson")
    # ----- constraint counts -----
    p.add_argument("--chi", type=float, default=None,
                   help="target: the count of |k| < K(chi)")  # fmt: skip
    p.add_argument("--m-stop", type=int, default=None, help="target count m_stop")
    p.add_argument("--chi-start", type=float, default=None,
                   help="start: the count of |k| < K(chi)")  # fmt: skip
    p.add_argument("--m-start", type=int, default=None, help="start count (0)")
    p.add_argument("--schedule", choices=SCHEDULE_MODES, default="vector")
    p.add_argument("--stride", type=int, default=1, help="step of --schedule stride")
    # ----- minimizer and retries -----
    p.add_argument("--tol", type=float, default=1e-20, help="ground state: Phi < tol")
    p.add_argument("--max-evals", type=int, default=None, help="L-BFGS evals per pass")
    p.add_argument("--retries", type=int, default=3, help="retries per step")
    p.add_argument("--kick", type=float, default=1e-3, help="first retry rms kick")
    p.add_argument("--kick-growth", type=float, default=3.0, help="kick growth")
    p.add_argument("--seed", type=int, default=0, help="seed of the retries")
    p.add_argument("--chunk-iters", type=int, default=2000, help="relax chunk")
    # ----- storage -----
    p.add_argument("--checkpoint-chi", type=float, nargs="+", default=[],
                   help="members at the count of |k| < K(C), as --chi C")  # fmt: skip
    p.add_argument("--full-path", type=int, nargs="*", default=[0],
                   help="path members (default 0; none if empty)")  # fmt: skip
    p.add_argument("--k-fixed", type=float, default=None,
                   help="Success/checkpoint packs in the cell of |k| < K "
                        "(not inputs for --load)")  # fmt: skip
    p.add_argument("--save", type=Path, required=True,
                   help="output prefix (a new one for a fresh run)")  # fmt: skip
    p.add_argument("--save-every", type=int, default=50, help="steps per save")
    p.add_argument("--resume", action="store_true", help="continue SAVE_state.npz")
    p.add_argument("--stop-after", type=int, default=None, help=argparse.SUPPRESS)
    # ----- execution -----
    p.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    p.add_argument("--chunk-size", type=int, default=None, help="k-chunk of energy")
    return p


def validate_args(args: argparse.Namespace) -> None:
    """Raise ValueError with a clear message on inconsistent arguments."""
    if args.dim not in (1, 2, 3):
        raise ValueError(f"--dim must be 1, 2 or 3, got {args.dim}")
    if (args.load is None) == (args.poisson is None):
        raise ValueError("exactly one of --load and --poisson is required")
    if (args.chi is None) == (args.m_stop is None):
        raise ValueError("exactly one of --chi and --m-stop is required")
    if args.chi_start is not None and args.m_start is not None:
        raise ValueError("give at most one of --chi-start and --m-start")
    if args.poisson is not None and (args.poisson[0] < 2 or args.poisson[1] < 1):
        raise ValueError(f"--poisson needs N >= 2 and COUNT >= 1, got {args.poisson}")
    for name in POSITIVE_FLOATS:
        value = getattr(args, name)
        if value is not None and not value > 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be > 0, got {value}")
    for name, low in INT_MINIMA.items():
        value = getattr(args, name)
        if value is not None and value < low:
            raise ValueError(
                f"--{name.replace('_', '-')} must be >= {low}, got {value}"
            )
    if not args.kick_growth >= 1.0:
        raise ValueError(f"--kick-growth must be >= 1, got {args.kick_growth}")
    if any(not c > 0.0 for c in args.checkpoint_chi):
        raise ValueError(f"--checkpoint-chi values must be > 0: {args.checkpoint_chi}")
    if min(args.full_path, default=0) < 0 or len(set(args.full_path)) != len(
        args.full_path
    ):
        raise ValueError(f"--full-path needs distinct indices >= 0: {args.full_path}")


# ============================================================
# STARTS, COUNTS AND K-SET
# ============================================================


def load_starts(args: argparse.Namespace) -> Tuple[List[PackedConfig], np.ndarray, Box]:
    """Return (unit-basis record templates, (B, N, d) starts, density-1 box).

    ``--load`` reads the pack with ``load_input``; the box is its unit basis
    times N^(1/d) (``cubic_box`` for the identity, as ``relax.build_physics``).
    ``--poisson N COUNT`` draws ``default_rng(seed_starts).random((COUNT, N,
    d))`` in ``cubic_box(N, d)``.
    """
    d = args.dim
    if args.load is not None:
        configs, s0, unit_basis = load_input(args.load, d, args.input_basis)
        n = int(s0.shape[1])
        if n < 2:
            raise ValueError(f"need at least 2 particles, got N = {n}")
        if np.array_equal(unit_basis, np.eye(d)):
            box = cubic_box(n, d)
        else:
            box = Box(basis=jnp.asarray(unit_basis * float(n) ** (1.0 / d)))
        return configs, np.asarray(s0, dtype=np.float64), box
    n, count = args.poisson
    s0 = np.random.default_rng(args.seed_starts).random((count, n, d))
    template = PackedConfig(np.eye(d), np.zeros((n, d)), 1.0, (NAME_TAG,) * n)
    assert s0.dtype == np.float64 and s0.shape == (count, n, d), "bad starts"
    return [template] * count, s0, cubic_box(n, d)


def count_of_chi(box: Box, chi: float, n_particles: int) -> int:
    """Return ``count_at_chi`` of chi on a k-set of ``box`` reaching beyond K(chi).

    The number of half-space wavevectors with |k| < K(chi); the k-set is
    enumerated with a cutoff grown (``KSET_GROWTH``) until its largest |k|
    is >= K(chi), so that ``count_at_chi`` certifies the count. The first
    cutoff exceeds the shortest reciprocal basis vector, so a k-set is never
    empty. Used for the target, the start and every checkpoint.
    """
    assert chi > 0.0 and n_particles >= 2, "need chi > 0 and N >= 2"
    basis = np.asarray(box.basis, dtype=np.float64)
    d = basis.shape[0]
    density = float(n_particles / float(box.volume))
    k_chi = k_outer_from_ka(ka_from_chi(chi, density, d), density, d)
    recip = 2.0 * math.pi * np.linalg.inv(basis).T
    k_cut = KSET_GROWTH * max(k_chi, float(np.min(np.linalg.norm(recip, axis=1))))
    for _ in range(KSET_MAX_TRIES):
        kset = enumerate_kvectors(basis, 0.0, k_cut)
        if kset.n.shape[0] and kset.k_sq[-1] >= k_chi * k_chi:
            return count_at_chi(box, kset, chi, n_particles)
        k_cut *= KSET_GROWTH
    raise RuntimeError(f"no wavevector beyond K(chi = {chi}) = {k_chi}")


def target_counts(args: argparse.Namespace, box: Box, n: int) -> Tuple[int, int]:
    """Return (m_start, m_stop); raise ValueError unless 0 <= m_start < m_stop."""
    m_stop = count_of_chi(box, args.chi, n) if args.chi is not None else args.m_stop
    if args.chi_start is not None:
        m_start = count_of_chi(box, args.chi_start, n)
    else:
        m_start = 0 if args.m_start is None else args.m_start
    if m_stop < 1:
        raise ValueError(f"m_stop must be >= 1, got {m_stop} (--chi {args.chi})")
    if not 0 <= m_start < m_stop:
        raise ValueError(
            f"need 0 <= m_start < m_stop, got m_start = {m_start}, m_stop = {m_stop}"
        )
    return int(m_start), int(m_stop)


def build_kset(box: Box, m_stop: int) -> KSet:
    """Return the k-set of ``box`` cut after the first shell end beyond m_stop.

    The trial cutoff grows until the enumeration holds a shell end e >
    m_stop that is followed by at least one more vector (so e is a real gap
    in |k|); the result is ``enumerate_kvectors(basis, 0, k_cut)`` with
    k_cut^2 halfway between k_sq[e - 1] and k_sq[e], i.e. exactly e rows.

    Raises
    ------
    ValueError
        If m_stop < 1.
    """
    if m_stop < 1:
        raise ValueError(f"m_stop must be >= 1, got {m_stop}")
    basis = np.asarray(box.basis, dtype=np.float64)
    d = basis.shape[0]
    volume = abs(float(np.linalg.det(basis)))
    # half the vectors of a ball of radius K: M ~ V_d K^d V / (2 (2 pi)^d)
    k_big = (
        2.0
        * math.pi
        * (2.0 * (m_stop + 1) / (unit_ball_volume(d) * volume)) ** (1.0 / d)
    )
    for _ in range(KSET_MAX_TRIES):
        big = enumerate_kvectors(basis, 0.0, k_big)
        ends = shell_ends(big)
        beyond = ends[(ends > m_stop) & (ends < big.n.shape[0])]
        if beyond.size:
            e = int(beyond[0])
            k_cut = math.sqrt((float(big.k_sq[e - 1]) + float(big.k_sq[e])) / 2.0)
            kset = enumerate_kvectors(basis, 0.0, k_cut)
            assert kset.n.shape[0] == e, "re-enumeration must give the cut"
            return kset
        k_big *= KSET_GROWTH
    raise RuntimeError(f"no shell end beyond m_stop = {m_stop} (cutoff {k_big})")


def checkpoint_counts(
    box: Box, chis: List[float], n_particles: int, m_start: int, m_stop: int
) -> List[int]:
    """Return the sorted distinct counts of the ``--checkpoint-chi`` values.

    Each C maps to the count of |k| < K(C) (``count_of_chi``), the rule of
    the target: a checkpoint at C holds the count of a run with ``--chi C``.
    Every such count is 0 or a shell end.

    Raises
    ------
    ValueError
        If a count lies outside (m_start, m_stop].
    """
    out = set()
    for chi in chis:
        m = count_of_chi(box, chi, n_particles)
        if not m_start < m <= m_stop:
            raise ValueError(
                f"--checkpoint-chi {chi} maps to the count {m} of |k| < K(chi), "
                f"outside (m_start, m_stop] = ({m_start}, {m_stop})"
            )
        out.add(m)
    result = sorted(out)
    assert all(m_start < m <= m_stop for m in result), "checked above"
    return result


def frame_arrays(
    m: np.ndarray,
    energy: np.ndarray,
    kset: KSet,
    n_particles: int,
    scales: Dict[int, float],
) -> Dict[str, np.ndarray]:
    """Return the per-frame arrays of a path trajectory.

    ``m`` and ``energy`` are the frames' counts and energies; ``shell_end``
    is ``m in shell_ends(kset)``; ``chi`` is ``chi_from_count(m)`` for every
    frame (finite also inside a shell); ``side_scale`` is ``scales[m]`` at a
    shell end below M = len(kset) present in ``scales``, else nan.
    """
    m = np.asarray(m, dtype=np.int64)
    energy = np.asarray(energy, dtype=np.float64)
    if m.ndim != 1 or energy.shape != m.shape:
        raise ValueError(f"need 1-D m and energy alike, got {m.shape}, {energy.shape}")
    if np.any(m < 0) or np.any(m > kset.n.shape[0]):
        raise ValueError(f"counts must lie in [0, {kset.n.shape[0]}]")
    d = int(kset.n.shape[1])
    shell_end = np.isin(m, shell_ends(kset))
    scaled = shell_end & (m < kset.n.shape[0])  # fixed_k_basis needs m < M
    chi = np.array([chi_from_count(int(x), n_particles, d) for x in m])
    side = np.array(
        [scales.get(int(x), np.nan) if e else np.nan
         for x, e in zip(m, scaled, strict=True)], dtype=np.float64,
    )  # fmt: skip
    assert chi.shape == m.shape and np.all(np.isfinite(chi)), "chi of every frame"
    return {"m": m, "chi": chi, "shell_end": shell_end, "energy": energy,
            "side_scale": side}  # fmt: skip


# ============================================================
# PLAN AND STATE
# ============================================================


class _Relaxed(NamedTuple):
    """The fields of a relax result that ``sequential_relax`` reads."""

    s: Any
    energy: Any
    status: Any
    n_evals: Any


def padded_relax(b_full: int) -> Callable[..., _Relaxed]:
    """Return a ``relax_fn`` that pads every batch to ``b_full`` rows.

    Padding rows copy the first row, as ``sequential_relax`` pads its own
    batch, so every relaxation of a run (fresh, segmented or resumed) has the
    same shape and the same active-row counts and gives the same numbers.
    """
    assert b_full >= 1, "need at least one member"

    def relax_padded(
        energy: Any, s0: Any, settings: LBFGSSettings, chunk_iters: int = 2_000
    ) -> _Relaxed:
        b = int(s0.shape[0])
        assert 1 <= b <= b_full, "batch larger than the full batch"
        pad = jnp.broadcast_to(s0[:1], (b_full - b,) + tuple(s0.shape[1:]))
        res = relax(energy, jnp.concatenate([s0, pad]), settings, chunk_iters)
        return _Relaxed(res.s[:b], res.energy[:b], res.status[:b], res.n_evals[:b])

    return relax_padded


@dataclasses.dataclass(frozen=True)
class _Plan:
    """Everything fixed by the arguments."""

    prefix: str
    templates: List[PackedConfig]
    s0: np.ndarray
    box: Box
    kset: KSet
    m_start: int
    m_stop: int
    schedule: np.ndarray
    checkpoints: List[int]  # checkpoint counts, all in the schedule
    paths: List[int]
    settings: SequentialSettings
    energy_fn: Callable[..., Any]
    k_fixed: Optional[float]
    fingerprint: str


@dataclasses.dataclass
class _State:
    """Progress of a run (rewritten into ``SAVE_state.npz``)."""

    s: np.ndarray
    m_reached: np.ndarray
    alive: np.ndarray
    done: int
    log: Dict[str, np.ndarray]
    written: List[Dict[str, Any]]
    wall: float  # wall seconds of earlier invocations
    t0: float  # perf_counter at the start of this invocation
    path_e0: np.ndarray


def make_settings(args: argparse.Namespace) -> SequentialSettings:
    """Return the retry policy and minimizer settings of the arguments."""
    lbfgs = LBFGSSettings(energy_tol=args.tol)
    if args.max_evals is not None:
        lbfgs = LBFGSSettings(energy_tol=args.tol, max_evals_per_pass=args.max_evals)
    assert lbfgs.energy_tol == args.tol > 0.0, "validated tolerance"
    return SequentialSettings(lbfgs=lbfgs, retries=args.retries, kick=args.kick,
                              kick_growth=args.kick_growth, seed=args.seed,
                              chunk_iters=args.chunk_iters)  # fmt: skip


def make_plan(args: argparse.Namespace) -> _Plan:
    """Load the starts and fix counts, k-set, schedule and outputs.

    Raises ValueError (before any relaxation) on a bad target, checkpoint,
    ``--full-path`` index, or a ``--k-fixed`` target inside a shell.
    """
    templates, s0, box = load_starts(args)
    b, n, _ = s0.shape
    m_start, m_stop = target_counts(args, box, n)
    kset = build_kset(box, m_stop)
    # the k-set of the run certifies the target count by the same rule
    assert args.chi is None or count_at_chi(box, kset, args.chi, n) == m_stop
    marks = checkpoint_counts(box, args.checkpoint_chi, n, m_start, m_stop)
    base = constraint_schedule(kset, args.schedule, args.stride, m_start, m_stop)
    # every checkpoint count is a step, so each pack holds states at its count
    schedule = np.union1d(base, np.asarray(marks, dtype=np.int64)).astype(np.int64)
    if args.k_fixed is not None and m_stop not in shell_ends(kset):
        raise ValueError(
            f"--k-fixed needs m_stop at a shell end; m_stop = {m_stop} lies "
            "inside a shell of equal |k|"
        )
    if any(not 0 <= i < b for i in args.full_path):
        raise ValueError(f"--full-path indices must be < {b}: {args.full_path}")
    kept = {k: v for k, v in vars(args).items() if k not in EXEC_ARGS}
    return _Plan(
        prefix=str(args.save), templates=list(templates), s0=s0, box=box,
        kset=kset, m_start=m_start, m_stop=m_stop, schedule=schedule,
        checkpoints=marks, paths=list(args.full_path),
        settings=make_settings(args),
        energy_fn=functools.partial(truncated_energy, chunk_size=args.chunk_size),
        k_fixed=args.k_fixed,
        fingerprint=json.dumps(kept, sort_keys=True, default=_jsonable),
    )  # fmt: skip


def _empty_log(t: int, b: int) -> Dict[str, np.ndarray]:
    """Per-step arrays holding the not-attempted values everywhere."""
    assert t >= 0 and b >= 1, "bad log shape"
    return {
        "energy": np.full((t, b), np.nan),
        "status": np.full((t, b), STATUS_NOT_ATTEMPTED, dtype=np.int64),
        "n_evals": np.zeros((t, b), dtype=np.int64),
        "attempts": np.zeros((t, b), dtype=np.int64),
        "displacement": np.full((t, b), np.nan),
    }


def check_start_energies(values: np.ndarray, tol: float, m_start: int) -> None:
    """Raise ValueError unless every start energy is below START_SLACK * tol.

    The criterion of ``sequential_relax`` for starts at m_start > 0 (D-122):
    a guard against starts that are not ground states of the first m_start
    wavevectors, with slack for stored ground states that rounding moved just
    above tol. Non-finite energies are rejected; the message names the
    members (indices into ``values``).
    """
    values = np.asarray(values, dtype=np.float64)
    assert values.ndim == 1 and tol > 0.0, "need 1-D energies and tol > 0"
    limit = START_SLACK * tol
    bad = np.flatnonzero(~(values < limit))  # nan and inf are rejected
    if bad.size:
        raise ValueError(
            f"starts of members {bad.tolist()} are not ground states of the "
            f"first {m_start} wavevectors (energies {values[bad].tolist()}, "
            f"limit START_SLACK * tol = {limit})"
        )


def _fresh_state(plan: _Plan, t0: float) -> _State:
    """State before the first step; energies of the path starts.

    With m_start > 0 the starts are checked (``check_start_energies``, the
    library's criterion) before any file is opened.
    """
    b = plan.s0.shape[0]
    e0 = np.zeros(len(plan.paths))
    if plan.m_start > 0:
        cap = capacity_for(plan.m_start, plan.settings.capacity_growth)
        energy = plan.energy_fn(plan.box, plan.kset, plan.m_start, cap)
        values = np.array([float(energy(jnp.asarray(row))) for row in plan.s0])
        check_start_energies(values, plan.settings.lbfgs.energy_tol, plan.m_start)
        e0 = values[plan.paths]
    return _State(
        s=plan.s0.copy(), m_reached=np.full(b, plan.m_start, dtype=np.int64),
        alive=np.ones(b, dtype=bool), done=0,
        log=_empty_log(plan.schedule.size, b), written=[], wall=0.0, t0=t0,
        path_e0=e0,
    )  # fmt: skip


# ============================================================
# STORAGE
# ============================================================


def _savez_atomic(path: Path, arrays: Dict[str, Any]) -> None:
    """Write ``path`` through a temporary file and ``os.replace``."""
    assert arrays, "nothing to write"
    tmp = Path(f"{path}.tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def _save(plan: _Plan, state: _State, writers: Dict[int, TrajectoryWriter]) -> None:
    """Flush (fsync) the path frames, then rewrite the steps and state files.

    The state never claims frames that are not on disk; a frame file ahead of
    the state is cut back on ``--resume``.
    """
    assert 0 <= state.done <= plan.schedule.size, "bad progress"
    for writer in writers.values():
        writer.flush()
    finals = {"m_reached": state.m_reached, "alive": state.alive}
    _savez_atomic(
        Path(plan.prefix + "_steps.npz"),
        {"counts": plan.schedule, **state.log, **finals},
    )
    _savez_atomic(
        Path(plan.prefix + "_state.npz"),
        {
            "s": state.s, **finals, "steps_done": np.int64(state.done),
            "schedule": plan.schedule, "fingerprint": np.array(plan.fingerprint),
            "checkpoints": np.array(json.dumps(state.written)),
            "wall_seconds": np.float64(_wall(state)), "path_e0": state.path_e0,
        },
    )  # fmt: skip


def _wall(state: _State) -> float:
    return state.wall + time.perf_counter() - state.t0


def _load_state(plan: _Plan, t0: float) -> _State:
    """Read the restart state; ValueError if the arguments differ."""
    with np.load(plan.prefix + "_state.npz") as z:
        saved = {k: z[k] for k in z.files}
    with np.load(plan.prefix + "_steps.npz") as z:
        steps = {k: z[k] for k in z.files}
    before, now = json.loads(str(saved["fingerprint"])), json.loads(plan.fingerprint)
    keys = sorted(set(before) | set(now))
    diff = [
        f"{k}: saved {before.get(k)!r}, now {now.get(k)!r}"
        for k in keys
        if before.get(k) != now.get(k)
    ]
    if diff or not np.array_equal(saved["schedule"], plan.schedule):
        raise ValueError(f"--resume: arguments differ from the saved run: {diff}")
    if saved["s"].shape != plan.s0.shape:
        raise ValueError(
            f"--resume: saved states {saved['s'].shape} != {plan.s0.shape}"
        )
    done = int(saved["steps_done"])
    log = {k: np.array(steps[k]) for k in STEP_FIELDS}
    blank = _empty_log(plan.schedule.size, plan.s0.shape[0])
    for k in STEP_FIELDS:  # rows after the saved progress are redone
        log[k][done:] = blank[k][done:]
    return _State(
        s=np.array(saved["s"]), m_reached=np.array(saved["m_reached"]),
        alive=np.array(saved["alive"]), done=done, log=log,
        written=json.loads(str(saved["checkpoints"])),
        wall=float(saved["wall_seconds"]), t0=t0, path_e0=np.array(saved["path_e0"]),
    )  # fmt: skip


def _kept_frames(plan: _Plan, state: _State, resume: bool) -> Optional[List[int]]:
    """Frames each path keeps on resume (None for a fresh run); opens nothing.

    The state records 1 + the advances of its saved steps per path member;
    ValueError if a frame file holds fewer (later frames, from a killed
    segment, are dropped when the writer reopens the file).
    """
    if not resume:
        return None
    _, n, d = plan.s0.shape
    tol = plan.settings.lbfgs.energy_tol
    keep = []
    for p in plan.paths:
        path = Path(f"{plan.prefix}_path{p}.positions.f64")
        k = 1 + int(np.sum(state.log["energy"][: state.done, p] < tol))
        if not path.is_file() or path.stat().st_size < k * n * d * FRAME_DTYPE.itemsize:
            raise ValueError(f"{path}: fewer than the {k} saved frames")
        keep.append(k)
    assert len(keep) == len(plan.paths), "one count per path member"
    return keep


def _open_paths(
    plan: _Plan, keep: Optional[List[int]], writers: Dict[int, TrajectoryWriter]
) -> None:
    """Open the path trajectories into ``writers``.

    Fresh run: new files holding the start. Resume: the existing files cut to
    the ``keep`` frames the state records, never rewritten (``keep_frames``),
    so a kill at any instant leaves at least those frames on disk (D-124).
    """
    _, n, d = plan.s0.shape
    assert not writers and (keep is None or len(keep) == len(plan.paths)), "bad"
    for j, p in enumerate(plan.paths):
        prefix = Path(f"{plan.prefix}_path{p}")
        if keep is None:
            writers[p] = TrajectoryWriter(prefix, n, d)
            writers[p].append(np.ascontiguousarray(plan.s0[p : p + 1]))
        else:
            writers[p] = TrajectoryWriter(prefix, n, d, keep_frames=keep[j])


def _records(
    plan: _Plan, members: np.ndarray, s: np.ndarray, m: Optional[int]
) -> List[PackedConfig]:
    """Pack records: density-1 cell, or the ``--k-fixed`` cell of count m."""
    assert s.shape[0] == members.size >= 1, "one state per member"
    templates = [plan.templates[int(i)] for i in members]
    _, n, d = plan.s0.shape
    if plan.k_fixed is None or m is None:
        return pack_configs(templates, s, float(n) ** (1.0 / d))
    basis = fixed_k_basis(plan.box, plan.kset, m, plan.k_fixed, n).basis
    cell = float(abs(np.linalg.det(basis)) ** (1.0 / d))
    return [PackedConfig(basis=np.array(basis), relative=np.ascontiguousarray(row),
                         cell_size=cell, names=t.names)
            for t, row in zip(templates, s, strict=True)]  # fmt: skip


def _close_paths(
    plan: _Plan, state: _State, writers: Dict[int, TrajectoryWriter]
) -> None:
    """Write the per-frame arrays of every path (from the per-step arrays)."""
    _, n, _ = plan.s0.shape
    tol = plan.settings.lbfgs.energy_tol
    ends = set(shell_ends(plan.kset).tolist())
    scales: Dict[int, float] = {}
    for j, p in enumerate(plan.paths):
        adv = state.log["energy"][:, p] < tol  # advanced at that step
        m = np.concatenate([[plan.m_start], plan.schedule[adv]]).astype(np.int64)
        energy = np.concatenate([[state.path_e0[j]], state.log["energy"][adv, p]])
        writer = writers[p]  # stays listed until closed (closed on any error)
        assert m.size == writer.n_frames, "one frame per advance"
        for x in m.tolist():
            if plan.k_fixed is not None and x in ends and x not in scales:
                fk = fixed_k_basis(plan.box, plan.kset, x, plan.k_fixed, n)
                scales[x] = fk.k_unit / plan.k_fixed
        meta = {"member": p, "m_start": plan.m_start, "m_stop": plan.m_stop,
                "k_fixed": plan.k_fixed}  # fmt: skip
        writer.close(frame_arrays(m, energy, plan.kset, n, scales), meta)
        del writers[p]


# ============================================================
# DRIVER
# ============================================================


def _on_step(
    plan: _Plan,
    state: _State,
    writers: Dict[int, TrajectoryWriter],
    idx: np.ndarray,
    step: int,
    m: int,
    s: np.ndarray,
    advanced: np.ndarray,
) -> None:
    """Append path frames and write the checkpoint of count m, if any."""
    assert s.shape[0] == idx.size == advanced.size, "rows follow idx"
    for member, writer in writers.items():
        pos = int(np.searchsorted(idx, member))
        if pos < idx.size and idx[pos] == member and advanced[pos]:
            writer.append(s[pos : pos + 1])
    _, n, d = plan.s0.shape
    members = idx[advanced]
    if int(m) not in plan.checkpoints or members.size == 0:
        return
    chi = chi_from_count(int(m), n, d)
    prefix = f"{plan.prefix}_chi{chi:.6f}"
    write_configpack(Path(prefix), _records(plan, members, s[advanced], int(m)))
    state.written.append(
        {"m": int(m), "chi": chi, "prefix": prefix, "members": members.tolist()}
    )


def _segment(
    plan: _Plan, state: _State, writers: Dict[int, TrajectoryWriter], length: int
) -> None:
    """Run the next ``length`` counts of the schedule for the alive members."""
    idx = np.flatnonzero(state.alive)
    assert idx.size >= 1 and length >= 1, "need alive members and a step"
    lo = state.done
    counts = plan.schedule[lo : lo + length]
    # later segments start from ground states by construction: no re-check
    m_from = plan.m_start if lo == 0 else 0
    res = sequential_relax(
        plan.box, plan.kset, state.s[idx], plan.settings, counts, m_start=m_from,
        on_step=functools.partial(_on_step, plan, state, writers, idx),
        relax_fn=padded_relax(plan.s0.shape[0]), energy_fn=plan.energy_fn,
        member_ids=idx,
    )  # fmt: skip
    for name in STEP_FIELDS:
        state.log[name][lo : lo + counts.size, idx] = getattr(res, name)
    state.s[idx] = res.s
    reached = res.m_reached > m_from  # advanced at least once
    state.m_reached[idx] = np.where(reached, res.m_reached, state.m_reached[idx])
    state.alive[idx] = res.alive
    state.done = lo + counts.size


def _advance(
    plan: _Plan,
    state: _State,
    writers: Dict[int, TrajectoryWriter],
    args: argparse.Namespace,
) -> None:
    """Run segments of ``--save-every`` steps, saving after each one."""
    total = plan.schedule.size
    budget = total if args.stop_after is None else args.stop_after
    ran = 0
    for _ in range(total + 1):  # each pass completes >= 1 step or ends
        if state.done >= total or ran >= budget:
            break
        if not state.alive.any():
            state.done = total  # nothing left to relax
            break
        length = min(args.save_every, total - state.done, budget - ran)
        _segment(plan, state, writers, length)
        ran += length
        _save(plan, state, writers)
        alive = f"alive {int(state.alive.sum())}/{state.alive.size}"
        m_now = plan.schedule[state.done - 1]
        print(f"step {state.done}/{total}: m = {m_now}, {alive}", flush=True)
    assert state.done <= total, "progress beyond the schedule"


def _finish(
    plan: _Plan, state: _State, args: argparse.Namespace, platform: str
) -> Dict[str, Any]:
    """Write the packs and the log; return the log."""
    b, n, d = plan.s0.shape
    write_configpack(
        Path(plan.prefix), pack_configs(plan.templates, state.s, float(n) ** (1.0 / d))
    )
    ok = np.flatnonzero(state.m_reached == plan.m_stop)
    if ok.size:
        records = _records(plan, ok, state.s[ok], plan.m_stop)
        write_configpack(Path(plan.prefix + "_Success"), records)
    status = state.log["status"]
    summary = {
        "args": vars(args), "N": n, "d": d, "M": int(plan.kset.n.shape[0]),
        "m_start": plan.m_start, "m_stop": plan.m_stop,
        "chi_stop": chi_from_count(plan.m_stop, n, d),
        "n_steps": int(plan.schedule.size), "steps_done": state.done,
        "status_counts": {STATUS_LABELS.get(int(c), f"STATUS_{int(c)}"):
                          int((status == c).sum()) for c in np.unique(status)},
        "n_alive": int(state.alive.sum()), "m_reached": state.m_reached.tolist(),
        "checkpoint_counts": plan.checkpoints, "checkpoints": state.written,
        "wall_seconds": _wall(state), "jax_version": jax.__version__,
        "device": platform,
    }  # fmt: skip
    assert len(summary["m_reached"]) == b, "one count per member"
    Path(plan.prefix + "_log.json").write_text(
        json.dumps(summary, indent=2, default=_jsonable) + "\n"
    )
    return summary


def check_fresh_prefix(prefix: str) -> None:
    """Raise ValueError if ``prefix`` already holds a run (state or log).

    A fresh run rewrites only the files it produces, so an earlier run's
    Success, checkpoint or path files would stay and pass for its own (D-129).
    """
    assert prefix, "need an output prefix"
    for suffix in ("_state.npz", "_log.json"):
        path = Path(prefix + suffix)
        if path.exists():
            raise ValueError(
                f"{path} exists: the prefix holds an earlier run; continue it "
                "with --resume or choose another --save prefix"
            )


def run(args: argparse.Namespace) -> Dict[str, Any]:
    """Run the driver; write all outputs and return the summary (the log).

    Without ``--resume`` a prefix that holds a state or log is refused
    (``check_fresh_prefix``) before anything is read or written.
    """
    validate_args(args)
    if not args.resume:
        check_fresh_prefix(str(args.save))
    t0 = time.perf_counter()
    platform = select_device(args.device)
    plan = make_plan(args)
    Path(plan.prefix).parent.mkdir(parents=True, exist_ok=True)
    state = _load_state(plan, t0) if args.resume else _fresh_state(plan, t0)
    keep = _kept_frames(plan, state, args.resume)  # every check passed
    b, n, d = plan.s0.shape
    print(
        f"sequential: {b} members, N={n} d={d}, m {plan.m_start} -> {plan.m_stop} "
        f"in {plan.schedule.size} steps ({state.done} done) on {platform}",
        flush=True,
    )
    writers: Dict[int, TrajectoryWriter] = {}
    try:
        _open_paths(plan, keep, writers)
        _advance(plan, state, writers, args)
        _save(plan, state, writers)
        _close_paths(plan, state, writers)
    finally:
        for writer in writers.values():  # still open only after an error
            writer.close({}, {"complete": False})  # frames kept for --resume
    return _finish(plan, state, args, platform)


# ============================================================
# __main__
# ============================================================

if __name__ == "__main__":
    parsed = build_parser().parse_args()
    try:
        result = run(parsed)
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
    print(json.dumps(result, indent=2, default=_jsonable), flush=True)
