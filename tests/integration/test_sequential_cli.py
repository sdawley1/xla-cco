#!/usr/bin/env python3

"""
Integration tests of the sequential-constraint CLI (``xla_cco.cli.sequential``).

Hand-computed k-sets used below (cubic boxes of density 1, side L, half-space
vectors k = 2 pi n / L): every chi, target or checkpoint, maps to the count
of |k| < K(chi). In d = 3, the shells |n|^2 = 1, 2, 3, 4 hold 3, 6, 4 and 3
vectors; at N = 100, K(0.05) bounds |n|^2 < 3.72, so m_stop = 13 and the
k-set ends after the next shell, M = 16; the checkpoint chi = 0.035 bounds
|n|^2 < 2.93: count 9 (tag chi 9 / 297 = 0.030303). In d = 2 the shells
|n|^2 = 1, 2, 4, 5 hold 2, 2, 2 and 4 vectors; at N = 12, K(chi) bounds
|n|^2 < 48 chi / pi, so chi = 0.5 gives m_stop = 10, and chi = 0.2 and 0.15
both give the count 4.

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

# ----- numerics -----
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import oracle
from strategies import dims

# ----- project -----
from xla_cco.box import cubic_box
from xla_cco.cli import sequential as sq
from xla_cco.energy import make_stealthy_energy
from xla_cco.io.configpack import read_configpack, stack_fractional
from xla_cco.io.trajstore import open_trajectory
from xla_cco.kvectors import (
    chi_from_count,
    enumerate_kvectors,
    k_outer_from_ka,
    ka_from_chi,
    unit_ball_volume,
)
from xla_cco.minimize.lbfgs import LBFGSSettings
from xla_cco.minimize.sequential import (
    START_SLACK,
    SequentialSettings,
    sequential_relax,
)

# ============================================================
# CONSTANTS
# ============================================================

D3_PACK = Path(__file__).resolve().parents[1] / "data" / "inputs" / "poisson_d3_n100"
TOL = 1e-20
ATOL_RESUME = 1e-12  # brief: resumed and uninterrupted runs agree to 1e-12
D3_TAG = "0.030303"  # f"{9 / 297:.6f}"
# a short L-BFGS budget makes the d = 2 runs retry and freeze members (seed 0)
SHORT_EVALS = 20
SHORT = ("--max-evals", str(SHORT_EVALS))
STEPS_FLOAT = ("energy", "displacement")
STEPS_EXACT = ("counts", "status", "n_evals", "attempts", "m_reached", "alive")
LOG_KEYS = {
    "args",
    "N",
    "d",
    "M",
    "m_start",
    "m_stop",
    "chi_stop",
    "status_counts",
    "n_alive",
    "m_reached",
    "checkpoints",
    "wall_seconds",
    "jax_version",
    "device",
}

# ============================================================
# HELPERS
# ============================================================


def _k_of_chi(chi: float, d: int) -> float:
    return k_outer_from_ka(ka_from_chi(chi, 1.0, d), 1.0, d)


def _d3(save: Path, *extra: str) -> List[str]:
    return [
        "--dim", "3", "--load", str(D3_PACK), "--chi", "0.05",
        "--checkpoint-chi", "0.035", "--save", str(save), "--device", "cpu",
        *extra,
    ]  # fmt: skip


def _d2(save: Path, *extra: str) -> List[str]:
    return [
        "--dim", "2", "--poisson", "12", "3", "--chi", "0.5",
        "--save", str(save), "--device", "cpu", *extra,
    ]  # fmt: skip


def _run(argv: List[str]) -> Dict[str, Any]:
    """Run the CLI in-process and restore the default device afterwards."""
    saved = jax.config.jax_default_device
    try:
        return sq.run(sq.build_parser().parse_args(argv))
    finally:
        jax.config.update("jax_default_device", saved)


def _phi(s: np.ndarray, basis: np.ndarray, k_outer: float) -> np.ndarray:
    """Energies of (b, n, d) configs under a k-set built from scratch."""
    box = cubic_box(s.shape[1], s.shape[2])
    assert np.array_equal(np.asarray(box.basis), basis)
    kset = enumerate_kvectors(basis, 0.0, k_outer)
    energy = make_stealthy_energy(box, kset)
    return np.array([float(energy(jnp.asarray(row))) for row in s])


def _pack(path: Path) -> Tuple[np.ndarray, List[Any]]:
    cfgs = read_configpack(path)
    return stack_fractional(cfgs)[0], cfgs


def _inside_shell(k_sq: np.ndarray, m: int) -> bool:
    """True when the first m vectors cut a shell of equal |k| (independent)."""
    return m > 0 and bool(np.isclose(k_sq[m], k_sq[m - 1], rtol=1e-9, atol=0.0))


@pytest.fixture(scope="module")
def smoke(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """One d = 3, N = 100 run shared by the smoke and checkpoint tests."""
    out = tmp_path_factory.mktemp("smoke")
    _run(_d3(out / "out"))
    yield out


# ============================================================
# END TO END
# ============================================================


@pytest.mark.critical
def test_smoke_outputs_are_ground_states(smoke: Path) -> None:
    for suffix in (
        ".ConfigPack", "_Success.ConfigPack", f"_chi{D3_TAG}.ConfigPack",
        "_path0.positions.f64", "_path0.npz", "_path0.json",
        "_steps.npz", "_state.npz", "_log.json",
    ):  # fmt: skip
        assert Path(str(smoke / "out") + suffix).is_file(), suffix
    log = json.loads((smoke / "out_log.json").read_text())
    assert set(log) >= LOG_KEYS
    assert (log["N"], log["d"], log["M"], log["m_start"], log["m_stop"]) == (
        100, 3, 16, 0, 13,
    )  # fmt: skip
    assert log["chi_stop"] == 13 / 297 and log["device"] == "cpu"
    assert log["n_alive"] == 5 and log["m_reached"] == [13] * 5
    assert log["jax_version"] == jax.__version__ and log["wall_seconds"] > 0.0
    assert sum(log["status_counts"].values()) == 13 * 5
    assert [c["m"] for c in log["checkpoints"]] == [9]
    s, cfgs = _pack(smoke / "out")
    side = 100.0 ** (1.0 / 3.0)
    assert s.shape == (5, 100, 3)
    for c in cfgs:
        assert c.cell_size == side and np.array_equal(c.basis, np.eye(3) * side)
    basis = np.eye(3) * side
    k_stop = _k_of_chi(0.05, 3)
    assert enumerate_kvectors(basis, 0.0, k_stop).n.shape[0] == 13
    assert np.all(_phi(s, basis, k_stop) < TOL)
    succ, _ = _pack(smoke / "out_Success")
    assert np.array_equal(succ, s)
    steps = np.load(smoke / "out_steps.npz")
    assert np.array_equal(steps["counts"], np.arange(1, 14))
    assert steps["energy"].shape == (13, 5) and np.all(steps["alive"])


@pytest.mark.critical
def test_checkpoint_is_ground_state_at_its_chi(smoke: Path) -> None:
    s, cfgs = _pack(smoke / f"out_chi{D3_TAG}")
    assert s.shape == (5, 100, 3)
    side = 100.0 ** (1.0 / 3.0)
    basis = np.eye(3) * side
    k9 = 2.0 * math.pi / side * math.sqrt(2.5)  # shells |n|^2 = 1, 2
    assert enumerate_kvectors(basis, 0.0, k9).n.shape[0] == 9
    assert np.all(_phi(s, basis, k9) < TOL)
    assert all(np.array_equal(c.basis, basis) for c in cfgs)
    # the pack holds the state each member had right after the step m = 9
    frames, arrays, _ = open_trajectory(smoke / "out_path0")
    at9 = int(np.flatnonzero(arrays["m"] == 9)[0])
    assert np.array_equal(np.asarray(frames[at9]), s[0])


@pytest.mark.critical
def test_k_fixed_cells_hold_the_counted_vectors(smoke: Path, tmp_path: Path) -> None:
    _run(_d3(tmp_path / "out", "--k-fixed", "1.0"))
    for name, m in ((f"_chi{D3_TAG}", 9), ("_Success", 13)):
        got, cfgs = _pack(Path(str(tmp_path / "out") + name))
        ref, _ = _pack(Path(str(smoke / "out") + name))
        basis = np.asarray(cfgs[0].basis)
        assert enumerate_kvectors(basis, 0.0, 1.0).n.shape[0] == m
        assert np.allclose(got, ref, rtol=0.0, atol=ATOL_RESUME)
    side = 100.0 ** (1.0 / 3.0)
    for c in read_configpack(tmp_path / "out"):  # the main pack stays at density 1
        assert np.array_equal(c.basis, np.eye(3) * side)
    _, arrays, _ = open_trajectory(tmp_path / "out_path0")
    # k_unit / K: |k| halfway (in |k|^2) between the cut shell and the next one
    want = {3: 1.5, 9: 2.5, 13: 3.5}
    for m, scale in zip(arrays["m"], arrays["side_scale"], strict=True):
        if int(m) in want:
            k_unit = 2.0 * math.pi / side * math.sqrt(want[int(m)])
            assert math.isclose(scale, k_unit, rel_tol=1e-12)
        else:
            assert math.isnan(scale)
    finite = np.isfinite(arrays["side_scale"])
    assert np.array_equal(finite, arrays["shell_end"] & (arrays["m"] < 16))


@pytest.mark.critical
def test_checkpoint_count_is_added_to_a_stride_schedule(tmp_path: Path) -> None:
    """Stride 4 gives counts 4, 8, 10; the shell end 6 (chi 0.3) joins them."""
    extra = ("--schedule", "stride", "--stride", "4", "--checkpoint-chi", "0.3")
    log = _run(_d2(tmp_path / "out", *extra))
    with np.load(tmp_path / "out_steps.npz") as steps:
        assert steps["counts"].tolist() == [4, 6, 8, 10]
    assert log["checkpoint_counts"] == [6] and log["n_steps"] == 4
    assert [c["m"] for c in log["checkpoints"]] == [6]
    s, _ = _pack(tmp_path / "out_chi0.272727")  # 6 / 22
    side = 12.0**0.5
    k6 = 2.0 * math.pi / side * math.sqrt(4.5)  # shells |n|^2 = 1, 2, 4
    assert enumerate_kvectors(np.eye(2) * side, 0.0, k6).n.shape[0] == 6
    assert np.all(_phi(s, np.eye(2) * side, k6) < TOL)
    # the pack holds the states right after the step m = 6 (not m = 8)
    members = log["checkpoints"][0]["members"]
    assert len(members) == s.shape[0] >= 1
    if 0 in members:
        frames, arrays, _ = open_trajectory(tmp_path / "out_path0")
        at6 = int(np.flatnonzero(arrays["m"] == 6)[0])
        assert np.array_equal(np.asarray(frames[at6]), s[members.index(0)])


@pytest.mark.high
def test_full_path_frames_match_direct_run(tmp_path: Path) -> None:
    _run(
        _d2(tmp_path / "out", "--full-path", "0", "1", "2", *SHORT, "--save-every", "5")
    )
    box = cubic_box(12, 2)
    kset = enumerate_kvectors(np.asarray(box.basis), 0.0, 10.0)
    s0 = np.random.default_rng(0).random((3, 12, 2))
    record: List[Tuple[int, np.ndarray, np.ndarray]] = []
    lbfgs = LBFGSSettings(energy_tol=TOL, max_evals_per_pass=SHORT_EVALS)
    res = sequential_relax(
        box, kset, s0, SequentialSettings(lbfgs=lbfgs), np.arange(1, 11),
        on_step=lambda j, m, s, adv: record.append((m, s, adv)),
    )  # fmt: skip
    # the case covered: member 1 freezes in the first segment (steps 0-4) and
    # the others are retried in the second, as rows 0, 1 of a 2-member batch
    assert res.m_reached.tolist() == [5, 4, 5] and res.attempts[5, 2] > 1
    with np.load(tmp_path / "out_steps.npz") as got:
        for key in ("counts", "status", "n_evals", "attempts", "m_reached", "alive"):
            assert np.array_equal(got[key], getattr(res, key)), key
        for key in STEPS_FLOAT:  # relative: failed energies are ~1e-16
            assert np.allclose(got[key], getattr(res, key), rtol=ATOL_RESUME,
                               atol=0.0, equal_nan=True), key  # fmt: skip
    for i in range(3):
        frames, arrays, _ = open_trajectory(tmp_path / f"out_path{i}")
        adv = np.array([a[i] for _, _, a in record])
        want = np.stack([s0[i]] + [s[i] for _, s, a in record if a[i]])
        assert np.allclose(np.asarray(frames), want, rtol=0.0, atol=ATOL_RESUME)
        m = arrays["m"]
        steps = np.array([count for count, _, _ in record])  # ends when all froze
        assert np.array_equal(m, np.concatenate([[0], steps[adv]]))
        assert np.all(np.diff(m) > 0)
        inside = np.array([_inside_shell(kset.k_sq, int(x)) for x in m])
        chi = arrays["chi"]  # chi_from_count(m, 12, 2) = m / 22, also inside shells
        assert np.all(np.isfinite(chi)) and np.all(np.diff(chi) > 0)
        assert np.allclose(chi, m / 22.0, rtol=1e-15, atol=0.0)
        assert np.array_equal(arrays["shell_end"], (m > 0) & ~inside)
        assert arrays["energy"][0] == 0.0
        energy = res.energy[: steps.size, i][adv]
        assert np.allclose(arrays["energy"][1:], energy, rtol=ATOL_RESUME, atol=0.0)
        assert np.all(np.isnan(arrays["side_scale"]))


RESUME_ARGS = ("--full-path", "0", "1", "2", "--checkpoint-chi", "0.2", *SHORT,
               "--save-every", "2")  # fmt: skip
LOG_SAME = (
    "N", "d", "M", "m_start", "m_stop", "chi_stop", "n_steps", "steps_done",
    "status_counts", "n_alive", "m_reached", "checkpoint_counts",
)  # fmt: skip
KILLED = 17  # exit status of the killed driver
KILLER = """
import os
import sys

from xla_cco.cli import sequential as sq

mode, at, calls = sys.argv[1], int(sys.argv[2]), [0]
real_save, real_step = sq._save, sq._on_step


def save(*args, **kwargs):
    real_save(*args, **kwargs)
    calls[0] += 1
    if calls[0] == at:
        os._exit(KILLED)  # no Python buffer flush, as SIGKILL


def step(plan, state, writers, *rest):
    real_step(plan, state, writers, *rest)
    calls[0] += 1
    if calls[0] == at:
        if mode == "mid_segment":  # frame files ahead of the state
            for writer in writers.values():
                writer.flush()
        os._exit(KILLED)  # "step": frames of this run only in the buffer


if mode == "after_save":
    sq._save = save
else:
    sq._on_step = step
sq.run(sq.build_parser().parse_args(sys.argv[3:]))
""".replace("KILLED", str(KILLED))


def _assert_same_run(got: Path, want: Path) -> None:
    """Outputs of a resumed run (dir ``got``) equal those of ``want``."""
    names = sorted(p.name for p in want.iterdir())
    assert sorted(p.name for p in got.iterdir()) == names
    for name in [n[: -len(".ConfigPack")] for n in names if n.endswith(".ConfigPack")]:
        assert np.allclose(_pack(got / name)[0], _pack(want / name)[0], rtol=0.0,
                           atol=ATOL_RESUME), name  # fmt: skip
    with (
        np.load(got / "out_steps.npz") as got_steps,
        np.load(want / "out_steps.npz") as want_steps,
    ):
        assert set(got_steps.files) == set(STEPS_FLOAT + STEPS_EXACT)
        for key in STEPS_EXACT:
            assert np.array_equal(got_steps[key], want_steps[key]), key
        for key in STEPS_FLOAT:  # relative: failed energies are ~1e-16
            assert np.allclose(
                got_steps[key], want_steps[key], rtol=ATOL_RESUME, atol=0.0,
                equal_nan=True,
            ), key  # fmt: skip
    paths = [n for n in names if n.startswith("out_path") and n.endswith(".json")]
    for name in [n[: -len(".json")] for n in paths]:
        got_f, got_a, _ = open_trajectory(got / name)
        want_f, want_a, _ = open_trajectory(want / name)
        assert got_f.shape == want_f.shape
        assert np.allclose(got_f, want_f, rtol=0.0, atol=ATOL_RESUME)
        assert np.array_equal(got_a["m"], want_a["m"])
        assert np.allclose(
            got_a["energy"], want_a["energy"], rtol=ATOL_RESUME, atol=0.0
        )
    got_log = json.loads((got / "out_log.json").read_text())
    want_log = json.loads((want / "out_log.json").read_text())
    for key in LOG_SAME:
        assert got_log[key] == want_log[key], key
    marks = [
        [
            (c["m"], c["chi"], c["members"], Path(c["prefix"]).name)
            for c in log["checkpoints"]
        ]
        for log in (got_log, want_log)
    ]
    assert marks[0] == marks[1] and len(marks[1]) == 1


@pytest.mark.critical
def test_resume_equals_uninterrupted_run(tmp_path: Path) -> None:
    (tmp_path / "u").mkdir()
    (tmp_path / "r").mkdir()
    _run(_d2(tmp_path / "u" / "out", *RESUME_ARGS))
    _run(_d2(tmp_path / "r" / "out", *RESUME_ARGS, "--stop-after", "5"))
    with np.load(tmp_path / "r" / "out_state.npz") as state:
        assert int(state["steps_done"]) == 5
        # member 1 froze before the stop: the resumed batch is members 0, 2
        assert state["alive"].tolist() == [True, False, True]
    with np.load(tmp_path / "r" / "out_steps.npz") as part:
        assert np.all(part["attempts"][5:] == 0)
    _run(_d2(tmp_path / "r" / "out", *RESUME_ARGS, "--resume"))
    with np.load(tmp_path / "u" / "out_steps.npz") as want_steps:
        assert np.max(want_steps["attempts"][5:]) > 1, "retries after the stop"
    _assert_same_run(tmp_path / "r", tmp_path / "u")


@pytest.mark.critical
@pytest.mark.parametrize(
    ("mode", "at", "saved"),
    [("after_save", 2, 4), ("mid_segment", 4, 2)],
)
def test_regression_D124_resume_after_a_hard_kill(
    tmp_path: Path, mode: str, at: int, saved: int
) -> None:
    """A process killed without flushing Python buffers resumes exactly.

    ``after_save``: killed right after the 2nd save (4 steps saved).
    ``mid_segment``: killed at step 4, inside the 2nd segment, after its frames
    and its checkpoint reached the disk (frame files ahead of the state).
    """
    (tmp_path / "u").mkdir()
    (tmp_path / "r").mkdir()
    _run(_d2(tmp_path / "u" / "out", *RESUME_ARGS))
    argv = _d2(tmp_path / "r" / "out", *RESUME_ARGS)
    _killed(tmp_path, mode, at, argv)
    with np.load(tmp_path / "r" / "out_state.npz") as state:
        assert int(state["steps_done"]) == saved
    _run([*argv, "--resume"])
    _assert_same_run(tmp_path / "r", tmp_path / "u")


def _killed(tmp_path: Path, mode: str, at: int, argv: List[str]) -> None:
    """Run the CLI in a subprocess that ``KILLER`` kills (mode, at)."""
    script = tmp_path / "killer.py"
    script.write_text(KILLER)
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    proc = subprocess.run(
        [sys.executable, str(script), mode, str(at), *argv],
        capture_output=True, text=True, env=env, check=False, cwd=tmp_path,
    )  # fmt: skip
    assert proc.returncode == KILLED, proc.stderr


@pytest.mark.critical
def test_regression_D124_resume_after_a_kill_during_a_resumed_run(
    tmp_path: Path,
) -> None:
    """D-124: a resumed run killed before its first save kept no frames.

    Leg 1 is killed right after its 1st save (2 steps saved); leg 2 resumes
    and is killed at its first step, before any save, with its own frames only
    in the write buffer; leg 3 resumes again and must equal an uninterrupted
    run (the frames of leg 1 must still be on disk).
    """
    (tmp_path / "u").mkdir()
    (tmp_path / "r").mkdir()
    _run(_d2(tmp_path / "u" / "out", *RESUME_ARGS))
    argv = _d2(tmp_path / "r" / "out", *RESUME_ARGS)
    _killed(tmp_path, "after_save", 1, argv)
    _killed(tmp_path, "step", 1, [*argv, "--resume"])
    with np.load(tmp_path / "r" / "out_state.npz") as state:
        assert int(state["steps_done"]) == 2
    _run([*argv, "--resume"])
    _assert_same_run(tmp_path / "r", tmp_path / "u")


def _snapshot(folder: Path) -> Dict[str, bytes]:
    return {p.name: p.read_bytes() for p in folder.iterdir()}


@pytest.mark.medium
@pytest.mark.parametrize("start", [("--chi-start", "0.2"), ("--m-start", "4")])
def test_regression_D127_failed_start_check_leaves_an_earlier_run_untouched(
    tmp_path: Path, start: Tuple[str, str]
) -> None:
    """D-127: a refused start check had opened (truncated) the path files.

    The prefix holds an earlier run's outputs without its state and log, so
    that a fresh run over it is allowed (D-129); random starts are not ground
    states of the first 4 wavevectors (the count of K(0.2)), and the refused
    run must leave every file, the path frames included, byte for byte.
    """
    _run(_d2(tmp_path / "out", "--checkpoint-chi", "0.2"))
    for suffix in ("_state.npz", "_log.json"):
        Path(f"{tmp_path / 'out'}{suffix}").unlink()
    before = _snapshot(tmp_path)
    assert len(before["out_path0.positions.f64"]) > 0, "frames to lose"
    with pytest.raises(ValueError, match="not ground states"):
        _run(_d2(tmp_path / "out", *start))
    assert _snapshot(tmp_path) == before


@pytest.mark.high
@pytest.mark.parametrize(
    "kept", [("_state.npz", "_log.json"), ("_state.npz",), ("_log.json",)]
)
def test_regression_D129_fresh_run_over_an_existing_prefix_is_refused(
    tmp_path: Path, kept: Tuple[str, ...]
) -> None:
    """D-129: a fresh run left an earlier run's Success/checkpoint/path files.

    Without --resume a run over a prefix that holds a state or a log is
    refused before anything is written, naming the file.
    """
    _run(_d2(tmp_path / "out", "--checkpoint-chi", "0.2", "--full-path", "0", "1"))
    for suffix in {"_state.npz", "_log.json"} - set(kept):
        Path(f"{tmp_path / 'out'}{suffix}").unlink()
    before = _snapshot(tmp_path)
    assert "out_Success.ConfigPack" in before and "out_path1.npz" in before
    name = f"out{kept[0]}".replace(".", r"\.")
    # another retry policy and no path of member 1: files it would not rewrite
    with pytest.raises(ValueError, match=rf"{name}.*--resume"):
        _run(_d2(tmp_path / "out", "--retries", "0", "--full-path", "0", *SHORT))
    assert _snapshot(tmp_path) == before
    # the same prefix continues with --resume (state present) as before
    if "_state.npz" in kept:
        argv = _d2(tmp_path / "out", "--checkpoint-chi", "0.2", "--full-path", "0", "1")
        log = _run([*argv, "--resume"])
        assert log["steps_done"] == log["n_steps"]


@pytest.mark.critical
def test_regression_D128_checkpoint_count_equals_the_target_count_at_the_same_chi(
    tmp_path: Path,
) -> None:
    """D-128: checkpoints mapped chi to the largest shell end with
    chi_from_count <= C, the target to the count of |k| < K(chi).

    N = 12, d = 2: K(0.15) bounds |n|^2 < 2.29, i.e. 4 vectors, while the old
    checkpoint rule gave 2 (4 / 22 > 0.15). A checkpoint at the target chi
    is accepted and holds the target count.
    """
    side = 12.0**0.5
    k15 = _k_of_chi(0.15, 2)
    assert enumerate_kvectors(np.eye(2) * side, 0.0, k15).n.shape[0] == 4
    assert chi_from_count(4, 12, 2) > 0.15  # the old rule's count was smaller
    log = _run(_d2(tmp_path / "long", "--checkpoint-chi", "0.15", "0.5"))
    short = _run(
        ["--dim", "2", "--poisson", "12", "3", "--chi", "0.15",
         "--save", str(tmp_path / "short"), "--device", "cpu"]
    )  # fmt: skip
    assert log["checkpoint_counts"] == [short["m_stop"], log["m_stop"]] == [4, 10]
    s, _ = _pack(tmp_path / "long_chi0.181818")  # tag: chi_from_count(4, 12, 2)
    assert s.shape[0] >= 1 and np.all(_phi(s, np.eye(2) * side, k15) < TOL)
    # the same starts and steps 1-4: the checkpoint is the short run's result
    ok, _ = _pack(tmp_path / "short_Success")
    assert np.allclose(s, ok, rtol=0.0, atol=ATOL_RESUME)
    at_target, _ = _pack(tmp_path / "long_chi0.454545")  # 10 / 22
    success, _ = _pack(tmp_path / "long_Success")
    assert np.array_equal(at_target, success)
    # N = 1024, d = 2, chi = 0.6: the old rule refused a checkpoint at the target
    big = sq.make_plan(
        sq.build_parser().parse_args(
            ["--dim", "2", "--poisson", "1024", "1", "--chi", "0.6",
             "--checkpoint-chi", "0.6", "--save", str(tmp_path / "big"),
             "--device", "cpu"]
        )
    )  # fmt: skip
    k06 = _k_of_chi(0.6, 2)
    assert enumerate_kvectors(np.eye(2) * 32.0, 0.0, k06).n.shape[0] == big.m_stop
    assert big.checkpoints == [big.m_stop] and big.schedule[-1] == big.m_stop


@pytest.mark.high
def test_m_start_continues_from_loaded_ground_states(tmp_path: Path) -> None:
    _run(_d2(tmp_path / "first", "--checkpoint-chi", "0.2"))
    argv = [
        "--dim", "2", "--load", str(tmp_path / "first_chi0.181818"),
        "--m-start", "4", "--chi", "0.5", "--save", str(tmp_path / "out"),
        "--device", "cpu",
    ]  # fmt: skip
    log = _run(argv)
    assert (log["m_start"], log["m_stop"], log["n_alive"]) == (4, 10, 3)
    s, _ = _pack(tmp_path / "out")
    assert np.all(_phi(s, np.eye(2) * 12.0**0.5, _k_of_chi(0.5, 2)) < TOL)
    _, arrays, _ = open_trajectory(tmp_path / "out_path0")
    assert arrays["m"][0] == 4 and 0.0 <= arrays["energy"][0] < TOL
    assert np.array_equal(arrays["m"], np.arange(4, 11))
    # random starts are not ground states of the first 4 wavevectors
    with pytest.raises(ValueError, match="not ground states"):
        _run(_d2(tmp_path / "bad", "--m-start", "4"))


# ============================================================
# ERRORS
# ============================================================


@pytest.mark.medium
@pytest.mark.parametrize(
    ("argv", "match"),
    [
        (["--dim", "2", "--chi", "0.5"], "--load"),
        (["--dim", "2", "--poisson", "12", "3", "--load", str(D3_PACK),
          "--chi", "0.5"], "--load"),
        (["--dim", "2", "--poisson", "12", "3"], "--chi"),
        (["--dim", "2", "--poisson", "12", "3", "--chi", "0.5", "--m-stop", "4"],
         "--chi"),
        (["--dim", "2", "--poisson", "12", "3", "--chi", "0.5",
          "--checkpoint-chi", "0.9"], "checkpoint"),
        (["--dim", "2", "--poisson", "12", "3", "--chi", "0.5",
          "--checkpoint-chi", "0.05"], "checkpoint"),
        (["--dim", "2", "--poisson", "12", "3", "--chi", "0.5", "--m-start", "4",
          "--checkpoint-chi", "0.2"], "checkpoint"),
        (["--dim", "2", "--poisson", "12", "3", "--chi", "0.5", "--stride", "0"],
         "--stride"),
        (["--dim", "2", "--poisson", "12", "3", "--chi", "0.5", "--full-path", "3"],
         "--full-path"),
        (["--dim", "2", "--poisson", "12", "3", "--m-stop", "1", "--k-fixed", "1"],
         "shell"),
        (["--dim", "2", "--poisson", "12", "3", "--m-stop", "4", "--m-start", "4"],
         "m_start"),
        (["--dim", "2", "--poisson", "12", "3", "--chi", "0.5", "--seed", "-1"],
         "--seed must be >= 0"),
        (["--dim", "2", "--poisson", "12", "3", "--chi", "0.5",
          "--seed-starts", "-1"], "--seed-starts must be >= 0"),
    ],
)  # fmt: skip
def test_rejects_bad_arguments(tmp_path: Path, argv: List[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _run([*argv, "--save", str(tmp_path / "out"), "--device", "cpu"])
    assert list(tmp_path.iterdir()) == [], "nothing is written before the checks"


@pytest.mark.medium
def test_resume_rejects_changed_arguments(tmp_path: Path) -> None:
    base = ["--dim", "2", "--poisson", "12", "3", "--m-stop", "2"]
    _run([*base, "--save", str(tmp_path / "out"), "--device", "cpu"])
    with pytest.raises(ValueError, match="seed"):
        _run([*base, "--seed", "1", "--resume", "--save", str(tmp_path / "out"),
              "--device", "cpu"])  # fmt: skip


@pytest.mark.medium
def test_module_exits_with_status_1_on_bad_argument(tmp_path: Path) -> None:
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    cmd = [
        sys.executable, "-m", "xla_cco.cli.sequential", "--dim", "2",
        "--poisson", "12", "3", "--chi", "0.5", "--m-stop", "4",
        "--save", str(tmp_path / "out"), "--device", "cpu",
    ]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 1
    assert "ERROR" in proc.stderr and "--chi" in proc.stderr


@pytest.mark.low
def test_help_runs() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "xla_cco.cli.sequential", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--checkpoint-chi" in proc.stdout and "--k-fixed" in proc.stdout
    assert "--stop-after" not in proc.stdout


# ============================================================
# PROPERTIES OF THE HELPERS
# ============================================================


def _oracle_shells(n: int, d: int, count: int) -> Tuple[np.ndarray, np.ndarray]:
    """(n rows, k_sq) of at least ``count`` vectors sorted by |k|^2 (scan)."""
    side = float(n) ** (1.0 / d)
    radius = (2.0 * count / unit_ball_volume(d)) ** (1.0 / d) + 2.0
    rows, k_sq = oracle.halfspace_kvectors(
        np.eye(d) * side, 0.0, 2.0 * math.pi * radius / side
    )
    order = np.argsort(k_sq, kind="stable")
    assert rows.shape[0] >= count, "scan radius too small"
    return rows[order], k_sq[order]


@pytest.mark.critical
@settings(deadline=None, max_examples=30)
@given(dims(), st.integers(2, 60), st.integers(1, 60))
def test_build_kset_ends_one_shell_beyond_m_stop(d: int, n: int, m_stop: int) -> None:
    rows, k_sq = _oracle_shells(n, d, 4 * m_stop + 20)
    gaps = [e for e in range(m_stop + 1, k_sq.size) if k_sq[e] > k_sq[e - 1] * 1.001]
    want = gaps[0]  # the first shell end beyond m_stop
    kset = sq.build_kset(cubic_box(n, d), m_stop)
    assert kset.n.shape[0] == want and kset.k_inner == 0.0
    assert {tuple(r) for r in kset.n} == {tuple(r) for r in rows[:want]}
    assert np.allclose(kset.k_sq, k_sq[:want], rtol=1e-12)


@pytest.mark.high
@settings(deadline=None, max_examples=40)
@given(dims(), st.integers(2, 40), st.lists(st.floats(0.001, 1.0), min_size=1,
                                            max_size=3))  # fmt: skip
def test_target_and_checkpoints_map_chi_to_the_count_below_k(
    d: int, n: int, chis: List[float]
) -> None:
    """Target and checkpoints: the count of |k| < K(chi) (oracle scan)."""
    side = float(n) ** (1.0 / d)
    want = []
    for chi in chis:
        k_chi = _k_of_chi(chi, d)
        bound = (k_chi * side / (2.0 * math.pi)) ** 2  # on |n|^2
        assume(abs(bound - round(bound)) > 1e-9 * max(bound, 1.0))  # no tie at K
        want.append(oracle.halfspace_kvectors(np.eye(d) * side, 0.0, k_chi)[0].shape[0])
    box = cubic_box(n, d)
    assert [sq.count_of_chi(box, chi, n) for chi in chis] == want
    assert sq.count_of_chi(box, 1e-300, n) == 0  # K far below the first shell
    if min(want) == 0:
        with pytest.raises(ValueError, match="checkpoint"):
            sq.checkpoint_counts(box, chis, n, 0, max(want))
        return
    assert sq.checkpoint_counts(box, chis, n, 0, max(want)) == sorted(set(want))
    # a count at or below m_start, or above m_stop, is refused
    with pytest.raises(ValueError, match="checkpoint"):
        sq.checkpoint_counts(box, chis, n, min(want), max(want))
    with pytest.raises(ValueError, match="checkpoint"):
        sq.checkpoint_counts(box, chis, n, 0, max(want) - 1)


@pytest.mark.high
@settings(deadline=None, max_examples=40)
@given(dims(), st.integers(2, 30), st.data())
def test_frame_arrays_mark_shells(d: int, n: int, data: st.DataObject) -> None:
    rows, k_sq = _oracle_shells(n, d, 40)
    kset = enumerate_kvectors(np.eye(d) * n ** (1.0 / d), 0.0, math.sqrt(k_sq[30]))
    m_total = kset.n.shape[0]
    picks = data.draw(st.sets(st.integers(0, m_total), min_size=1))
    m = np.array(sorted(picks), dtype=np.int64)
    energy = np.arange(m.size, dtype=np.float64) * 1e-22
    # a scale offered for every complete shell, the last one (m = M) included
    scales = {int(x): 0.5 + x for x in m if x > 0 and not _inside_shell(k_sq, int(x))}
    out = sq.frame_arrays(m, energy, kset, n, scales)
    inside = np.array([_inside_shell(k_sq, int(x)) for x in m])
    assert np.array_equal(out["m"], m) and np.array_equal(out["energy"], energy)
    assert np.all(np.isfinite(out["chi"])) and np.all(np.diff(out["chi"]) > 0)
    assert np.allclose(out["chi"], m / (d * (n - 1)), rtol=1e-15, atol=0.0)
    assert np.array_equal(out["shell_end"], (m > 0) & ~inside)
    below_last = (m > 0) & ~inside & (m < m_total)  # side_scale stays nan at M
    want_scale = np.array(
        [scales[int(x)] if b else np.nan for x, b in zip(m, below_last, strict=True)]
    )
    assert np.array_equal(out["side_scale"], want_scale, equal_nan=True)


@pytest.mark.high
@settings(deadline=None, max_examples=60)
@given(
    st.lists(
        st.one_of(
            st.floats(0.0, 1e-17),
            st.sampled_from([np.nan, np.inf, 2e-20, START_SLACK * 1e-20]),
        ),
        min_size=1,
        max_size=6,
    )
)
def test_start_check_uses_the_library_slack(values: List[float]) -> None:
    """Starts pass below START_SLACK * tol (finite); the error names the rest."""
    energies = np.array(values)
    bad = [i for i, e in enumerate(values) if not e < START_SLACK * TOL]
    if not bad:
        sq.check_start_energies(energies, TOL, 4)
        return
    with pytest.raises(ValueError, match="not ground states") as err:
        sq.check_start_energies(energies, TOL, 4)
    assert f"members {bad}" in str(err.value)


@pytest.mark.medium
def test_start_check_accepts_energies_between_tol_and_the_slack() -> None:
    sq.check_start_energies(np.array([0.5, 2.0, 9.9]) * TOL, TOL, 4)  # all accepted
    with pytest.raises(ValueError, match=r"members \[1\]"):
        sq.check_start_energies(np.array([2.0, 10.0]) * TOL, TOL, 4)
