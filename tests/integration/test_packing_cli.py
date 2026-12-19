#!/usr/bin/env python3

"""
Integration tests of the packing command line (``xla_cco.cli.packing``):
Poisson and bundled inputs, the files and log fields it writes, ground states
verified by the NumPy oracles, the cell list against all pairs, capacity
overflow and argument errors.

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
from typing import Any, Dict, List

# ----- numerics -----
import jax.numpy as jnp
import numpy as np
import pytest

# ----- project -----
import oracle
import softcore_oracle as sco
from tolerances import ATOL_SOFTCORE_GROUND_S, RTOL_SOFTCORE_GROUND_R
from xla_cco.box import Box
from xla_cco.cli import packing
from xla_cco.io.configpack import read_configpack, stack_fractional
from xla_cco.kvectors import enumerate_kvectors, k_outer_from_ka, ka_from_chi
from xla_cco.softcore import packing_fraction_from_sigma

# ============================================================
# HELPERS
# ============================================================

D1_PACK = Path(__file__).resolve().parents[1] / "data" / "inputs" / "poisson_d1_n50"
LOG_KEYS = {
    "args",
    "N",
    "d",
    "M",
    "chi",
    "chi_target",
    "K",
    "sigma",
    "phi",
    "epsilon",
    "tol",
    "pair_method",
    "capacity",
    "grid",
    "n_configs",
    "n_success",
    "status_counts",
    "n_evals",
    "min_pair_distance",
    "packing_fraction_reached",
    "mean_contact_number",
    "contact_rtol",
    "start_overflows",
    "final_overflows",
    "wall_seconds",
    "jax_version",
    "device",
}


def _run(tmp_path: Path, extra: List[str], name: str = "out") -> Dict[str, Any]:
    argv = ["--device", "cpu", "--save", str(tmp_path / name)] + extra
    return packing.run(packing.build_parser().parse_args(argv))


def _verify_success(prefix: Path, d: int, chi: float, sigma: float) -> int:
    """Check the Success pack with the oracles; return its size."""
    configs = read_configpack(prefix.parent / (prefix.name + "_Success"))
    s, _ = stack_fractional(configs)
    n = s.shape[1]
    basis = np.asarray(configs[0].basis, dtype=np.float64)
    assert abs(abs(np.linalg.det(basis)) - n) < 1e-9 * n, "written cell: volume N"
    k_outer = k_outer_from_ka(ka_from_chi(chi, 1.0, d), 1.0, d)
    kset = enumerate_kvectors(basis, 0.0, k_outer)
    for cfg in np.asarray(s):
        assert np.all(oracle.structure_factor(cfg, kset.n) < ATOL_SOFTCORE_GROUND_S)
        r_min = sco.min_pair_distance(cfg, basis)
        assert r_min >= sigma * (1.0 - RTOL_SOFTCORE_GROUND_R)
    return int(s.shape[0])


# ============================================================
# RUNS
# ============================================================


@pytest.mark.critical
def test_poisson_run_writes_verified_ground_states(tmp_path: Path) -> None:
    log = _run(
        tmp_path,
        [
            "--dim",
            "2",
            "--chi",
            "0.2",
            "--phi",
            "0.5",
            "--poisson",
            "30",
            "3",
            "--seed",
            "4",
        ],
    )
    assert set(log) >= LOG_KEYS
    on_disk = json.loads((tmp_path / "out_log.json").read_text())
    assert on_disk["n_success"] == log["n_success"]
    assert log["n_configs"] == 3 and log["N"] == 30 and log["d"] == 2
    assert log["sigma"] == pytest.approx(2.0 * math.sqrt(0.5 / math.pi), rel=1e-14)
    assert log["phi"] == pytest.approx(0.5, rel=1e-14)
    assert log["pair_method"] == "pairs" and log["epsilon"] == 100.0
    assert log["n_success"] >= 2, log["status_counts"]
    assert len(read_configpack(tmp_path / "out")) == 3
    got = _verify_success(tmp_path / "out", 2, 0.2, log["sigma"])
    assert got == log["n_success"]
    reached = log["packing_fraction_reached"]
    assert reached["min"] >= 0.5 * (1.0 - 2 * RTOL_SOFTCORE_GROUND_R)
    assert log["min_pair_distance"]["min"] == pytest.approx(
        math.sqrt(reached["min"] * 4.0 / math.pi), rel=1e-12
    )
    assert log["mean_contact_number"]["mean"] >= 0.0
    arrays = np.load(tmp_path / "out_packing.npz")
    assert arrays["energy"].shape == (3,) and arrays["success"].sum() == got
    ok = arrays["success"]
    np.testing.assert_allclose(
        arrays["packing_fraction"][ok],
        [packing_fraction_from_sigma(r, 1.0, 2) for r in arrays["min_distance"][ok]],
        rtol=1e-14,
    )


@pytest.mark.critical
def test_bundled_input_in_one_dimension(tmp_path: Path) -> None:
    """The bundled d = 1, N = 50 pack at phi = 0.9 (sigma = 0.9)."""
    log = _run(
        tmp_path,
        ["--dim", "1", "--chi", "0.2", "--sigma", "0.9", "--load", str(D1_PACK)],
    )
    n_pack = len(read_configpack(D1_PACK))
    assert log["n_configs"] == n_pack and log["N"] == 50
    assert log["phi"] == pytest.approx(0.9, rel=1e-14)
    assert log["n_success"] >= n_pack - 1, log["status_counts"]
    assert _verify_success(tmp_path / "out", 1, 0.2, 0.9) == log["n_success"]
    contacts = np.load(tmp_path / "out_packing.npz")["mean_contact"]
    assert np.all(contacts[np.load(tmp_path / "out_packing.npz")["success"]] <= 2.0)


@pytest.mark.critical
def test_d1_close_packing_has_two_contacts(tmp_path: Path) -> None:
    """d = 1, chi = 0.3, phi = 1.0: every ground state is the integer lattice.

    Table I of Kim and Torquato gives Z = 2; it needs the paper's contact gap,
    since the gaps of a ground state are 1 only to within ~1e-11 (D-168).
    """
    log = _run(
        tmp_path,
        ["--dim", "1", "--chi", "0.3", "--phi", "1.0", "--poisson", "40", "3"]
        + ["--seed", "1"],
    )
    assert log["n_success"] >= 1, log["status_counts"]
    assert log["contact_rtol"] == pytest.approx(1e-3, rel=1e-12)
    z = log["mean_contact_number"]
    assert z["min"] == z["mean"] == z["max"] == 2.0, z
    arrays = np.load(tmp_path / "out_packing.npz")
    assert np.all(arrays["mean_contact"][arrays["success"]] == 2.0)


@pytest.mark.critical
def test_analyse_states_uses_the_paper_contact_gap() -> None:
    """Gaps 0.9996 and 1.0004 in turn, sigma just below 0.9996: Z = 2.

    The paper's cutoff sigma + 0.001 holds both neighbours; a cutoff of sigma
    itself (rtol = 0) would hold none, Z = 0 (D-168).
    """
    gaps = np.tile([0.9996, 1.0004], 5)
    x = np.concatenate([[0.0], np.cumsum(gaps)[:-1]])
    s = np.stack([x / 10.0, x / 10.0])[:, :, None]
    box = Box(basis=jnp.asarray([[10.0]]))
    sigma = 0.9996 - 1e-9
    out = packing.analyse_states(s, np.array([True, False]), box, sigma)
    assert out["mean_contact"][0] == 2.0
    assert out["min_distance"][0] == pytest.approx(0.9996, rel=1e-12)
    assert out["packing_fraction"][0] == pytest.approx(0.9996, rel=1e-12)
    assert all(np.isnan(out[k][1]) for k in out)


@pytest.mark.high
def test_default_epsilon_is_100() -> None:
    """The command line default of --epsilon is eps_0 = 100 (D-168)."""
    args = packing.build_parser().parse_args(
        ["--dim", "2", "--chi", "0.2", "--save", "unused"]
    )
    assert args.epsilon == 100.0


@pytest.mark.high
def test_cells_and_pairs_give_the_same_packings(tmp_path: Path) -> None:
    args = ["--dim", "2", "--chi", "0.2", "--phi", "0.5", "--poisson", "64", "2"]
    a = _run(tmp_path, args + ["--pair-method", "pairs"], "a")
    b = _run(tmp_path, args + ["--pair-method", "cells"], "b")
    assert a["pair_method"] == "pairs" and b["pair_method"] == "cells"
    assert b["capacity"] >= 1 and b["grid"] == [8, 8]
    assert a["n_success"] == b["n_success"] == 2
    assert b["start_overflows"] == 0 and b["final_overflows"] == 0
    ea = np.load(tmp_path / "a_packing.npz")["energy"]
    eb = np.load(tmp_path / "b_packing.npz")["energy"]
    assert np.all(ea < 1e-20) and np.all(eb < 1e-20)
    _verify_success(tmp_path / "b", 2, 0.2, b["sigma"])


@pytest.mark.medium
def test_no_ground_state_is_reported_without_error(tmp_path: Path) -> None:
    """Over-packed d = 1 (phi > 1): the run ends, logs no success, writes no pack."""
    log = _run(
        tmp_path,
        [
            "--dim",
            "1",
            "--chi",
            "0.2",
            "--phi",
            "1.05",
            "--poisson",
            "20",
            "2",
            "--max-evals",
            "50",
        ],
    )
    assert log["n_success"] == 0
    assert log["min_pair_distance"] is None and log["mean_contact_number"] is None
    assert not (tmp_path / "out_Success.ConfigPack").exists()


# ============================================================
# ERRORS
# ============================================================

BAD_ARGS = [
    (["--dim", "4", "--chi", "0.2", "--phi", "0.5", "--poisson", "20", "1"], "--dim"),
    (["--dim", "2", "--chi", "0.2", "--phi", "0.5"], "--load and --poisson"),
    (["--dim", "2", "--chi", "0.2", "--poisson", "20", "1"], "--phi and --sigma"),
    (
        [
            "--dim",
            "2",
            "--chi",
            "0.2",
            "--phi",
            "0.5",
            "--sigma",
            "1",
            "--poisson",
            "20",
            "1",
        ],
        "--phi and --sigma",
    ),
    (["--dim", "2", "--chi", "-1", "--phi", "0.5", "--poisson", "20", "1"], "--chi"),
    (["--dim", "2", "--chi", "0.2", "--phi", "0", "--poisson", "20", "1"], "--phi"),
    (
        [
            "--dim",
            "2",
            "--chi",
            "0.2",
            "--phi",
            "0.5",
            "--epsilon",
            "0",
            "--poisson",
            "20",
            "1",
        ],
        "--epsilon",
    ),
    (
        [
            "--dim",
            "2",
            "--chi",
            "0.2",
            "--phi",
            "0.5",
            "--tol",
            "0",
            "--poisson",
            "20",
            "1",
        ],
        "--tol",
    ),
    (
        ["--dim", "2", "--chi", "0.2", "--phi", "0.5", "--poisson", "1", "1"],
        "--poisson",
    ),
    (
        [
            "--dim",
            "2",
            "--chi",
            "0.2",
            "--phi",
            "0.5",
            "--poisson",
            "20",
            "1",
            "--batch-size",
            "0",
        ],
        "--batch-size",
    ),
    (
        [
            "--dim",
            "2",
            "--chi",
            "0.2",
            "--phi",
            "0.5",
            "--poisson",
            "20",
            "1",
            "--capacity",
            "0",
        ],
        "--capacity",
    ),
    (
        [
            "--dim",
            "2",
            "--chi",
            "0.2",
            "--phi",
            "0.5",
            "--poisson",
            "20",
            "1",
            "--max-evals",
            "0",
        ],
        "--max-evals",
    ),
]


@pytest.mark.medium
@pytest.mark.parametrize(("argv", "match"), BAD_ARGS)
def test_argument_errors(tmp_path: Path, argv: List[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _run(tmp_path, argv)


@pytest.mark.medium
def test_physics_errors(tmp_path: Path) -> None:
    """sigma beyond the minimum-image limit; too few cells; overfull starts."""
    with pytest.raises(ValueError, match="minimum-image"):
        _run(
            tmp_path,
            ["--dim", "2", "--chi", "0.2", "--sigma", "3.0", "--poisson", "20", "1"],
        )
    with pytest.raises(ValueError, match="3 cells"):
        _run(
            tmp_path,
            [
                "--dim",
                "2",
                "--chi",
                "0.2",
                "--sigma",
                "1.6",
                "--poisson",
                "20",
                "1",
                "--pair-method",
                "cells",
            ],
        )
    with pytest.raises(ValueError, match="overflow"):
        _run(
            tmp_path,
            [
                "--dim",
                "2",
                "--chi",
                "0.2",
                "--phi",
                "0.5",
                "--poisson",
                "64",
                "2",
                "--pair-method",
                "cells",
                "--capacity",
                "1",
            ],
        )


@pytest.mark.low
def test_main_reports_errors_and_help(tmp_path: Path) -> None:
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    cmd = [sys.executable, "-m", "xla_cco.cli.packing"]
    proc = subprocess.run(
        cmd + ["--help"], capture_output=True, text=True, env=env, check=False
    )
    text = " ".join(proc.stdout.split())
    assert proc.returncode == 0 and "Kim and Torquato" in text
    # D-170: the help names the paper's printed threshold (R2-5)
    assert "The paper prints Phi < 7 chi x 10^-20" in text, text
    assert "ambiguous" not in text and "chi >= 0.143" in text, text
    bad = [
        "--dim",
        "2",
        "--chi",
        "0.2",
        "--sigma",
        "3.0",
        "--poisson",
        "20",
        "1",
        "--device",
        "cpu",
        "--save",
        str(tmp_path / "x"),
    ]
    proc = subprocess.run(
        cmd + bad, capture_output=True, text=True, env=env, check=False
    )
    assert proc.returncode == 1 and "ERROR" in proc.stderr
