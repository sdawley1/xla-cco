#!/usr/bin/env python3

"""
Example tests of the stealthy pair potentials in Fourier space: the values of
the power-law and overlap profiles of Torquato, Zhang and Stillinger (2015),
the weights they give a k-set, the weighted energy against the NumPy oracle,
and the options of the MD driver that select them.

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import json
import math
from pathlib import Path
from typing import Any, Dict, List

# ----- numerics -----
import jax.numpy as jnp
import numpy as np
import pytest

# ----- project -----
import oracle
from tolerances import RTOL_KERNEL_E, RTOL_KERNEL_F
from xla_cco.box import cubic_box
from xla_cco.cli import md
from xla_cco.energy import make_stealthy_energy
from xla_cco.kvectors import enumerate_kvectors
from xla_cco.potentials import (
    POTENTIALS,
    overlap_integral,
    overlap_profile,
    potential_profile,
    power_profile,
    with_potential,
)

# ============================================================
# CONSTANTS
# ============================================================

SIDE, N, D = 6.0, 36, 2
K_CUT = 2.6  # 2 pi / 6 = 1.047: shells at |n|^2 = 1, 2, 4, 5 inside

# ============================================================
# HELPERS
# ============================================================


def _write_input(root: Path) -> Path:
    """Ground-state input of the MD driver: random states in a 6 x 6 cell."""
    rng = np.random.default_rng(11)
    path = root / "gs.npz"
    np.savez(path, s_final=rng.uniform(size=(2, N, D)), basis=SIDE * np.eye(D))
    m = int(enumerate_kvectors(SIDE * np.eye(D), 0.0, K_CUT).n.shape[0])
    path.with_suffix(".json").write_text(json.dumps({"K": K_CUT, "M": m}))
    return path


def _args(root: Path, *extra: str) -> Any:
    argv: List[str] = [
        "--input", str(_write_input(root)), "--temperature", "1e-3", "--dt", "0.01",
        "--device", "cpu", "--save", str(root / "out"), *extra,
    ]  # fmt: skip
    return md.build_parser().parse_args(argv)


# ============================================================
# PROFILES
# ============================================================


@pytest.mark.critical
def test_power_profile_values() -> None:
    x = np.array([0.0, 0.25, 0.5, 1.0, 1.5])
    np.testing.assert_allclose(power_profile(x, 2), [1.0, 0.5625, 0.25, 0.0, 0.0])
    np.testing.assert_allclose(power_profile(x, 1), [1.0, 0.75, 0.5, 0.0, 0.0])
    np.testing.assert_array_equal(power_profile(x, 0), [1.0, 1.0, 1.0, 0.0, 0.0])


@pytest.mark.critical
def test_overlap_profile_values_at_half() -> None:
    """alpha at k = K / 2 (r = R), from Eqs. (22)-(25) evaluated by hand."""
    root = math.sqrt(0.75)
    want: Dict[int, float] = {
        1: 0.5,
        2: (2.0 / math.pi) * (math.pi / 3.0 - 0.5 * root),
        3: 1.0 - 0.75 + 1.0 / 16.0,
        4: (2.0 / math.pi) * (math.pi / 3.0 - (5.0 / 6.0 - 1.0 / 12.0) * root),
    }
    for d, value in want.items():
        assert overlap_profile(np.array([0.5]), d)[0] == pytest.approx(value, rel=1e-14)


@pytest.mark.critical
@pytest.mark.parametrize("d", [1, 2, 3, 4])
def test_overlap_closed_forms_equal_the_integral(d: int) -> None:
    x = np.linspace(0.0, 1.2, 241)
    np.testing.assert_allclose(
        overlap_profile(x, d), overlap_integral(x, d), rtol=1e-12, atol=1e-14
    )


@pytest.mark.high
@pytest.mark.parametrize("d", [5, 6, 9])
def test_overlap_profile_in_higher_dimensions(d: int) -> None:
    """Beyond d = 4 the profile is the integral: 1 at 0, 0 at 1, decreasing."""
    x = np.linspace(0.0, 1.0, 101)
    alpha = overlap_profile(x, d)
    assert alpha[0] == pytest.approx(1.0, rel=1e-13) and alpha[-1] == 0.0
    assert np.all(np.diff(alpha) < 0.0)


@pytest.mark.high
def test_profile_dispatch() -> None:
    x = np.linspace(0.0, 1.5, 31)
    np.testing.assert_array_equal(potential_profile("step", x, 3), power_profile(x, 0))
    np.testing.assert_array_equal(
        potential_profile("power", x, 3, 4), power_profile(x, 4)
    )
    np.testing.assert_array_equal(
        potential_profile("overlap", x, 3), overlap_profile(x, 3)
    )
    assert POTENTIALS == ("step", "overlap", "power")


@pytest.mark.medium
@pytest.mark.parametrize(
    "call",
    [
        lambda: power_profile(np.array([0.5]), -1),
        lambda: power_profile(np.array([0.5]), 1.5),  # type: ignore[arg-type]
        lambda: power_profile(np.array([-0.1]), 2),
        lambda: power_profile(np.array([np.nan]), 2),
        lambda: overlap_profile(np.array([0.5]), 0),
        lambda: overlap_integral(np.array([np.inf]), 2),
        lambda: potential_profile("gaussian", np.array([0.5]), 2),
    ],
)
def test_profiles_reject_bad_arguments(call: Any) -> None:
    with pytest.raises(ValueError):
        call()


# ============================================================
# K-SET AND ENERGY
# ============================================================


@pytest.mark.critical
@pytest.mark.parametrize("kind", ["overlap", "power"])
def test_with_potential_weights_and_energy(kind: str) -> None:
    """w_k = f(|k| / K), and the energy is (1 / V) sum_k w_k |rho_k|^2."""
    box = cubic_box(N, D)
    kset = with_potential(enumerate_kvectors(np.asarray(box.basis), 0.0, K_CUT), kind)
    x = np.sqrt(kset.k_sq) / K_CUT
    np.testing.assert_allclose(kset.weights, potential_profile(kind, x, D), rtol=0)
    assert np.all((kset.weights > 0.0) & (kset.weights < 1.0))
    assert len(np.unique(np.round(kset.weights, 12))) >= 3, "one weight per shell"
    s = np.random.default_rng(5).uniform(size=(N, D))
    energy = make_stealthy_energy(box, kset)
    value, grad = energy.value_and_grad(jnp.asarray(s))
    want = oracle.energy(s, kset.n, kset.weights, float(box.volume))
    assert float(value) == pytest.approx(want, rel=RTOL_KERNEL_E)
    forces = oracle.cartesian_forces(
        s, kset.n, kset.weights, np.asarray(box.basis), float(box.volume)
    )
    np.testing.assert_allclose(
        -np.asarray(grad) @ np.linalg.inv(np.asarray(box.basis)).T,
        forces, rtol=RTOL_KERNEL_F, atol=RTOL_KERNEL_F * np.abs(forces).max(),
    )  # fmt: skip


@pytest.mark.high
def test_with_potential_step_keeps_unit_weights() -> None:
    kset = enumerate_kvectors(SIDE * np.eye(D), 0.0, K_CUT)
    same = with_potential(kset, "step")
    np.testing.assert_array_equal(same.weights, np.ones(kset.n.shape[0]))
    np.testing.assert_array_equal(same.n, kset.n)


@pytest.mark.medium
def test_with_potential_rejects_a_shell_and_an_unknown_kind() -> None:
    with pytest.raises(ValueError, match="k_inner"):
        with_potential(enumerate_kvectors(SIDE * np.eye(D), 1.2, K_CUT), "overlap")
    with pytest.raises(ValueError, match="potential must be one of"):
        with_potential(enumerate_kvectors(SIDE * np.eye(D), 0.0, K_CUT), "gaussian")


# ============================================================
# MD DRIVER
# ============================================================


@pytest.mark.critical
@pytest.mark.parametrize(
    "extra, kind, m",
    [([], "step", 2), (["--potential", "overlap"], "overlap", 2),
     (["--potential", "power"], "power", 2),
     (["--potential", "power", "--power-m", "4"], "power", 4)],
)  # fmt: skip
def test_md_driver_builds_the_weighted_energy(
    tmp_path: Path, extra: List[str], kind: str, m: int
) -> None:
    args = _args(tmp_path, *extra)
    basis = SIDE * np.eye(D)
    energy, waves, info = md.build_system(args, basis, N)
    kset = enumerate_kvectors(basis, 0.0, K_CUT)
    want = potential_profile(kind, np.sqrt(kset.k_sq) / K_CUT, D, m)
    count = int(kset.n.shape[0])
    np.testing.assert_allclose(np.asarray(energy.weights)[:count], want, rtol=0)
    assert np.all(np.asarray(energy.weights)[count:] == 0.0), "padding rows"
    assert info["potential"] == kind and info["M"] == count
    assert info.get("power_m") == (m if kind == "power" else None)
    assert int(waves.n_constrained) == count


@pytest.mark.high
def test_md_fingerprint_separates_the_potentials(tmp_path: Path) -> None:
    """A checkpoint of one potential is not resumed by another; the step
    function keeps the fingerprint of the checkpoints written before the
    option existed."""
    prints = {}
    options: Dict[str, List[str]] = {
        "step": [],
        "overlap": ["--potential", "overlap"],
        "power2": ["--potential", "power"],
        "power4": ["--potential", "power", "--power-m", "4"],
    }
    for name, extra in options.items():
        args = _args(tmp_path, *extra)
        _, _, info = md.build_system(args, SIDE * np.eye(D), N)
        prints[name] = md.fingerprint(args, info, md.input_digest(args.input))
    assert "potential" not in prints["step"] and "power_m" not in prints["step"]
    assert set(prints["step"]) == set(md.FINGERPRINT_ARGS) | {"input_sha256", "M", "K"}
    assert len({json.dumps(p, sort_keys=True) for p in prints.values()}) == 4
