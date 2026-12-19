#!/usr/bin/env python3

"""
Integration tests of the soft-core energy in the minimizers: ``relax`` from
Poisson starts reaches stealthy packings in d = 1, 2, 3, checked by NumPy
oracles independent of the package energy (S(k) inside K, minimum pair
distance by image enumeration); the soft core alone separates a dilute
system exactly; an over-packed system ends unconverged without an error; the
cell list and weighted potentials work in ``relax``; and the three minimizers
accept the summed energy.

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Tuple

# ----- numerics -----
import jax
import jax.numpy as jnp
import numpy as np
import pytest

# ----- project -----
import oracle
import softcore_oracle as sco
from tolerances import (
    ATOL_SOFTCORE_GROUND_S,
    RTOL_SOFTCORE_E,
    RTOL_SOFTCORE_F,
    RTOL_SOFTCORE_GROUND_R,
)
from xla_cco.box import Box, cubic_box
from xla_cco.kvectors import KSet, enumerate_kvectors, k_outer_from_ka, ka_from_chi
from xla_cco.minimize import relax
from xla_cco.minimize.descent import DescentSettings
from xla_cco.minimize.flow import FlowSettings, gradient_flow
from xla_cco.minimize.lbfgs import LBFGSSettings
from xla_cco.potentials import with_potential
from xla_cco.softcore import (
    CellListSoftCoreEnergy,
    SoftCoreEnergy,
    SumEnergy,
    make_soft_core_energy,
    make_soft_core_stealthy_energy,
)

# ============================================================
# HELPERS
# ============================================================

TOL = 1e-20
LBFGS = LBFGSSettings(energy_tol=TOL, max_evals_per_pass=20_000)
# (d, N, chi, phi): moderate packing fractions; d = 1 at phi = 0.9
CASES = [(1, 30, 0.2, 0.9), (2, 40, 0.2, 0.5), (3, 40, 0.2, 0.3)]


def _system(d: int, n: int, chi: float) -> Tuple[Box, KSet]:
    box = cubic_box(n, d)
    k_outer = k_outer_from_ka(ka_from_chi(chi, 1.0, d), 1.0, d)
    return box, enumerate_kvectors(np.asarray(box.basis), 0.0, k_outer)


def _starts(seed: int, b: int, n: int, d: int) -> Any:
    return jnp.asarray(np.random.default_rng(seed).uniform(size=(b, n, d)))


def _sigma(energy: SumEnergy) -> float:
    return float(energy.terms[1].sigma)  # type: ignore[attr-defined]


def _assert_packing(s: np.ndarray, box: Box, kset: KSet, sigma: float) -> None:
    """Oracle checks: stealthy inside K and no pair closer than sigma."""
    sk = oracle.structure_factor(s, kset.n) * kset.weights
    assert np.all(sk < ATOL_SOFTCORE_GROUND_S), float(sk.max())
    r_min = sco.min_pair_distance(s, np.asarray(box.basis))
    assert r_min >= sigma * (1.0 - RTOL_SOFTCORE_GROUND_R), (r_min, sigma)


# ============================================================
# TESTS
# ============================================================


@pytest.mark.critical
@pytest.mark.parametrize(("d", "n", "chi", "phi"), CASES)
def test_relax_reaches_stealthy_packings(
    d: int, n: int, chi: float, phi: float
) -> None:
    box, kset = _system(d, n, chi)
    energy = make_soft_core_stealthy_energy(box, kset, n, phi=phi, method="pairs")
    res = relax(energy, _starts(d, 4, n, d), LBFGS)
    ok = np.asarray(res.energy) < TOL
    assert ok.sum() >= 3, np.asarray(res.energy)
    for s in np.asarray(res.s)[ok]:
        _assert_packing(s, box, kset, _sigma(energy))


@pytest.mark.critical
def test_soft_core_alone_separates_a_dilute_system_exactly() -> None:
    n, d = 40, 2
    box = cubic_box(n, d)
    soft = make_soft_core_energy(box, n, phi=0.2, method="pairs")
    res = relax(soft, _starts(7, 4, n, d), LBFGSSettings(energy_tol=1e-300))
    assert np.all(np.asarray(res.energy) == 0.0)
    for s in np.asarray(res.s):
        assert sco.min_pair_distance(s, np.asarray(box.basis)) >= float(soft.sigma)
        assert (
            sco.soft_core_energy(s, np.asarray(box.basis), float(soft.sigma), 100.0)
            == 0.0
        )


@pytest.mark.high
def test_overpacked_system_ends_unconverged_without_error() -> None:
    """phi = 1.05 > 1 in d = 1: no ground state; relax stops on its budget."""
    n, d = 30, 1
    box, kset = _system(d, n, 0.2)
    energy = make_soft_core_stealthy_energy(box, kset, n, phi=1.05, method="pairs")
    res = relax(
        energy,
        _starts(3, 2, n, d),
        LBFGSSettings(energy_tol=TOL, max_evals_per_pass=300),
    )
    values = np.asarray(res.energy)
    assert np.all(np.isfinite(values)) and np.all(values > 1e-3)
    assert np.all(np.asarray(res.status) != 0), "every lane finished"


@pytest.mark.high
def test_cell_list_energy_in_relax() -> None:
    """The cell list (8 x 8 cells) relaxes to verified packings like all pairs."""
    n, d = 64, 2
    box, kset = _system(d, n, 0.2)
    energy = make_soft_core_stealthy_energy(box, kset, n, phi=0.5, method="cells")
    assert isinstance(energy.terms[1], CellListSoftCoreEnergy)
    res = relax(energy, _starts(11, 2, n, d), LBFGS)
    assert np.all(np.asarray(res.energy) < TOL), np.asarray(res.energy)
    for s in np.asarray(res.s):
        _assert_packing(s, box, kset, _sigma(energy))


@pytest.mark.high
def test_weighted_stealthy_potential_combines_with_the_soft_core() -> None:
    n, d = 40, 2
    box, kset = _system(d, n, 0.2)
    weighted = with_potential(kset, "power", 2)
    energy = make_soft_core_stealthy_energy(box, weighted, n, phi=0.5, method="pairs")
    assert np.array_equal(
        np.asarray(energy.terms[0].weights)[: len(weighted.weights)],  # type: ignore[attr-defined]
        weighted.weights,
    )
    res = relax(energy, _starts(5, 2, n, d), LBFGS)
    assert np.all(np.asarray(res.energy) < TOL), np.asarray(res.energy)
    for s in np.asarray(res.s):
        _assert_packing(s, box, weighted, _sigma(energy))


@pytest.mark.high
def test_all_minimizers_accept_the_energy() -> None:
    """Adaptive descent, L-BFGS and both gradient-flow integrators."""
    n, d = 20, 2
    box, kset = _system(d, n, 0.2)
    energy = make_soft_core_stealthy_energy(box, kset, n, phi=0.4, method="pairs")
    assert isinstance(energy.terms[1], SoftCoreEnergy)
    s0 = _starts(2, 2, n, d)
    start = float(energy(s0[0]))
    desc = relax(
        energy, s0, DescentSettings(grow=2.0, max_evals=20_000, energy_tol=TOL)
    )
    assert np.all(np.asarray(desc.energy) < 1e-12 * start), np.asarray(desc.energy)
    lb = relax(energy, s0, LBFGS)
    assert np.all(np.asarray(lb.energy) < TOL)
    for settings in (
        FlowSettings(energy_tol=TOL, max_steps=20_000),
        FlowSettings(
            energy_tol=TOL, method="rosenbrock", atol=1e-6, rtol=1e-2, max_steps=5_000
        ),
    ):
        fr = gradient_flow(energy, s0[0], box.basis, settings)
        assert float(fr.energy) < TOL, (settings.method, float(fr.energy))
        _assert_packing(np.asarray(fr.s) % 1.0, box, kset, _sigma(energy))


# ============================================================
# GPU (run through slurm/test_gpu.slurm; deselected by -m "not gpu")
# ============================================================


def _gpu_value_and_grad(energy: Any, s: np.ndarray, device: Any) -> Tuple[Any, Any]:
    e = jax.device_put(energy, device)
    value, grad = e.value_and_grad(jax.device_put(jnp.asarray(s), device))
    assert value.devices() == {device} and grad.devices() == {device}
    return float(value), np.asarray(grad)


def gpu_main() -> None:
    """GPU checks in a fresh interpreter (JAX_PLATFORMS=cuda,cpu).

    Placement on the GPU, GPU = CPU for all pairs and the cell list, cell list
    = all pairs on the GPU (N = 2000, d = 2, 44 x 44 cells), and a relax with
    the cell list on the GPU ending in packings verified by the oracles.
    """
    gpus = [d for d in jax.devices() if d.platform in ("gpu", "cuda")]
    assert gpus, f"no GPU device present: {jax.devices()}"
    gpu, cpu = gpus[0], jax.devices("cpu")[0]
    n, d = 2000, 2
    box, kset = _system(d, n, 0.1)
    s = np.random.default_rng(0).uniform(size=(n, d))
    out = {}
    for method in ("pairs", "cells"):
        energy = make_soft_core_stealthy_energy(box, kset, n, phi=0.6, method=method)
        out[method, "gpu"] = _gpu_value_and_grad(energy, s, gpu)
        out[method, "cpu"] = _gpu_value_and_grad(energy, s, cpu)
    ref_v, ref_g = out["pairs", "cpu"]
    scale = n * 2.0 * 100.0 / _sigma(energy) * float(np.asarray(box.basis).max())
    for key, (value, grad) in out.items():
        assert abs(value - ref_v) <= RTOL_SOFTCORE_E * abs(ref_v), key
        np.testing.assert_allclose(grad, ref_g, rtol=0, atol=RTOL_SOFTCORE_F * scale)
    n_small = 64
    box_s, kset_s = _system(d, n_small, 0.2)
    energy = make_soft_core_stealthy_energy(
        box_s, kset_s, n_small, phi=0.5, method="cells"
    )
    with jax.default_device(gpu):
        res = relax(energy, _starts(11, 4, n_small, d), LBFGS)
    assert res.s.devices() == {gpu}
    ok = np.asarray(res.energy) < TOL
    assert ok.sum() >= 3, np.asarray(res.energy)
    for cfg in np.asarray(res.s)[ok]:
        _assert_packing(cfg, box_s, kset_s, _sigma(energy))
    print("GPU-OK", flush=True)


@pytest.mark.high
@pytest.mark.gpu
def test_soft_core_on_gpu_matches_cpu_and_relaxes() -> None:
    here = Path(__file__).resolve().parent
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cuda,cpu"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(here), str(here.parent)] + [env.get("PYTHONPATH", "")]
    )
    code = "import test_softcore_relax as t; t.gpu_main()"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0 and "GPU-OK" in proc.stdout, proc.stderr[-3000:]
