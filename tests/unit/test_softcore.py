#!/usr/bin/env python3

"""
Example tests of the soft-core repulsion (``xla_cco.softcore``): the pair
function, the energy and gradient against the image-enumeration oracle, the
cell list against the all-pairs sum, overflow, coincident particles, error
contracts, the phi <-> sigma conversions, ``SumEnergy`` and compilation.

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
from typing import Any, Dict, Tuple

# ----- numerics -----
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

# ----- project -----
import softcore_oracle as sco
from strategies import boxes, fractional_configs
from systems import small_system
from tolerances import (
    ATOL_FD,
    ATOL_SOFTCORE_E_PER_EPS,
    R_SOFTCORE_COINCIDENT,
    RTOL_SOFTCORE_E,
    RTOL_SOFTCORE_F,
    RTOL_SOFTCORE_HESS,
    RTOL_SOFTCORE_REORDER,
    RTOL_SOFTCORE_SHIFT,
    RTOL_SOFTCORE_ULP,
)
from xla_cco.box import Box, cubic_box
from xla_cco.softcore import (
    DEFAULT_EPSILON,
    CellListSoftCoreEnergy,
    SoftCoreEnergy,
    SumEnergy,
    cell_grid,
    default_capacity,
    make_soft_core_energy,
    make_soft_core_stealthy_energy,
    min_image_limit,
    packing_fraction_from_sigma,
    perpendicular_widths,
    sigma_from_packing_fraction,
    soft_core_pair,
)

# ============================================================
# HELPERS
# ============================================================

EPS = 7.0  # a strength other than the default, so a hard-coded 100 shows up
_vg = eqx.filter_jit(lambda e, s: e.value_and_grad(s))
_val = eqx.filter_jit(lambda e, s: e(s))
_grad = eqx.filter_jit(lambda e, s: jax.grad(e)(s))


def _pairs(basis: np.ndarray, sigma: float, eps: float = EPS, **kw: Any) -> Any:
    """All-pairs energy in ``basis``."""
    return SoftCoreEnergy(
        basis=jnp.asarray(basis, dtype=jnp.float64), sigma=sigma, epsilon=eps, **kw
    )


def _cells(basis: np.ndarray, sigma: float, n: int, capacity: int) -> Any:
    """Cell-list energy in ``basis`` with the factory's grid."""
    grid = cell_grid(np.asarray(basis), sigma, n)
    return CellListSoftCoreEnergy(
        basis=jnp.asarray(basis, dtype=jnp.float64),
        sigma=sigma,
        epsilon=EPS,
        grid=grid,
        capacity=capacity,
    )


def _grad_scale(n: int, basis: np.ndarray, sigma: float, eps: float) -> float:
    """Scale of a gradient component: N pair forces of 2 eps / sigma times |B|."""
    return float(n * 2.0 * eps / sigma * max(1.0, np.abs(basis).max()))


def _assert_matches_oracle(s: np.ndarray, basis: np.ndarray, sigma: float) -> None:
    """Energy of every configuration; gradient of rows not near-coincident.

    Rows with another particle at 0 < r < R_SOFTCORE_COINCIDENT are compared on
    the energy only: the package treats them as coincident (D-163).
    """
    energy = _pairs(basis, sigma)
    value, grad = _vg(energy, jnp.asarray(s))
    want_e = sco.soft_core_energy(s, basis, sigma, EPS)
    want_g = sco.soft_core_gradient(s, basis, sigma, EPS)
    atol_e = ATOL_SOFTCORE_E_PER_EPS * EPS
    assert float(value) == pytest.approx(want_e, rel=RTOL_SOFTCORE_E, abs=atol_e)
    assert float(_val(energy, jnp.asarray(s))) == pytest.approx(
        want_e, rel=RTOL_SOFTCORE_E, abs=atol_e
    )
    scale = _grad_scale(s.shape[0], basis, sigma, EPS)
    keep = ~sco.near_coincident_rows(s, basis, R_SOFTCORE_COINCIDENT)
    np.testing.assert_allclose(
        np.asarray(grad)[keep], want_g[keep], rtol=0, atol=RTOL_SOFTCORE_F * scale
    )


def _clustered(rng: np.random.Generator, n: int, d: int, side: float) -> np.ndarray:
    """``n`` fractional points in a few tight clusters (crowded cells)."""
    centres = rng.uniform(size=(max(n // 10, 1), d))
    pick = rng.integers(0, centres.shape[0], size=n)
    s = centres[pick] + rng.normal(scale=0.3 / side, size=(n, d))
    return np.asarray(s - np.floor(s))


def _lattice(m: int, d: int) -> np.ndarray:
    """The m^d simple cubic lattice in fractional coordinates."""
    g = np.arange(m) / m
    grids = np.meshgrid(*([g] * d), indexing="ij")
    return np.stack(grids, axis=-1).reshape(-1, d)


# ============================================================
# PAIR FUNCTION AND CONVERSIONS
# ============================================================


@pytest.mark.critical
def test_pair_function_values() -> None:
    """u(0) = eps, u(sigma / 2) = eps / 4, u = 0 from sigma on (Eq. (18))."""
    r = jnp.asarray([0.0, 0.5, 1.0, 1.5, 3.0])
    got = np.asarray(soft_core_pair(r, 1.0, 4.0))
    np.testing.assert_allclose(got, [4.0, 1.0, 0.0, 0.0, 0.0], rtol=0, atol=1e-15)
    got2 = float(soft_core_pair(jnp.asarray(0.3), 2.0, 3.0))
    assert got2 == pytest.approx(3.0 * (1.0 - 0.15) ** 2, rel=1e-15)


@pytest.mark.critical
def test_pair_function_is_c1_at_sigma() -> None:
    """u and du/dr both vanish as r -> sigma from below and beyond it."""
    du = jax.grad(lambda r: soft_core_pair(r, 1.5, 9.0))
    below = float(du(jnp.asarray(1.5 * (1.0 - 1e-9))))
    assert abs(below) <= 2.0 * 9.0 / 1.5 * 1e-8
    assert float(du(jnp.asarray(1.5))) == 0.0
    assert float(du(jnp.asarray(2.0))) == 0.0
    assert float(du(jnp.asarray(0.75))) == pytest.approx(-2.0 * 9.0 / 1.5 * 0.5)
    assert float(soft_core_pair(jnp.asarray(1.5), 1.5, 9.0)) == 0.0


@pytest.mark.critical
@pytest.mark.parametrize(
    ("d", "sigma", "phi"),
    [
        (1, 0.9, 0.9),
        (2, 1.0, math.pi / 4.0),
        (3, 1.0, math.pi / 6.0),
        (2, 2.0 / math.sqrt(math.pi), 1.0),
    ],
)
def test_packing_fraction_conversions(d: int, sigma: float, phi: float) -> None:
    """phi = rho v_1(sigma / 2): 1D sigma, 2D pi sigma^2/4, 3D pi sigma^3/6."""
    assert packing_fraction_from_sigma(sigma, 1.0, d) == pytest.approx(phi, rel=1e-14)
    assert sigma_from_packing_fraction(phi, 1.0, d) == pytest.approx(sigma, rel=1e-14)
    # density rho scales phi linearly at fixed sigma
    assert packing_fraction_from_sigma(sigma, 2.5, d) == pytest.approx(
        2.5 * phi, rel=1e-14
    )


@pytest.mark.critical
def test_min_image_limit_and_widths() -> None:
    """Half the smallest perpendicular width: L / 2 for a cube; sheared by hand."""
    assert min_image_limit(np.eye(3) * 4.0) == pytest.approx(2.0, rel=1e-15)
    sheared = np.array([[1.0, 0.0], [0.5, 1.0]])
    # widths 1 / |g_i|, g = inv(B)^T rows: |(1, -0.5)| = sqrt(1.25), |(0, 1)| = 1
    np.testing.assert_allclose(
        perpendicular_widths(sheared), [1.0 / math.sqrt(1.25), 1.0], rtol=1e-15
    )
    assert min_image_limit(sheared) == pytest.approx(0.5 / math.sqrt(1.25))


# ============================================================
# ENERGY AND GRADIENT VS ORACLE
# ============================================================


@pytest.mark.critical
@pytest.mark.parametrize("d", [1, 2, 3])
def test_energy_and_gradient_match_oracle_cubic(d: int) -> None:
    """Dense random configurations in cubic boxes of density 1, many overlaps."""
    n = {1: 12, 2: 25, 3: 27}[d]
    box = cubic_box(n, d)
    basis = np.asarray(box.basis)
    s = np.random.default_rng(d).uniform(size=(n, d))
    sigma = 0.95 * min_image_limit(basis)
    _assert_matches_oracle(s, basis, sigma)


@pytest.mark.critical
@settings(max_examples=40, deadline=None)
@given(
    basis=boxes(),
    data=st.data(),
    frac=st.floats(0.2, 1.0),
)
def test_energy_and_gradient_match_oracle_any_cell(
    basis: np.ndarray, data: Any, frac: float
) -> None:
    """Cubic and sheared cells (``strategies.boxes``), sigma up to the limit."""
    d = basis.shape[0]
    s = data.draw(fractional_configs(n_grid=(2, 7, 16), dim=d))
    sigma = frac * min_image_limit(basis)
    _assert_matches_oracle(s, basis, sigma)


@pytest.mark.critical
def test_unwrapped_positions_give_the_wrapped_energy() -> None:
    """L-BFGS iterates are unwrapped: integer shifts change nothing."""
    basis = np.asarray(cubic_box(16, 2).basis)
    s = np.random.default_rng(3).uniform(size=(16, 2))
    shift = np.random.default_rng(4).integers(-5, 6, size=(16, 2))
    e = _pairs(basis, 1.5)
    v0, g0 = _vg(e, jnp.asarray(s))
    v1, g1 = _vg(e, jnp.asarray(s + shift))
    assert float(v1) == pytest.approx(float(v0), rel=RTOL_SOFTCORE_E)
    g_max = float(np.abs(g0).max())
    np.testing.assert_allclose(g1, g0, rtol=0, atol=RTOL_SOFTCORE_SHIFT * g_max)


@pytest.mark.high
@pytest.mark.parametrize("d", [1, 2, 3])
def test_analytic_gradient_matches_autodiff_and_differences(d: int) -> None:
    """value_and_grad = jax.grad(__call__) = central differences."""
    n = 10
    basis = np.asarray(cubic_box(n, d).basis)
    s = np.random.default_rng(10 + d).uniform(size=(n, d))
    e = _pairs(basis, 0.9 * min_image_limit(basis))
    _, g = _vg(e, jnp.asarray(s))
    scale = _grad_scale(n, basis, float(e.sigma), EPS)
    np.testing.assert_allclose(
        g, _grad(e, jnp.asarray(s)), rtol=0, atol=RTOL_SOFTCORE_F * scale
    )
    h = 1e-7
    fd = np.zeros_like(s)
    for i in range(n):
        for a in range(d):
            sp, sm = s.copy(), s.copy()
            sp[i, a] += h
            sm[i, a] -= h
            fd[i, a] = (
                float(_val(e, jnp.asarray(sp))) - float(_val(e, jnp.asarray(sm)))
            ) / (2 * h)
    np.testing.assert_allclose(g, fd, rtol=0, atol=ATOL_FD * scale)


@pytest.mark.high
@pytest.mark.parametrize("block", [1, 3, 8, 64])
def test_blocked_equals_unblocked(block: int) -> None:
    """Row blocks (with a padded last block) reproduce the single block."""
    n, d = 21, 2
    basis = np.asarray(cubic_box(n, d).basis)
    s = jnp.asarray(np.random.default_rng(5).uniform(size=(n, d)))
    ref_v, ref_g = _vg(_pairs(basis, 1.8), s)
    v, g = _vg(_pairs(basis, 1.8, row_block=block), s)
    assert float(v) == pytest.approx(float(ref_v), rel=RTOL_SOFTCORE_E)
    np.testing.assert_allclose(
        g, ref_g, rtol=0, atol=RTOL_SOFTCORE_REORDER * float(np.abs(ref_g).max())
    )
    assert float(_val(_pairs(basis, 1.8, row_block=block), s)) == pytest.approx(
        float(ref_v), rel=RTOL_SOFTCORE_E
    )


@pytest.mark.high
def test_hessian_matches_autodiff() -> None:
    """Closed-form Hessian = jax.hessian of __call__ (no pair at r = sigma)."""
    n, d = 9, 3
    basis = np.asarray(cubic_box(n, d).basis)
    s = np.random.default_rng(8).uniform(size=(n, d))
    e = _pairs(basis, 1.0)
    got = np.asarray(e.hessian(jnp.asarray(s)))
    flat = jnp.asarray(s.reshape(-1))
    want = np.asarray(jax.hessian(lambda y: e(y.reshape(n, d)))(flat))
    assert got.shape == (n * d, n * d)
    scale = float(np.abs(want).max())
    assert scale > 0.0, "the configuration must have overlapping pairs"
    np.testing.assert_allclose(got, want, rtol=0, atol=RTOL_SOFTCORE_HESS * scale)


SHEARED_BASES = [
    np.array([[3.0, 0.0], [1.3, 2.6]]),
    np.array([[3.0, 0.0, 0.0], [1.1, 2.7, 0.0], [-0.8, 0.9, 2.5]]),
]


@pytest.mark.critical
@pytest.mark.parametrize("basis", SHEARED_BASES, ids=["d2", "d3"])
def test_hessian_in_a_sheared_cell(basis: np.ndarray) -> None:
    """D-167: closed form = jax.hessian = central differences of the gradient.

    A non-symmetric basis, so that B H_r B^T and B^T H_r B differ; every pair
    inside sigma is away from the kink at r = sigma and from r = 0.
    """
    n, d = 8, basis.shape[0]
    s = np.random.default_rng(40).uniform(size=(n, d))
    sigma = 0.95 * min_image_limit(basis)
    dists = [r for _, _, r in sco.pair_image_distances(s, basis, 1.5 * sigma)]
    assert sum(r < sigma for r in dists) >= 3, "pairs inside sigma"
    assert all(abs(r - sigma) > 1e-3 * sigma and r > 1e-2 * sigma for r in dists)
    e = _pairs(basis, sigma)
    got = np.asarray(e.hessian(jnp.asarray(s)))
    want = np.asarray(jax.hessian(lambda y: e(y.reshape(n, d)))(jnp.asarray(s.ravel())))
    scale = float(np.abs(want).max())
    np.testing.assert_allclose(got, want, rtol=0, atol=RTOL_SOFTCORE_HESS * scale)
    step = 1e-6
    fd = np.zeros_like(got)
    for k in range(n * d):
        dx = np.zeros(n * d)
        dx[k] = step
        _, gp = _vg(e, jnp.asarray((s.ravel() + dx).reshape(n, d)))
        _, gm = _vg(e, jnp.asarray((s.ravel() - dx).reshape(n, d)))
        fd[:, k] = (np.asarray(gp) - np.asarray(gm)).ravel() / (2.0 * step)
    np.testing.assert_allclose(got, fd, rtol=0, atol=ATOL_FD * scale)


# ============================================================
# COINCIDENT PARTICLES
# ============================================================


@pytest.mark.critical
def test_coincident_particles_are_finite() -> None:
    """r = 0 adds eps to the energy and nothing to the gradient; no NaN anywhere."""
    basis = np.asarray(cubic_box(4, 2).basis)
    s = np.array([[0.1, 0.1], [0.1, 0.1], [0.6, 0.6], [0.6, 0.85]])
    e = _pairs(basis, 0.8)
    value, grad = _vg(e, jnp.asarray(s))
    want = sco.soft_core_energy(s, basis, 0.8, EPS)
    assert float(value) == pytest.approx(want, rel=RTOL_SOFTCORE_E)
    assert float(value) >= EPS
    np.testing.assert_allclose(grad[:2], 0.0, atol=0.0)
    np.testing.assert_allclose(grad, sco.soft_core_gradient(s, basis, 0.8, EPS))
    for arr in (grad, _grad(e, jnp.asarray(s)), e.hessian(jnp.asarray(s))):
        assert np.all(np.isfinite(np.asarray(arr)))
    hess_ad = jax.hessian(lambda y: e(y.reshape(4, 2)))(jnp.asarray(s.reshape(-1)))
    assert np.all(np.isfinite(np.asarray(hess_ad)))
    built = make_soft_core_energy(
        Box(basis=jnp.asarray(basis)), 4, sigma=0.8, epsilon=EPS, method="pairs"
    )
    assert float(built(jnp.asarray(s))) == pytest.approx(float(value), rel=1e-14)


@pytest.mark.critical
def test_regression_D163_underflowing_distance_is_coincident() -> None:
    """D-163, D-172: a pair is coincident when r^2 is exactly 0.0.

    r = 1e-170 squares to 0 on every platform: energy eps_0 (the cone tip),
    zero force, finite. r = 2.2e-162 squares to 0 where subnormals are flushed
    (XLA CPU) and to the smallest subnormal where they are kept (XLA GPU): the
    force is then 0 or the cone force with r from that r^2 (27.71, not 28),
    which the NumPy oracle reproduces. At r = 1e-150 (r^2 = 1e-300, a normal
    float) the full cone force 2 eps_0 / sigma acts everywhere.
    """
    basis = np.array([[1.0]])
    e = _pairs(basis, 0.5)
    # the cell list needs >= 3 cells: same s, side 2 (r doubled), 4 cells
    cases = ((e, basis), (_cells(2.0 * basis, 0.5, 8, 2), 2.0 * basis))
    for energy, b in cases:
        for r in (1e-170, 2.2e-162):
            s = np.array([[0.0], [r]])
            value, grad = _vg(energy, jnp.asarray(s))
            auto = np.asarray(_grad(energy, jnp.asarray(s)))
            assert float(value) == pytest.approx(EPS, rel=1e-15)  # gap = 1 - 4r
            assert np.all(np.isfinite(grad)) and np.all(np.isfinite(auto))
            if r == 1e-170:
                assert np.all(np.asarray(grad) == 0.0) and np.all(auto == 0.0)
                continue
            kept = sco.soft_core_gradient(s, b, 0.5, EPS)  # NumPy keeps subnormals
            atol = RTOL_SOFTCORE_F * _grad_scale(2, b, 0.5, EPS)
            for g in (np.asarray(grad), auto):
                # flushing is a property of the runtime, not of the package;
                # the exact zero of the convention is pinned at r = 1e-170
                flushed = bool(np.all(g == 0.0))
                assert flushed or np.allclose(g, kept, rtol=0, atol=atol), (
                    f"r = {r}: want exactly 0 (subnormal r^2 flushed, CPU) or "
                    f"the cone force from the subnormal r^2 {kept.ravel()} "
                    f"(subnormals kept, GPU); got {g.ravel()}"
                )
    for r in (1e-170, 2.2e-162):
        s = np.array([[0.0], [r]])
        assert np.all(np.isfinite(np.asarray(e.hessian(jnp.asarray(s)))))
        _assert_matches_oracle(s, basis, 0.5)
    _, grad = _vg(e, jnp.asarray([[0.0], [1e-150]]))
    np.testing.assert_allclose(grad, [[2.0 * EPS / 0.5], [-2.0 * EPS / 0.5]])


# ============================================================
# CELL LIST
# ============================================================

CELL_CASES = [(1, 60), (2, 100), (3, 125)]


def _cell_configs(d: int, n: int) -> Tuple[Tuple[str, np.ndarray, float], ...]:
    rng = np.random.default_rng(100 + d)
    side = float(n) ** (1.0 / d)
    m = round(n ** (1.0 / d))
    return (
        ("random", rng.uniform(size=(n, d)), 0.9),
        ("clustered", _clustered(rng, n, d, side), 0.9),
        ("lattice", _lattice(m, d), 1.05),  # neighbours at r = 1 < sigma
    )


@pytest.mark.critical
@pytest.mark.parametrize(("d", "n"), CELL_CASES)
def test_cell_list_equals_all_pairs(d: int, n: int) -> None:
    """Random, clustered and lattice configurations; capacity large enough."""
    basis = np.asarray(cubic_box(n, d).basis)
    for name, s, sigma in _cell_configs(d, n):
        grid = cell_grid(basis, sigma, n)
        assert min(grid) >= 3, f"{name}: need 3 cells per axis"
        cells = _cells(basis, sigma, n, capacity=n)
        v_ref, g_ref = _vg(_pairs(basis, sigma), jnp.asarray(s))
        v, g = _vg(cells, jnp.asarray(s))
        assert not bool(cells.cell_overflow(jnp.asarray(s)))
        assert float(v) == pytest.approx(float(v_ref), rel=RTOL_SOFTCORE_E), name
        scale = _grad_scale(n, basis, sigma, EPS)
        np.testing.assert_allclose(g, g_ref, rtol=0, atol=RTOL_SOFTCORE_F * scale)
        assert float(_val(cells, jnp.asarray(s))) == pytest.approx(
            float(v_ref), rel=RTOL_SOFTCORE_E
        )
        assert float(v_ref) > 0.0, f"{name}: the test needs overlapping pairs"


@pytest.mark.critical
@pytest.mark.parametrize(("d", "n"), CELL_CASES)
def test_cell_list_on_unwrapped_positions(d: int, n: int) -> None:
    """D-166: L-BFGS iterates are unwrapped; the cell list wraps before binning.

    Positions shifted by integers in [-5, 5] and positions spread over
    [-3, 4) give the all-pairs energy and gradient and the oracle's (which
    wraps them), with the grid of the factory (>= 3 cells per axis).
    """
    basis = np.asarray(cubic_box(n, d).basis)
    rng = np.random.default_rng(300 + d)
    s = rng.uniform(size=(n, d))
    sigma = 0.9
    cells = _cells(basis, sigma, n, capacity=n)
    assert min(cells.grid) >= 3
    scale = _grad_scale(n, basis, sigma, EPS)
    moved = {
        "shifted": s + rng.integers(-5, 6, size=(n, d)),
        "spread": rng.uniform(-3.0, 4.0, size=(n, d)),
    }
    for name, x in moved.items():
        assert np.any(x < 0.0) and np.any(x >= 1.0), name
        v, g = _vg(cells, jnp.asarray(x))
        assert not bool(cells.cell_overflow(jnp.asarray(x))), name
        v_ref, g_ref = _vg(_pairs(basis, sigma), jnp.asarray(x))
        assert float(v_ref) > 0.0, f"{name}: the test needs overlapping pairs"
        assert float(v) == pytest.approx(float(v_ref), rel=RTOL_SOFTCORE_E), name
        assert float(_val(cells, jnp.asarray(x))) == pytest.approx(
            float(v_ref), rel=RTOL_SOFTCORE_E
        )
        np.testing.assert_allclose(g, g_ref, rtol=0, atol=RTOL_SOFTCORE_F * scale)
        want_e = sco.soft_core_energy(x, basis, sigma, EPS)
        assert float(v) == pytest.approx(want_e, rel=RTOL_SOFTCORE_E), name
        want_g = sco.soft_core_gradient(x, basis, sigma, EPS)
        np.testing.assert_allclose(g, want_g, rtol=0, atol=RTOL_SOFTCORE_F * scale)


@pytest.mark.critical
def test_cell_list_in_a_sheared_cell_matches_oracle() -> None:
    """Fractional cells of a sheared box still hold every pair closer than sigma."""
    basis = np.array([[6.0, 0.0], [2.5, 5.5]])
    n = 33
    s = np.random.default_rng(21).uniform(size=(n, 2))
    sigma = 1.2
    cells = _cells(basis, sigma, n, capacity=n)
    assert min(cells.grid) >= 3
    v, g = _vg(cells, jnp.asarray(s))
    assert float(v) == pytest.approx(
        sco.soft_core_energy(s, basis, sigma, EPS), rel=RTOL_SOFTCORE_E
    )
    scale = _grad_scale(n, basis, sigma, EPS)
    np.testing.assert_allclose(
        g,
        sco.soft_core_gradient(s, basis, sigma, EPS),
        rtol=0,
        atol=RTOL_SOFTCORE_F * scale,
    )


@pytest.mark.critical
def test_cell_overflow_gives_nan_and_flag() -> None:
    """Three particles in one cell of capacity 2: NaN value and grad, flag set."""
    basis = np.asarray(cubic_box(16, 1).basis)
    s = np.linspace(0.0, 1.0, 16, endpoint=False)[:, None]
    s[1:3, 0] = s[0, 0] + np.array([0.01, 0.02])  # cell 0 now holds 3
    cells = _cells(basis, 0.9, 16, capacity=2)
    v, g = _vg(cells, jnp.asarray(s))
    assert bool(cells.cell_overflow(jnp.asarray(s)))
    assert int(cells.max_cell_count(jnp.asarray(s))) == 3
    assert np.isnan(float(v)) and np.all(np.isnan(np.asarray(g)))
    assert np.isnan(float(_val(cells, jnp.asarray(s))))
    ok = _cells(basis, 0.9, 16, capacity=3)
    assert not bool(ok.cell_overflow(jnp.asarray(s)))
    v_ok, _ = _vg(ok, jnp.asarray(s))
    assert float(v_ok) == pytest.approx(
        sco.soft_core_energy(s, basis, 0.9, EPS), rel=RTOL_SOFTCORE_E
    )


def _overflow_case() -> Tuple[np.ndarray, np.ndarray]:
    """(basis, s): 16 particles in d = 1, three of them in cell 0."""
    basis = np.asarray(cubic_box(16, 1).basis)
    s = np.linspace(0.0, 1.0, 16, endpoint=False)[:, None]
    s[1:3, 0] = s[0, 0] + np.array([0.01, 0.02])
    return basis, s


@pytest.mark.critical
def test_regression_D165_autodiff_of_call_is_nan_on_overflow() -> None:
    """D-165: jax.grad of __call__ gave a finite zero gradient on overflow.

    grad, value_and_grad, jacfwd and hessian of ``__call__`` must be NaN in
    every entry on overflow, under jit and under vmap.
    """
    basis, s = _overflow_case()
    cells = _cells(basis, 0.9, 16, capacity=2)
    x = jnp.asarray(s)
    outs = {
        "grad": jax.jit(jax.grad(cells))(x),
        "value_and_grad.value": jax.jit(jax.value_and_grad(cells))(x)[0],
        "value_and_grad.grad": jax.jit(jax.value_and_grad(cells))(x)[1],
        "jacfwd": jax.jit(jax.jacfwd(cells))(x),
        "hessian": jax.jit(jax.hessian(cells))(x),
        "vmap grad": jax.vmap(jax.grad(cells))(jnp.stack([x, x])),
    }
    for name, arr in outs.items():
        assert np.all(np.isnan(np.asarray(arr))), name
    # one overflowing and one clean lane in the same vmapped batch; the clean
    # lane (pairs 0.4 apart, two per cell) equals that configuration alone
    k = np.arange(16.0)
    clean = ((k + 0.3 * (-1.0) ** k) / 16.0)[:, None]
    both = jax.vmap(jax.grad(cells))(jnp.asarray(np.stack([s, clean])))
    assert np.all(np.isnan(np.asarray(both[0])))
    alone = np.asarray(jax.jit(jax.grad(cells))(jnp.asarray(clean)))
    assert not bool(cells.cell_overflow(jnp.asarray(clean)))
    assert np.abs(alone).max() > 0.0, "the clean lane needs overlapping pairs"
    np.testing.assert_allclose(
        np.asarray(both[1]),
        alone,
        rtol=0,
        atol=RTOL_SOFTCORE_REORDER * float(np.abs(alone).max()),
    )


def _assert_same_program_result(got: np.ndarray, want: np.ndarray, name: str) -> None:
    """Bitwise on CPU; within RTOL_SOFTCORE_ULP elsewhere (D-172).

    Two separately compiled programs with the same arithmetic: XLA on CPU
    gives identical bits here; on a GPU fusion, FMA contraction and atomic
    scatter-adds (the transposes of the cell-list gathers) may round them
    differently by a few ulp.
    """
    got, want = np.atleast_1d(got), np.atleast_1d(want)
    if jax.default_backend() == "cpu":
        np.testing.assert_array_equal(
            got.view(np.int64), want.view(np.int64), err_msg=name
        )
        return
    atol = RTOL_SOFTCORE_ULP * float(np.abs(want).max())
    np.testing.assert_allclose(
        got, want, rtol=RTOL_SOFTCORE_ULP, atol=atol, err_msg=name
    )


@pytest.mark.critical
def test_autodiff_of_call_is_unchanged_without_overflow() -> None:
    """Without overflow, autodiff of __call__ is that of the plain sum.

    Both sides run the same cell-list pass (positions times the factor 1.0);
    ``call`` also multiplies the total by it. Bitwise on CPU; a few ulp on
    other backends (D-172).
    """
    basis = np.asarray(cubic_box(40, 2).basis)
    s = jnp.asarray(np.random.default_rng(21).uniform(size=(40, 2)))
    cells = _cells(basis, 1.2, 40, default_capacity(40, cell_grid(basis, 1.2, 40)))
    assert not bool(cells.cell_overflow(s))

    def call(y: Any) -> Any:
        return cells(y)

    def plain(y: Any) -> Any:
        return 0.5 * jnp.sum(cells._pass(y, with_grad=False)[0])

    for name, transform in (("grad", jax.grad), ("jacfwd", jax.jacfwd)):
        got = np.asarray(jax.jit(transform(call))(s))
        want = np.asarray(jax.jit(transform(plain))(s))
        assert np.all(np.isfinite(got)) and np.abs(got).max() > 0.0
        _assert_same_program_result(got, want, name)
    value = np.asarray(jax.jit(call)(s))
    _assert_same_program_result(value, np.asarray(jax.jit(plain)(s)), "value")


@pytest.mark.medium
def test_tiny_negative_coordinate_is_binned_in_cell_zero() -> None:
    """s = -1e-17 wraps to 1.0 in floating point; it belongs to cell 0."""
    basis = np.asarray(cubic_box(9, 1).basis)
    cells = _cells(basis, 1.0, 9, capacity=1)
    s = (np.arange(9) / 9.0)[:, None]
    s[0, 0] = -1e-17
    coords = np.asarray(cells._coords(jnp.asarray(s)))
    assert coords[0, 0] == 0 and coords[-1, 0] == cells.grid[0] - 1


@pytest.mark.high
def test_default_capacity_covers_poisson_starts() -> None:
    """The default capacity holds seeded Poisson starts of the CLI sizes."""
    for d, n in ((1, 400), (2, 400), (3, 400)):
        basis = np.asarray(cubic_box(n, d).basis)
        sigma = 0.5 * min(1.0, min_image_limit(basis))
        grid = cell_grid(basis, sigma, n)
        cap = default_capacity(n, grid)
        cells = _cells(basis, sigma, n, cap)
        starts = np.random.default_rng(0).uniform(size=(50, n, d))
        flags = jax.vmap(cells.cell_overflow)(jnp.asarray(starts))
        assert not bool(jnp.any(flags)), (d, cap)


@pytest.mark.high
def test_cell_grid_rule() -> None:
    """Cells are at least max(sigma, rho^(-1/d)) wide along every axis."""
    basis = np.asarray(cubic_box(1000, 3).basis)  # side 10
    assert cell_grid(basis, 0.5, 1000) == (10, 10, 10)  # rho^(-1/3) = 1 wins
    assert cell_grid(basis, 2.4, 1000) == (4, 4, 4)
    assert cell_grid(np.array([[9.0]]), 3.0, 9) == (3,)
    sheared = np.array([[10.0, 0.0], [5.0, 10.0]])
    widths = perpendicular_widths(sheared)
    grid = cell_grid(sheared, 1.5, 100)
    for w, m in zip(widths, grid, strict=True):
        assert m * 1.5 <= w < (m + 1) * 1.5


# ============================================================
# SUM ENERGY AND FACTORIES
# ============================================================


@pytest.mark.critical
def test_sum_of_one_stealthy_term_is_bitwise_the_term() -> None:
    _, _, stealthy = small_system(12, 2, 3.0)
    total = SumEnergy(terms=(stealthy,))
    s = jnp.asarray(np.random.default_rng(1).uniform(size=(12, 2)))
    v0, g0 = _vg(stealthy, s)
    v1, g1 = _vg(total, s)
    assert np.array_equal(np.asarray(v0), np.asarray(v1))
    assert np.array_equal(np.asarray(g0), np.asarray(g1))
    assert np.array_equal(np.asarray(_val(stealthy, s)), np.asarray(_val(total, s)))
    assert np.array_equal(np.asarray(stealthy.hessian(s)), np.asarray(total.hessian(s)))


@pytest.mark.critical
def test_soft_core_stealthy_energy_is_the_sum_of_its_terms() -> None:
    box, kset, stealthy = small_system(12, 2, 3.0)
    total = make_soft_core_stealthy_energy(
        box, kset, 12, sigma=1.1, epsilon=EPS, method="pairs"
    )
    assert isinstance(total, SumEnergy) and len(total.terms) == 2
    soft = _pairs(np.asarray(box.basis), 1.1)
    s = jnp.asarray(np.random.default_rng(2).uniform(size=(12, 2)))
    v, g = _vg(total, s)
    vs, gs = _vg(stealthy, s)
    vc, gc = _vg(soft, s)
    assert float(v) == pytest.approx(float(vs) + float(vc), rel=RTOL_SOFTCORE_REORDER)
    g_max = float(np.abs(gs + gc).max())
    np.testing.assert_allclose(g, gs + gc, rtol=0, atol=RTOL_SOFTCORE_REORDER * g_max)
    h_sum = np.asarray(stealthy.hessian(s) + soft.hessian(s))
    np.testing.assert_allclose(
        total.hessian(s),
        h_sum,
        rtol=0,
        atol=RTOL_SOFTCORE_REORDER * float(np.abs(h_sum).max()),
    )
    assert float(_val(total, s)) == pytest.approx(float(v), rel=RTOL_SOFTCORE_E)


@pytest.mark.high
def test_factory_methods_and_auto_rule() -> None:
    small = make_soft_core_energy(cubic_box(50, 2), 50, phi=0.5)
    assert isinstance(small, SoftCoreEnergy)
    # eps_0 = 100 v_0 (Kim and Torquato): the literal, not the constant (D-168)
    assert float(small.epsilon) == 100.0
    assert DEFAULT_EPSILON == 100.0
    box, kset, _ = small_system(12, 2, 3.0)
    both = make_soft_core_stealthy_energy(box, kset, 12, sigma=1.1, method="pairs")
    assert float(both.terms[1].epsilon) == 100.0  # type: ignore[attr-defined]
    assert float(small.sigma) == pytest.approx(sigma_from_packing_fraction(0.5, 1, 2))
    cells = make_soft_core_energy(cubic_box(50, 2), 50, phi=0.5, method="cells")
    assert isinstance(cells, CellListSoftCoreEnergy)
    big = make_soft_core_energy(cubic_box(20_000, 2), 20_000, phi=0.5)
    assert isinstance(big, CellListSoftCoreEnergy)
    assert big.capacity == default_capacity(20_000, big.grid)
    few = make_soft_core_energy(cubic_box(20_000, 1), 20_000, sigma=8000.0)
    assert isinstance(few, SoftCoreEnergy), "fewer than 3 cells: all pairs"


@pytest.mark.medium
def test_error_contracts() -> None:
    box = cubic_box(16, 2)  # side 4, limit 2
    basis = np.asarray(box.basis)
    with pytest.raises(ValueError, match="minimum-image"):
        _pairs(basis, 2.0 + 1e-9)
    _pairs(basis, 2.0)  # exactly at the limit is allowed
    with pytest.raises(ValueError, match="minimum-image"):
        make_soft_core_energy(box, 16, sigma=2.5)
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="sigma"):
            _pairs(basis, bad)
        with pytest.raises(ValueError, match="epsilon"):
            _pairs(basis, 1.0, eps=bad)
    with pytest.raises(ValueError, match="exactly one"):
        make_soft_core_energy(box, 16)
    with pytest.raises(ValueError, match="exactly one"):
        make_soft_core_energy(box, 16, sigma=1.0, phi=0.3)
    with pytest.raises(ValueError, match="phi"):
        make_soft_core_energy(box, 16, phi=-0.1)
    with pytest.raises(ValueError, match="method"):
        make_soft_core_energy(box, 16, sigma=1.0, method="grid")
    with pytest.raises(ValueError, match="3 cells"):
        make_soft_core_energy(box, 16, sigma=1.5, method="cells")
    with pytest.raises(ValueError, match="capacity"):
        make_soft_core_energy(
            cubic_box(100, 2), 100, sigma=1.0, method="cells", capacity=0
        )
    with pytest.raises(ValueError, match="cells"):
        CellListSoftCoreEnergy(
            basis=jnp.asarray(basis), sigma=1.5, epsilon=1.0, grid=(3, 3), capacity=4
        )
    with pytest.raises(ValueError, match="grid"):
        CellListSoftCoreEnergy(
            basis=jnp.asarray(basis), sigma=1.0, epsilon=1.0, grid=(4,), capacity=4
        )
    with pytest.raises(TypeError):
        _pairs(basis, 1.0).value_and_grad(jnp.zeros((16, 2), dtype=jnp.float32))
    with pytest.raises(TypeError):
        SoftCoreEnergy(basis=jnp.eye(2, dtype=jnp.float32), sigma=0.1, epsilon=1.0)
    with pytest.raises(ValueError, match="terms"):
        SumEnergy(terms=())
    with pytest.raises(ValueError, match="phi"):
        sigma_from_packing_fraction(0.0, 1.0, 2)
    with pytest.raises(ValueError, match="density"):
        packing_fraction_from_sigma(1.0, 0.0, 2)


@pytest.mark.medium
def test_more_error_contracts() -> None:
    basis = np.asarray(cubic_box(100, 2).basis)  # side 10
    with pytest.raises(ValueError, match="r must be"):
        soft_core_pair(jnp.asarray([-0.1]), 1.0, 1.0)
    for bad_d in (0, 1.5, True):
        with pytest.raises(ValueError, match="dimension"):
            packing_fraction_from_sigma(1.0, 1.0, bad_d)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="dimension"):
            sigma_from_packing_fraction(0.5, 1.0, bad_d)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="square"):
        perpendicular_widths(np.ones((2, 3)))
    with pytest.raises(ValueError, match="determinant"):
        min_image_limit(np.array([[1.0, 2.0], [2.0, 4.0]]))
    with pytest.raises(ValueError, match="row_block"):
        _pairs(basis, 1.0, row_block=0)
    grid = cell_grid(basis, 1.0, 100)
    kw: Dict[str, Any] = dict(basis=jnp.asarray(basis), sigma=1.0, epsilon=1.0)
    with pytest.raises(ValueError, match="row_block"):
        CellListSoftCoreEnergy(**kw, grid=grid, capacity=4, row_block=0)
    with pytest.raises(ValueError, match="capacity"):
        CellListSoftCoreEnergy(**kw, grid=grid, capacity=0)
    with pytest.raises(ValueError, match="3 cells"):
        CellListSoftCoreEnergy(**kw, grid=(2, 10), capacity=4)
    with pytest.raises(ValueError, match="terms"):
        SumEnergy(terms=(_pairs(basis, 1.0), "not an energy"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_particles"):
        make_soft_core_energy(cubic_box(4, 1), 0, sigma=1.0)


@pytest.mark.high
def test_cell_list_hessian_and_construction_under_jit() -> None:
    """The cell list's dense Hessian is the all-pairs one; leaves may be traced."""
    n, d = 27, 3
    basis = np.asarray(cubic_box(n, d).basis)
    s = jnp.asarray(np.random.default_rng(12).uniform(size=(n, d)))
    cells = _cells(basis, 0.95, n, capacity=n)
    np.testing.assert_array_equal(
        np.asarray(cells.hessian(s)), np.asarray(_pairs(basis, 0.95).hessian(s))
    )

    @jax.jit
    def build_and_eval(sig: Any, x: Any) -> Any:
        return SoftCoreEnergy(basis=jnp.asarray(basis), sigma=sig, epsilon=EPS)(x)

    want = float(_val(_pairs(basis, 0.95), s))
    assert float(build_and_eval(jnp.asarray(0.95), s)) == pytest.approx(want)


# ============================================================
# JIT AND VMAP
# ============================================================


@pytest.mark.medium
def test_no_recompilation_at_fixed_shapes() -> None:
    """sigma, epsilon and the basis are traced leaves: one compilation."""
    fn = jax.jit(lambda e, s: e.value_and_grad(s))
    basis = np.asarray(cubic_box(30, 2).basis)
    s = np.random.default_rng(0).uniform(size=(2, 30, 2))
    fn(_pairs(basis, 1.0, 2.0), jnp.asarray(s[0]))
    fn(_pairs(1.1 * basis, 1.3, 5.0), jnp.asarray(s[1]))
    assert fn._cache_size() == 1
    fc = jax.jit(lambda e, s: e.value_and_grad(s))
    grid = cell_grid(basis, 1.0, 30)
    for sig, eps in ((1.0, 2.0), (0.9, 3.0)):
        e = CellListSoftCoreEnergy(
            basis=jnp.asarray(basis), sigma=sig, epsilon=eps, grid=grid, capacity=8
        )
        fc(e, jnp.asarray(s[0]))
    assert fc._cache_size() == 1


@pytest.mark.high
@pytest.mark.parametrize("method", ["pairs", "cells"])
def test_vmap_equals_a_loop(method: str) -> None:
    n, d = 64, 2
    box = cubic_box(n, d)
    e = make_soft_core_energy(box, n, sigma=1.0, epsilon=EPS, method=method)
    s = jnp.asarray(np.random.default_rng(9).uniform(size=(4, n, d)))
    vb, gb = eqx.filter_jit(eqx.filter_vmap(lambda x: e.value_and_grad(x)))(s)
    for b in range(4):
        v, g = _vg(e, s[b])
        assert float(vb[b]) == pytest.approx(float(v), rel=RTOL_SOFTCORE_REORDER)
        g_max = float(abs(g).max())
        np.testing.assert_allclose(gb[b], g, rtol=0, atol=RTOL_SOFTCORE_REORDER * g_max)


# ============================================================
# REGRESSIONS
# ============================================================


@pytest.mark.high
def test_regression_D161_pair_is_zero_at_sigma() -> None:
    """D-161: u(sigma) was eps (1 - r * (1/sigma))^2 ~ 1e-32 eps, not 0.

    XLA folds r / sigma into r * (1 / sigma) for a constant sigma, and
    4.608740450192167 * (1 / 4.608740450192167) = 1 - 2^-53. The repro of
    Hypothesis, and the energy of a pair exactly sigma apart under jit.
    """
    sig = 4.608740450192167
    r = jnp.asarray([0.0, sig, sig])
    assert float(soft_core_pair(r, sig, 1.0)[1]) == 0.0
    assert float(jax.jit(lambda x: soft_core_pair(x, sig, 1.0))(r)[2]) == 0.0
    basis = np.array([[4.0 * sig]])
    s = np.array([[0.0], [0.25]])  # r = sigma exactly
    e = _pairs(basis, sig, eps=1.0)
    v, g = _vg(e, jnp.asarray(s))
    assert float(v) == 0.0 and float(_val(e, jnp.asarray(s))) == 0.0
    assert np.all(np.asarray(g) == 0.0)


# ============================================================
# EXPORTS
# ============================================================


@pytest.mark.low
def test_package_re_exports_the_soft_core_names() -> None:
    """The twelve soft-core names are attributes of xla_cco and in ``__all__``."""
    import xla_cco
    from xla_cco import softcore
    from xla_cco.analysis import packing

    soft_names = (
        "SoftCoreEnergy",
        "CellListSoftCoreEnergy",
        "SumEnergy",
        "make_soft_core_energy",
        "make_soft_core_stealthy_energy",
        "soft_core_pair",
        "sigma_from_packing_fraction",
        "packing_fraction_from_sigma",
        "min_image_limit",
    )
    packing_names = (
        "contact_numbers",
        "min_pair_distance",
        "packing_fraction_from_distance",
    )
    for name in soft_names:
        assert getattr(xla_cco, name) is getattr(softcore, name)
    for name in packing_names:
        assert getattr(xla_cco, name) is getattr(packing, name)
    for name in soft_names + packing_names:
        assert name in xla_cco.__all__, name


@pytest.mark.medium
def test_regression_D162_sigma_at_half_the_side_is_accepted() -> None:
    """D-162: sigma = L / 2 was refused when 1 / |inv(B)^T row| rounds below L.

    cubic_box(4000, 3) has side 15.874010519681992 but a computed width one
    ulp smaller, so the documented limit sigma <= w_min / 2 failed at equality.
    The limit is now checked with a relative slack of MIN_IMAGE_RTOL.
    """
    box = cubic_box(4000, 3)
    half = 0.5 * float(np.asarray(box.basis)[0, 0])
    _pairs(np.asarray(box.basis), half)
    make_soft_core_energy(box, 4000, sigma=half, method="pairs")
    with pytest.raises(ValueError, match="minimum-image"):
        _pairs(np.asarray(box.basis), half * (1.0 + 1e-9))
