#!/usr/bin/env python3

"""
Property tests of the soft-core repulsion (``xla_cco.softcore``): invariance
under translation, permutation, integer shifts and a unimodular change of
basis; non-negativity and exact zeros against the oracle's minimum distance;
linearity in epsilon and monotonicity in sigma; zero net force; Hessian
symmetry and agreement with differences of the gradient; the cell list
against the all-pairs sum; the pair function and the phi <-> sigma maps.

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from typing import Any, Tuple

# ----- numerics -----
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import assume, event, example, given, settings
from hypothesis import strategies as st

# ----- project -----
import softcore_oracle as sco
from strategies import boxes, fractional_configs
from tolerances import (
    ATOL_FD,
    ATOL_SOFTCORE_E_PER_EPS,
    ATOL_SOFTCORE_PAIR_PER_EPS,
    BAND_SOFTCORE_CONTACT,
    DELTA_SOFTCORE_COORD,
    FD_SOFTCORE_STEP_OVER_ROUND,
    FD_SOFTCORE_STEP_REL,
    FD_SOFTCORE_THIRD,
    R_SOFTCORE_COINCIDENT,
    REJECT_SOFTCORE_TRANSFORM,
    RTOL_SOFTCORE_E,
    RTOL_SOFTCORE_F,
    RTOL_SOFTCORE_FSUM,
    RTOL_SOFTCORE_HESS,
    ULP_SOFTCORE_CONTACT,
)
from xla_cco.box import cubic_box
from xla_cco.softcore import (
    CellListSoftCoreEnergy,
    SoftCoreEnergy,
    cell_grid,
    min_image_limit,
    packing_fraction_from_sigma,
    sigma_from_packing_fraction,
    soft_core_pair,
)

# ============================================================
# HELPERS
# ============================================================

_vg = eqx.filter_jit(lambda e, s: e.value_and_grad(s))
_auto_hessian = eqx.filter_jit(
    lambda e, s: jax.hessian(lambda y: e(y.reshape(s.shape)))(s.reshape(-1))
)
N_GRID = (2, 7, 16)
fracs = st.floats(0.2, 1.0)
strengths = st.floats(0.1, 1e3)


def _energy(basis: np.ndarray, sigma: float, eps: float = 3.0) -> SoftCoreEnergy:
    return SoftCoreEnergy(
        basis=jnp.asarray(basis, dtype=jnp.float64), sigma=sigma, epsilon=eps
    )


def _vg_np(e: Any, s: np.ndarray) -> Tuple[float, np.ndarray]:
    v, g = _vg(e, jnp.asarray(s))
    return float(v), np.asarray(g)


def _atol_g(s: np.ndarray, basis: np.ndarray, sigma: float, eps: float) -> float:
    scale = s.shape[0] * 2.0 * eps / sigma * max(1.0, float(np.abs(basis).max()))
    return RTOL_SOFTCORE_F * scale


def _row_norms(basis: np.ndarray) -> np.ndarray:
    """Lengths |B_a| of the lattice vectors (rows of the basis)."""
    return np.asarray(np.linalg.norm(basis, axis=1))


def _force_scale(basis: np.ndarray, sigma: float, eps: float) -> float:
    """Largest gradient component of one pair force: (2 eps / sigma) max |B_a|."""
    return 2.0 * eps / sigma * float(_row_norms(basis).max())


def _rounding_bounds(
    s: np.ndarray, basis: np.ndarray, sigma: float, eps: float, delta: float
) -> Tuple[np.ndarray, float]:
    """Return (per-particle Cartesian force bound, energy bound) when every pair
    vector of ``s`` in ``basis`` is moved by at most ``delta`` (D-174).

    Derivation: a pair force f(v) = (2 eps / sigma)(1 - |v| / sigma) v / |v|
    changes by at most (2 eps / sigma)(delta / sigma + 2 delta / r) when v moves
    by delta <= r / 2: the magnitude by (2 eps / sigma^2) delta, the unit vector
    v / |v| by at most 2 delta / r. Particle i with n_i pairs inside sigma, the
    closest at r_min_i, moves by n_i (2 eps / sigma)(delta / sigma + 2 delta /
    r_min_i). Each pair term u changes by at most |u'| delta <= (2 eps / sigma)
    delta. Coincident pairs (r = 0) stay coincident: equal coordinates round
    alike.
    """
    count, r_min, _ = sco.cone_neighbours(s, basis, sigma)
    assert delta >= 0.0 and count.shape == (s.shape[0],), "one bound per particle"
    pull = 2.0 * eps / sigma
    force = count * pull * (delta / sigma + 2.0 * delta / r_min)
    energy = pull * delta * float(count.sum()) / 2.0
    return np.asarray(force), energy


def _assume_bounded(force: np.ndarray, basis: np.ndarray, sigma: float) -> None:
    """Reject examples whose rounding bound exceeds REJECT_SOFTCORE_TRANSFORM
    of the force scale (pairs so close that rounding turns their force)."""
    scale = _force_scale(basis, sigma, 3.0)
    assume(float(force.max(initial=0.0)) <= REJECT_SOFTCORE_TRANSFORM * scale)


def _keep_rows(s: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Rows with no other particle at 0 < r < R_SOFTCORE_COINCIDENT (D-177).

    Their force is platform dependent below the underflow of r^2 (D-172), so
    two programs may round it differently; energies are compared on all rows.
    """
    return np.asarray(~sco.near_coincident_rows(s, basis, R_SOFTCORE_COINCIDENT))


@st.composite
def systems(draw: Any) -> Tuple[np.ndarray, np.ndarray, float]:
    """(s, basis, sigma) with sigma a fraction of the minimum-image limit."""
    basis = draw(boxes())
    s = draw(fractional_configs(n_grid=N_GRID, dim=basis.shape[0]))
    return s, basis, draw(fracs) * min_image_limit(basis)


# ============================================================
# PAIR FUNCTION AND CONVERSIONS
# ============================================================


@pytest.mark.critical
@settings(max_examples=200, deadline=None)
@given(st.floats(0.0, 10.0), st.floats(0.0, 10.0), st.floats(0.05, 5.0), strengths)
@example(0.0, 4.608740450192167, 4.608740450192167, 1.0)  # D-161 repro
def test_pair_function_bounded_and_non_increasing(
    r1: float, r2: float, sigma: float, eps: float
) -> None:
    lo, hi = min(r1, r2), max(r1, r2)
    u = np.asarray(soft_core_pair(jnp.asarray([0.0, lo, hi]), sigma, eps))
    assert u[0] == pytest.approx(eps, rel=1e-15)
    assert 0.0 <= u[2] <= u[1] <= u[0]
    assert (u[2] == 0.0) == (hi >= sigma)
    want = sco.pair_potential(lo, sigma, eps)
    # gap = 1 - r / sigma cancels near r = sigma: XLA's r * (1 / sigma) and the
    # oracle's r / sigma differ by <= 4 u, so |du| <= 2 eps gap 4 u (explicit,
    # was pytest.approx's implicit abs = 1e-12)
    assert u[1] == pytest.approx(want, rel=1e-14, abs=ATOL_SOFTCORE_PAIR_PER_EPS * eps)


@pytest.mark.high
@settings(max_examples=200, deadline=None)
@given(st.floats(1e-3, 0.99), st.sampled_from((1, 2, 3, 4)), st.floats(0.1, 10.0))
def test_phi_sigma_round_trip(phi: float, d: int, rho: float) -> None:
    sigma = sigma_from_packing_fraction(phi, rho, d)
    assert sigma > 0.0
    assert packing_fraction_from_sigma(sigma, rho, d) == pytest.approx(phi, rel=1e-13)
    # doubling sigma multiplies phi by 2^d
    assert packing_fraction_from_sigma(2 * sigma, rho, d) == pytest.approx(
        2**d * phi, rel=1e-13
    )


# ============================================================
# INVARIANCES
# ============================================================


@pytest.mark.critical
@settings(max_examples=60, deadline=None)
@given(systems(), st.data())
def test_integer_shift_invariance_on_a_dyadic_grid(sys_: Any, data: Any) -> None:
    """D-174 (i): on s = m / 2^20, s + k is exact, so every pair vector is the
    same and the energy and gradient agree to summation rounding."""
    s, basis, sigma = sys_
    dyadic = np.floor(s * 2.0**20) / 2.0**20
    ints = np.asarray(
        data.draw(st.lists(st.integers(-4, 4), min_size=s.size, max_size=s.size))
    ).reshape(s.shape)
    e = _energy(basis, sigma)
    v0, g0 = _vg_np(e, dyadic)
    v1, g1 = _vg_np(e, dyadic + ints)
    assert v1 == pytest.approx(
        v0, rel=RTOL_SOFTCORE_E, abs=ATOL_SOFTCORE_E_PER_EPS * 3.0
    )
    np.testing.assert_allclose(g1, g0, rtol=0, atol=_atol_g(s, basis, sigma, 3.0))


@pytest.mark.critical
@settings(max_examples=60, deadline=None)
@given(systems(), st.data())
def test_translation_invariance_within_the_rounding_bound(sys_: Any, data: Any) -> None:
    """D-174 (ii): s + c rounds coordinates; the change is within the bound.

    fl(x + c) rounds each coordinate, so a pair difference moves by at most
    DELTA_SOFTCORE_COORD (M + 1) per fractional axis (M = largest |coordinate|),
    a Cartesian pair vector by delta = that times sum_a |B_a|; ``_rounding_bounds``
    turns delta into per-particle force and energy bounds (1 / r near the cone
    tip). Allowance: the tight summation term plus that bound.
    """
    s, basis, sigma = sys_
    d = s.shape[1]
    shift = np.asarray(data.draw(st.lists(st.floats(-3, 3), min_size=d, max_size=d)))
    moved = s + shift
    coord = max(float(np.abs(moved).max()), float(np.abs(s).max()))
    delta = DELTA_SOFTCORE_COORD * (coord + 1.0) * float(_row_norms(basis).sum())
    force, energy = _rounding_bounds(s, basis, sigma, 3.0, delta)
    _assume_bounded(force, basis, sigma)
    e = _energy(basis, sigma)
    v0, g0 = _vg_np(e, s)
    v1, g1 = _vg_np(e, moved)
    atol_e = ATOL_SOFTCORE_E_PER_EPS * 3.0 + energy
    assert v1 == pytest.approx(v0, rel=RTOL_SOFTCORE_E, abs=atol_e)
    allowed = _atol_g(s, basis, sigma, 3.0) + force[:, None] * _row_norms(basis).max()
    assert np.all(np.abs(g1 - g0) <= allowed), np.abs(g1 - g0) - allowed


@pytest.mark.critical
def test_regression_D174_shift_turns_a_close_pair_within_the_bound() -> None:
    """D-174 repro (seed 3038): +2 on y rounds 1e-14 by 2 %, turning the force
    of a pair at r = 1e-6 by 2.6e-9, beyond the old fixed tolerance 2.4e-9 but
    within the derived bound."""
    s = np.array([[1e-6, 0.0], [0.0, 1e-14]])
    basis, sigma = np.eye(2), 0.5
    moved = s + np.array([[0.0, 0.0], [0.0, 2.0]])
    delta = DELTA_SOFTCORE_COORD * (2.0 + 1.0) * float(_row_norms(basis).sum())
    force, _ = _rounding_bounds(s, basis, sigma, 3.0, delta)
    e = _energy(basis, sigma)
    _, g0 = _vg_np(e, s)
    _, g1 = _vg_np(e, moved)
    change = float(np.abs(g1 - g0).max())
    old_atol = 1e2 * _atol_g(s, basis, sigma, 3.0)  # the tolerance before D-174
    assert change > old_atol, "the old fixed tolerance fails here"
    allowed = _atol_g(s, basis, sigma, 3.0) + force[:, None] * _row_norms(basis).max()
    assert np.all(np.abs(g1 - g0) <= allowed)
    assert float(allowed.max()) < 1e-6 * _force_scale(basis, sigma, 3.0)


@pytest.mark.critical
@settings(max_examples=60, deadline=None)
@given(systems(), st.randoms(use_true_random=False))
def test_permutation_invariance(sys_: Any, rnd: Any) -> None:
    s, basis, sigma = sys_
    perm = list(range(s.shape[0]))
    rnd.shuffle(perm)
    e = _energy(basis, sigma)
    v0, g0 = _vg_np(e, s)
    v1, g1 = _vg_np(e, s[perm])
    assert v1 == pytest.approx(v0, rel=RTOL_SOFTCORE_E, abs=1e-12)
    np.testing.assert_allclose(g1, g0[perm], rtol=0, atol=_atol_g(s, basis, sigma, 3))


UNIMODULAR = {
    1: [np.array([[-1]])],
    2: [
        np.array([[1, 1], [0, 1]]),
        np.array([[0, 1], [-1, 0]]),
        np.array([[2, 1], [1, 1]]),
    ],
    3: [
        np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1]]),
        np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]]),
    ],
}


@pytest.mark.high
@settings(max_examples=60, deadline=None)
@given(systems(), st.data())
def test_unimodular_change_of_basis(sys_: Any, data: Any) -> None:
    """Basis U B and fractional s U^-1 describe the same periodic system."""
    s, basis, _ = sys_
    d = s.shape[1]
    u = data.draw(st.sampled_from(UNIMODULAR[d])).astype(np.float64)
    basis2 = u @ basis
    limit = min(min_image_limit(basis), min_image_limit(basis2))
    sigma = data.draw(fracs) * limit
    u_inv = np.linalg.inv(u)
    s2 = s @ u_inv
    # D-174: s2 = s inv(U) rounds each entry by <= d u_r K (K = largest row sum
    # of |inv(U)|, u_r = 2^-53), so a pair difference by <= (2 d K + 1) u_r, and
    # U B rounds by <= d u_r sum_b |U_ab| |B_b|; with |ds| <= 1/2 the Cartesian
    # pair vector moves by at most delta below (DELTA_SOFTCORE_COORD = 8 u_r).
    k = float(np.abs(u_inv).sum(axis=1).max())
    delta = DELTA_SOFTCORE_COORD * (
        (d * k + 1.0) * float(_row_norms(basis2).sum())
        + d * float((np.abs(u) @ _row_norms(basis)).sum())
    )
    force, energy = _rounding_bounds(s, basis, sigma, 3.0, delta)
    _assume_bounded(force, basis, sigma)
    v0, g0 = _vg_np(_energy(basis, sigma), s)
    v1, g1 = _vg_np(_energy(basis2, sigma), s2)
    atol_e = ATOL_SOFTCORE_E_PER_EPS * 3.0 + energy
    assert v1 == pytest.approx(v0, rel=RTOL_SOFTCORE_E, abs=atol_e)
    # Cartesian gradients agree: dE/dr = dE/ds inv(B)^T
    gr0 = g0 @ np.linalg.inv(basis).T
    gr1 = g1 @ np.linalg.inv(basis2).T
    allowed = 10.0 * _atol_g(s, basis, sigma, 3.0) + force[:, None]
    assert np.all(np.abs(gr1 - gr0) <= allowed), np.abs(gr1 - gr0) - allowed


# ============================================================
# VALUES
# ============================================================


@pytest.mark.critical
@settings(max_examples=60, deadline=None)
@given(systems())
@example((np.array([[0.0], [0.5]]), np.array([[2.0]]), 1.0))  # r = sigma exactly
@example(  # D-182 directed fuzz: oracle r one ulp below sigma, package value 0
    (
        np.array([[0.75, 0.125, 0.25], [1.0, 0.25, 0.25]]),
        np.array(
            [
                [1.3818375162092122, 0.0, 0.0],
                [0.08310941970010899, 0.8658255953730245, 0.0],
                [0.19268958699750005, 0.02111264407676605, 1.5485359298157921],
            ]
        ),
        0.37194244511136376,
    )
)
def test_non_negative_and_zero_exactly_when_separated(sys_: Any) -> None:
    """E >= 0; E == 0 exactly when the oracle's r_min >= sigma (D-182).

    Within (1 +- BAND_SOFTCORE_CONTACT) sigma the two programs may round r to
    either side of sigma, so there only the bound holds: every pair has
    r >= r_min >= sigma (1 - band), so E <= eps n_band (band + ulp)^2.
    """
    s, basis, sigma = sys_
    value, _ = _vg_np(_energy(basis, sigma), s)
    assert value >= 0.0
    r_min = sco.min_pair_distance(s, basis)
    if abs(r_min - sigma) > BAND_SOFTCORE_CONTACT * sigma:
        assert (value == 0.0) == (r_min >= sigma), (value, r_min, sigma)
        return
    n_band = int(sco.near_contact_pairs(s, basis, sigma, BAND_SOFTCORE_CONTACT).sum())
    gap = BAND_SOFTCORE_CONTACT + ULP_SOFTCORE_CONTACT
    assert value <= 3.0 * (n_band // 2) * gap**2, (value, n_band)


@pytest.mark.high
def test_regression_D182_exact_zero_at_and_beyond_representable_contact() -> None:
    """r == sigma exactly in floating point gives E == 0 and no force; one
    ulp inside gives E > 0. The band of the property tests is only for
    distances the two programs round differently."""
    cases = [
        (np.array([[0.0], [0.5]]), np.array([[2.0]])),
        (np.array([[0.0, 0.0], [0.5, 0.0]]), 2.0 * np.eye(2)),
        (np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.25]]), 4.0 * np.eye(3)),
    ]
    for s, basis in cases:
        value, g = _vg_np(_energy(basis, 1.0), s)
        assert value == 0.0 and np.all(g == 0.0), (value, g)
        inside, g_in = _vg_np(_energy(basis, float(np.nextafter(1.0, 2.0))), s)
        assert inside > 0.0 and np.any(g_in != 0.0)


@pytest.mark.high
@settings(max_examples=60, deadline=None)
@given(systems(), strengths, strengths)
@example(  # D-173 repro (seed 5024): net forces of 24 cancel to 1.4e-6
    (
        np.array([[3.18863116e-113], [2.0**-24], [0.0], [0.5], [0.5], [0.5], [0.5]]),
        np.array([[1.0]]),
        0.5,
    ),
    1.0,
    3.0,
)
@example(  # D-182 directed fuzz: r = sigma to an ulp, oracle sees no pair
    (
        np.array(
            [
                [0.885536746285449, 0.3984152271362096],
                [0.47318383098158934, 0.16791543683102106],
            ]
        ),
        np.array([[0.8903841471045233, 0.0], [0.0, 0.8903841471045233]]),
        0.42062059994992446,
    ),
    1.0,
    3.0,
)
def test_linear_in_epsilon(sys_: Any, e1: float, e2: float) -> None:
    """E and dE/ds scale with epsilon (D-173).

    The energy is a sum of non-negative terms (relative check). A gradient
    entry is a sum of pair forces that may cancel, so it is compared to the
    sum of the force magnitudes on the particle (oracle), times max |B_a|,
    plus a floor for pairs at contact to an ulp (D-182; zero when no pair is
    within the band, so a separated system still needs an exact zero).
    """
    s, basis, sigma = sys_
    v1, g1 = _vg_np(_energy(basis, sigma, e1), s)
    v2, g2 = _vg_np(_energy(basis, sigma, e2), s)
    assert v2 * e1 == pytest.approx(v1 * e2, rel=1e-12, abs=1e-300)
    _, _, fsum = sco.cone_neighbours(s, basis, sigma)
    # D-182 floor: a pair within the contact band that the oracle puts outside
    # sigma may be inside for the package, with a force of a few ulp
    near = sco.near_contact_pairs(s, basis, sigma, BAND_SOFTCORE_CONTACT)
    scale = e1 * e2 * _row_norms(basis).max()
    floor = ULP_SOFTCORE_CONTACT * (2.0 / sigma) * near
    allowed = scale * (RTOL_SOFTCORE_FSUM * fsum + floor)[:, None]
    diff = np.abs(g2 * e1 - g1 * e2)
    assert np.all(diff <= allowed), diff - allowed


@pytest.mark.high
@settings(max_examples=60, deadline=None)
@given(systems(), fracs)
def test_monotone_in_sigma(sys_: Any, frac: float) -> None:
    s, basis, sigma = sys_
    smaller = frac * sigma
    v_big, _ = _vg_np(_energy(basis, sigma), s)
    v_small, _ = _vg_np(_energy(basis, smaller), s)
    assert v_small <= v_big * (1.0 + 1e-14)


@pytest.mark.critical
@settings(max_examples=60, deadline=None)
@given(systems())
def test_gradient_sums_to_zero(sys_: Any) -> None:
    """Pair forces cancel: sum_i dE/ds_i = (sum_i dE/dr_i) B^T = 0."""
    s, basis, sigma = sys_
    _, g = _vg_np(_energy(basis, sigma), s)
    np.testing.assert_allclose(
        g.sum(axis=0), 0.0, atol=10.0 * _atol_g(s, basis, sigma, 3.0)
    )


# ============================================================
# HESSIAN
# ============================================================


@pytest.mark.high
@settings(max_examples=30, deadline=None)
@given(systems())
@example(  # D-180 repro (seed 13400): pair at 0.0113 sigma, old step 1e-6 failed
    (np.array([[0.0, 0.0, 0.001], [0.001, 0.001, 0.001]]), np.eye(3), 0.125)
)
@example(  # D-180: autodiff cancels terms of size (2 eps / sigma) / r = 1e8 here
    (np.array([[2.0**-23], [0.0]]), np.array([[1.0]]), 0.5)
)
def test_hessian_symmetric_and_matches_gradient_differences(sys_: Any) -> None:
    """H = H^T, H = jax.hessian of the energy, and H dx = central difference of
    the gradient along dx with a step and tolerance set by the configuration
    (D-180; derivation in ``_fd_allowance``)."""
    s, basis, sigma = sys_
    dists = [r for _, _, r in sco.pair_image_distances(s, basis, 1.5 * sigma)]
    reach = min([min(r, abs(r - sigma)) for r in dists], default=sigma)
    direction = np.random.default_rng(s.shape[0]).normal(size=s.shape)
    move = 2.0 * float(np.linalg.norm(direction @ basis, axis=1).max())
    step = FD_SOFTCORE_STEP_REL * reach / move  # pair vectors move <= 1e-3 reach
    coord = float(np.abs(s).max()) + step * float(np.abs(direction).max())
    delta = DELTA_SOFTCORE_COORD * (coord + 1.0) * float(_row_norms(basis).sum())
    assume(step * move >= FD_SOFTCORE_STEP_OVER_ROUND * delta)
    e = _energy(basis, sigma)
    h = np.asarray(e.hessian(jnp.asarray(s)))
    scale = max(1.0, float(np.abs(h).max()))
    np.testing.assert_allclose(h, h.T, rtol=0, atol=1e-13 * scale)
    auto = np.asarray(_auto_hessian(e, jnp.asarray(s)))
    # autodiff of v / |v| cancels terms of size (2 eps / sigma) / r per pair
    # (1 / r - v v^T / r^3), which can far exceed |H| itself (1d, close pair)
    count, r_min, _ = sco.cone_neighbours(s, basis, sigma)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(count > 0, count * 6.0 / sigma / r_min, 0.0)
    cancel = float(terms.max(initial=0.0)) * float(_row_norms(basis).max()) ** 2
    atol = RTOL_SOFTCORE_HESS * max(scale, cancel)
    np.testing.assert_allclose(h, auto, rtol=0, atol=atol)
    _, gp = _vg_np(e, s + step * direction)
    _, gm = _vg_np(e, s - step * direction)
    fd = (gp - gm) / (2 * step)
    allowed = ATOL_FD * scale * s.size + _fd_allowance(
        s, basis, sigma, step, move, delta
    )
    got = (h @ direction.reshape(-1)).reshape(s.shape)
    assert np.all(np.abs(got - fd) <= allowed), np.abs(got - fd) - allowed


def _fd_allowance(
    s: np.ndarray,
    basis: np.ndarray,
    sigma: float,
    step: float,
    move: float,
    delta: float,
) -> np.ndarray:
    """Truncation and rounding bound of the central difference, per entry.

    Truncation: (g(x + h w) - g(x - h w)) / 2h - H w = (h^2 / 6) d^3 g / dt^3.
    A pair force is F(v) = -(2 eps / sigma) v / |v| + (2 eps / sigma^2) v; the
    linear part has no third derivative and |d^3 (v / |v|) / dt^3| <=
    FD_SOFTCORE_THIRD move^3 / r^3 (move = largest |dv / dt|), so particle i
    with n_i pairs inside sigma, the closest at r_min_i, is off by at most
    (h^2 / 6) K (2 eps / sigma) n_i move^3 / r_min_i^3, times max |B_a| in
    fractional units; it grows as 1 / r_min^3 at fixed h, but with h ~ r_min
    it falls as 1 / r_min like H itself. Rounding: each gradient is off by
    ``_atol_g`` (summation) plus the D-174 bound for coordinates rounded by
    delta (``_rounding_bounds``); both are divided by h (2 errors over 2h).
    """
    eps = 3.0
    count, r_min, _ = sco.cone_neighbours(s, basis, sigma)
    assert step > 0.0 and move > 0.0, "a positive step along a moving direction"
    pull = 2.0 * eps / sigma * float(_row_norms(basis).max())
    with np.errstate(divide="ignore", invalid="ignore"):
        third = np.where(count > 0, count * (move / r_min) ** 3, 0.0)
    trunc = step**2 / 6.0 * FD_SOFTCORE_THIRD * pull * third
    force, _ = _rounding_bounds(s, basis, sigma, eps, delta)
    rounding = (_atol_g(s, basis, sigma, eps) + force * _row_norms(basis).max()) / step
    return np.asarray((trunc + rounding)[:, None])


# ============================================================
# CELL LIST
# ============================================================


@st.composite
def cell_systems(draw: Any) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """(s, basis, sigma, n) in a box of density ~1 with >= 3 cells per axis."""
    d = draw(st.sampled_from((1, 2, 3)))
    n = draw(st.sampled_from({1: (20, 50), 2: (36, 64), 3: (64,)}[d]))
    basis = np.asarray(cubic_box(n, d).basis)
    if d > 1 and draw(st.booleans()):
        basis = basis.copy()
        basis[1, 0] = draw(st.floats(-0.4, 0.4)) * basis[0, 0]
    sigma = draw(st.floats(0.3, 1.25))
    assume(min(cell_grid(basis, sigma, n)) >= 3)
    s = draw(fractional_configs(n_grid=(n,), dim=d))
    return s, basis, sigma, n


def _cells(basis: np.ndarray, sigma: float, n: int, capacity: int) -> Any:
    """The cell-list energy of ``cell_systems`` with eps = 3 and ``capacity``."""
    return CellListSoftCoreEnergy(
        basis=jnp.asarray(basis),
        sigma=sigma,
        epsilon=3.0,
        grid=cell_grid(basis, sigma, n),
        capacity=capacity,
    )


def _capacity_choice(occupancy: int, below: bool, extra: int) -> int:
    """Capacity relative to the largest cell occupancy (D-181).

    ``below`` (when possible) gives occupancy - 1 - extra, at least 1: the
    overflow branch; otherwise occupancy + extra: the comparison branch.
    """
    assert occupancy >= 1 and extra >= 0, "a positive occupancy"
    if below and occupancy > 1:
        return max(1, occupancy - 1 - extra)
    return occupancy + extra


@pytest.mark.critical
@settings(max_examples=60, deadline=None)
@given(cell_systems(), st.booleans(), st.integers(0, 2))
def test_cell_list_equals_all_pairs_or_overflows(
    sys_: Any, below: bool, extra: int
) -> None:
    """With any capacity the cell list is NaN with its flag set, or equals the
    all-pairs sum. The capacity is drawn about the largest occupancy, so
    about half of the examples reach the comparison (D-181)."""
    s, basis, sigma, n = sys_
    occupancy = int(_cells(basis, sigma, n, n).max_cell_count(jnp.asarray(s)))
    capacity = _capacity_choice(occupancy, below, extra)
    cells = _cells(basis, sigma, n, capacity)
    v, g = _vg_np(cells, s)
    overflow = bool(cells.cell_overflow(jnp.asarray(s)))
    assert overflow == (capacity < occupancy)
    event("overflow" if overflow else "compared")
    if overflow:
        assert np.isnan(v) and np.all(np.isnan(g))
        return
    v_ref, g_ref = _vg_np(_energy(basis, sigma), s)
    assert v == pytest.approx(v_ref, rel=RTOL_SOFTCORE_E, abs=ATOL_SOFTCORE_E_PER_EPS)
    keep = _keep_rows(s, basis)
    np.testing.assert_allclose(
        g[keep], g_ref[keep], rtol=0, atol=_atol_g(s, basis, sigma, 3.0)
    )


@pytest.mark.high
def test_cell_list_capacity_choice_reaches_both_branches() -> None:
    """D-181: the capacity rule of the property test overflows when drawn
    below the occupancy and compares otherwise, on a fixed configuration."""
    n, d = 36, 2
    basis = np.asarray(cubic_box(n, d).basis)
    s = np.random.default_rng(3).random((n, d))
    occupancy = int(_cells(basis, 1.0, n, n).max_cell_count(jnp.asarray(s)))
    assert occupancy >= 2, "the fixed configuration needs a shared cell"
    for extra in (0, 1, 2):
        under = _cells(basis, 1.0, n, _capacity_choice(occupancy, True, extra))
        over = _cells(basis, 1.0, n, _capacity_choice(occupancy, False, extra))
        assert bool(under.cell_overflow(jnp.asarray(s)))
        assert not bool(over.cell_overflow(jnp.asarray(s)))
        v, _ = _vg_np(over, s)
        assert np.isfinite(v)
    assert _capacity_choice(1, True, 0) == 1  # a lone occupancy cannot overflow


@pytest.mark.critical
@settings(max_examples=40, deadline=None)
@given(cell_systems(), st.data())
def test_cell_list_invariant_under_integer_shifts(sys_: Any, data: Any) -> None:
    """D-166: the cell list on s + integers is the all-pairs energy of s.

    Unwrapped positions (L-BFGS iterates) equal the all-pairs sum on the same
    input; on a dyadic grid (s = m / 2^20, so s + k and its wrap are exact) the
    cell list is invariant under integer shifts and equal to the wrapped energy.
    """
    s, basis, sigma, n = sys_
    ints = np.asarray(
        data.draw(st.lists(st.integers(-4, 4), min_size=s.size, max_size=s.size))
    ).reshape(s.shape)
    cells = CellListSoftCoreEnergy(
        basis=jnp.asarray(basis),
        sigma=sigma,
        epsilon=3.0,
        grid=cell_grid(basis, sigma, n),
        capacity=n,
    )
    atol_e = ATOL_SOFTCORE_E_PER_EPS * 3.0
    v, _ = _vg_np(cells, s + ints)
    v_pairs, _ = _vg_np(_energy(basis, sigma), s + ints)
    assert v == pytest.approx(v_pairs, rel=RTOL_SOFTCORE_E, abs=atol_e)
    dyadic = np.floor(s * 2.0**20) / 2.0**20
    v_wrapped, g_wrapped = _vg_np(_energy(basis, sigma), dyadic)
    v_shift, g_shift = _vg_np(cells, dyadic + ints)
    assert v_shift == pytest.approx(v_wrapped, rel=RTOL_SOFTCORE_E, abs=atol_e)
    keep = _keep_rows(dyadic, basis)  # no pair in (0, 2^-20): keeps every row
    np.testing.assert_allclose(
        g_shift[keep], g_wrapped[keep], rtol=0, atol=_atol_g(s, basis, sigma, 3.0)
    )


@pytest.mark.high
@settings(max_examples=30, deadline=None)
@given(cell_systems())
def test_cell_list_autodiff_matches_its_gradient(sys_: Any) -> None:
    s, basis, sigma, n = sys_
    cells = CellListSoftCoreEnergy(
        basis=jnp.asarray(basis),
        sigma=sigma,
        epsilon=3.0,
        grid=cell_grid(basis, sigma, n),
        capacity=n,
    )
    _, g = _vg_np(cells, s)
    g_ad = np.asarray(
        eqx.filter_jit(lambda e, x: jax.grad(e)(x))(cells, jnp.asarray(s))
    )
    keep = _keep_rows(s, basis)
    np.testing.assert_allclose(
        g_ad[keep], g[keep], rtol=0, atol=_atol_g(s, basis, sigma, 3.0)
    )


@pytest.mark.medium
@settings(max_examples=200, deadline=None)
@given(st.integers(2, 100_000), st.sampled_from((1, 2, 3)))
@example(4000, 3)  # D-162 repro
def test_half_the_side_is_within_the_limit(n: int, d: int) -> None:
    """In every cubic box of density 1, sigma = L / 2 is accepted (D-162)."""
    basis = np.asarray(cubic_box(n, d).basis)
    _energy(basis, 0.5 * float(basis[0, 0]))
    assert min_image_limit(basis) == pytest.approx(0.5 * basis[0, 0], rel=1e-14)
