#!/usr/bin/env python3

"""
Property tests of the stealthy pair potentials in Fourier space: bounds,
monotonicity and special cases of the profiles, their agreement with the
regularized incomplete beta function, and the weights and energy of random
k-sets.

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from typing import Any

# ----- numerics -----
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st
from scipy.special import betainc

# ----- project -----
import oracle
from strategies import boxes, fractional_configs
from tolerances import RTOL_KERNEL_E
from xla_cco.box import Box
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
# STRATEGIES
# ============================================================

inside = st.floats(0.0, 1.0, exclude_max=True)
dimensions = st.integers(1, 8)
exponents = st.integers(0, 8)

# ============================================================
# PROFILES
# ============================================================


@pytest.mark.critical
@settings(max_examples=200, deadline=None)
@given(inside, dimensions)
@example(0.0, 1)
@example(0.5, 4)
@example(0.999999, 3)
def test_overlap_profile_is_the_incomplete_beta_function(x: float, d: int) -> None:
    """alpha(k; K / 2) = I_{1 - x^2}((d + 1) / 2, 1 / 2), an independent form
    of the volume common to two spheres (below x = 1 / 2 in the mirrored form
    1 - I_{x^2}(1 / 2, (d + 1) / 2), which keeps its digits as x -> 0)."""
    got = float(overlap_profile(np.array([x]), d)[0])
    a = 0.5 * (d + 1)
    if x < 0.5:
        want = 1.0 - float(betainc(0.5, a, x * x))
    else:
        want = float(betainc(a, 0.5, 1.0 - x * x))
    assert got == pytest.approx(want, rel=1e-10, abs=1e-15)
    assert float(overlap_integral(np.array([x]), d)[0]) == pytest.approx(
        want, rel=1e-10, abs=1e-15
    )


@pytest.mark.critical
@settings(max_examples=200, deadline=None)
@given(st.sampled_from(POTENTIALS), inside, inside, dimensions, exponents)
def test_profiles_are_bounded_and_do_not_increase(
    kind: str, x1: float, x2: float, d: int, m: int
) -> None:
    """1 at k = 0, in (0, 1] inside K, 0 from K on, and non-increasing."""
    lo, hi = min(x1, x2), max(x1, x2)
    f = potential_profile(kind, np.array([0.0, lo, hi, 1.0, 1.0 + hi]), d, m)
    assert f[0] == pytest.approx(1.0, abs=1e-13) and f[3] == 0.0 and f[4] == 0.0
    assert 0.0 <= f[2] <= f[1] <= f[0] <= 1.0
    if kind != "overlap" or d <= 4:
        assert f[0] == 1.0, "closed forms: v~(0) = v_0 to the last digit"
    assume(hi < 1.0 - 1e-6)
    assert f[2] > 0.0, "positive inside K: the constraint is kept"


@pytest.mark.high
@settings(max_examples=100, deadline=None)
@given(st.lists(inside, min_size=1, max_size=8))
def test_overlap_in_one_dimension_is_the_linear_power_law(xs: Any) -> None:
    """The remark below Eq. (26): d = 1 overlap equals the power law m = 1."""
    x = np.array(xs)
    np.testing.assert_allclose(
        overlap_profile(x, 1), power_profile(x, 1), rtol=1e-15, atol=0.0
    )


@pytest.mark.high
@settings(max_examples=100, deadline=None)
@given(inside, exponents, exponents)
def test_power_profile_exponents_multiply(x: float, m1: int, m2: int) -> None:
    a, b = power_profile(np.array([x]), m1)[0], power_profile(np.array([x]), m2)[0]
    assert power_profile(np.array([x]), m1 + m2)[0] == pytest.approx(a * b, rel=1e-12)
    assert power_profile(np.array([x]), 0)[0] == 1.0


@pytest.mark.high
@settings(max_examples=100, deadline=None)
@given(inside, st.integers(1, 7))
def test_overlap_profile_falls_with_the_dimension(x: float, d: int) -> None:
    """Spheres of higher dimension share less of their volume at equal k / K."""
    lower = float(overlap_profile(np.array([x]), d)[0])
    upper = float(overlap_profile(np.array([x]), d + 1)[0])
    assert upper <= lower + 1e-14


# ============================================================
# K-SET AND ENERGY
# ============================================================


@pytest.mark.critical
@settings(max_examples=40, deadline=None)
@given(st.data(), st.sampled_from(POTENTIALS), st.integers(0, 4))
def test_weighted_energy_matches_the_oracle(data: Any, kind: str, m: int) -> None:
    """Random cell and configuration: the weights are the profile at |k| / K
    and the energy is the oracle's (1 / V) sum_k w_k |rho_k|^2."""
    basis = data.draw(boxes())
    d = int(basis.shape[0])
    volume = abs(float(np.linalg.det(basis)))
    k_cut = data.draw(st.floats(1.5, 3.5)) * 2.0 * np.pi / volume ** (1.0 / d)
    plain = enumerate_kvectors(basis, 0.0, k_cut)
    assume(1 <= plain.n.shape[0] <= 400)
    assume(np.sqrt(plain.k_sq.max()) / k_cut < 1.0 - 1e-9)
    kset = with_potential(plain, kind, m)
    x = np.sqrt(plain.k_sq) / k_cut
    np.testing.assert_allclose(kset.weights, potential_profile(kind, x, d, m), rtol=0)
    assert np.all(kset.weights > 0.0) and np.all(kset.weights <= 1.0)
    np.testing.assert_array_equal(kset.n, plain.n)
    s = data.draw(fractional_configs(n_grid=(6,), dim=d))
    energy = make_stealthy_energy(Box(basis=jnp.asarray(basis)), kset)
    want = oracle.energy(s, kset.n, kset.weights, volume)
    assert float(energy(jnp.asarray(s))) == pytest.approx(
        want, rel=RTOL_KERNEL_E, abs=1e-300
    )
    full = oracle.energy(s, plain.n, plain.weights, volume)
    assert want <= full * (1.0 + 1e-12), "v~(k) <= v_0: no more than the step"
