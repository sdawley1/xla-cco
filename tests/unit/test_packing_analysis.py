#!/usr/bin/env python3

"""
Tests of the packing analyses (``xla_cco.analysis.packing``): minimum pair
distance, packing fraction and contact numbers of the integer, square,
triangular and fcc lattices (contact numbers 2, 4, 6 and 12), agreement with
the image-enumeration oracle on random configurations, and error contracts.

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
from typing import Any, Tuple

# ----- numerics -----
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

# ----- project -----
import softcore_oracle as sco
from strategies import fractional_configs
from tolerances import R_SOFTCORE_COINCIDENT
from xla_cco.analysis.packing import (
    PAPER_CONTACT_GAP,
    contact_numbers,
    min_pair_distance,
    packing_fraction_from_distance,
    paper_contact_rtol,
)
from xla_cco.box import Box, cubic_box
from xla_cco.softcore import min_image_limit

# ============================================================
# LATTICES
# ============================================================


def _integer(n: int) -> Tuple[np.ndarray, Box]:
    return (np.arange(n) / n)[:, None], cubic_box(n, 1)


def _square(m: int) -> Tuple[np.ndarray, Box]:
    g = np.arange(m) / m
    s = np.stack(np.meshgrid(g, g, indexing="ij"), axis=-1).reshape(-1, 2)
    return s, cubic_box(m * m, 2)


def _triangular(m: int) -> Tuple[np.ndarray, Box]:
    """m rows of m points, unit spacing, in a rectangular m x m sqrt(3)/2 cell."""
    assert m % 2 == 0, "an even number of rows closes the lattice"
    i, j = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    s = np.stack([(i + 0.5 * (j % 2)) / m, j / m], axis=-1).reshape(-1, 2)
    basis = np.diag([float(m), m * math.sqrt(3.0) / 2.0])
    return s, Box(basis=jnp.asarray(basis))


def _fcc(m: int) -> Tuple[np.ndarray, Box]:
    """m^3 conventional cells of side 2 (nearest neighbours at sqrt(2))."""
    motif = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2.0
    cells = np.stack(
        np.meshgrid(*([np.arange(m)] * 3), indexing="ij"), axis=-1
    ).reshape(-1, 3)
    s = ((cells[:, None, :] + motif[None]) / m).reshape(-1, 3)
    return s, Box(basis=jnp.asarray(2.0 * m * np.eye(3)))


LATTICES = [
    ("integer", _integer(8), 1.0, 1.0, 2),
    ("square", _square(6), 1.0, math.pi / 4.0, 4),
    ("triangular", _triangular(6), 1.0, math.pi / (2.0 * math.sqrt(3.0)), 6),
    ("fcc", _fcc(2), math.sqrt(2.0), math.pi / (3.0 * math.sqrt(2.0)), 12),
]

# ============================================================
# TESTS
# ============================================================


@pytest.mark.critical
@pytest.mark.parametrize(("name", "lattice", "r_min", "phi", "z"), LATTICES)
def test_lattices(name: str, lattice: Any, r_min: float, phi: float, z: int) -> None:
    """Known minimum distance, packing fraction and contact number."""
    s, box = lattice
    n, d = s.shape
    density = n / float(box.volume)
    got = min_pair_distance(jnp.asarray(s), box)
    assert got == pytest.approx(r_min, rel=1e-12), name
    assert packing_fraction_from_distance(got, density, d) == pytest.approx(
        phi, rel=1e-12
    )
    rtol = paper_contact_rtol(r_min, density, d)
    counts = contact_numbers(jnp.asarray(s), box, r_min, rtol)
    assert counts.dtype == np.int64 and counts.shape == (n,)
    assert np.all(counts == z), (name, np.unique(counts))
    # a cutoff just below the neighbour distance sees no contacts
    assert np.all(contact_numbers(jnp.asarray(s), box, 0.999 * r_min, 0.0) == 0)


@pytest.mark.critical
def test_paper_contact_criterion() -> None:
    """Kim and Torquato: contact when r < sigma + 0.001 rho^(-1/d)."""
    assert PAPER_CONTACT_GAP == 1e-3
    assert paper_contact_rtol(2.0, 1.0, 2) == pytest.approx(5e-4)
    assert paper_contact_rtol(1.0, 8.0, 3) == pytest.approx(5e-4)
    # two particles 1 + 0.0009 apart touch at sigma = 1, density 1; 1.0011 do not
    box = cubic_box(10, 1)
    for gap, touching in ((0.0009, 1), (0.0011, 0)):
        s = jnp.asarray(
            [[0.0], [(1.0 + gap) / 10.0]] + [[0.3 + 0.08 * k] for k in range(8)]
        )
        counts = contact_numbers(s, box, 1.0, paper_contact_rtol(1.0, 1.0, 1))
        assert int(counts[0]) == touching


def _assert_min_distance(got: float, s: np.ndarray, basis: np.ndarray) -> None:
    """r_min against the oracle (D-178): relative above the underflow band.

    Below R_SOFTCORE_COINCIDENT the squared distance may underflow (to 0 where
    subnormals are flushed, inexact where kept), so there the check is
    absolute; above it, relative with no absolute part.
    """
    want = sco.min_pair_distance(s, basis)
    if want < R_SOFTCORE_COINCIDENT:
        assert 0.0 <= got < R_SOFTCORE_COINCIDENT, (got, want)
        return
    assert got == pytest.approx(want, rel=1e-12, abs=0.0)


@pytest.mark.high
def test_regression_D178_small_distances_are_compared_relatively() -> None:
    """1e-14 and 1e-150 are exact distances; 1e-160 may underflow to 0."""
    basis = np.array([[2.0]])
    box = Box(basis=jnp.asarray(basis))
    for r in (1e-14, 1e-150, 1e-160, 0.3):
        s = np.array([[0.0], [r]])
        _assert_min_distance(min_pair_distance(jnp.asarray(s), box), s, basis)
    s = np.array([[0.0], [1e-14]])
    assert min_pair_distance(jnp.asarray(s), box) == pytest.approx(2e-14, rel=1e-12)


@pytest.mark.high
@pytest.mark.parametrize(
    ("basis", "s"),
    [
        (np.array([[2.0]]), np.array([[0.0], [0.5]])),
        (np.array([[1.5748635298182325]]), np.array([[0.0], [0.5]])),
        (2.0 * np.eye(2), np.array([[0.0, 0.0], [0.5, 0.0]])),
    ],
)
def test_equidistant_images_at_the_limit_count_once(
    basis: np.ndarray, s: np.ndarray
) -> None:
    """D-175: a pair exactly half a cell apart, cutoff inside the rounding
    slack above w_min / 2: the minimum image is counted once (both images
    are at the same distance; the oracle, enumerating images, counts 2)."""
    box = Box(basis=jnp.asarray(basis))
    limit = min_image_limit(basis)
    half = 0.5 * float(basis[0, 0])
    for sigma, rtol in ((limit, 1e-13), (half, 1e-13)):  # cutoff just above L / 2
        got = contact_numbers(jnp.asarray(s), box, sigma, rtol)
        np.testing.assert_array_equal(got, [1, 1])
        assert np.all(sco.contact_numbers(s, basis, sigma * (1.0 + rtol)) == 2)
    # at exactly r = cutoff there is no contact (r < cutoff)
    np.testing.assert_array_equal(
        contact_numbers(jnp.asarray(s), box, half, 0.0), [0, 0]
    )


@pytest.mark.high
@settings(max_examples=50, deadline=None)
@given(
    st.sampled_from((1, 2, 3)),
    st.data(),
    st.floats(0.05, 1.0 - 1e-9),  # D-175: cutoff below the slack at the limit
    st.floats(0.0, 0.2),
)
def test_matches_oracle(d: int, data: Any, frac: float, rtol: float) -> None:
    """min_pair_distance and contact_numbers against image enumeration.

    The cutoff stays at most (1 - 1e-9) of the limit: inside the rounding
    slack above it, an equidistant image pair is counted once by the package
    and twice by the oracle (D-175, pinned by a fixed test).
    """
    diag = data.draw(hnp.arrays(np.float64, d, elements=st.floats(1.0, 3.0)))
    basis = np.diag(diag)
    if d > 1:
        basis[1, 0] = data.draw(st.floats(-0.2, 0.2)) * diag[0]
    s = data.draw(fractional_configs(n_grid=(1, 2, 7, 16), dim=d))
    box = Box(basis=jnp.asarray(basis))
    _assert_min_distance(min_pair_distance(jnp.asarray(s), box), s, basis)
    sigma = frac * min_image_limit(basis) / (1.0 + rtol)
    got = contact_numbers(jnp.asarray(s), box, sigma, rtol)
    np.testing.assert_array_equal(
        got, sco.contact_numbers(s, basis, sigma * (1 + rtol))
    )


@pytest.mark.high
def test_regression_D164_own_images_are_distinct_points() -> None:
    """D-164: a particle's own periodic images count as distinct points.

    In diag(1, 3) with s = [[0, 0.5], [0, 0]] the other particle is 1.5 away
    but each particle's own image is 1.0 away along the short side.
    """
    basis = np.diag([1.0, 3.0])
    s = np.array([[0.0, 0.5], [0.0, 0.0]])
    box = Box(basis=jnp.asarray(basis))
    assert min_pair_distance(jnp.asarray(s), box) == pytest.approx(1.0, rel=1e-15)
    assert sco.min_pair_distance(s, basis) == pytest.approx(1.0, rel=1e-15)


@pytest.mark.high
@pytest.mark.parametrize(
    ("basis", "shortest"),
    [
        (np.array([[2.5]]), 2.5),
        (np.diag([1.0, 3.0]), 1.0),
        # shortest lattice vector a2 - a1 = (-0.4, 0.9) is not a basis row
        (np.array([[1.0, 0.0], [0.6, 0.9]]), math.sqrt(0.97)),
        (np.diag([2.0, 1.5, 3.0]), 1.5),
    ],
)
def test_one_particle_sees_the_shortest_lattice_vector(
    basis: np.ndarray, shortest: float
) -> None:
    """N = 1: r_min is the shortest lattice vector; no contact within the limit."""
    d = basis.shape[0]
    s = np.full((1, d), 0.3)
    box = Box(basis=jnp.asarray(basis))
    assert min_pair_distance(jnp.asarray(s), box) == pytest.approx(shortest)
    assert sco.min_pair_distance(s, basis) == pytest.approx(shortest)
    limit = min_image_limit(basis)
    assert np.all(contact_numbers(jnp.asarray(s), box, limit, 0.0) == 0)
    assert np.all(sco.contact_numbers(s, basis, limit) == 0)


@pytest.mark.high
def test_contacts_never_reach_own_images() -> None:
    """Own images are at >= the smallest width w_min > the largest cutoff.

    contact_numbers counts the points of the pattern within the cutoff, own
    images included in principle; since the cutoff is at most w_min / 2, it
    agrees with the oracle that enumerates own images, even at the limit.
    """
    basis = np.array([[1.0, 0.0], [0.4, 2.0]])
    s = np.array([[0.1, 0.1], [0.55, 0.1], [0.1, 0.55]])
    box = Box(basis=jnp.asarray(basis))
    limit = min_image_limit(basis)
    got = contact_numbers(jnp.asarray(s), box, limit, 0.0)
    np.testing.assert_array_equal(got, sco.contact_numbers(s, basis, limit))
    assert sco.min_pair_distance(s[:1], basis) >= 2.0 * limit


@pytest.mark.high
@settings(max_examples=100, deadline=None)
@given(st.floats(1e-3, 10.0), st.floats(0.1, 10.0), st.sampled_from((1, 2, 3)))
def test_packing_fraction_scales_as_r_to_the_d(r: float, rho: float, d: int) -> None:
    phi = packing_fraction_from_distance(r, rho, d)
    assert phi > 0.0
    assert packing_fraction_from_distance(2.0 * r, rho, d) == pytest.approx(
        2**d * phi, rel=1e-13
    )


@pytest.mark.medium
def test_error_contracts() -> None:
    s, box = _square(4)
    with pytest.raises(ValueError, match="minimum-image"):
        contact_numbers(jnp.asarray(s), box, 2.0, 0.01)  # limit is 2
    with pytest.raises(ValueError, match="sigma"):
        contact_numbers(jnp.asarray(s), box, 0.0, 0.01)
    with pytest.raises(ValueError, match="rtol"):
        contact_numbers(jnp.asarray(s), box, 1.0, -0.1)
    with pytest.raises(ValueError, match="at least one particle"):
        min_pair_distance(jnp.zeros((0, 2)), box)
    with pytest.raises(TypeError):
        min_pair_distance(jnp.asarray(s, dtype=jnp.float32), box)
    with pytest.raises(TypeError):
        contact_numbers(jnp.asarray(s, dtype=jnp.float32), box, 1.0, 0.0)
    with pytest.raises(ValueError, match="distance"):
        packing_fraction_from_distance(-1.0, 1.0, 2)
    with pytest.raises(ValueError, match="sigma"):
        paper_contact_rtol(0.0, 1.0, 2)
