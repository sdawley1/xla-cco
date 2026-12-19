#!/usr/bin/env python3

"""
Packing analyses of soft-core ground states: minimum pair distance, packing
fraction and contact numbers.

A configuration with no pair closer than r_min is a packing of spheres of
diameter r_min at packing fraction phi = rho v_1(r_min / 2). Kim and Torquato
(J. Chem. Phys. 163, 024902 (2025), Sec. IV B) count two particles as in
contact when r < sigma + 0.001 rho^(-1/d); ``paper_contact_rtol`` converts
that gap to the relative tolerance of ``contact_numbers``. Distances are
minimum-image distances in length units (``analysis.pairs`` block helpers).

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math

# ----- numerics -----
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

# ----- project -----
from xla_cco._types import Positions, require_float64
from xla_cco.analysis.pairs import (
    _block_distances,
    _row_blocks,
    nearest_neighbor_distances,
)
from xla_cco.box import Box, wrap_fractional
from xla_cco.softcore import (
    MIN_IMAGE_RTOL,
    min_image_limit,
    packing_fraction_from_sigma,
)

# ============================================================
# CONSTANTS
# ============================================================

PAPER_CONTACT_GAP: float = 1e-3  # contact gap in units of rho^(-1/d) (Sec. IV B)

# ============================================================
# ANALYSES
# ============================================================


def min_pair_distance(s: Positions, box: Box) -> float:
    """Return the smallest distance between two distinct points of the pattern.

    The periodic point pattern holds every image of every particle, so a
    particle's own images at non-zero lattice shift count (D-164): r_min is
    the minimum over i of ``nearest_neighbor_distances``, which scans them.
    For N = 1 it is the length of the shortest lattice vector. A sphere of
    diameter above r_min overlaps another sphere or its own image.
    Separations whose square underflows return 0 (D-178): below about
    1.5e-154 where subnormals are flushed (CPU), about 2.2e-162 where they are
    kept (GPU, inexact in between).

    Same preconditions as ``nearest_neighbor_distances`` (a reasonably
    reduced cell); positions are wrapped first.

    Raises
    ------
    TypeError
        If ``s`` is not float64.
    ValueError
        If there is no particle.
    """
    require_float64(s, "s")
    if s.ndim != 2 or s.shape[0] < 1:
        raise ValueError(f"need at least one particle, got shape {s.shape}")
    out = float(jnp.min(nearest_neighbor_distances(wrap_fractional(s), box)))
    assert math.isfinite(out) and out >= 0.0, "a finite distance"
    assert s.shape[0] > 1 or out > 0.0, "N = 1: a lattice vector is non-zero"
    return out


def packing_fraction_from_distance(r_min: float, density: float, d: int) -> float:
    """Return phi = rho v_1(r_min / 2), spheres of diameter r_min.

    Raises
    ------
    ValueError
        If the distance or the density is not finite and positive.
    """
    if not (math.isfinite(r_min) and r_min > 0.0):
        raise ValueError(f"distance r_min must be finite and positive, got {r_min}")
    return packing_fraction_from_sigma(r_min, density, d)


def paper_contact_rtol(sigma: float, density: float, d: int) -> float:
    """Return rtol with sigma (1 + rtol) = sigma + 0.001 rho^(-1/d).

    Raises
    ------
    ValueError
        If sigma or the density is not finite and positive.
    """
    if not (math.isfinite(sigma) and sigma > 0.0):
        raise ValueError(f"sigma must be finite and positive, got {sigma}")
    if not (math.isfinite(density) and density > 0.0) or d < 1:
        raise ValueError(f"need a positive density and d >= 1, got {density}, {d}")
    return float(PAPER_CONTACT_GAP * density ** (-1.0 / d) / sigma)


def contact_numbers(s: Positions, box: Box, sigma: float, rtol: float) -> np.ndarray:
    """Return, per particle, the number of pattern points within sigma (1 + rtol).

    As in ``min_pair_distance``, the points are those of the periodic point
    pattern other than the particle itself, own images at non-zero shift
    included (D-164). The cutoff must not exceed ``min_image_limit(box.basis)``
    (times 1 + ``MIN_IMAGE_RTOL``), half the smallest perpendicular width
    w_min; every non-zero lattice vector is at least w_min long, so no own
    image is ever within the cutoff, and every other particle within it is
    seen once, at its nearest image. Inside the rounding slack above the
    limit, a particle exactly half a width away has two images at the same
    distance below the cutoff; it is counted once (D-175).

    Parameters
    ----------
    s : Positions
        Fractional positions (n, d), float64.
    box : Box
        Periodic cell.
    sigma : float
        Contact distance (sphere diameter).
    rtol : float
        Relative tolerance >= 0 (``paper_contact_rtol`` for the paper's).

    Returns
    -------
    np.ndarray
        int64 counts, shape (n,).

    Raises
    ------
    TypeError
        If ``s`` is not float64.
    ValueError
        If sigma <= 0, rtol < 0, or the cutoff exceeds the minimum-image limit.
    """
    require_float64(s, "s")
    assert s.ndim == 2 and s.shape[1] == box.dim, "s must have shape (n, d)"
    if not (math.isfinite(sigma) and sigma > 0.0):
        raise ValueError(f"sigma must be finite and positive, got {sigma}")
    if not (math.isfinite(rtol) and rtol >= 0.0):
        raise ValueError(f"rtol must be finite and >= 0, got {rtol}")
    cutoff = sigma * (1.0 + rtol)
    limit = min_image_limit(np.asarray(box.basis))
    if cutoff > limit * (1.0 + MIN_IMAGE_RTOL):
        raise ValueError(
            f"contact cutoff {cutoff!r} exceeds the minimum-image limit {limit!r}"
        )
    counts = _contacts_jit(wrap_fractional(s), box.basis, jnp.asarray(cutoff))
    out = np.asarray(counts).astype(np.int64)
    assert out.shape == (s.shape[0],) and np.all(out >= 0), "one count per particle"
    return out


# ============================================================
# HELPERS
# ============================================================


@jax.jit
def _contacts_jit(s: Array, basis: Array, cutoff: Array) -> Array:
    """Contacts per particle, scanning row blocks with ``lax.map``."""
    n = s.shape[0]
    out = jax.lax.map(
        lambda rows: jnp.sum(_block_distances(s, basis, rows) < cutoff, axis=1),
        _row_blocks(n),
    )
    return jnp.asarray(out).reshape(-1)[:n]
