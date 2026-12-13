#!/usr/bin/env python3

"""
Stealthy pair potentials in Fourier space (host-side, NumPy).

v~(k) = v_0 f(k / K) Theta(K - k) with one of the profiles f of Torquato,
Zhang and Stillinger, Phys. Rev. X 5, 021020 (2015) (equation numbers of
arXiv:1503.06436v2):

- "step":    f(x) = 1, the power law with m = 0;
- "power":   f(x) = (1 - x)^m with m a whole number, Eq. (15);
- "overlap": f(x) = alpha(k; K / 2), the volume common to two d-dimensional
  spheres of radius K / 2 whose centres are k apart, in units of the volume
  of one sphere, Eqs. (20)-(26). In d = 1 it is the power law with m = 1.

Every profile is 1 at x = 0, so v~(0) = v_0 for all of them, and positive on
0 <= x < 1, so all of them have the ground states of the step function
(S(k) = 0 for 0 < |k| < K). The energy of the package is
Phi = (1 / V) sum_k w_k |rho_k|^2 over the half-space k-set in units of v_0,
and ``with_potential`` sets w_k = f(|k| / K).

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import dataclasses
import math
from typing import Tuple

# ----- numerics -----
import numpy as np

# ----- project -----
from xla_cco.kvectors import KSet

# ============================================================
# CONSTANTS
# ============================================================

POTENTIALS: Tuple[str, ...] = ("step", "overlap", "power")
QUAD_NODES: int = 96  # Gauss-Legendre nodes of the overlap integral

# ============================================================
# PROFILES
# ============================================================


def _scaled_wavenumber(x: np.ndarray) -> np.ndarray:
    """Return x = k / K as float64; raise ``ValueError`` unless finite, >= 0."""
    out = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(out)) or np.any(out < 0.0):
        raise ValueError("k / K must be finite and non-negative")
    return out


def power_profile(x: np.ndarray, m: int) -> np.ndarray:
    """Return (1 - x)^m for x < 1 and 0 beyond (m = 0: the step function).

    Raises
    ------
    ValueError
        If ``m`` is not a whole number or ``x`` is negative or not finite.
    """
    x = _scaled_wavenumber(x)
    if isinstance(m, bool) or not isinstance(m, (int, np.integer)) or m < 0:
        raise ValueError(f"the exponent m must be a whole number, got {m!r}")
    inside = x < 1.0
    out: np.ndarray = np.where(inside, (1.0 - np.where(inside, x, 0.0)) ** int(m), 0.0)
    return out


def overlap_integral(x: np.ndarray, d: int) -> np.ndarray:
    """Return alpha(k; K / 2) from its integral, in any dimension.

    alpha = c(d) int_0^{arccos(x)} sin^d(t) dt with c(d) = 2 Gamma(1 + d / 2)
    / (sqrt(pi) Gamma((d + 1) / 2)), by Gauss-Legendre quadrature with
    ``QUAD_NODES`` nodes; 0 for x >= 1.

    Raises
    ------
    ValueError
        If ``d`` < 1 or ``x`` is negative or not finite.
    """
    x = _scaled_wavenumber(x)
    if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or d < 1:
        raise ValueError(f"the dimension must be a positive integer, got {d!r}")
    nodes, weights = np.polynomial.legendre.leggauss(QUAD_NODES)
    upper = np.arccos(np.clip(x, 0.0, 1.0))
    theta = 0.5 * upper[..., None] * (nodes + 1.0)
    integral = 0.5 * upper * np.sum(weights * np.sin(theta) ** int(d), axis=-1)
    c_d = (
        2.0
        * math.gamma(1.0 + 0.5 * d)
        / (math.sqrt(math.pi) * math.gamma(0.5 * (d + 1)))
    )
    out: np.ndarray = np.where(x < 1.0, c_d * integral, 0.0)
    return out


def overlap_profile(x: np.ndarray, d: int) -> np.ndarray:
    """Return alpha(k; K / 2) at x = k / K: closed forms in d = 1 to 4.

    With r / (2 R) = k / K = x (Eqs. (22)-(25)): d = 1: 1 - x; d = 2:
    (2 / pi) [arccos(x) - x sqrt(1 - x^2)]; d = 3: 1 - 3 x / 2 + x^3 / 2;
    d = 4: (2 / pi) [arccos(x) - (5 x / 3 - 2 x^3 / 3) sqrt(1 - x^2)]. Higher
    dimensions use ``overlap_integral``. 0 for x >= 1.

    Raises
    ------
    ValueError
        If ``d`` < 1 or ``x`` is negative or not finite.
    """
    x = _scaled_wavenumber(x)
    if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or d < 1:
        raise ValueError(f"the dimension must be a positive integer, got {d!r}")
    if d > 4:
        return overlap_integral(x, d)
    y = np.clip(x, 0.0, 1.0)
    root = np.sqrt(1.0 - y * y)
    if d == 1:
        alpha = 1.0 - y
    elif d == 2:
        alpha = (2.0 / math.pi) * (np.arccos(y) - y * root)
    elif d == 3:
        alpha = 0.5 * (1.0 - y) ** 2 * (y + 2.0)  # 1 - 3 y / 2 + y^3 / 2, stable at 1
    else:
        alpha = (2.0 / math.pi) * (
            np.arccos(y) - (5.0 * y / 3.0 - 2.0 * y**3 / 3.0) * root
        )
    out: np.ndarray = np.where(x < 1.0, alpha, 0.0)
    return out


def potential_profile(kind: str, x: np.ndarray, d: int, m: int = 2) -> np.ndarray:
    """Return f(k / K) = v~(k) / v_0 of the potential ``kind``.

    Parameters
    ----------
    kind : str
        One of ``POTENTIALS``.
    x : np.ndarray
        k / K, finite and non-negative; the profile is 0 for x >= 1.
    d : int
        Space dimension (used by "overlap").
    m : int
        Exponent of "power" (ignored otherwise).

    Raises
    ------
    ValueError
        If ``kind`` is unknown, or the arguments of its profile are invalid.
    """
    if kind not in POTENTIALS:
        raise ValueError(f"potential must be one of {POTENTIALS}, got {kind!r}")
    if kind == "overlap":
        return overlap_profile(x, d)
    return power_profile(x, 0 if kind == "step" else m)


# ============================================================
# K-SET
# ============================================================


def with_potential(kset: KSet, kind: str, m: int = 2) -> KSet:
    """Return ``kset`` with the weights w_k = f(|k| / K), K = ``kset.k_outer``.

    Raises
    ------
    ValueError
        If ``kind`` is unknown, the k-set has an inner cutoff (the profiles
        are those of the whole ball |k| < K), or a weight is not in (0, 1]
        (a wavevector so close to K that its weight underflows would drop
        out of the constraints without notice).
    """
    if kset.k_inner != 0.0:
        raise ValueError(f"need the ball 0 < |k| < K, got k_inner = {kset.k_inner}")
    d = int(kset.n.shape[1])
    x = np.sqrt(np.asarray(kset.k_sq, dtype=np.float64)) / float(kset.k_outer)
    weights = potential_profile(kind, x, d, m)
    if weights.shape != kset.weights.shape:
        raise ValueError("one weight per wavevector")
    if np.any(weights <= 0.0) or np.any(weights > 1.0):
        raise ValueError(f"weights of {kind!r} must lie in (0, 1]")
    return dataclasses.replace(kset, weights=weights)
