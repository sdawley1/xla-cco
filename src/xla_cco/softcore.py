#!/usr/bin/env python3

"""
Soft-core repulsion of Kim and Torquato for stealthy ground-state packings.

Kim and Torquato, J. Chem. Phys. 163, 024902 (2025), Eqs. (17)-(18), add a
short-range pair repulsion to the collective-coordinate energy:

    Phi(r^N) = (rho/2) sum_{k != 0} v~(k) S(k) + sum_{i<j} u(r_ij),
    v~(k) = v_0 Theta(K - |k|),   u(r) = eps_0 (1 - r/sigma)^2 Theta(sigma - r),

with v_0 = 1 and eps_0 = 100 v_0 in the paper. Both sums are non-negative, so
Phi = 0 means a stealthy configuration with no pair closer than sigma: a
packing of spheres of diameter sigma at packing fraction phi = rho v_1(sigma/2).

Stealthy term. With S(k) = |rho_k|^2 / N, rho = N / V and the +-k terms equal,
(rho/2) sum_{k != 0} v~(k) S(k) = (1/(2V)) sum_{k != 0} v~(k) |rho_k|^2
= (1/V) sum over one of each +-k pair of v~(k) |rho_k|^2, which is exactly
``StealthyEnergy`` (Phi = (1/V) sum_k w_k |rho_k|^2 over the half-space k-set)
with w_k = v~(k) / v_0 and v_0 = 1: the energy unit of the package is v_0 and
no factor separates the two. Any weights (``potentials.with_potential``)
combine with the soft core in ``make_soft_core_stealthy_energy``.

Soft core. Distances are minimum-image distances in the cell ``basis`` (rows
are lattice vectors), from fractional differences ds - round(ds). This is the
nearest image of every pair closer than half the smallest perpendicular width
w_min of the cell, and no pair has two images (nor a particle an image of
itself) within such a distance, so the sum is exact for sigma <= w_min / 2
(``min_image_limit``); larger sigma raises ``ValueError``. Coincident
particles (r = 0) contribute eps_0 and no gradient (double ``where``: no NaN).

Two pair searches give the same numbers: ``SoftCoreEnergy`` sums all pairs
in row blocks (O(N^2), like the stealthy term's O(M N)), and
``CellListSoftCoreEnergy`` bins particles into a static grid of fractional
cells at least sigma wide with a fixed capacity per cell and scans the 3^d
neighbouring cells (O(N)). An overfull cell never drops a pair: the value and
gradient are NaN, and ``cell_overflow`` reports it. ``SumEnergy`` adds terms.

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import itertools
import math
from typing import Callable, Optional, Tuple, Union

# ----- numerics -----
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import ArrayLike, Bool, Float, Int

# ----- project -----
from xla_cco._types import Positions, require_float64
from xla_cco.box import Box
from xla_cco.energy import AbstractEnergy, make_stealthy_energy
from xla_cco.kvectors import KSet, unit_ball_volume

# ============================================================
# CONSTANTS
# ============================================================

DEFAULT_EPSILON: float = 100.0  # eps_0 = 100 v_0 (Kim and Torquato 2025)
PAIR_METHODS: Tuple[str, ...] = ("auto", "pairs", "cells")
MIN_CELLS: int = 3  # per axis, so that the 3^d neighbouring cells are distinct
ROW_BLOCK: int = 256  # rows per block of the all-pairs sum (factory, large N)
UNBLOCKED_MAX: int = 1024  # factory: one block of all rows up to this N
CELL_ROW_BLOCK: int = 4096  # particles per block of the cell-list sum
# Smallest N at which method="auto" picks the cell list (when >= 3 cells fit
# along every axis). Provisional, CPU only: on 4 login-node cores (12/2026)
# the cell list was faster from N = 256 (d = 1, 2) and N = 512 (d = 3), for
# one configuration and for vmapped batches of 16 (benchmarks/RESULTS.md);
# not measured on a GPU. benchmarks/bench_softcore.py (N from 128) measures
# it on CPU and GPU (D-169).
CELL_CROSSOVER_N: int = 512
# Relative slack of the minimum-image check: the computed widths 1 / |g_a| can
# be an ulp below the exact ones (cubic_box(4000, 3), D-162); a pair that the
# slack lets in lies within 1e-12 sigma of r = sigma, where u ~ 1e-24 eps_0.
MIN_IMAGE_RTOL: float = 1e-12
CAPACITY_SIGMAS: float = 6.0  # default capacity: mean + 6 sqrt(mean) + slack
CAPACITY_SLACK: int = 6

RowFn = Callable[[Array, Array], Tuple[Array, ...]]

# ============================================================
# PAIR FUNCTION AND CONVERSIONS
# ============================================================


def _is_concrete(*xs: object) -> bool:
    """True unless one of ``xs`` is a JAX tracer (checks then run at trace time)."""
    return not any(isinstance(x, jax.core.Tracer) for x in xs)


def _check_positive(value: float, name: str) -> float:
    """Return ``value`` as float; raise ValueError unless finite and > 0."""
    out = float(value)
    if not (math.isfinite(out) and out > 0.0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return out


def soft_core_pair(r: ArrayLike, sigma: ArrayLike, epsilon: ArrayLike) -> Array:
    """Return u(r) = epsilon (1 - r / sigma)^2 for r < sigma and 0 beyond.

    u and du/dr are continuous at r = sigma (both vanish), so the energy is
    C^1; d^2u/dr^2 jumps from 2 epsilon / sigma^2 to 0 there.

    Raises
    ------
    ValueError
        If concrete ``sigma`` or ``epsilon`` is not finite and positive, or a
        concrete ``r`` is negative.
    """
    if _is_concrete(sigma, epsilon, r):
        _check_positive(float(np.asarray(sigma)), "sigma")
        _check_positive(float(np.asarray(epsilon)), "epsilon")
        if np.any(np.asarray(r) < 0.0):
            raise ValueError("distances r must be >= 0")
    dist = jnp.asarray(r, dtype=jnp.float64)
    # explicit mask: XLA may fold r / sigma into r * (1 / sigma), which is
    # 1 - 2^-53 at r = sigma for some sigma (D-161)
    inside = dist < sigma
    x = jnp.where(inside, dist / sigma, 1.0)
    out: Array = jnp.where(inside, epsilon * (1.0 - x) ** 2, 0.0)
    return out


def packing_fraction_from_sigma(sigma: float, density: float, d: int) -> float:
    """Return phi = rho v_1(sigma / 2), the packing fraction of diameter sigma.

    Raises
    ------
    ValueError
        If sigma or the density is not finite and positive, or d < 1.
    """
    sig = _check_positive(sigma, "sigma")
    rho = _check_positive(density, "density")
    if isinstance(d, bool) or int(d) != d or d < 1:
        raise ValueError(f"dimension d must be an integer >= 1, got {d!r}")
    out = rho * unit_ball_volume(int(d)) * (0.5 * sig) ** int(d)
    assert out > 0.0 and math.isfinite(out), "phi must be positive"
    return float(out)


def sigma_from_packing_fraction(phi: float, density: float, d: int) -> float:
    """Return sigma = 2 (phi / (rho v_1(1)))^(1/d), the inverse of phi(sigma).

    Raises
    ------
    ValueError
        If phi or the density is not finite and positive, or d < 1.
    """
    frac = _check_positive(phi, "phi")
    rho = _check_positive(density, "density")
    if isinstance(d, bool) or int(d) != d or d < 1:
        raise ValueError(f"dimension d must be an integer >= 1, got {d!r}")
    out = 2.0 * (frac / (rho * unit_ball_volume(int(d)))) ** (1.0 / int(d))
    assert out > 0.0 and math.isfinite(out), "sigma must be positive"
    return float(out)


# ============================================================
# CELL GEOMETRY
# ============================================================


def perpendicular_widths(basis: ArrayLike) -> np.ndarray:
    """Return the widths 1 / |g_a| of the cell between its opposite faces.

    g_a are the rows of inv(B)^T (g_a . a_b = delta_ab); a vector v has the
    fractional component v . g_a along axis a, so |v| < w_a implies
    |v . g_a| < 1.

    Raises
    ------
    ValueError
        If the basis is not a finite, square, non-singular matrix.
    """
    b = np.asarray(basis, dtype=np.float64)
    if b.ndim != 2 or b.shape[0] != b.shape[1] or b.shape[0] < 1:
        raise ValueError(f"basis must be square (d, d), got shape {b.shape}")
    if not np.all(np.isfinite(b)) or not abs(np.linalg.det(b)) > 0.0:
        raise ValueError("basis must be finite with a non-zero determinant")
    out: np.ndarray = 1.0 / np.linalg.norm(np.linalg.inv(b).T, axis=1)
    assert out.shape == (b.shape[0],) and np.all(out > 0.0), "positive widths"
    return out


def min_image_limit(basis: ArrayLike) -> float:
    """Return w_min / 2, the largest sigma for which minimum image is exact.

    Energies accept sigma up to this value times 1 + ``MIN_IMAGE_RTOL``.
    """
    widths = perpendicular_widths(basis)
    return float(0.5 * widths.min())


def cell_grid(basis: ArrayLike, sigma: float, n_particles: int) -> Tuple[int, ...]:
    """Return cells per axis: fractional cells at least max(sigma, a) wide.

    a = (V / N)^(1/d) keeps about one particle per cell when sigma is small.
    Two particles closer than sigma then lie in the same or adjacent cells
    along every axis (|ds_a| < sigma / w_a <= 1 / grid_a).
    """
    widths = perpendicular_widths(basis)
    sig = _check_positive(sigma, "sigma")
    assert n_particles >= 1, "n_particles must be >= 1"
    b = np.asarray(basis, dtype=np.float64)
    d = b.shape[0]
    spacing = (abs(float(np.linalg.det(b))) / n_particles) ** (1.0 / d)
    width = max(sig, spacing)
    grid = []
    for w in widths:
        m = max(int(math.floor(w / width)), 1)
        while m > 1 and m * width > w:  # guard the rounding of w / width
            m -= 1
        grid.append(m)
    assert all(m * sig <= w for m, w in zip(grid, widths, strict=True)), "width"
    return tuple(grid)


def default_capacity(n_particles: int, grid: Tuple[int, ...]) -> int:
    """Return mean + CAPACITY_SIGMAS sqrt(mean) + CAPACITY_SLACK particles per cell.

    The mean occupancy is N / (number of cells); a Poisson start exceeds this
    in a cell with probability below 1e-9 for every mean.
    """
    assert n_particles >= 1 and len(grid) >= 1, "need particles and a grid"
    assert all(m >= 1 for m in grid), "grid entries must be >= 1"
    mean = n_particles / float(np.prod(grid))
    return int(math.ceil(mean + CAPACITY_SIGMAS * math.sqrt(mean))) + CAPACITY_SLACK


# ============================================================
# PAIR KERNELS
# ============================================================


def _min_image(ds: Array) -> Array:
    """Fractional differences reduced to [-1/2, 1/2] per axis."""
    return ds - jnp.round(ds)


def _safe_distance(dv: Array, valid: Array, sigma: Array) -> Tuple[Array, Array, Array]:
    """Return (r, inside, positive) with r = 0 (and no NaN gradient) at r2 = 0.

    ``inside`` marks valid pairs with r < sigma, compared on r itself so that
    a pair at r = sigma is outside exactly (D-161); ``positive`` those of them
    with r > 0. The double ``where`` keeps sqrt away from 0 on every path.

    Convention (D-163, D-172): a pair is coincident when its squared distance
    r2 is exactly 0.0 in floating point; it then has energy epsilon and zero
    force. The separation below which r2 is 0 is platform dependent: about
    1.5e-154 in cell (Cartesian length) units where subnormals are flushed to
    zero (XLA on CPU; sqrt of the smallest normal float64), about 2.2e-162
    where they are kept (XLA on GPU; sqrt of the smallest subnormal). Between
    the two, a platform that keeps subnormals gives the cone force with r
    from a subnormal r2 (a few digits only).
    """
    r2 = jnp.sum(dv * dv, axis=-1)
    nonzero = valid & (r2 > 0.0)
    r = jnp.where(nonzero, jnp.sqrt(jnp.where(nonzero, r2, 1.0)), 0.0)
    inside = valid & (r < sigma)
    return r, inside, inside & nonzero


def _rows_energy(dv: Array, valid: Array, sigma: Array, epsilon: Array) -> Array:
    """Return sum_j u(r_ij) per row of (rows, c, d) Cartesian pair vectors."""
    r, inside, _ = _safe_distance(dv, valid, sigma)
    gap = jnp.where(inside, 1.0 - r / sigma, 0.0)
    out: Array = jnp.sum(epsilon * gap * gap, axis=-1)
    return out


def _rows_energy_grad(
    dv: Array, valid: Array, sigma: Array, epsilon: Array
) -> Tuple[Array, Array]:
    """Return (sum_j u, sum_j du/dr_i) per row; dv_ij = r_j - r_i.

    du(r_ij)/dr_i = 2 epsilon (1 - r/sigma) / (sigma r) dv_ij for 0 < r < sigma.
    """
    r, inside, positive = _safe_distance(dv, valid, sigma)
    gap = jnp.where(inside, 1.0 - r / sigma, 0.0)
    u = epsilon * gap * gap
    coef = jnp.where(
        positive, 2.0 * epsilon * gap / (sigma * jnp.where(positive, r, 1.0)), 0.0
    )
    return jnp.sum(u, axis=-1), jnp.sum(coef[..., None] * dv, axis=-2)


def _row_blocks(n: int, block: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (indices, valid) of shape (n_blocks, block); padding repeats row 0."""
    assert n >= 1 and block >= 1, "need n, block >= 1"
    n_blocks = -(-n // block)
    flat = np.arange(n_blocks * block)
    valid = flat < n
    idx = np.where(valid, flat, 0).astype(np.int32)
    return idx.reshape(n_blocks, block), valid.reshape(n_blocks, block)


def _map_rows(n: int, block: Optional[int], fn: RowFn) -> Tuple[Array, ...]:
    """Apply ``fn(rows, ok)`` to row blocks; return per-row outputs for n rows."""
    assert n >= 1, "need at least one row"
    assert block is None or block >= 1, "row block must be >= 1"
    if block is None or block >= n:
        return fn(jnp.arange(n, dtype=jnp.int32), jnp.ones(n, dtype=bool))
    idx, ok = _row_blocks(n, block)
    outs = jax.lax.map(lambda a: fn(a[0], a[1]), (jnp.asarray(idx), jnp.asarray(ok)))
    return tuple(o.reshape((-1,) + o.shape[2:])[:n] for o in outs)


def _dense_hessian(
    s: Positions, basis: Array, sigma: Array, epsilon: Array
) -> Float[Array, "nd nd"]:
    """Closed-form d^2E/ds^2, flattened row-major to (n d, n d).

    Per pair, K = u'' rhat rhat^T + (u' / r)(I - rhat rhat^T) is d^2u/dv^2 for
    v = r_j - r_i; H_r[i, j] = -K_ij (i != j), H_r[i, i] = sum_j K_ij, and
    H_s = B H_r B^T per block. Coincident pairs and pairs at r >= sigma add 0.
    """
    n, d = s.shape
    dv = _min_image(s[None, :, :] - s[:, None, :]) @ basis  # (n, n, d)
    r, _, positive = _safe_distance(dv, ~jnp.eye(n, dtype=bool), sigma)
    safe = jnp.where(positive, r, 1.0)
    rhat = dv / safe[..., None]
    du = -2.0 * epsilon / sigma * (1.0 - r / sigma)
    d2u = 2.0 * epsilon / (sigma * sigma)
    outer = rhat[..., :, None] * rhat[..., None, :]
    k = d2u * outer + (du / safe)[..., None, None] * (jnp.eye(d) - outer)
    k = jnp.where(positive[..., None, None], k, 0.0)  # (n, n, d, d)
    h_r = jnp.eye(n)[:, :, None, None] * jnp.sum(k, axis=1)[:, None] - k
    h_s = jnp.einsum("ac,ijce,be->iajb", basis, h_r, basis)
    out: Array = h_s.reshape(n * d, n * d)
    return out


def _as_f64(x: ArrayLike) -> Array:
    return jnp.asarray(x, dtype=jnp.float64)


def _nan_if(flag: Array) -> Array:
    """Return NaN where ``flag`` is True and 1.0 elsewhere (no derivative)."""
    out: Array = jnp.where(flag, jnp.nan, 1.0)
    return out


def _check_leaves(basis: Array, sigma: Array, epsilon: Array) -> None:
    """Validate basis, sigma and epsilon (skipped for traced leaves).

    Raises
    ------
    TypeError
        If ``basis`` is an array that is not float64.
    ValueError
        If sigma or epsilon is not finite and positive, or sigma exceeds the
        minimum-image limit of the basis.
    """
    if not _is_concrete(basis, sigma, epsilon):
        return
    if not isinstance(basis, (np.ndarray, jax.Array)):
        return  # pytree placeholder built by a transformation
    require_float64(basis, "basis")
    sig = _check_positive(float(np.asarray(sigma)), "sigma")
    _check_positive(float(np.asarray(epsilon)), "epsilon")
    limit = min_image_limit(np.asarray(basis))
    if sig > limit * (1.0 + MIN_IMAGE_RTOL):
        raise ValueError(
            f"sigma = {sig!r} exceeds the minimum-image limit {limit!r} (half the "
            "smallest perpendicular width of the cell); use a larger cell"
        )


# ============================================================
# ENERGIES
# ============================================================


class SoftCoreEnergy(AbstractEnergy):
    """All-pairs soft-core energy sum_{i<j} u(r_ij) in row blocks.

    Coincident pairs (D-163, D-172): a pair whose squared distance is
    exactly 0.0 in floating point has energy epsilon (the cone tip u(0)) and
    zero force. Which separations that covers is platform dependent: r below
    about 1.5e-154 in cell units where subnormals are flushed (CPU), below
    about 2.2e-162 where they are kept (GPU); see ``_safe_distance``.

    Attributes
    ----------
    basis : Float[Array, "d d"]
        Cell basis, rows are lattice vectors (Cartesian length units).
    sigma : Float[Array, ""]
        Range of u (sphere diameter); at most ``min_image_limit(basis)``.
    epsilon : Float[Array, ""]
        Strength eps_0 of u, in units of v_0.
    row_block : Optional[int]
        Static rows per block (None = all rows at once); memory O(block N d).
    """

    basis: Float[Array, "d d"]
    sigma: Float[Array, ""] = eqx.field(converter=_as_f64)
    epsilon: Float[Array, ""] = eqx.field(converter=_as_f64)
    row_block: Optional[int] = eqx.field(static=True, default=None)

    def __check_init__(self) -> None:
        """Validate the leaves (see ``_check_leaves``) and the row block."""
        if self.row_block is not None and self.row_block < 1:
            raise ValueError(f"row_block must be >= 1, got {self.row_block}")
        _check_leaves(self.basis, self.sigma, self.epsilon)

    def _check(self, s: Positions) -> None:
        require_float64(s, "s")
        assert s.ndim == 2, "s must have shape (n, d)"
        assert s.shape[1] == self.basis.shape[0], "dimension mismatch"

    def _block_vectors(self, s: Positions, rows: Array, ok: Array) -> Tuple[Array, ...]:
        """Return (dv, valid) for rows against every particle."""
        dv = _min_image(s[None, :, :] - s[rows][:, None, :]) @ self.basis
        cols = jnp.arange(s.shape[0])[None, :]
        return dv, ok[:, None] & (cols != rows[:, None])

    def __call__(self, s: Positions) -> Float[Array, ""]:
        """Return sum_{i<j} u(r_ij) (plain jnp: autodiff to any order)."""
        self._check(s)

        def rows_fn(rows: Array, ok: Array) -> Tuple[Array, ...]:
            dv, valid = self._block_vectors(s, rows, ok)
            return (_rows_energy(dv, valid, self.sigma, self.epsilon),)

        (per_row,) = _map_rows(s.shape[0], self.row_block, rows_fn)
        out: Array = 0.5 * jnp.sum(per_row)
        return out

    def value_and_grad(self, s: Positions) -> Tuple[Float[Array, ""], Positions]:
        """Return (E, dE/ds) from one blocked pass; dE/ds = dE/dr B^T."""
        self._check(s)

        def rows_fn(rows: Array, ok: Array) -> Tuple[Array, ...]:
            dv, valid = self._block_vectors(s, rows, ok)
            return _rows_energy_grad(dv, valid, self.sigma, self.epsilon)

        per_row, grad_r = _map_rows(s.shape[0], self.row_block, rows_fn)
        return 0.5 * jnp.sum(per_row), grad_r @ self.basis.T

    def hessian(self, s: Positions) -> Float[Array, "nd nd"]:
        """Closed-form Hessian (n d, n d); O(n^2 d^2) memory."""
        self._check(s)
        return _dense_hessian(s, self.basis, self.sigma, self.epsilon)


class CellListSoftCoreEnergy(AbstractEnergy):
    """Cell-list soft-core energy: the all-pairs sum restricted to 3^d cells.

    Particles are binned (positions wrapped) into ``grid`` fractional cells,
    each at least sigma wide; a table of ``capacity`` slots per cell is built
    inside every call (static shapes, so ``jit`` and ``vmap`` apply). If a
    cell holds more than ``capacity`` particles the value and gradient are
    NaN, also by autodiff of ``__call__``; ``cell_overflow`` and
    ``max_cell_count`` report it (``hessian`` does not). Coincident pairs as
    in ``SoftCoreEnergy`` (D-163).

    Attributes
    ----------
    basis : Float[Array, "d d"]
        Cell basis, rows are lattice vectors.
    sigma, epsilon : Float[Array, ""]
        Range and strength of u.
    grid : Tuple[int, ...]
        Static cells per axis, each >= 3 and grid_a sigma <= w_a.
    capacity : int
        Static slots per cell.
    row_block : Optional[int]
        Static particles per block of the sum (None = all at once).
    """

    basis: Float[Array, "d d"]
    sigma: Float[Array, ""] = eqx.field(converter=_as_f64)
    epsilon: Float[Array, ""] = eqx.field(converter=_as_f64)
    grid: Tuple[int, ...] = eqx.field(static=True, default=())
    capacity: int = eqx.field(static=True, default=8)
    row_block: Optional[int] = eqx.field(static=True, default=None)

    def __check_init__(self) -> None:
        """Validate leaves, grid, capacity and row block.

        Raises
        ------
        ValueError
            If the grid does not have one entry >= 3 per axis, a cell is
            narrower than sigma, the capacity is < 1, or a leaf is invalid.
        """
        _check_leaves(self.basis, self.sigma, self.epsilon)
        if self.capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {self.capacity}")
        if self.row_block is not None and self.row_block < 1:
            raise ValueError(f"row_block must be >= 1, got {self.row_block}")
        d = int(np.shape(self.basis)[0])
        if len(self.grid) != d:
            raise ValueError(f"grid must have one entry per axis (d = {d})")
        if min(self.grid) < MIN_CELLS:
            raise ValueError(f"need at least {MIN_CELLS} cells per axis: {self.grid}")
        if not _is_concrete(self.basis, self.sigma):
            return
        widths = perpendicular_widths(np.asarray(self.basis))
        if any(
            m * float(self.sigma) > w for m, w in zip(self.grid, widths, strict=True)
        ):
            raise ValueError(
                f"cells must be at least sigma wide along every axis: grid "
                f"{self.grid}, widths {widths.tolist()}, sigma {float(self.sigma)}"
            )

    def _strides(self) -> np.ndarray:
        """Row-major strides of the flat cell index."""
        return np.array(
            [int(np.prod(self.grid[a + 1 :])) for a in range(len(self.grid))],
            dtype=np.int32,
        )

    def _coords(self, s: Positions) -> Array:
        """Integer cell coordinates (n, d) of the wrapped positions."""
        require_float64(s, "s")
        assert s.ndim == 2 and s.shape[1] == len(self.grid), "s must be (n, d)"
        grid = jnp.asarray(self.grid, dtype=jnp.int32)
        frac = s - jnp.floor(s)
        # s - floor(s) rounds to 1.0 for s in (-2^-54, 0): that point is at 0
        frac = jnp.where(frac >= 1.0, 0.0, frac)
        coords = jnp.floor(frac * grid.astype(s.dtype)).astype(jnp.int32)
        return jnp.clip(coords, 0, grid - 1)

    def _counts(self, flat: Array) -> Array:
        n_cells = int(np.prod(self.grid))
        return jnp.zeros(n_cells, dtype=jnp.int32).at[flat].add(1)

    def max_cell_count(self, s: Positions) -> Int[Array, ""]:
        """Return the largest number of particles in one cell."""
        flat = self._coords(s) @ jnp.asarray(self._strides())
        out: Array = jnp.max(self._counts(flat))
        return out

    def cell_overflow(self, s: Positions) -> Bool[Array, ""]:
        """Return True if some cell holds more than ``capacity`` particles."""
        out: Array = self.max_cell_count(s) > self.capacity
        return out

    def _table(self, flat: Array) -> Array:
        """Return (n_cells, capacity) particle indices; empty slots hold n."""
        n = flat.shape[0]
        order = jnp.argsort(flat, stable=True)
        sorted_flat = flat[order]
        rank = jnp.arange(n) - jnp.searchsorted(sorted_flat, sorted_flat, side="left")
        table = jnp.full((int(np.prod(self.grid)), self.capacity), n, dtype=jnp.int32)
        return table.at[sorted_flat, rank].set(order.astype(jnp.int32), mode="drop")

    def _pass(self, s: Positions, with_grad: bool) -> Tuple[Array, ...]:
        """Return per-row outputs of the cell-list sum and the overflow flag."""
        n, d = s.shape
        coords = self._coords(s)
        strides = jnp.asarray(self._strides())
        flat = coords @ strides
        table = self._table(flat)
        overflow = jnp.max(self._counts(flat)) > self.capacity
        offsets = jnp.asarray(
            list(itertools.product((-1, 0, 1), repeat=d)), dtype=jnp.int32
        )
        grid = jnp.asarray(self.grid, dtype=jnp.int32)
        # on overflow the distances use NaN positions, so that the derivative
        # of every entry of s is NaN (D-165); otherwise s * 1.0 equals s, but
        # the extra operation changes the compiled program (D-176)
        s = s * _nan_if(overflow)
        s_ext = jnp.concatenate([s, jnp.zeros((1, d), dtype=s.dtype)], axis=0)

        def rows_fn(rows: Array, ok: Array) -> Tuple[Array, ...]:
            near = (coords[rows][:, None, :] + offsets[None]) % grid  # (B, 3^d, d)
            cand = table[near @ strides].reshape(rows.shape[0], -1)  # (B, C)
            dv = _min_image(s_ext[cand] - s[rows][:, None, :]) @ self.basis
            valid = ok[:, None] & (cand != n) & (cand != rows[:, None])
            if with_grad:
                return _rows_energy_grad(dv, valid, self.sigma, self.epsilon)
            return (_rows_energy(dv, valid, self.sigma, self.epsilon),)

        return _map_rows(n, self.row_block, rows_fn) + (overflow,)

    def __call__(self, s: Positions) -> Float[Array, ""]:
        """Return sum_{i<j} u(r_ij), or NaN on overflow (differentiable in s).

        On overflow the pair distances are computed from s times NaN and the
        total is multiplied by NaN, so the value and every autodiff derivative
        (``jax.grad``, ``jacfwd``, ``hessian``) are NaN in every entry
        (D-165); otherwise both factors are 1.0. A ``where`` selecting a
        constant NaN would give a finite zero derivative.

        The factors change the compiled program (D-176): direct calls and
        single-lane L-BFGS are bitwise equal to the code without them on the
        CPU; vmapped programs (a batched ``relax``) agree to rounding, which a
        relaxation can amplify along a degenerate ground-state manifold.
        """
        per_row, overflow = self._pass(s, with_grad=False)
        out: Array = 0.5 * jnp.sum(per_row) * _nan_if(overflow)
        return out

    def value_and_grad(self, s: Positions) -> Tuple[Float[Array, ""], Positions]:
        """Return (E, dE/ds) from one cell-list pass; both NaN on overflow."""
        per_row, grad_r, overflow = self._pass(s, with_grad=True)
        value = jnp.where(overflow, jnp.nan, 0.5 * jnp.sum(per_row))
        grad = jnp.where(overflow, jnp.nan, grad_r @ self.basis.T)
        return value, grad

    def hessian(self, s: Positions) -> Float[Array, "nd nd"]:
        """Dense closed-form Hessian (n^2 d^2 entries whatever the pair search).

        All pairs, as ``SoftCoreEnergy.hessian``: it does not use the cell
        table, so it is finite and correct when a cell overflows and does not
        signal overflow (check ``cell_overflow``).
        """
        require_float64(s, "s")
        assert s.ndim == 2 and s.shape[1] == len(self.grid), "s must be (n, d)"
        return _dense_hessian(s, self.basis, self.sigma, self.epsilon)


class SumEnergy(AbstractEnergy):
    """Sum of energies, using each term's ``value_and_grad`` and ``hessian``.

    With a single term every method returns that term's output unchanged
    (bitwise).
    """

    terms: Tuple[AbstractEnergy, ...]

    def __check_init__(self) -> None:
        """Raise ValueError if there are no terms or a term is not an energy."""
        if len(self.terms) == 0:
            raise ValueError("SumEnergy needs at least one of its terms")
        if not all(isinstance(t, AbstractEnergy) for t in self.terms):
            raise ValueError("every one of the terms must be an AbstractEnergy")

    def __call__(self, s: Positions) -> Float[Array, ""]:
        """Return sum_t E_t(s)."""
        out = self.terms[0](s)
        for term in self.terms[1:]:
            out = out + term(s)
        return out

    def value_and_grad(self, s: Positions) -> Tuple[Float[Array, ""], Positions]:
        """Return (sum_t E_t, sum_t dE_t/ds)."""
        value, grad = self.terms[0].value_and_grad(s)
        for term in self.terms[1:]:
            v, g = term.value_and_grad(s)
            value, grad = value + v, grad + g
        return value, grad

    def hessian(self, s: Positions) -> Float[Array, "nd nd"]:
        """Return sum_t of the terms' Hessians."""
        out = self.terms[0].hessian(s)
        for term in self.terms[1:]:
            out = out + term.hessian(s)
        return out


# ============================================================
# FACTORIES
# ============================================================


def resolve_pair_method(method: str, n_particles: int, grid: Tuple[int, ...]) -> str:
    """Return "pairs" or "cells" for ``method`` ("auto", "pairs" or "cells").

    "auto" picks the cell list when at least ``MIN_CELLS`` cells fit along
    every axis and N >= ``CELL_CROSSOVER_N``.

    Raises
    ------
    ValueError
        If ``method`` is unknown, or "cells" is asked with fewer than
        ``MIN_CELLS`` cells along some axis.
    """
    if method not in PAIR_METHODS:
        raise ValueError(f"method must be one of {PAIR_METHODS}, got {method!r}")
    assert n_particles >= 1 and len(grid) >= 1, "need particles and a grid"
    enough = min(grid) >= MIN_CELLS
    if method == "cells" and not enough:
        raise ValueError(
            f"the cell list needs at least {MIN_CELLS} cells along every axis, "
            f"got {grid}: use method='pairs' (or a larger box / smaller sigma)"
        )
    if method == "auto":
        return "cells" if enough and n_particles >= CELL_CROSSOVER_N else "pairs"
    return method


def _resolve_sigma(
    box: Box, n_particles: int, sigma: Optional[float], phi: Optional[float]
) -> float:
    """Return sigma from exactly one of ``sigma`` and ``phi`` (rho = N / V)."""
    if (sigma is None) == (phi is None):
        raise ValueError("give exactly one of sigma and phi")
    if sigma is not None:
        return _check_positive(sigma, "sigma")
    assert phi is not None, "checked above"
    density = n_particles / abs(float(np.linalg.det(np.asarray(box.basis))))
    return sigma_from_packing_fraction(phi, density, box.dim)


def make_soft_core_energy(
    box: Box,
    n_particles: int,
    sigma: Optional[float] = None,
    phi: Optional[float] = None,
    epsilon: float = DEFAULT_EPSILON,
    method: str = "auto",
    capacity: Optional[int] = None,
    row_block: Optional[int] = None,
) -> Union[SoftCoreEnergy, CellListSoftCoreEnergy]:
    """Build the soft-core energy of N particles in ``box``.

    Parameters
    ----------
    box : Box
        Periodic cell (density rho = N / V).
    n_particles : int
        Number of particles N >= 1 (sets rho, the grid and the method).
    sigma, phi : Optional[float]
        Exactly one: the range sigma, or the packing fraction phi = rho
        v_1(sigma / 2) it is computed from.
    epsilon : float
        Strength eps_0 (default 100, as in the paper).
    method : str
        "pairs", "cells" or "auto" (``resolve_pair_method``).
    capacity : Optional[int]
        Slots per cell of the cell list (default ``default_capacity``).
    row_block : Optional[int]
        Rows per block (default: all rows up to ``UNBLOCKED_MAX`` particles,
        else ``ROW_BLOCK``; ``CELL_ROW_BLOCK`` for the cell list).

    Raises
    ------
    ValueError
        On a missing or doubled sigma / phi, a sigma beyond the minimum-image
        limit, an unknown method, too few cells, or a capacity < 1.
    """
    if n_particles < 1:
        raise ValueError(f"n_particles must be >= 1, got {n_particles}")
    basis = np.asarray(box.basis, dtype=np.float64)
    sig = _resolve_sigma(box, n_particles, sigma, phi)
    limit = min_image_limit(basis)
    if sig > limit * (1.0 + MIN_IMAGE_RTOL):
        raise ValueError(
            f"sigma = {sig!r} exceeds the minimum-image limit {limit!r} of the cell"
        )
    grid = cell_grid(basis, sig, n_particles)
    if resolve_pair_method(method, n_particles, grid) == "pairs":
        block = row_block
        if block is None and n_particles > UNBLOCKED_MAX:
            block = ROW_BLOCK
        return SoftCoreEnergy(
            basis=box.basis,
            sigma=_as_f64(sig),
            epsilon=_as_f64(epsilon),
            row_block=block,
        )
    cap = default_capacity(n_particles, grid) if capacity is None else int(capacity)
    if cap < 1:
        raise ValueError(f"capacity must be >= 1, got {capacity}")
    block = row_block
    if block is None and n_particles > CELL_ROW_BLOCK:
        block = CELL_ROW_BLOCK
    return CellListSoftCoreEnergy(
        basis=box.basis,
        sigma=_as_f64(sig),
        epsilon=_as_f64(epsilon),
        grid=tuple(int(m) for m in grid),
        capacity=cap,
        row_block=block,
    )


def make_soft_core_stealthy_energy(
    box: Box,
    kset: KSet,
    n_particles: int,
    sigma: Optional[float] = None,
    phi: Optional[float] = None,
    epsilon: float = DEFAULT_EPSILON,
    method: str = "auto",
    capacity: Optional[int] = None,
    chunk_size: Optional[int] = None,
) -> SumEnergy:
    """Return Phi = stealthy term (weights of ``kset``) + soft core (Eq. (17)).

    The stealthy term is ``make_stealthy_energy(box, kset, chunk_size)``, so
    any weights of the k-set (``potentials.with_potential``) are kept; the
    soft core is ``make_soft_core_energy`` with the remaining arguments.

    Raises
    ------
    ValueError
        As ``make_stealthy_energy`` and ``make_soft_core_energy``.
    """
    assert kset.n.shape[1] == box.dim, "k-set and box dimensions differ"
    stealthy = make_stealthy_energy(box, kset, chunk_size=chunk_size)
    soft = make_soft_core_energy(
        box,
        n_particles,
        sigma=sigma,
        phi=phi,
        epsilon=epsilon,
        method=method,
        capacity=capacity,
    )
    return SumEnergy(terms=(stealthy, soft))
