#!/usr/bin/env python3

"""
Command line: python -m xla_cco.cli.packing (soft-core stealthy packings).

Minimizes the energy of Kim and Torquato, J. Chem. Phys. 163, 024902 (2025),
Eqs. (17)-(18): Phi = stealthy term (step v~(k), |k| < K(chi)) + sum_{i<j}
eps_0 (1 - r_ij / sigma)^2 Theta(sigma - r_ij), by L-BFGS from a batch of
starts (``--load`` ConfigPack or ``--poisson`` uniform random) in the box of
density 1. A ground state (Phi < ``--tol``) is stealthy and has no pair
closer than sigma: a packing at phi = rho v_1(sigma / 2). Writes, for prefix
``SAVE``:

- ``SAVE.ConfigPack``: every final state, in the cell ``xla_cco.cli.relax``
  writes (basis = unit basis * N^(1/d));
- ``SAVE_Success.ConfigPack``: the ground states (none written if none);
- ``SAVE_packing.npz``: per state energy, status, evaluations, success,
  minimum pair distance, packing fraction of that distance and mean contact
  number (contact: r < sigma + 0.001 rho^(-1/d), as in the paper; NaN for
  states that are not ground states);
- ``SAVE_log.json``: the summary (success count, minimum pair distance,
  packing fraction reached, mean contact number, pair method used, ...).

chi maps to K as in ``xla_cco.cli.sequential`` (K = k_outer_from_ka(
ka_from_chi(chi))); the realised chi = M / (d (N - 1)) is logged as ``chi``.
With ``--pair-method cells`` (or ``auto`` at large N) a start with an
overfull cell is refused (raise ``--capacity``).

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ----- numerics -----
import jax
import jax.numpy as jnp
import numpy as np

# ----- project -----
from xla_cco.analysis.packing import (
    contact_numbers,
    min_pair_distance,
    packing_fraction_from_distance,
    paper_contact_rtol,
)
from xla_cco.box import Box
from xla_cco.cli.relax import (
    _jsonable,
    pack_configs,
    relax_batches,
    select_device,
    success_mask,
    summarize,
)
from xla_cco.cli.sequential import load_starts
from xla_cco.io.configpack import write_configpack
from xla_cco.kvectors import (
    KSet,
    chi_from_count,
    enumerate_kvectors,
    k_outer_from_ka,
    ka_from_chi,
)
from xla_cco.minimize.lbfgs import LBFGSSettings
from xla_cco.softcore import (
    DEFAULT_EPSILON,
    CellListSoftCoreEnergy,
    SumEnergy,
    make_soft_core_stealthy_energy,
    packing_fraction_from_sigma,
)

# ============================================================
# CONSTANTS
# ============================================================

POSITIVE_FLOATS: Tuple[str, ...] = ("chi", "phi", "sigma", "epsilon", "tol")
INT_MINIMA: Dict[str, int] = {
    "max_evals": 1,
    "batch_size": 1,
    "capacity": 1,
    "chunk_size": 1,
    "seed_starts": 0,
}

# ============================================================
# ARGUMENTS
# ============================================================


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the packing driver."""
    p = argparse.ArgumentParser(
        prog="python -m xla_cco.cli.packing",
        description=(
            "Relax starts to stealthy ground states with the soft-core repulsion "
            "of Kim and Torquato (JCP 163, 024902 (2025)): Phi = stealthy term + "
            "sum eps (1 - r/sigma)^2 over pairs closer than sigma. Ground states "
            "(Phi < --tol) are packings at phi = rho v_1(sigma/2). Box of "
            "density 1; chi maps to K as in xla_cco.cli.sequential."
        ),
    )
    # ----- system and starts -----
    p.add_argument("--dim", type=int, required=True, help="dimension d (1-3)")
    p.add_argument("--chi", type=float, required=True, help="stealthiness chi")
    p.add_argument("--phi", type=float, default=None, help="target packing fraction")
    p.add_argument("--sigma", type=float, default=None, help="soft-core diameter")
    p.add_argument(
        "--epsilon",
        type=float,
        default=DEFAULT_EPSILON,
        help="soft-core strength eps_0 (units of v_0; paper: 100)",
    )
    p.add_argument("--load", type=Path, default=None, help="input pack prefix")
    p.add_argument(
        "--input-basis",
        choices=("auto", "unit", "scaled"),
        default="auto",
        help="cell convention of --load",
    )
    p.add_argument(
        "--poisson",
        type=int,
        nargs=2,
        metavar=("N", "COUNT"),
        help="COUNT uniform random starts of N points",
    )
    p.add_argument(
        "--seed", dest="seed_starts", type=int, default=0, help="seed of --poisson"
    )
    # ----- minimizer -----
    p.add_argument(
        "--tol",
        type=float,
        default=1e-20,
        help=(
            "ground state: Phi < tol (default 1e-20). The paper prints Phi "
            "< 7 chi x 10^-20; 1e-20 is at least as strict for chi >= 0.143"
        ),
    )
    p.add_argument("--max-evals", type=int, default=None, help="L-BFGS evals per pass")
    p.add_argument(
        "--pair-method",
        choices=("auto", "pairs", "cells"),
        default="auto",
        help="soft-core pair search",
    )
    p.add_argument("--capacity", type=int, default=None, help="slots per cell")
    # ----- execution and output -----
    p.add_argument("--batch-size", type=int, default=64, help="configs per call")
    p.add_argument("--chunk-size", type=int, default=None, help="k-chunk of energy")
    p.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    p.add_argument("--save", type=Path, required=True, help="output prefix")
    return p


def validate_args(args: argparse.Namespace) -> None:
    """Raise ValueError with a clear message on inconsistent arguments."""
    if args.dim not in (1, 2, 3):
        raise ValueError(f"--dim must be 1, 2 or 3, got {args.dim}")
    if (args.load is None) == (args.poisson is None):
        raise ValueError("exactly one of --load and --poisson is required")
    if (args.phi is None) == (args.sigma is None):
        raise ValueError("exactly one of --phi and --sigma is required")
    if args.poisson is not None and (args.poisson[0] < 2 or args.poisson[1] < 1):
        raise ValueError(f"--poisson needs N >= 2 and COUNT >= 1, got {args.poisson}")
    for name in POSITIVE_FLOATS:
        value = getattr(args, name)
        if value is not None and not (np.isfinite(value) and value > 0.0):
            raise ValueError(f"--{name} must be finite and > 0, got {value}")
    for name, low in INT_MINIMA.items():
        value = getattr(args, name)
        if value is not None and value < low:
            flag = "seed" if name == "seed_starts" else name.replace("_", "-")
            raise ValueError(f"--{flag} must be >= {low}, got {value}")


# ============================================================
# PHYSICS
# ============================================================


def build_energy(
    args: argparse.Namespace, box: Box, n: int
) -> Tuple[SumEnergy, KSet, Dict[str, Any]]:
    """Return (energy, k-set, info): K from chi at the density N / V of ``box``.

    Raises
    ------
    ValueError
        If the k-set is empty, or as ``make_soft_core_stealthy_energy``.
    """
    d = args.dim
    basis = np.asarray(box.basis, dtype=np.float64)
    density = n / abs(float(np.linalg.det(basis)))
    k_outer = k_outer_from_ka(ka_from_chi(args.chi, density, d), density, d)
    kset = enumerate_kvectors(basis, 0.0, k_outer)
    m = int(kset.n.shape[0])
    if m == 0:
        raise ValueError(f"empty k-set at --chi {args.chi} (K = {k_outer})")
    energy = make_soft_core_stealthy_energy(
        box,
        kset,
        n,
        sigma=args.sigma,
        phi=args.phi,
        epsilon=args.epsilon,
        method=args.pair_method,
        capacity=args.capacity,
        chunk_size=args.chunk_size,
    )
    soft: Any = energy.terms[1]
    cells = isinstance(soft, CellListSoftCoreEnergy)
    sigma = float(soft.sigma)
    info = {
        "N": n,
        "d": d,
        "M": m,
        "chi": chi_from_count(m, n, d),
        "chi_target": args.chi,
        "K": k_outer,
        "sigma": sigma,
        "phi": packing_fraction_from_sigma(sigma, density, d),
        "epsilon": float(soft.epsilon),
        "pair_method": "cells" if cells else "pairs",
        "capacity": soft.capacity if cells else None,
        "grid": list(soft.grid) if cells else None,
    }
    assert info["phi"] > 0.0 and sigma > 0.0, "positive packing"
    return energy, kset, info


def count_overflows(energy: SumEnergy, s: np.ndarray) -> int:
    """Return how many configurations overfill a cell (0 for all pairs)."""
    soft = energy.terms[1]
    if not isinstance(soft, CellListSoftCoreEnergy):
        return 0
    assert s.ndim == 3, "s must have shape (b, n, d)"
    flags = jax.vmap(soft.cell_overflow)(jnp.asarray(s))
    return int(np.asarray(flags).sum())


# ============================================================
# ANALYSIS
# ============================================================


def analyse_states(
    s: np.ndarray, ok: np.ndarray, box: Box, sigma: float
) -> Dict[str, np.ndarray]:
    """Return per-state min distance, packing fraction and mean contact number.

    Entries of states that are not ground states (``ok`` False) are NaN. The
    contact cutoff is sigma + 0.001 rho^(-1/d); it is NaN if that exceeds the
    minimum-image limit of the cell.
    """
    b, n, d = s.shape
    assert ok.shape == (b,), "one success flag per state"
    density = n / float(box.volume)
    rtol = paper_contact_rtol(sigma, density, d)
    out = {
        k: np.full(b, np.nan)
        for k in ("min_distance", "packing_fraction", "mean_contact")
    }
    for i in np.flatnonzero(ok):
        cfg = jnp.asarray(s[i])
        r_min = min_pair_distance(cfg, box)
        out["min_distance"][i] = r_min
        out["packing_fraction"][i] = packing_fraction_from_distance(r_min, density, d)
        try:
            out["mean_contact"][i] = float(
                contact_numbers(cfg, box, sigma, rtol).mean()
            )
        except ValueError:  # cutoff beyond the minimum-image limit
            out["mean_contact"][i] = np.nan
    return out


def _stats(values: np.ndarray) -> Optional[Dict[str, float]]:
    """Return min / mean / max of the finite values, or None if there are none."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return {
        "min": float(finite.min()),
        "mean": float(finite.mean()),
        "max": float(finite.max()),
    }


# ============================================================
# DRIVER
# ============================================================


def _write_outputs(
    prefix: str,
    configs: List[Any],
    out: Dict[str, np.ndarray],
    ok: np.ndarray,
    per_state: Dict[str, np.ndarray],
    side: float,
) -> None:
    """Write the packs of all and of the ground states, and the npz arrays."""
    assert out["s"].shape[0] == ok.shape[0] == len(configs), "one row per state"
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    write_configpack(Path(prefix), pack_configs(configs, out["s"], side))
    if ok.any():
        succ = [c for c, f in zip(configs, ok, strict=True) if f]
        write_configpack(
            Path(prefix + "_Success"), pack_configs(succ, out["s"][ok], side)
        )
    arrays: Dict[str, Any] = {
        "energy": out["energy"],
        "status": out["status"],
        "n_evals": out["n_evals"],
        "success": ok,
        **per_state,
    }
    np.savez(prefix + "_packing.npz", **arrays)


def run(args: argparse.Namespace) -> Dict[str, Any]:
    """Run the driver; write all outputs and return the summary (the log)."""
    validate_args(args)
    t0 = time.perf_counter()
    platform = select_device(args.device)
    configs, s0, box = load_starts(args)
    n = int(s0.shape[1])
    energy, _, info = build_energy(args, box, n)
    start_overflows = count_overflows(energy, s0)
    if start_overflows:
        raise ValueError(
            f"{start_overflows} start(s) overflow a cell of capacity "
            f"{info['capacity']}: raise --capacity or use --pair-method pairs"
        )
    settings = LBFGSSettings(
        energy_tol=args.tol,
        **({} if args.max_evals is None else {"max_evals_per_pass": args.max_evals}),
    )
    t_setup = time.perf_counter()
    print(
        f"packing: {s0.shape[0]} starts, N={n} d={args.dim} M={info['M']} "
        f"sigma={info['sigma']:.6g} ({info['pair_method']}) on {platform}",
        flush=True,
    )
    out = relax_batches(energy, s0, settings, args.batch_size)
    t_relax = time.perf_counter()
    ok = success_mask(out["energy"], args.tol)
    per_state = analyse_states(out["s"], ok, box, info["sigma"])
    _write_outputs(
        str(args.save), configs, out, ok, per_state, float(n) ** (1.0 / args.dim)
    )
    summary = summarize(out, args.tol)
    summary.update(
        {
            "args": vars(args),
            **info,
            "tol": args.tol,
            "n_configs": int(s0.shape[0]),
            "min_pair_distance": _stats(per_state["min_distance"]),
            "packing_fraction_reached": _stats(per_state["packing_fraction"]),
            "mean_contact_number": _stats(per_state["mean_contact"]),
            "contact_rtol": paper_contact_rtol(
                info["sigma"], n / float(box.volume), args.dim
            ),
            "start_overflows": start_overflows,
            "final_overflows": count_overflows(energy, out["s"]),
            "wall_seconds": {
                "setup": t_setup - t0,
                "relax": t_relax - t_setup,
                "output": time.perf_counter() - t_relax,
            },
            "jax_version": jax.__version__,
            "device": platform,
        }
    )
    Path(str(args.save) + "_log.json").write_text(
        json.dumps(summary, indent=2, default=_jsonable) + "\n"
    )
    return summary


# ============================================================
# __main__
# ============================================================

if __name__ == "__main__":
    parsed = build_parser().parse_args()
    try:
        result = run(parsed)
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
    print(json.dumps(result, indent=2, default=_jsonable), flush=True)
