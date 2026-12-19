#!/usr/bin/env python3

"""
Benchmark one energy-and-gradient call of the soft-core terms against the
stealthy term on CPU or GPU.

Terms: ``stealthy`` (``make_stealthy_energy``, k-chunked by
``auto_chunk_size`` with a 1 GiB budget, at chi in ``CHIS``), ``pairs``
(``SoftCoreEnergy``, all pairs in row blocks) and ``cells``
(``CellListSoftCoreEnergy``, default capacity), for d = 1, 2, 3 and N from
128 to 6.4e4, at the packing fraction ``PHI`` of each d (Table I of Kim and
Torquato 2025 at chi = 0.30, d = 1 at phi = 0.9). Each row is the best of
``--reps`` jitted calls on one seeded Poisson configuration after a
compilation call; a (term, d) series stops once a call exceeds
``--max-seconds``. Every row runs in a fresh subprocess, so its peak memory
is its own. The output JSON holds the rows and, per d, the crossover: the
smallest N from which the cell list is faster than all pairs (the rule of
``method="auto"``, ``softcore.CELL_CROSSOVER_N``).

    JAX_PLATFORMS=cpu python benchmarks/bench_softcore.py --device cpu \
        --out benchmarks/results_softcore_cpu.json

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import datetime
import json
import os
import resource
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

# ----- numerics -----
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

# ----- project -----
from xla_cco._device import require_gpu
from xla_cco.box import cubic_box
from xla_cco.energy import AbstractEnergy, auto_chunk_size, make_stealthy_energy
from xla_cco.kvectors import enumerate_kvectors, k_outer_from_ka, ka_from_chi
from xla_cco.softcore import CellListSoftCoreEnergy, make_soft_core_energy

# ============================================================
# CONSTANTS
# ============================================================

TERMS: Tuple[str, ...] = ("stealthy", "pairs", "cells")
DIMS: Tuple[int, ...] = (1, 2, 3)
# 128 to 512 bracket the provisional CELL_CROSSOVER_N = 512 (D-169)
SIZES: Tuple[int, ...] = (
    128,
    256,
    512,
    1_000,
    2_000,
    4_000,
    8_000,
    16_000,
    32_000,
    64_000,
)
SMALL_SIZES: Tuple[int, ...] = (64, 128)
CHIS: Tuple[float, ...] = (0.0025, 0.1, 0.3)
PHI: Dict[int, float] = {1: 0.9, 2: 0.77, 3: 0.55}
BUDGET_BYTES: int = 1 << 30  # work-array budget of the stealthy k-chunks

# ============================================================
# BUILDING BLOCKS
# ============================================================


def build_term(
    term: str, d: int, n: int, chi: Optional[float]
) -> Tuple[AbstractEnergy, Dict[str, Any]]:
    """Return (energy, description) of one term at (d, N)."""
    assert term in TERMS, f"unknown term {term}"
    assert d in DIMS and n >= 2, "bad system"
    box = cubic_box(n, d)
    if term == "stealthy":
        assert chi is not None, "the stealthy term needs chi"
        k_outer = k_outer_from_ka(ka_from_chi(chi, 1.0, d), 1.0, d)
        kset = enumerate_kvectors(np.asarray(box.basis), 0.0, k_outer)
        m = int(kset.n.shape[0])
        chunk = auto_chunk_size(n, m, BUDGET_BYTES)
        energy: AbstractEnergy = make_stealthy_energy(box, kset, chunk_size=chunk)
        return energy, {"m": m, "chunk_size": chunk}
    soft = make_soft_core_energy(box, n, phi=PHI[d], method=term)
    info: Dict[str, Any] = {"sigma": float(soft.sigma), "row_block": soft.row_block}
    if isinstance(soft, CellListSoftCoreEnergy):
        info.update(grid=list(soft.grid), capacity=soft.capacity)
    return soft, info


def peak_memory_mb() -> float:
    """Return peak device memory (GPU) or peak RSS (CPU) in MiB."""
    dev = jax.devices()[0]
    stats = dev.memory_stats() if dev.platform != "cpu" else None
    if stats:
        return float(stats["peak_bytes_in_use"]) / 2**20
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def time_call(fn: Callable[[], Any], reps: int) -> Tuple[float, float, Any]:
    """Return (first-call seconds, best of ``reps`` seconds, last output)."""
    assert reps >= 1, "reps must be positive"
    t0 = time.perf_counter()
    out = jax.block_until_ready(fn())
    first = time.perf_counter() - t0
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        out = jax.block_until_ready(fn())
        best = min(best, time.perf_counter() - t0)
    return first, best, out


def run_one(spec: Dict[str, Any], reps: int) -> Dict[str, Any]:
    """Time one (term, d, N, chi) energy-and-gradient call."""
    energy, info = build_term(spec["term"], spec["d"], spec["n"], spec["chi"])
    s = jnp.asarray(np.random.default_rng(0).random((spec["n"], spec["d"])))
    fn = eqx.filter_jit(lambda e, x: e.value_and_grad(x))
    first, best, (value, grad) = time_call(lambda: fn(energy, s), reps)
    assert np.isfinite(float(value)), "the benchmark energy must be finite"
    return {
        **spec,
        **info,
        "compile_s": max(first - best, 0.0),
        "run_s": best,
        "energy": float(value),
        "grad_absmax": float(jnp.max(jnp.abs(grad))),
        "peak_mem_mb": peak_memory_mb(),
    }


# ============================================================
# DRIVER
# ============================================================


def make_specs(small: bool) -> List[Dict[str, Any]]:
    """Return the measurement list, ordered by N within each (term, d, chi)."""
    sizes = SMALL_SIZES if small else SIZES
    chis = CHIS[1:2] if small else CHIS
    specs: List[Dict[str, Any]] = []
    for d in DIMS:
        for term in TERMS:
            for chi in chis if term == "stealthy" else (None,):
                specs += [dict(term=term, d=d, n=n, chi=chi) for n in sizes]
    return specs


def run_isolated(spec: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Run ``spec`` in a fresh subprocess and parse its JSON line."""
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", json.dumps(spec)]
    cmd += ["--reps", str(args.reps), "--device", args.device]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {**spec, "error": proc.stderr[-2000:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])  # type: ignore[no-any-return]


def crossover(rows: List[Dict[str, Any]]) -> Dict[int, Optional[int]]:
    """Per d: the smallest N from which every measured N has cells < pairs."""
    out: Dict[int, Optional[int]] = {}
    for d in DIMS:
        t = {
            (r["term"], r["n"]): r["run_s"]
            for r in rows
            if r["d"] == d and "run_s" in r and r["term"] in ("pairs", "cells")
        }
        sizes = sorted({n for _, n in t})
        both = [n for n in sizes if ("pairs", n) in t and ("cells", n) in t]
        out[d] = None
        for n in reversed(both):
            if t[("cells", n)] >= t[("pairs", n)]:
                break
            out[d] = n
    return out


def hardware_info() -> Dict[str, Any]:
    """Return CPU model, core counts, device, jax version and date."""
    model = "unknown"
    with open("/proc/cpuinfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    dev = jax.devices()[0]
    return {
        "cpu_model": model,
        "cpu_cores_visible": len(os.sched_getaffinity(0)),
        "device": dev.device_kind,
        "platform": dev.platform,
        "jax": jax.__version__,
        "date": datetime.date.today().isoformat(),
    }


def check_device(device: str) -> None:
    """Fail fast: a requested device never silently falls back to another."""
    if device == "gpu":
        try:
            require_gpu()
        except RuntimeError as exc:
            print(f"ERROR: --device gpu: {exc}", file=sys.stderr, flush=True)
            raise SystemExit(1) from exc
    elif jax.devices()[0].platform != "cpu":
        print(
            "ERROR: --device cpu but JAX default is a GPU.", file=sys.stderr, flush=True
        )
        raise SystemExit(1)


# ============================================================
# __main__
# ============================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=["cpu", "gpu"], required=True)
    ap.add_argument("--out", default=None, help="JSON output path")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument(
        "--max-seconds",
        type=float,
        default=30.0,
        help="stop a (term, d, chi) series after a slower call",
    )
    ap.add_argument("--small", action="store_true", help="tiny sizes (smoke test)")
    ap.add_argument("--no-isolate", action="store_true", help="run in-process")
    ap.add_argument("--worker", default=None, help="internal: one JSON spec")
    cli = ap.parse_args()
    if cli.device == "cpu":
        jax.config.update("jax_platforms", "cpu")  # type: ignore[no-untyped-call]
    check_device(cli.device)
    if cli.worker is not None:
        print(json.dumps(run_one(json.loads(cli.worker), cli.reps)), flush=True)
        raise SystemExit(0)

    # =========================================================
    # MEASURE
    # =========================================================
    results: List[Dict[str, Any]] = []
    stopped: set = set()
    for item in make_specs(cli.small):
        series = (item["term"], item["d"], item["chi"])
        if series in stopped:
            continue
        row = run_one(item, cli.reps) if cli.no_isolate else run_isolated(item, cli)
        results.append(row)
        print(json.dumps(row), flush=True)
        if "error" in row or row["run_s"] > cli.max_seconds:
            stopped.add(series)

    # =========================================================
    # WRITE
    # =========================================================
    payload = {
        "hardware": hardware_info(),
        "args": vars(cli),
        "crossover_n": crossover(results),
        "results": results,
    }
    print(
        f"crossover N (cells faster than pairs): {payload['crossover_n']}", flush=True
    )
    if cli.out:
        with open(cli.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1)
        print(f"wrote {cli.out}", flush=True)
