#!/usr/bin/env python3

"""
Spot checks of the soft-core packings against Kim and Torquato, J. Chem.
Phys. 163, 024902 (2025).

The paper defines phi_max(chi, d) as the largest target packing fraction
(steps of 0.01) at which at least 5 of 50 random starts reach a ground state
(Sec. III), with eps_0 = 100 v_0 and L-BFGS. Each case here relaxes
``--starts`` seeded Poisson starts of N = ``--n`` particles with the packing
command line (``xla_cco.cli.packing``) and reports the number of ground
states, the smallest minimum pair distance over sigma and the mean contact
number (contact: r < sigma + 0.001 rho^(-1/d)) against Table I. Cases: Fig. 1
(d = 2, chi = 0.30, phi = 0.77), and d = 1 at chi = 0.30, d = 2 and 3 at
chi = 0.30 and 0.45, each at the paper's phi_max and at phi_max -+ 0.02;
``--cases`` reruns a subset by tag (d2_chi0.30_phi0.77).

Ground-state criterion (D-170). The paper prints Phi < 7 chi x 10^-20 as
its stopping criterion (i). Every case is minimised to the stricter of that
and the package default, min(1e-20, 7 chi 1e-20) (nominal chi), every final
energy is stored, and the success counts are reported at three thresholds:
1e-20 (the package default), 7 chi 1e-20 (the paper's) and 7e-20 (a looser
sensitivity check), with the status counts and a flag ``budget_limited``:
some lane stopped on the evaluation budget (``--max-evals`` per pass; the
paper allows 5e6) with Phi above the loosest threshold, so more evaluations
could have added ground states. Each verdict uses the same test at its own
threshold (``budget_limited_at``).

Expected: >= 5 successes (of 50, scaled to ``--starts``) at phi_max and at
phi_max - 0.02; at phi_max + 0.02 fewer than 5 (the paper found none at
phi_max + 0.01 for any of its N). ``meets_criterion`` reports that fact
per threshold; the label adds budget and sampling error. Any count that
more evaluations could change (a shortfall at or below phi_max, too few
ground states above it) is "inconclusive (budget)" when a lane stopped on
the budget (D-179). Otherwise the paper's side "agrees", and the wrong side
"disagrees" only if an exact one-sided binomial test at 5 % rejects the
boundary success rate 5/50, else "inconclusive (sampling)" (D-184); at 50
starts, "disagrees" needs k <= 1 at or below phi_max, k >= 10 above. A
Wilson 95 % interval of the success rate is reported per threshold. A lane
that stalls (failed line search, stagnation, step floor, non-finite energy)
is a final non-ground state, as in the paper's criterion (iii); the count of
stalled lanes and their largest final energy are reported next to the
budget count (D-183). A budget-limited case is rerun with a larger
``--max-evals``. The Table I contact numbers are for N = 1000 (d = 1) and
4000 (d = 2, 3), so the N = 400 values
are compared, not required to agree. A disagreement is a result to report
(a defect, or a difference of minimizer: this package's L-BFGS stops at
Phi < tol or on its evaluation budget, the paper's also at 5e6 evaluations
or a mean displacement below 1e-15 rho^(-1/d)); it is not tuned away. chi
maps to K by the thermodynamic-limit relation of the command line; the
nominal chi and the realised chi = M / (d (N - 1)) at N = 400 are logged.

    JAX_PLATFORMS=cpu python benchmarks/softcore_paper_checks.py --device cpu \
        --out benchmarks/results_softcore_paper.json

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
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ----- numerics -----
import jax
import numpy as np

# ----- project -----
from xla_cco.cli import packing
from xla_cco.minimize.result import STATUS_BUDGET, STATUS_ENERGY_TOL, STATUS_GRAD_TOL

# ============================================================
# CONSTANTS (Table I of Kim and Torquato 2025)
# ============================================================

# phi_max(chi, d): maximal packing fraction of the soft-core ground states,
# Table I (N = 1000 in d = 1; N = 4000 in d = 2, 3). Read from the PDF text.
TABLE_I_PHI_MAX: Dict[Tuple[int, float], float] = {
    (1, 0.0025): 1.00,
    (1, 0.10): 1.00,
    (1, 0.20): 1.00,
    (1, 0.30): 1.00,
    (1, 0.35): 1.00,
    (1, 0.40): 1.00,
    (1, 0.45): 1.00,
    (2, 0.0025): 0.86,
    (2, 0.10): 0.82,
    (2, 0.20): 0.79,
    (2, 0.30): 0.77,
    (2, 0.35): 0.76,
    (2, 0.40): 0.73,
    (2, 0.45): 0.67,
    (3, 0.0025): 0.63,
    (3, 0.10): 0.61,
    (3, 0.20): 0.58,
    (3, 0.30): 0.55,
    (3, 0.35): 0.53,
    (3, 0.40): 0.50,
    (3, 0.45): 0.47,
}
# Z(r = sigma^+): mean contact number per particle at phi_max, Table I (the
# standard error in the last digits is in parentheses in the paper).
TABLE_I_CONTACT: Dict[Tuple[int, float], float] = {
    (1, 0.0025): 2.0,
    (1, 0.10): 2.0,
    (1, 0.20): 2.0,
    (1, 0.30): 2.0,
    (1, 0.35): 2.0,
    (1, 0.40): 2.0,
    (1, 0.45): 2.0,
    (2, 0.0025): 4.418,
    (2, 0.10): 3.037,
    (2, 0.20): 1.625,
    (2, 0.30): 1.389,
    (2, 0.35): 1.197,
    (2, 0.40): 0.781,
    (2, 0.45): 0.302,
    (3, 0.0025): 5.906,
    (3, 0.10): 4.388,
    (3, 0.20): 2.960,
    (3, 0.30): 1.975,
    (3, 0.35): 1.514,
    (3, 0.40): 0.975,
    (3, 0.45): 0.600,
}
PAPER_MIN_SUCCESS: int = 5  # ground states out of 50 that define phi_max
BOUNDARY_RATE: float = PAPER_MIN_SUCCESS / 50.0  # success rate at the criterion
TEST_LEVEL: float = 0.05  # one-sided exact binomial test of BOUNDARY_RATE (D-184)
WILSON_Z: float = 1.959963984540054  # 95 % two-sided normal quantile
FIG1_CASE: Tuple[int, float, float] = (2, 0.30, 0.77)  # Fig. 1 of the paper
CHECKED: Tuple[Tuple[int, float], ...] = (
    (1, 0.30),
    (2, 0.30),
    (2, 0.45),
    (3, 0.30),
    (3, 0.45),
)
OFFSETS: Tuple[float, ...] = (-0.02, 0.0, 0.02)
SMALL_CASES: Tuple[Tuple[int, float, float], ...] = ((1, 0.30, 0.9), (2, 0.30, 0.5))
# ground-state thresholds (D-170): the package default; the paper prints
# Phi < 7 chi x 10^-20 (``thresholds``); 7e-20 is a looser sensitivity check
PACKAGE_TOL: float = 1e-20
SENSITIVITY_TOL: float = 7e-20

# ============================================================
# CASES
# ============================================================


def make_cases(small: bool) -> List[Dict[str, Any]]:
    """Return the (label, d, chi, phi, offset) cases; Fig. 1 once (it is phi_max)."""
    if small:
        return [
            dict(label="smoke", d=d, chi=c, phi=p, offset=None, tag=_tag(d, c, p))
            for d, c, p in SMALL_CASES
        ]
    cases: List[Dict[str, Any]] = []
    for d, chi in CHECKED:
        phi_max = TABLE_I_PHI_MAX[(d, chi)]
        for off in OFFSETS:
            label = "phi_max" if off == 0.0 else f"phi_max{off:+.2f}"
            if (d, chi, round(phi_max + off, 6)) == FIG1_CASE:
                label += "+fig1"
            phi = round(phi_max + off, 6)
            cases.append(
                dict(
                    label=label,
                    d=d,
                    chi=chi,
                    phi=phi,
                    offset=off,
                    tag=_tag(d, chi, phi),
                )
            )
    assert any("fig1" in c["label"] for c in cases), "Fig. 1 case included"
    return cases


def _tag(d: int, chi: float, phi: float) -> str:
    """Return the tag of a case (its --cases name and output prefix)."""
    return f"d{d}_chi{chi:.2f}_phi{phi:.2f}"


def thresholds(chi: float) -> Dict[str, float]:
    """Return the three ground-state thresholds of D-170, by name."""
    assert 0.0 < chi < 1.0, "chi in (0, 1)"
    return {
        "1e-20": PACKAGE_TOL,
        "7chi_e-20": 1e-20 * 7.0 * chi,
        "7e-20": SENSITIVITY_TOL,
    }


def strict_tol(chi: float) -> float:
    """Return the minimisation tolerance min(1e-20, 7 chi 1e-20)."""
    out = min(thresholds(chi).values())
    assert out > 0.0, "a positive tolerance"
    return out


def success_counts(energy: Any, levels: Dict[str, float]) -> Dict[str, int]:
    """Return the number of finite final energies below each threshold."""
    e = np.asarray(energy, dtype=np.float64)
    assert e.ndim == 1, "one energy per start"
    finite = np.isfinite(e)
    return {k: int(np.sum(finite & (e < v))) for k, v in levels.items()}


def is_budget_limited(energy: Any, status: Any, loosest: float) -> bool:
    """Return True if a lane stopped on the budget with Phi >= ``loosest``."""
    e = np.asarray(energy, dtype=np.float64)
    st = np.asarray(status)
    assert e.shape == st.shape, "one status per energy"
    return bool(np.any((st == STATUS_BUDGET) & ~(e < loosest)))


def lane_summary(energy: Any, status: Any, loosest: float) -> Dict[str, Any]:
    """Return the budget stops, the stalls and the stalls' largest energy.

    A lane with Phi >= ``loosest`` (or non-finite) stopped on the budget, or
    stalled: any status other than the budget, the energy tolerance and the
    gradient tolerance (failed line search, stagnation, step floor). Stalls
    are final non-ground states (D-183); NaN counts as +inf.
    """
    e = np.asarray(energy, dtype=np.float64)
    st = np.asarray(status)
    assert e.shape == st.shape and e.ndim == 1, "one status per energy"
    above = ~(e < loosest)
    final = (st == STATUS_ENERGY_TOL) | (st == STATUS_GRAD_TOL)
    budget = above & (st == STATUS_BUDGET)
    stalled = above & ~final & (st != STATUS_BUDGET)
    worst = np.where(np.isnan(e[stalled]), np.inf, e[stalled])
    return {
        "n_budget": int(budget.sum()),
        "n_stalled": int(stalled.sum()),
        "stalled_max_energy": float(worst.max()) if worst.size else None,
    }


def binomial_tail(k: int, n: int, p: float, upper: bool) -> float:
    """Return P(X >= k) if ``upper`` else P(X <= k), X ~ Binomial(n, p)."""
    assert 0 <= k <= n and 0.0 <= p <= 1.0, "0 <= k <= n, p in [0, 1]"
    ks = range(k, n + 1) if upper else range(0, k + 1)
    out = math.fsum(math.comb(n, j) * p**j * (1.0 - p) ** (n - j) for j in ks)
    return min(1.0, out)


def wilson_interval(k: int, n: int) -> Tuple[float, float]:
    """Return the Wilson 95 % interval of a success rate k / n."""
    assert n >= 1 and 0 <= k <= n, "0 <= k <= n, n >= 1"
    z2 = WILSON_Z**2
    centre = (k + z2 / 2.0) / (n + z2)
    half = WILSON_Z * math.sqrt(k * (n - k) / n + z2 / 4.0) / (n + z2)
    return max(0.0, centre - half), min(1.0, centre + half)


def meets_criterion(
    offset: Optional[float], n_success: int, starts: int
) -> Optional[bool]:
    """Return whether the count is on the paper's side (None if no offset).

    At phi_max and below the paper needs >= 5 of 50 (scaled to ``starts``);
    above phi_max it expects fewer.
    """
    assert starts >= 1 and 0 <= n_success <= starts, "0 <= successes <= starts"
    if offset is None:
        return None
    enough = n_success >= BOUNDARY_RATE * starts
    return enough if offset <= 0.0 else not enough


def verdict(
    offset: Optional[float], n_success: int, starts: int, budget_limited: bool
) -> Optional[str]:
    """Return "agrees", "disagrees", "inconclusive (budget)" or "inconclusive
    (sampling)" (None if n/a).

    On the paper's side (``meets_criterion``): "agrees", except a count below
    the criterion above phi_max when a lane stopped on the budget (more
    evaluations could add ground states, D-179). On the wrong side: at or
    below phi_max a budget stop makes it "inconclusive (budget)"; above it a
    surplus is final. Then "disagrees" only if the exact one-sided binomial
    test rejects the boundary rate 5/50 at 5 %, else "inconclusive
    (sampling)" (D-184). Lanes that stall are final non-ground states
    (D-183), counted by ``lane_summary``.
    """
    meets = meets_criterion(offset, n_success, starts)
    if meets is None or offset is None:
        return None
    below = offset <= 0.0
    if budget_limited and (meets != below):
        return "inconclusive (budget)"
    if meets:
        return "agrees"
    tail = binomial_tail(n_success, starts, BOUNDARY_RATE, upper=not below)
    return "disagrees" if tail < TEST_LEVEL else "inconclusive (sampling)"


def _argv(case: Dict[str, Any], args: argparse.Namespace) -> List[str]:
    """Return the packing command line of one case."""
    argv = ["--dim", str(case["d"]), "--chi", str(case["chi"])]
    argv += ["--phi", str(case["phi"]), "--poisson", str(args.n), str(args.starts)]
    argv += ["--seed", str(args.seed), "--tol", repr(strict_tol(case["chi"]))]
    argv += ["--max-evals", str(args.max_evals), "--batch-size", str(args.starts)]
    argv += ["--device", args.device, "--save", str(Path(args.work_dir) / case["tag"])]
    return argv


def run_case(case: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Relax one case with the packing command line; return its report row."""
    log = packing.run(packing.build_parser().parse_args(_argv(case, args)))
    arrays = np.load(Path(args.work_dir) / f"{case['tag']}_packing.npz")
    levels = thresholds(case["chi"])
    counts = success_counts(arrays["energy"], levels)
    limited = is_budget_limited(arrays["energy"], arrays["status"], SENSITIVITY_TOL)
    limited_at = {
        k: is_budget_limited(arrays["energy"], arrays["status"], v)
        for k, v in levels.items()
    }
    lanes = lane_summary(arrays["energy"], arrays["status"], SENSITIVITY_TOL)
    key = (case["d"], case["chi"])
    rmin = log["min_pair_distance"]
    contact = log["mean_contact_number"]
    return {
        **case,
        "n": args.n,
        "starts": args.starts,
        "max_evals": args.max_evals,
        "chi_nominal": case["chi"],
        "chi_realised": log["chi"],
        "M": log["M"],
        "sigma": log["sigma"],
        "tol": log["tol"],
        "energies": [float(e) for e in arrays["energy"]],
        "thresholds": levels,
        "n_success": log["n_success"],
        "n_success_at": counts,
        "status_counts": log["status_counts"],
        "budget_limited": limited,
        "budget_limited_at": limited_at,
        **lanes,
        "meets_criterion": {
            k: meets_criterion(case["offset"], c, args.starts)
            for k, c in counts.items()
        },
        "verdict": {
            k: verdict(case["offset"], c, args.starts, limited_at[k])
            for k, c in counts.items()
        },
        "wilson95": {k: wilson_interval(c, args.starts) for k, c in counts.items()},
        "rmin_over_sigma": None if rmin is None else rmin["min"] / log["sigma"],
        "contact_measured": None if contact is None else contact["mean"],
        "contact_table_i": TABLE_I_CONTACT.get(key),
        "phi_max_table_i": TABLE_I_PHI_MAX.get(key),
        "relax_seconds": log["wall_seconds"]["relax"],
    }


def summarize_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return one short line per case: counts and verdict per threshold."""
    keys = (
        "tag",
        "label",
        "n_success_at",
        "wilson95",
        "budget_limited",
        "n_budget",
        "n_stalled",
        "stalled_max_energy",
        "meets_criterion",
        "verdict",
    )
    assert all(set(keys) <= set(row) for row in rows), "complete report rows"
    return [{k: row[k] for k in keys} for row in rows]


def select_cases(
    cases: List[Dict[str, Any]], tags: Optional[List[str]]
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Return (the cases named by ``tags``, all if None; the unknown tags)."""
    assert all("tag" in c for c in cases), "every case has a tag"
    if tags is None:
        return cases, []
    known = {c["tag"] for c in cases}
    unknown = [t for t in tags if t not in known]
    return [c for c in cases if c["tag"] in tags], unknown


# ============================================================
# __main__
# ============================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=["cpu", "gpu"], required=True)
    ap.add_argument("--out", default=None, help="JSON output path")
    ap.add_argument(
        "--work-dir",
        required=True,
        help="directory of the packing outputs (outside the repository)",
    )
    ap.add_argument("--n", type=int, default=400, help="particles per start")
    ap.add_argument("--starts", type=int, default=50, help="starts per case")
    ap.add_argument("--seed", type=int, default=0, help="seed of the starts")
    ap.add_argument(
        "--max-evals",
        type=int,
        default=100_000,
        help="L-BFGS evaluations per pass (default 1e5; the paper allows 5e6)",
    )
    ap.add_argument(
        "--cases",
        nargs="+",
        default=None,
        help="rerun only these case tags, e.g. d2_chi0.30_phi0.77 (default: all)",
    )
    ap.add_argument("--small", action="store_true", help="tiny cases (smoke test)")
    cli = ap.parse_args()
    if cli.n < 2 or cli.starts < 1 or cli.max_evals < 1:
        print(
            "ERROR: need --n >= 2, --starts >= 1, --max-evals >= 1",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)
    todo, unknown = select_cases(make_cases(cli.small), cli.cases)
    if unknown:
        print(f"ERROR: unknown case tags {unknown}", file=sys.stderr, flush=True)
        sys.exit(1)

    # =========================================================
    # RUN
    # =========================================================
    rows = []
    for item in todo:
        row = run_case(item, cli)
        rows.append(row)
        print(json.dumps(row), flush=True)
    summary = summarize_rows(rows)
    for line in summary:
        print(json.dumps(line), flush=True)

    # =========================================================
    # WRITE
    # =========================================================
    payload = {
        "paper": "Kim and Torquato, J. Chem. Phys. 163, 024902 (2025), Table I",
        "date": datetime.date.today().isoformat(),
        "jax": jax.__version__,
        "args": vars(cli),
        "criterion": (
            "the paper prints Phi < 7 chi x 10^-20; counts also at 1e-20 "
            "(package default) and 7e-20 (looser sensitivity check)"
        ),
        "summary": summary,
        "results": rows,
    }
    if cli.out:
        with open(cli.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1)
        print(f"wrote {cli.out}", flush=True)
