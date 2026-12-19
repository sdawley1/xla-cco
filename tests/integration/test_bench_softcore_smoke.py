#!/usr/bin/env python3

"""
Smoke tests: the soft-core benchmark and paper-check scripts run end to end
with tiny sizes on the CPU, and the GPU SLURM script follows the repository
rules (submit directory, GPU guard, nothing written to /tmp).

Samuel J. Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, List

# ----- testing -----
import pytest

# ============================================================
# HELPERS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks" / "bench_softcore.py"
PAPER = ROOT / "benchmarks" / "softcore_paper_checks.py"
SLURM = ROOT / "slurm" / "bench_softcore_gpu.slurm"


def _load(path: Path) -> Any:
    """Import a benchmark script as a module (it is not a package)."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(cmd: List[str]) -> subprocess.CompletedProcess:  # type: ignore[type-arg]
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    return subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)


# ============================================================
# TESTS
# ============================================================


@pytest.mark.low
def test_bench_softcore_smoke(tmp_path: Path) -> None:
    out = tmp_path / "res.json"
    cmd = [sys.executable, str(BENCH), "--device", "cpu", "--small", "--reps", "1"]
    proc = _run(cmd + ["--no-isolate", "--out", str(out)])
    assert proc.returncode == 0, proc.stderr[-1500:]
    data = json.loads(out.read_text())
    rows = data["results"]
    assert {(r["term"], r["d"]) for r in rows} == {
        (t, d) for t in ("stealthy", "pairs", "cells") for d in (1, 2, 3)
    }
    assert all(r["run_s"] > 0 and r["peak_mem_mb"] > 0 for r in rows)
    assert set(data["crossover_n"]) == {"1", "2", "3"}
    # the cell list and all pairs time the same energy
    by = {(r["term"], r["d"], r["n"]): r["energy"] for r in rows}
    for d in (1, 2, 3):
        for n in (64, 128):
            pairs, cells = by[("pairs", d, n)], by[("cells", d, n)]
            assert abs(cells - pairs) <= 1e-12 * max(1.0, abs(pairs))


@pytest.mark.low
def test_bench_grid_can_place_the_crossover_below_1000() -> None:
    """D-169: N = 128, 256, 512 are measured, so crossover_n can be below 1000."""
    bench = _load(BENCH)
    assert {128, 256, 512} <= set(bench.SIZES) and max(bench.SIZES) == 64_000
    assert bench.SMALL_SIZES == (64, 128), "the smoke test stays small"
    ms = {"pairs": (0.5, 0.5, 2.4, 9.0), "cells": (0.9, 0.2, 1.8, 1.2)}
    rows = [
        {"term": term, "d": d, "n": n, "run_s": t * 1e-3 * d}
        for d in (1, 2, 3)
        for term, times in ms.items()
        for n, t in zip((128, 256, 512, 1000), times, strict=True)
    ]
    assert bench.crossover(rows) == {1: 256, 2: 256, 3: 256}
    slow = [r for r in rows if not (r["d"] == 3 and r["n"] == 256)]
    slow.append({"term": "pairs", "d": 3, "n": 256, "run_s": 1e-6})
    slow.append({"term": "cells", "d": 3, "n": 256, "run_s": 2e-6})
    assert bench.crossover(slow)[3] == 512


@pytest.mark.low
def test_paper_checks_smoke(tmp_path: Path) -> None:
    """Both small cases (via --cases); every field of D-170 is written."""
    out = tmp_path / "paper.json"
    cmd = [sys.executable, str(PAPER), "--device", "cpu", "--small", "--n", "30"]
    cmd += ["--starts", "2", "--max-evals", "3000", "--work-dir", str(tmp_path / "w")]
    tags = ["d1_chi0.30_phi0.90", "d2_chi0.30_phi0.50"]
    cmd += ["--cases", *tags]
    proc = _run(cmd + ["--out", str(out)])
    assert proc.returncode == 0, proc.stderr[-1500:]
    payload = json.loads(out.read_text())
    rows = payload["results"]
    assert [r["tag"] for r in rows] == tags
    for row in rows:
        assert row["n"] == 30 and row["contact_table_i"] is not None
        assert row["chi_nominal"] == 0.30 and 0.0 < row["chi_realised"] < 1.0
        assert row["tol"] == 1e-20 and len(row["energies"]) == 2
        counts = [row["n_success_at"][k] for k in ("1e-20", "7chi_e-20", "7e-20")]
        assert 0 <= counts[0] <= counts[1] <= counts[2] <= 2, counts
        assert sum(row["status_counts"].values()) == 2
        assert isinstance(row["budget_limited"], bool)
        assert row["verdict"] == {"1e-20": None, "7chi_e-20": None, "7e-20": None}
        assert row["meets_criterion"] == row["verdict"]
        assert set(row["wilson95"]) == set(row["verdict"])
        assert 0 <= row["n_budget"] + row["n_stalled"] <= 2
        if row["n_success"]:
            assert row["rmin_over_sigma"] >= 1.0 - 1e-10
    assert [line["tag"] for line in payload["summary"]] == tags
    keys = {"n_budget", "n_stalled", "stalled_max_energy", "wilson95"}
    assert keys <= set(payload["summary"][0]), payload["summary"][0]
    assert "7 chi x 10^-20" in payload["criterion"]
    cmd = cmd[: -len(tags) - 1]
    bad = _run(cmd + ["--cases", "no_such_case", "--out", str(out)])
    assert bad.returncode == 1 and "no_such_case" in bad.stderr


@pytest.mark.low
def test_paper_checks_thresholds_and_verdicts() -> None:
    """D-170 thresholds; verdicts with budget (D-179), stalls (D-183) and
    sampling error (D-184)."""
    pc = _load(PAPER)
    assert pc.thresholds(0.30) == pytest.approx(
        {"1e-20": 1e-20, "7chi_e-20": 2.1e-20, "7e-20": 7e-20}, rel=1e-15
    )
    assert pc.strict_tol(0.30) == 1e-20
    assert pc.strict_tol(0.10) == pytest.approx(7e-21, rel=1e-15)
    energy = [5e-21, 1.5e-20, 5e-20, 1e-3]
    assert pc.success_counts(energy, pc.thresholds(0.30)) == {
        "1e-20": 1,
        "7chi_e-20": 2,
        "7e-20": 3,
    }
    budget, done = 3, 1
    assert pc.is_budget_limited([1e-21, 5e-20, 1e-5], [done, budget, budget], 7e-20)
    assert not pc.is_budget_limited([1e-21, 5e-20], [done, budget], 7e-20)
    assert not pc.is_budget_limited([1e-21, 1e-5], [done, 5], 7e-20)
    need_5 = 50  # starts: 5 of 50, as in the paper
    # D-184: paper's side agrees; wrong side is "disagrees" only when an exact
    # one-sided binomial test at 5 % rejects the boundary rate 5/50; at
    # n = 50 that is k <= 1 at or below phi_max and k >= 10 above it
    below = [pc.verdict(0.0, k, need_5, False) for k in range(7)]
    assert (
        below == ["disagrees"] * 2 + ["inconclusive (sampling)"] * 3 + ["agrees"] * 2
    ), below
    above = [pc.verdict(0.02, k, need_5, False) for k in range(12)]
    assert (
        above == ["agrees"] * 5 + ["inconclusive (sampling)"] * 5 + ["disagrees"] * 2
    ), above
    assert pc.verdict(-0.02, 1, need_5, False) == "disagrees"
    assert pc.verdict(0.0, 1, need_5, True) == "inconclusive (budget)"
    assert pc.verdict(-0.02, 2, need_5, True) == "inconclusive (budget)"
    assert pc.verdict(0.0, 5, need_5, True) == "agrees"
    # D-179: above phi_max, too few successes agree only without a budget
    # stop; a surplus is final whatever the budget (more evaluations add)
    assert pc.verdict(0.02, 0, need_5, True) == "inconclusive (budget)"
    assert pc.verdict(0.02, 4, need_5, True) == "inconclusive (budget)"
    assert pc.verdict(0.02, 6, need_5, True) == "inconclusive (sampling)"
    assert pc.verdict(0.02, 10, need_5, True) == "disagrees"
    assert pc.verdict(None, 0, need_5, False) is None
    # small n (the smoke test's starts = 2): the tails come from math.comb
    assert pc.verdict(0.0, 0, 2, False) == "inconclusive (sampling)"  # 0.81
    assert pc.verdict(0.02, 1, 2, False) == "inconclusive (sampling)"  # 0.19
    assert pc.verdict(0.02, 2, 2, False) == "disagrees"  # 0.01
    assert pc.binomial_tail(1, 50, 0.1, upper=False) == pytest.approx(
        0.9**50 + 50 * 0.1 * 0.9**49, rel=1e-12
    )
    assert pc.binomial_tail(10, 50, 0.1, upper=True) < 0.05
    assert pc.binomial_tail(9, 50, 0.1, upper=True) > 0.05
    assert pc.binomial_tail(0, 7, 0.3, upper=True) == pytest.approx(1.0, rel=1e-14)
    assert [pc.meets_criterion(o, k, 50) for o, k in ((0.0, 5), (0.0, 4))] == [
        True,
        False,
    ]
    assert [pc.meets_criterion(0.02, k, 50) for k in (4, 5)] == [True, False]
    assert pc.meets_criterion(None, 3, 50) is None
    lo, hi = pc.wilson_interval(5, 50)
    assert (lo, hi) == pytest.approx((0.04347, 0.21360), abs=5e-5)
    assert pc.wilson_interval(0, 50)[0] == 0.0 and pc.wilson_interval(50, 50)[1] == 1.0
    # D-183: stalls (failed line search, stagnation, step floor, non-finite)
    # are final non-ground states, counted next to the budget stops
    lanes = pc.lane_summary(
        [1e-21, 5e-20, 1e-5, 2e-3, 4e-4, 1e-9, float("nan")],
        [1, 3, 3, 5, 4, 6, 2],
        7e-20,
    )
    assert lanes == {
        "n_budget": 1,
        "n_stalled": 3,
        "stalled_max_energy": float("inf"),
    }, lanes
    assert pc.lane_summary([2e-3, 4e-4], [5, 2], 7e-20)["stalled_max_energy"] == 2e-3
    assert pc.lane_summary([1e-21], [1], 7e-20)["stalled_max_energy"] is None
    assert "stall" in str(pc.verdict.__doc__) and "final" in str(pc.verdict.__doc__)
    help_text = " ".join(_run([sys.executable, str(PAPER), "--help"]).stdout.split())
    assert "5e6" in help_text and "--cases" in help_text
    doc = " ".join(str(pc.__doc__).split())
    assert "prints Phi < 7 chi x 10^-20" in doc and "ambiguous" not in doc


@pytest.mark.low
def test_paper_checks_hold_table_i() -> None:
    """The Table I constants: 7 chi per d; d = 1 at phi_max = 1 and Z = 2."""
    sys.path.insert(0, str(PAPER.parent))
    try:
        import softcore_paper_checks as pc
    finally:
        sys.path.pop(0)
    assert len(pc.TABLE_I_PHI_MAX) == len(pc.TABLE_I_CONTACT) == 21
    assert (
        pc.TABLE_I_PHI_MAX[(2, 0.30)] == 0.77 and pc.TABLE_I_PHI_MAX[(3, 0.45)] == 0.47
    )
    assert all(pc.TABLE_I_PHI_MAX[(1, c)] == 1.0 for c in (0.0025, 0.30, 0.45))
    cases = pc.make_cases(small=False)
    assert len(cases) == 15 and sum("fig1" in c["label"] for c in cases) == 1
    assert len({c["tag"] for c in cases}) == 15, "--cases tags are unique"


@pytest.mark.low
def test_slurm_script_rules() -> None:
    text = SLURM.read_text()
    assert "SLURM_SUBMIT_DIR" in text and "scripts/gpu_assert.py" in text
    assert "--gres=gpu:1" in text and "export TMPDIR=" in text
    code = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    assert not any(re.search(r"(?<![\w}])/tmp\b", ln) for ln in code), "no /tmp"
    assert "results_softcore_gpu.json" in text and "results_softcore_paper.json" in text
    # D-171: interpreter from XLA_CCO_PYTHON, called directly (no uv run)
    assert 'PY="${XLA_CCO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv-cuda/bin/python}"' in text
    assert not any("uv run" in ln for ln in code), "no uv run"
    assert '"${PY}" scripts/gpu_assert.py' in text
    assert sum('"${PY}" benchmarks/' in ln for ln in code) == 2
    assert 'export PYTHONPATH="${SLURM_SUBMIT_DIR}/src"' in text


def _slurm_dry_run(submit_dir: Path, scratch: Path) -> Any:
    """Run the SLURM script's checks with bash (DRY_RUN=1: no guard, no job)."""
    env = {
        **os.environ,
        "SLURM_SUBMIT_DIR": str(submit_dir),
        "XLA_CCO_PYTHON": sys.executable,
        "JOB_SCRATCH": str(scratch),
        "DRY_RUN": "1",
    }
    env.pop("PYTHONPATH", None)
    cmd = ["bash", str(SLURM)]
    return subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)


@pytest.mark.low
def test_slurm_script_checks_the_package(tmp_path: Path) -> None:
    """D-171: runs from a tree without .venv-cuda; aborts on a foreign xla_cco."""
    ok = _slurm_dry_run(ROOT, tmp_path / "job")
    assert ok.returncode == 0, ok.stderr[-1500:]
    assert f"xla_cco: {ROOT}/src/xla_cco/__init__.py" in ok.stdout, ok.stdout
    (tmp_path / "other").mkdir()
    bad = _slurm_dry_run(tmp_path / "other", tmp_path / "job2")
    assert bad.returncode == 1, bad.stdout + bad.stderr
    assert "not under" in bad.stderr or "No module named" in bad.stderr, bad.stderr
