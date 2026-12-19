#!/bin/bash
#SBATCH --job-name=xla-cco-bench-softcore-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.out
# Soft-core benchmarks on a Della GPU (Kim-Torquato soft core, xla_cco.softcore):
#   PART=speed  benchmarks/bench_softcore.py -> benchmarks/results_softcore_gpu.json
#   PART=paper  benchmarks/softcore_paper_checks.py -> benchmarks/results_softcore_paper.json
#   PART=all    both (default)
# Submit from the root of the tree to benchmark (its src/ is imported):
#   sbatch slurm/bench_softcore_gpu.slurm
#   sbatch --export=ALL,PART=speed slurm/bench_softcore_gpu.slurm
# Interpreter: XLA_CCO_PYTHON, default ${SLURM_SUBMIT_DIR}/.venv-cuda/bin/python.
# From a worktree without its own .venv-cuda, point it at another tree's env:
#   sbatch --export=ALL,XLA_CCO_PYTHON=/path/to/xla-cco/.venv-cuda/bin/python \
#       slurm/bench_softcore_gpu.slurm
# The job prints xla_cco.__file__ and aborts unless it is under SLURM_SUBMIT_DIR.
# DRY_RUN=1 stops after those checks (no GPU guard, no benchmark).
# The --time above is a first estimate; resize it to ~1.5x the measured run.
# The paper checks write ConfigPacks and logs to JOB_SCRATCH (outside the
# repository, never /tmp). The CPU counterpart of the speed benchmark (an
# 8-core CPU job, not this script):
#   JAX_PLATFORMS=cpu .venv/bin/python benchmarks/bench_softcore.py --device cpu \
#       --out benchmarks/results_softcore_cpu.json
# Compute nodes are offline: sync the GPU env once on a login node first:
#   UV_PROJECT_ENVIRONMENT=.venv-cuda uv sync --dev --extra cuda --locked
# Samuel J. Dawley, 12/2026
set -euo pipefail
export JAX_PLATFORMS=cuda
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the root of the tree}"
export PYTHONPATH="${SLURM_SUBMIT_DIR}/src"
PY="${XLA_CCO_PYTHON:-${SLURM_SUBMIT_DIR}/.venv-cuda/bin/python}"

PART="${PART:-all}"
case "${PART}" in
    speed|paper|all) ;;
    *) echo "ERROR: PART must be speed, paper or all, got '${PART}'." >&2; exit 1 ;;
esac
JOB_SCRATCH="${JOB_SCRATCH:-/scratch/gpfs/TORQUATO/${USER}/xla-cco-softcore-bench/${SLURM_JOB_ID:-manual}}"
mkdir -p "${JOB_SCRATCH}/tmp"
export TMPDIR="${JOB_SCRATCH}/tmp"  # temporary files stay in the job scratch

if [ ! -x "${PY}" ]; then
    echo "ERROR: interpreter ${PY} missing; set XLA_CCO_PYTHON or sync .venv-cuda (see header)." >&2
    exit 1
fi
echo "python: ${PY}"

# ----- the package under test must be this tree's src/ -----
PKG="$(JAX_PLATFORMS=cpu "${PY}" -c 'import xla_cco; print(xla_cco.__file__)')" || {
    echo "ERROR: ${PY} cannot import xla_cco from ${PYTHONPATH}." >&2
    exit 1
}
echo "xla_cco: ${PKG}"
case "${PKG}" in
    "${SLURM_SUBMIT_DIR}"/*) ;;
    *) echo "ERROR: xla_cco is ${PKG}, not under ${SLURM_SUBMIT_DIR}; aborting." >&2; exit 1 ;;
esac
if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "DRY_RUN=1: checks passed; no guard, no benchmark."
    exit 0
fi

# ----- fail fast: abort before any long step if no GPU is visible -----
"${PY}" scripts/gpu_assert.py || {
    echo "ERROR: GPU guard failed; aborting." >&2
    exit 1
}
nvidia-smi --query-gpu=name,memory.total --format=csv

# ============================================================
# RUN
# ============================================================
if [ "${PART}" = speed ] || [ "${PART}" = all ]; then
    "${PY}" benchmarks/bench_softcore.py --device gpu \
        --out benchmarks/results_softcore_gpu.json
fi
if [ "${PART}" = paper ] || [ "${PART}" = all ]; then
    "${PY}" benchmarks/softcore_paper_checks.py --device gpu \
        --work-dir "${JOB_SCRATCH}/paper" --out benchmarks/results_softcore_paper.json
fi

echo "Done."
