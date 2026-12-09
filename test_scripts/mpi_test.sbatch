#!/bin/bash
#SBATCH --job-name=integral_mpi_test
#SBATCH --partition=cascade
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=00:10:00
#SBATCH --output=logs/mpi_test_%j.out
#SBATCH --error=logs/mpi_test_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"

MODE="${MODE:-c_mpi}"
[[ "$MODE" == c_mpi || "$MODE" == python_mpi ]] || {
  echo 'MODE must be c_mpi or python_mpi' >&2
  exit 2
}

if [[ -f /etc/profile.d/modules-basis.sh ]]; then
  source /etc/profile.d/modules-basis.sh
fi
module load compiler/gcc/11
module load mpi/openmpi/4.1.6/gcc/11
module load python/3.10

PROJECT_DIR="$PWD"
if [[ "$MODE" == c_mpi ]]; then
  APP="$PROJECT_DIR/c_mpi_tests"
  [[ -x "$APP" ]] || { echo "Missing executable $APP" >&2; exit 2; }
  CMD=("$APP")
else
  PYTHON="$HOME/venv_mpi/bin/python"
  APP="$PROJECT_DIR/zadanie/python_mpi_tests.py"
  [[ -x "$PYTHON" && -f "$APP" ]] || {
    echo "Missing Python or Python test source" >&2
    exit 2
  }
  CMD=("$PYTHON" "$APP")
fi

OUTDIR="$PROJECT_DIR/results"
mkdir -p "$OUTDIR"
export TEST_CSV="$OUTDIR/${MODE}_job${SLURM_JOB_ID}.csv"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$OUTDIR"
printf 'Verification: %s, job=%s, node=%s, N=100\n' \
  "$MODE" "$SLURM_JOB_ID" "$SLURM_JOB_NODELIST"

for p in 1 2 4; do
  echo "Running $MODE with p=$p"
  mpirun --map-by slot --bind-to core -np "$p" "${CMD[@]}" 100 1
done

echo "Finished $MODE. CSV: $TEST_CSV"
