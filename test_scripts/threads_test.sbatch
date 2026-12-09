#!/bin/bash
#SBATCH --job-name=integral_threads_test
#SBATCH --partition=cascade
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=00:10:00
#SBATCH --output=logs/threads_test_%j.out
#SBATCH --error=logs/threads_test_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"

MODE="${MODE:-pthreads}"
[[ "$MODE" == pthreads || "$MODE" == openmp ]] || {
  echo 'MODE must be pthreads or openmp' >&2
  exit 2
}

if [[ -f /etc/profile.d/modules-basis.sh ]]; then
  source /etc/profile.d/modules-basis.sh
fi
module load compiler/gcc/11

if [[ "$MODE" == pthreads ]]; then
  APP="$PWD/c_pthread"
else
  APP="$PWD/c_openmp"
fi
[[ -x "$APP" ]] || { echo "Missing executable $APP" >&2; exit 2; }

OUTDIR="$PWD/results"
mkdir -p "$OUTDIR"
cd "$OUTDIR"

export OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close
printf 'Test: %s, job=%s, node=%s, N=100\n' \
  "$MODE" "$SLURM_JOB_ID" "$SLURM_JOB_NODELIST"

for p in 1 2 4; do
  export OMP_NUM_THREADS="$p"
  echo "Running $MODE with p=$p"
  srun --nodes=1 --ntasks=1 --cpus-per-task="$p" --cpu-bind=cores "$APP" "$p"
done

echo "Finished $MODE. CSV in $OUTDIR"
