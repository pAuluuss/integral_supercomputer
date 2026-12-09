#!/bin/bash
#SBATCH --job-name=integral_threads
#SBATCH --partition=cascade
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --output=logs/threads_%j.out
#SBATCH --error=logs/threads_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"

MODE="${MODE:-pthreads}"
N="${N:-1000000}"
P_START="${P_START:-1}"
P_END="${P_END:-48}"

[[ "$MODE" == pthreads || "$MODE" == openmp ]] || { echo 'MODE: pthreads or openmp required' >&2; exit 2; }
[[ "$N" =~ ^[0-9]+$ ]] && (( N>=2 && N%2==0 )) || { echo 'N must be even and >=2' >&2; exit 2; }
[[ "$P_START" =~ ^[0-9]+$ && "$P_END" =~ ^[0-9]+$ ]] && (( 1<=P_START && P_START<=P_END && P_END<=48 )) || { echo 'P_START/P_END must fit 1..48' >&2; exit 2; }

if [[ -f /etc/profile.d/modules-basis.sh ]]; then source /etc/profile.d/modules-basis.sh; fi
module load compiler/gcc/11

if [[ "$MODE" == pthreads ]]; then APP=./c_pthread; else APP=./c_openmp; fi
[[ -x "$APP" ]] || { echo "Missing executable $APP" >&2; exit 2; }
mkdir -p results
export OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close
export BENCH_CSV="results/${MODE}_p${P_START}-${P_END}_job${SLURM_JOB_ID}.csv"
echo "MODE=$MODE, N=$N, P=$P_START..$P_END, job=$SLURM_JOB_ID, node=$SLURM_JOB_NODELIST"

for ((p=P_START;p<=P_END;p++)); do
  export OMP_NUM_THREADS="$p"
  echo "Running $MODE p=$p"
  srun --exact --nodes=1 --ntasks=1 --cpus-per-task="$p" --cpu-bind=cores "$APP" "$p" "$N" 1
done

echo "Saved $BENCH_CSV"
