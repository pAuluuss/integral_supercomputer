#!/bin/bash
#SBATCH --job-name=integral_mpi
#SBATCH --partition=cascade
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --output=logs/mpi_%j.out
#SBATCH --error=logs/mpi_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
MODE="${MODE:-c_mpi}"
N="${N:-1000000}"
P_START="${P_START:-1}"
P_END="${P_END:-2}"

[[ "$MODE" == c_mpi || "$MODE" == python_mpi ]] || { echo 'MODE: c_mpi or python_mpi required' >&2; exit 2; }
[[ "$N" =~ ^[0-9]+$ ]] && (( N>=2 && N%2==0 )) || { echo 'N must be even and >=2' >&2; exit 2; }
[[ "$P_START" =~ ^[0-9]+$ && "$P_END" =~ ^[0-9]+$ ]] && (( 1<=P_START && P_START<=P_END && P_END<=112 )) || { echo 'P_START/P_END must fit 1..112' >&2; exit 2; }

if [[ -f /etc/profile.d/modules-basis.sh ]]; then source /etc/profile.d/modules-basis.sh; fi
module load compiler/gcc/11
module load mpi/openmpi/4.1.6/gcc/11
module load python/3.10

mkdir -p results
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BENCH_CSV="results/${MODE}_p${P_START}-${P_END}_job${SLURM_JOB_ID}.csv"

if [[ "$MODE" == c_mpi ]]; then
  [[ -x ./c_mpi ]] || { echo 'Missing ./c_mpi' >&2; exit 2; }
  CMD=(./c_mpi)
else
  PYTHON="$HOME/venv_mpi/bin/python"
  [[ -x "$PYTHON" ]] || { echo "Missing Python $PYTHON" >&2; exit 2; }
  "$PYTHON" -c 'import numpy; from mpi4py import MPI; print(MPI.Get_library_version())'
  CMD=("$PYTHON" python_mpi.py)
fi

TOTAL_SLOTS="${SLURM_NTASKS:-0}"
(( TOTAL_SLOTS >= P_END )) || { echo "Allocation has $TOTAL_SLOTS tasks, need at least $P_END" >&2; exit 2; }
echo "MODE=$MODE, N=$N, P=$P_START..$P_END, job=$SLURM_JOB_ID, nodes=$SLURM_JOB_NODELIST, slots=$TOTAL_SLOTS"
for ((p=P_START;p<=P_END;p++)); do
  echo "Running $MODE p=$p"
  mpirun --map-by slot --bind-to core -np "$p" "${CMD[@]}" "$N" 1
done

echo "Saved $BENCH_CSV"
