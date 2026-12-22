#!/bin/bash
# Talapas: timestep-convergence test of eruption statistics, restarted from a late saved state of
# the elastic and viscoelastic production runs (dt = 0.066 yr). 12 tasks:
#   case        : elastic, viscoelastic
#   threshold   : sharp (scale 0, as production), smooth (5 Pa/m ramp)
#   timestep    : 0.066 (= production; sharp reproduces it exactly), 0.033, 0.0165 yr
# Each task restarts from the production segment ending nearest RESTART_YEARS and simulates
# SPAN_YEARS. Submit AFTER the production runs have finished:
#   mkdir -p logs && sbatch --account=karlstrom talapas_convergence.sbatch
# Then compare:  python network_convergence.py --base <repo>
#
#SBATCH --job-name=magma-conv
#SBATCH --account=CHANGE_ME_PIRG
#SBATCH --partition=compute
#SBATCH --array=0-11
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0-23:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --requeue

set -euo pipefail
CASES=(elastic viscoelastic)
SCALES=(0 5)
SCALE_NAMES=(sharp smooth)
DTS=(0.066 0.033 0.0165)
i=$SLURM_ARRAY_TASK_ID
CASE=${CASES[$(( i / 6 ))]}
j=$(( (i % 6) / 3 ))
SCALE=${SCALES[$j]}; SNAME=${SCALE_NAMES[$j]}
DT=${DTS[$(( i % 3 ))]}

REPO=${REPO:-$SLURM_SUBMIT_DIR}
RESTART_YEARS=${RESTART_YEARS:-25000}
SPAN_YEARS=${SPAN_YEARS:-3000}
SOURCE=${SOURCE:-$REPO/runs/${CASE}_dt0.066_tf1e12}
NAME=${CASE}_${SNAME}_conv
OUTDIR=$REPO/runs/convergence/${CASE}_${SNAME}_dt${DT}
ENV_NAME=${ENV_NAME:-magma}
PYTHON=${PYTHON:-$HOME/.conda/envs/$ENV_NAME/bin/python}
if [ ! -x "$PYTHON" ]; then
  echo "ERROR: $PYTHON not found. Create the env with 'bash talapas_setup.sh' or set PYTHON=<path>." >&2
  exit 1
fi
if ! ls "$SOURCE"/*_seg[0-9][0-9][0-9].npz >/dev/null 2>&1; then
  echo "ERROR: no segment files in $SOURCE (run the production job first)." >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg

mkdir -p "$OUTDIR"
echo "task=$i case=$CASE threshold=$SNAME (scale $SCALE) dt=$DT yr restart~${RESTART_YEARS} yr span=${SPAN_YEARS} yr"
echo "node=$(hostname) start=$(date) source=$SOURCE outdir=$OUTDIR"
"$PYTHON" "$REPO/network_run.py" --case "$CASE" --name "$NAME" --dpdx-threshold-scale "$SCALE" \
       --dt-years "$DT" --restart-from "$SOURCE" --restart-years "$RESTART_YEARS" \
       --span-years "$SPAN_YEARS" --repo "$REPO" --outdir "$OUTDIR" --no-synthesis
echo "end=$(date)"
