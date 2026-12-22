#!/bin/bash
# Talapas: viscoelastic network runs with STRONGER lower-crust viscoelasticity (t_d = 3e10 s) (smooth dike threshold,
# t_final = 1e12 s, dt = 0.066 yr). Outputs go to new folders; nothing existing is overwritten.
#   task 0: viscoelastic_td3e10_smooth       lower-crust t_d = 3e10 s (was 1e11), transition at -20 km
#   task 1: viscoelastic_td3e10_z15_smooth   lower-crust t_d = 3e10 s, transition at -15 km (was -20)
# Estimated creep sink ~71% (task 0) and ~78% (task 1) of the supply (current run ~22%);
# estimated mean IET ~60 and ~80 yr (current 22 yr). The run lasts 33 t_d: the discrete crust
# absorbs mass within 0-7% of the analytic shell (Nr = 40) or 2-8% low (Nr = 50) up to 33 t_d.

#
#   mkdir -p logs && sbatch --account=karlstrom talapas_network_visco_td3e10.sbatch
#
#SBATCH --job-name=magma-net-visco-td3e10
#SBATCH --account=CHANGE_ME_PIRG
#SBATCH --partition=compute
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0-23:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --requeue

set -euo pipefail
NAMES=(viscoelastic_td3e10_smooth viscoelastic_td3e10_z15_smooth)
CUTOFFS=(-20 -15)
NAME=${NAMES[$SLURM_ARRAY_TASK_ID]}
TD_CUTOFF=${CUTOFFS[$SLURM_ARRAY_TASK_ID]}
TD_MIN=${TD_MIN:-3e10}
NR=${NR:-40}                 # radial points per chamber shell (NR=50: see header)
THRESHOLD_SCALE=${THRESHOLD_SCALE:-5}
DT_YEARS=${DT_YEARS:-0.066}
T_FINAL=${T_FINAL:-1e12}
REPO=${REPO:-$SLURM_SUBMIT_DIR}
OUTDIR=${OUTDIR:-$REPO/runs/${NAME}_dt${DT_YEARS}_tf${T_FINAL}}
ENV_NAME=${ENV_NAME:-magma}
PYTHON=${PYTHON:-$HOME/.conda/envs/$ENV_NAME/bin/python}
if [ ! -x "$PYTHON" ]; then
  echo "ERROR: $PYTHON not found. Create the env with 'bash talapas_setup.sh' or set PYTHON=<path>." >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
mkdir -p "$OUTDIR"
echo "run=$NAME Nr=$NR td_min=$TD_MIN cutoff=${TD_CUTOFF} km ramp=$THRESHOLD_SCALE dt=$DT_YEARS node=$(hostname) start=$(date)"
"$PYTHON" "$REPO/network_run.py" --case viscoelastic --name "$NAME" \
       --td-min "$TD_MIN" --td-cutoff-km "$TD_CUTOFF" --nr "$NR" --dpdx-threshold-scale "$THRESHOLD_SCALE" \
       --dt-years "$DT_YEARS" --t-final "$T_FINAL" --repo "$REPO" --outdir "$OUTDIR"
echo "end=$(date)"
