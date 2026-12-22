#!/bin/bash
# Talapas (University of Oregon) job array, SMOOTH dike threshold: elastic (task 0) and
# viscoelastic (task 1), dikes open on a 5 Pa/m ramp below dpdx_crit = 500 Pa/m (1%),
# t_final = 1e12 s, dt = 0.066 yr (480,452 steps in 25 segments of 20,000).
#
# 1. Set --account to your PIRG (Talapas requires an account and a partition).
# 2. Submit from the directory containing network_run.py, cnetwork.py, graph_coordinates.npz:
#      mkdir -p logs && sbatch talapas_network_smooth.sbatch
#    One case only:            sbatch --array=1 talapas_network_smooth.sbatch
#    Python from another env:   sbatch --export=ALL,PYTHON=/path/to/envs/x/bin/python ...
#    Other timestep:           sbatch --export=ALL,DT_YEARS=0.132 talapas_network_smooth.sbatch
#    Group partition (condo):  sbatch --partition=<your_condo> talapas_network_smooth.sbatch
#
#SBATCH --job-name=magma-net-smooth
#SBATCH --account=CHANGE_ME_PIRG          ### your PIRG (e.g. from `groups`: is.racs.pirg.<name> -> <name>)
#SBATCH --partition=compute               ### 1-day limit; use computelong (14 days) for longer runs
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0-14:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --requeue                         ### safe: the run resumes from finished segments

set -euo pipefail
CASES=(elastic viscoelastic)
CASE=${CASES[$SLURM_ARRAY_TASK_ID]}
NAME=${CASE}_smooth
THRESHOLD_SCALE=${THRESHOLD_SCALE:-5}
DT_YEARS=${DT_YEARS:-0.066}
T_FINAL=${T_FINAL:-1e12}
REPO=${REPO:-$SLURM_SUBMIT_DIR}
OUTDIR=${OUTDIR:-$REPO/runs/${NAME}_dt${DT_YEARS}_tf${T_FINAL}}
ENV_NAME=${ENV_NAME:-magma}

# Use the conda environment's interpreter directly (no module load / conda activate needed;
# avoids PATH conflicts when submitting from a shell with an active conda environment).
PYTHON=${PYTHON:-$HOME/.conda/envs/$ENV_NAME/bin/python}
if [ ! -x "$PYTHON" ]; then
  echo "ERROR: $PYTHON not found. Create the env with 'bash talapas_setup.sh' or set PYTHON=<path>." >&2
  exit 1
fi

# preflight: fail early with a clear message if a package is missing
if ! "$PYTHON" -c "import numpy, scipy, matplotlib, networkx" 2>/dev/null; then
  echo "ERROR: $PYTHON is missing packages. Fix with:" >&2
  echo "  conda install -n $ENV_NAME -c conda-forge numpy=1.26 scipy=1.11 matplotlib networkx" >&2
  exit 1
fi
"$PYTHON" -c "import sys, numpy, scipy, matplotlib, networkx; print('python', sys.version.split()[0], sys.executable, '| numpy', numpy.__version__, '| scipy', scipy.__version__, '| matplotlib', matplotlib.__version__, '| networkx', networkx.__version__)"

# single-threaded numerics (one core requested)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg

mkdir -p "$OUTDIR"
echo "job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID case=$CASE dt=$DT_YEARS yr t_final=$T_FINAL s"
echo "node=$(hostname) start=$(date) outdir=$OUTDIR"
"$PYTHON" "$REPO/network_run.py" --case "$CASE" --name "$NAME" --dpdx-threshold-scale "$THRESHOLD_SCALE" --dt-years "$DT_YEARS" --t-final "$T_FINAL" \
       --repo "$REPO" --outdir "$OUTDIR"
echo "end=$(date)"
