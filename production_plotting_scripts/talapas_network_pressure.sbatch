#!/bin/bash
# Talapas (University of Oregon): pressure-difference dike threshold network production run.
# Dikes open when the pressure difference (incl. hydrostatic) exceeds 5 MPa (threshold=absdiff)
# instead of a pressure gradient; constant recharge as in the viscoelastic run.
# t_final = 1e12 s, dt = 0.066 yr (480,452 steps in 25 segments of 20,000).
# Crust: viscoelastic, depth-dependent shear Maxwell time (1e11 s below ~-20 km to 1e15 s near
# the surface), bulk Maxwell time 1e16 s; all other parameters as the viscoelastic run.
#
# 1. Set --account to your PIRG (Talapas requires an account and a partition).
# 2. Submit from the directory containing network_run.py, cnetwork.py, graph_coordinates.npz:
#      mkdir -p logs && sbatch talapas_network_pressure.sbatch
#    Python from another env:   sbatch --export=ALL,PYTHON=/path/to/envs/x/bin/python ...
#    Other timestep:           sbatch --export=ALL,DT_YEARS=0.132 talapas_network_pressure.sbatch
#    Group partition (condo):  sbatch --partition=<your_condo> talapas_network_pressure.sbatch
#
#SBATCH --job-name=magma-net-pressure
#SBATCH --account=CHANGE_ME_PIRG          ### your PIRG
#SBATCH --partition=compute               ### 1-day limit; use computelong (14 days) for longer runs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0-14:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --requeue                         ### safe: the run resumes from finished segments

set -euo pipefail
CASE=${CASE:-viscoelastic}              # viscoelastic or elastic crust
TD_MIN=${TD_MIN:-1e11}                  # lower-crust shear Maxwell time (s); 3e10 = stronger creep
TD_CUTOFF=${TD_CUTOFF:--20}             # lower/upper crust transition depth (km)
NAME=${NAME:-pressure}                  # e.g. NAME=pressure_smooth
THRESHOLD_SCALE=${THRESHOLD_SCALE:-0}   # smooth dike-opening ramp; 0 = sharp
EXTRA_ARGS="--threshold absdiff --dpdx-crit 5e6 --dpdx-threshold-scale $THRESHOLD_SCALE --td-min $TD_MIN --td-cutoff-km $TD_CUTOFF"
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
echo "job=$SLURM_JOB_ID run=$NAME case=$CASE extra=$EXTRA_ARGS dt=$DT_YEARS yr t_final=$T_FINAL s"
echo "node=$(hostname) start=$(date) outdir=$OUTDIR"
"$PYTHON" "$REPO/network_run.py" --case "$CASE" --name "$NAME" $EXTRA_ARGS --dt-years "$DT_YEARS" --t-final "$T_FINAL" \
       --repo "$REPO" --outdir "$OUTDIR"
echo "end=$(date)"
