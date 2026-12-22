#!/bin/bash
# Talapas: post-processing after the production runs. Builds the multipanel figure for every run
# found (elastic, viscoelastic, lognormal, pressure) and the cross-run synthesis of eruption
# statistics. Missing runs are skipped.
#
# Submit after the runs finish, e.g. with job dependencies:
#   sbatch --account=karlstrom --dependency=afterok:<elastic_id>:<visco_id>:<lognormal_id>:<pressure_id> talapas_synthesis.sbatch
# or simply once they are done:
#   sbatch --account=karlstrom talapas_synthesis.sbatch
#
#SBATCH --job-name=magma-synthesis
#SBATCH --account=CHANGE_ME_PIRG
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
REPO=${REPO:-$SLURM_SUBMIT_DIR}
ENV_NAME=${ENV_NAME:-magma}
PYTHON=${PYTHON:-$HOME/.conda/envs/$ENV_NAME/bin/python}
FIG_DIR=${FIG_DIR:-$REPO/figures}
if [ ! -x "$PYTHON" ]; then
  echo "ERROR: $PYTHON not found. Create the env with 'bash talapas_setup.sh' or set PYTHON=<path>." >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg

echo "start=$(date) repo=$REPO figures=$FIG_DIR"
"$PYTHON" "$REPO/network_analysis.py" --base "$REPO" --fig-dir "$FIG_DIR"
"$PYTHON" "$REPO/network_synthesis.py" --base "$REPO" --fig-dir "$FIG_DIR"
echo "end=$(date)"
