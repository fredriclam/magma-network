#!/bin/bash
# Talapas: magma provenance / mixing figure for the production runs elastic, viscoelastic t_d 1e11 and
# viscoelastic t_d 3e10. Uses the saved *_reduced.npz only (about 1-2 min per run). Submit FROM THE REPO FOLDER:
#   cd /gpfs/projects/karlstrom/leif/magma_network && sbatch talapas_provenance.sbatch
# Optional: T_END_YEARS=15850 (the original notebook's window), EXTRA="--recompute" (or other options)
# Output: figures/v5/fig_provenance.png/.pdf, provenance.json, provenance_<run>.npz
#
#SBATCH --job-name=magma-provenance
#SBATCH --account=karlstrom
#SBATCH --partition=karlstrom
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0-01:00:00
#SBATCH --output=magma-provenance_%j.out
#SBATCH --error=magma-provenance_%j.out

set -uo pipefail
B=${REPO:-/gpfs/projects/karlstrom/leif/magma_network}
P=${PYTHON:-$HOME/.conda/envs/magma/bin/python}
FIG=${FIG_DIR:-$B/figures/v5}
cd "$B" || { echo "ERROR: cannot cd to $B"; exit 1; }
[ -e network_provenance.py ] || { echo "ERROR: $B/network_provenance.py not found"; exit 1; }
export MPLBACKEND=Agg OMP_NUM_THREADS=1
ARGS=(--base "$B" --coords "$B/graph_coordinates.npz" --fig-dir "$FIG")
[ -n "${T_END_YEARS:-}" ] && ARGS+=(--t-end-years "$T_END_YEARS")
echo "job ${SLURM_JOB_ID:-none} on $(hostname), start $(date)"
"$P" network_provenance.py "${ARGS[@]}" ${EXTRA:-}
echo "end $(date)"
