#!/bin/bash
# Talapas: magma pathways at peak recharge vs the low-flux tail of the two lognormal-recharge runs
# (t_d 1e11 and 3e10 s): one network panel per run, dikes coloured by the change in their share of net
# transport (2-kyr window at the end of the run vs 2-kyr window centred on the recharge peak), red
# circles = change in each chamber's throughput share.
# Uses the saved *_reduced.npz only (a few minutes). Needs network_pathway_change.py AND
# network_provenance.py in the repo folder. Submit FROM THE REPO FOLDER:
#   cd /gpfs/projects/karlstrom/leif/magma_network && sbatch talapas_pathway_change.sbatch
# Optional: EXTRA="--window-years 1000"  EXTRA="--peak eruption"  EXTRA="--absolute"
#           (see python network_pathway_change.py -h)
# Output: figures/v5/fig_pathway_change_lognormal.png/.pdf, pathway_change_lognormal.json
#
#SBATCH --job-name=magma-pathway-change
#SBATCH --account=karlstrom
#SBATCH --partition=karlstrom
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=0-01:00:00
#SBATCH --output=magma-pathway-change_%j.out
#SBATCH --error=magma-pathway-change_%j.out

set -uo pipefail
B=${REPO:-/gpfs/projects/karlstrom/leif/magma_network}
P=${PYTHON:-$HOME/.conda/envs/magma/bin/python}
FIG=${FIG_DIR:-$B/figures/v5}
cd "$B" || { echo "ERROR: cannot cd to $B"; exit 1; }
for f in network_pathway_change.py network_provenance.py graph_coordinates.npz; do
  [ -e "$f" ] || { echo "ERROR: $B/$f not found"; exit 1; }
done
export MPLBACKEND=Agg OMP_NUM_THREADS=1
echo "job ${SLURM_JOB_ID:-none} on $(hostname), start $(date)"
"$P" network_pathway_change.py --base "$B" --coords "$B/graph_coordinates.npz" --fig-dir "$FIG" ${EXTRA:-}
echo "end $(date)"
