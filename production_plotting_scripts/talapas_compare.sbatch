#!/bin/bash
# Talapas: case-comparison figures (network_compare.py) from finished production runs.
#   fig_compare_cases    elastic, viscoelastic (t_d 1e11), viscoelastic (t_d 3e10), pressure threshold
#   fig_compare_traffic  traffic / conductance differences vs elastic
# Submit FROM THE REPO FOLDER:
#   cd /gpfs/projects/karlstrom/leif/magma_network && sbatch talapas_compare.sbatch
# The Slurm log (magma-compare_<jobid>.out) is written in the folder you submit from; a copy of the
# run log is also written to figures/comparison/compare_<jobid>.log.
# Override a case with EXTRA, e.g.
#   sbatch --export=ALL,EXTRA='--case pressure "pressure (viscoelastic crust)=pressure_smooth_dt0.066_tf1e12"' talapas_compare.sbatch
#
#SBATCH --job-name=magma-compare
#SBATCH --account=karlstrom
#SBATCH --partition=karlstrom
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=0-02:00:00
#SBATCH --output=magma-compare_%j.out
#SBATCH --error=magma-compare_%j.out

set -uo pipefail
B=${REPO:-/gpfs/projects/karlstrom/leif/magma_network}
P=${PYTHON:-$HOME/.conda/envs/magma/bin/python}
OUT=$B/figures/comparison
mkdir -p "$OUT"
LOG=$OUT/compare_${SLURM_JOB_ID:-manual}.log
exec > >(tee -a "$LOG") 2>&1          # everything below also goes to figures/comparison/*.log

echo "job ${SLURM_JOB_ID:-none} on $(hostname) start $(date)"
echo "repo=$B python=$P submit_dir=${SLURM_SUBMIT_DIR:-$PWD}"
cd "$B" || { echo "ERROR: cannot cd to $B"; exit 1; }
[ -x "$P" ] || { echo "ERROR: python not found at $P (set PYTHON=...)"; exit 1; }
for f in network_compare.py graph_coordinates.npz; do
  [ -e "$f" ] || { echo "ERROR: $B/$f not found"; exit 1; }
done
"$P" -c "import numpy, scipy, matplotlib, networkx; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'matplotlib', matplotlib.__version__)"
grep -q "fig_compare_cases" network_compare.py || { echo "ERROR: network_compare.py is an old version; copy the latest"; exit 1; }

echo "runs with finished output:"
ls -1d runs/*/ 2>/dev/null | while read -r d; do
  if ls "$d"*_reduced.npz >/dev/null 2>&1; then echo "  done     $d"; else echo "  running? $d"; fi
done

export MPLBACKEND=Agg OMP_NUM_THREADS=1
eval "\"$P\" network_compare.py --base \"$B\" --coords \"$B/graph_coordinates.npz\" --fig-dir \"$OUT\" ${EXTRA:-}"
status=$?
echo "network_compare.py exit status $status"
echo "end $(date)"
ls -l "$OUT"
exit $status
