#!/bin/bash
# Talapas: all post-processing figures from finished runs (no simulation), in ONE folder.
#   1 network_analysis.py   multipanel figure per run:
#                             elastic, viscoelastic t_d 1e11 and 3e10, pressure threshold (viscoelastic, t_d 1e11)
#                             lognormal t_d 1e11 and 3e10 (whole-run top panel + conductance /
#                             erupted fraction vs input rate)
#   2 network_lognormal.py  lognormal summary, four panels (rates, IET, conductance, erupted fraction
#                           vs input rate; shared-inlet conductance as in the multipanel figures)
#   3 network_compare.py    fig_compare_cases (four panels: A conductance to 5 kyr, B m_in/m_out since
#                           the 1st eruption over the whole run, C IET to 10 kyr, D mass transported)
#                           + fig_compare_traffic (three panels in a
#                           row: elastic vs viscoelastic 1e11, 3e10 and pressure threshold)
#                           + fig_storage_last_half (where the non-erupted mass is stored)
#   4 network_provenance.py fig_provenance (origin of the erupted magma: elastic vs both viscoelastic
#                           runs), if network_provenance.py is in the repo folder
# Not made any more: eruption-aligned (epochs), cross-run synthesis, IET statistics figure.
# Missing runs are skipped. Submit FROM THE REPO FOLDER:
#   cd /gpfs/projects/karlstrom/leif/magma_network && sbatch talapas_figures_v5.sbatch
# Output: figures/v5/ (override with FIG_DIR=...); log magma-figs-v5_<jobid>.out in the repo folder,
# copy in figures/v5/figures_<jobid>.log.
#
#SBATCH --job-name=magma-figs-v5
#SBATCH --account=karlstrom
#SBATCH --partition=karlstrom
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=0-06:00:00
#SBATCH --output=magma-figs-v5_%j.out
#SBATCH --error=magma-figs-v5_%j.out

set -uo pipefail
B=${REPO:-/gpfs/projects/karlstrom/leif/magma_network}
P=${PYTHON:-$HOME/.conda/envs/magma/bin/python}
FIG=${FIG_DIR:-$B/figures/v5}
mkdir -p "$FIG"
exec > >(tee -a "$FIG/figures_${SLURM_JOB_ID:-manual}.log") 2>&1
cd "$B" || { echo "ERROR: cannot cd to $B"; exit 1; }
[ -x "$P" ] || { echo "ERROR: python not found at $P"; exit 1; }
for f in network_analysis.py network_compare.py network_lognormal.py graph_coordinates.npz; do
  [ -e "$f" ] || { echo "ERROR: $B/$f not found"; exit 1; }
done
grep -q -- "--no-iet-figure" network_analysis.py || { echo "ERROR: network_analysis.py is not the v5 version"; exit 1; }
grep -q "ONLY_IN_CASE_COLOR" network_compare.py  || { echo "ERROR: network_compare.py is not the v5 version"; exit 1; }
grep -q -- "--full" network_lognormal.py         || { echo "ERROR: network_lognormal.py is not the v5 version"; exit 1; }
export MPLBACKEND=Agg OMP_NUM_THREADS=1
C=(--coords "$B/graph_coordinates.npz")
r() { echo "--run" "$1=$B/runs/$2_dt0.066_tf1e12"; }

echo "job ${SLURM_JOB_ID:-none} on $(hostname), start $(date)"
for d in runs/*_smooth_dt0.066_tf1e12/; do
  if ls "$d"*_reduced.npz >/dev/null 2>&1; then echo "  done     $d"; else echo "  missing  $d"; fi
done
# show what each run actually used (case / t_d / threshold), to catch mislabelled runs
"$P" - <<'PY'
import glob, json
for f in sorted(glob.glob("runs/*_smooth_dt0.066_tf1e12/*_meta.json")):
  try:
    m = json.load(open(f))
    print(f"  {f.split('/')[1]:45s} case={m.get('case')} td_min={m.get('td_min')} "
          f"threshold={m.get('threshold')} recharge={m.get('recharge')}")
  except Exception as e:
    print(f"  {f}: meta not readable ({e})")
PY
step() { echo; echo "== $1 ($(date +%H:%M))"; shift; "$@" || echo "   -> failed (continuing)"; }

SUMMARY=( $(r elastic elastic_smooth) $(r viscoelastic viscoelastic_smooth)
          $(r viscoelastic_td3e10 viscoelastic_td3e10_smooth) $(r pressure pressure_smooth)
          $(r lognormal lognormal_smooth) $(r lognormal_td3e10 lognormal_td3e10_smooth) )
step "multipanel figures"   "$P" network_analysis.py  --base "$B" "${C[@]}" --fig-dir "$FIG" --no-iet-figure "${SUMMARY[@]}"
step "lognormal summary"    "$P" network_lognormal.py --base "$B" "${C[@]}" --fig-dir "$FIG" --rule combined
step "case comparison"      "$P" network_compare.py   --base "$B" "${C[@]}" --fig-dir "$FIG" --rule combined \
                                                      --a-xlim-years 5000 --xlim-years 10000
if [ -e network_provenance.py ]; then
  step "magma provenance"   "$P" network_provenance.py --base "$B" "${C[@]}" --fig-dir "$FIG"
fi
echo; echo "end $(date)"; ls -l "$FIG"
