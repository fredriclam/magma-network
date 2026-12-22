#!/bin/bash
# Submit all production runs on Talapas (karlstrom account), then the figure job, which starts
# automatically when every run has ended.
#
#   cd /gpfs/projects/karlstrom/leif/magma_network
#   bash submit_all_production.sh            # submit
#   DRY_RUN=1 bash submit_all_production.sh  # only print the sbatch commands
#   FORCE=1 bash submit_all_production.sh    # also resubmit runs that already finished
#
# Runs (smooth dike threshold, dt = 0.066 yr, t_final = 1e12 s; each in its own folder under runs/):
#   elastic_smooth, viscoelastic_smooth                 talapas_network_smooth.sbatch      (array 0,1)
#   lognormal_smooth                                    talapas_network_lognormal.sbatch
#   pressure_smooth                                     talapas_network_pressure.sbatch
#   viscoelastic_td3e10_smooth, viscoelastic_td3e10_z15_smooth
#                                                       talapas_network_visco_td3e10.sbatch (array 0,1)
# A run whose folder already has *_reduced.npz is finished and skipped (unless FORCE=1). An
# unfinished run is resubmitted and resumes from its last saved segment.
# Then: talapas_figures_v3.sbatch with --dependency=afterany on all submitted jobs.
set -euo pipefail

ACCOUNT=${ACCOUNT:-karlstrom}
REPO=${REPO:-$PWD}
DRY_RUN=${DRY_RUN:-0}
FORCE=${FORCE:-0}
cd "$REPO"
mkdir -p logs

for f in network_run.py network_analysis.py cnetwork.py graph_coordinates.npz \
         talapas_network_smooth.sbatch talapas_network_lognormal.sbatch \
         talapas_network_pressure.sbatch talapas_network_visco_td3e10.sbatch talapas_figures_v3.sbatch; do
  [ -e "$f" ] || { echo "ERROR: $f not found in $REPO" >&2; exit 1; }
done

done_run() {   # 0 if the run folder has a finished (reduced) output
  [ "$FORCE" = "1" ] && return 1
  ls "runs/$1_dt0.066_tf1e12/"*_reduced.npz >/dev/null 2>&1
}

JOBS=()
submit() {     # submit <description> <sbatch args...>; records the job id
  local desc=$1; shift
  if [ "$DRY_RUN" = "1" ]; then
    echo "[dry run] sbatch --parsable --account=$ACCOUNT $*"
    JOBS+=("DRYRUN")
    return
  fi
  local id
  id=$(sbatch --parsable --account="$ACCOUNT" "$@")
  id=${id%%;*}
  JOBS+=("$id")
  echo "submitted $desc: job $id"
}

array_for() {  # array_for <name0> <name1>: indices of unfinished tasks, e.g. "0,1", "1" or ""
  local idx=()
  done_run "$1" || idx+=(0)
  done_run "$2" || idx+=(1)
  (IFS=,; echo "${idx[*]:-}")
}

# elastic + viscoelastic, smooth threshold
A=$(array_for elastic_smooth viscoelastic_smooth)
if [ -n "$A" ]; then submit "elastic/viscoelastic smooth (tasks $A)" --array="$A" talapas_network_smooth.sbatch
else echo "skip elastic_smooth, viscoelastic_smooth (finished)"; fi

# lognormal recharge, smooth threshold (5 Pa/m)
if ! done_run lognormal_smooth; then
  submit "lognormal_smooth" --time=1-00:00:00 --export=ALL,NAME=lognormal_smooth,THRESHOLD_SCALE=5 \
         talapas_network_lognormal.sbatch
else echo "skip lognormal_smooth (finished)"; fi

# pressure-difference threshold, smooth (5e4 Pa)
if ! done_run pressure_smooth; then
  submit "pressure_smooth" --export=ALL,NAME=pressure_smooth,THRESHOLD_SCALE=5e4 talapas_network_pressure.sbatch
else echo "skip pressure_smooth (finished)"; fi

# stronger lower-crust viscoelasticity (t_d = 3e10 s; transition at -20 and -15 km)
A=$(array_for viscoelastic_td3e10_smooth viscoelastic_td3e10_z15_smooth)
if [ -n "$A" ]; then submit "viscoelastic t_d=3e10 (tasks $A)" --array="$A" talapas_network_visco_td3e10.sbatch
else echo "skip viscoelastic_td3e10 runs (finished)"; fi

# figures after all runs have ended (afterany: also if one run fails, so the others still get figures)
if [ ${#JOBS[@]} -gt 0 ] && [ "$DRY_RUN" != "1" ]; then
  DEP=$(IFS=:; echo "${JOBS[*]}")
  submit "figures (after jobs $DEP)" --dependency=afterany:"$DEP" talapas_figures_v3.sbatch
elif [ "$DRY_RUN" = "1" ]; then
  echo "[dry run] sbatch --parsable --account=$ACCOUNT --dependency=afterany:<all job ids> talapas_figures_v3.sbatch"
else
  submit "figures" talapas_figures_v3.sbatch
fi

[ "$DRY_RUN" = "1" ] || { echo; squeue --me; }
