# Running the magma-network production runs on Talapas (UO)

Production settings: **t_final = 1e12 s (~31,700 yr), dt = 0.066 yr** (half of the 0.132 yr at
which the elastic case converged), i.e. 480,452 steps in 25 segments of 20,000 steps, for both
the elastic and viscoelastic cases.

## Files
Put these in one directory on Talapas (e.g. a copy of the repo):

| file | purpose |
|---|---|
| `network_run.py` | the run script (simulation, statistics, figures, data) |
| `talapas_network.sbatch` | Slurm job array: task 0 = elastic, task 1 = viscoelastic |
| `talapas_setup.sh` | one-time conda environment setup |
| `cnetwork.py` | from the repo |
| `graph_coordinates.npz` | chamber coordinates (not in the repo) |

Large outputs are best written to your PIRG's project space (e.g. `/projects/<PIRG>/<user>/`)
rather than home (250 GB quota); set `OUTDIR` when submitting, or run from there.

## 1. One-time environment
```bash
bash talapas_setup.sh          # creates conda env "magma" with miniconda3
```
The environment pins NumPy 1.26 / SciPy 1.11. Newer releases changed behaviour that
`cnetwork.py` relies on (scalar conversion of 1-element arrays; `np.matrix` in
`spsolve_triangular`), which broke the code in a NumPy 2 / recent SciPy environment.

## 2. Quick test (about 5 minutes, interactive)
```bash
srun --account=<PIRG> --partition=interactive --time=1:00:00 --mem=4G --pty bash
module load miniconda3 && source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate magma
python network_run.py --case elastic --quick --outdir runs/test
```
Expected: 3 segments, ~9.5e10 kg erupted, and a resolution WARNING (the quick test uses the coarse
dt = 1.06 yr on purpose). Check `runs/test/*.png`.

## 3. Production
Edit `#SBATCH --account=CHANGE_ME_PIRG` in `talapas_network.sbatch`, then
```bash
mkdir -p logs
sbatch talapas_network.sbatch                       # both cases
squeue --me                                         # monitor
tail -f logs/magma-network_<jobid>_1.out            # progress (one line per segment)
```
Options (environment variables at submission):
```bash
sbatch --array=1 talapas_network.sbatch                              # viscoelastic only
sbatch --export=ALL,DT_YEARS=0.132 talapas_network.sbatch            # coarser comparison run
sbatch --export=ALL,OUTDIR=/projects/<PIRG>/<user>/runs/el talapas_network.sbatch
sbatch --partition=<condo> talapas_network.sbatch                    # your group's partition
```

**Resources requested:** 1 core, 8 GB, 14 h on `compute` (1-day limit; use `computelong` for
longer). Estimated need per case: ~4.5 h of simulation plus ~0.5 h of post-processing, peak
memory ~1.5 GB, ~0.5 GB of disk. If a job hits the time limit or is requeued, resubmitting the same
command resumes from the last finished segment.

## 4. Outputs (in `runs/<case>_dt0.066_tf1e12/`)
- `data_seg_<case>_dt0.066yr_tf1e+12_reduced.npz`: per-step chamber masses and pressures,
  cumulative erupted mass, effective conductance (1/10/100-step windows), mean/max conductance,
  traffic
- `..._eruptions.npz`: eruption onset times, masses, pulses per event, statistics
- `..._meta.json`: configuration, eruption statistics, simulation wall time, cnetwork git hash
- `..._segXXX.npz`: per-segment data and restart states (delete after the run if space is tight)
- `data_synthesis_<case>_dt0.066yr_tf1e+12.npz`: input for the elastic/viscoelastic comparison
- `fig_network_<case>_dt0.066yr_tf1e+12.png/.pdf/.eps`, `..._eruption_stats.png`,
  `..._td_profile.png`

Re-make figures without re-running: `python network_run.py --case <case> --plot-only --outdir <dir>`.

## 5. Checks after the run
In the log and `_meta.json`: `pulses_mean` should be ~1 and `overshoot` small (a few %); no
resolution WARNING. Compare `iet_mean_yr`, `mass_mean_kg` and `erupted_over_injected` with a
dt = 0.132 yr run to confirm convergence (the viscoelastic event timing was not yet confirmed at
0.132 yr).

## Additional runs: lognormal recharge and pressure-difference threshold
Both use the viscoelastic crust and all other viscoelastic-run parameters (t_final = 1e12 s,
dt = 0.066 yr), with one change each:

| job file | run name | change |
|---|---|---|
| `talapas_network_lognormal.sbatch` | `lognormal` | recharge `--recharge lognormal`: truncated lognormal pulse (median 2e11 s, sigma 1, mean = constant rate over [0, 1.5e12 s]); the original lognormal run compressed in time by 2 |
| `talapas_network_pressure.sbatch` | `pressure` | dikes open on pressure difference `--threshold absdiff --dpdx-crit 5e6` (Pa), constant recharge |

```bash
sbatch --account=karlstrom talapas_network_lognormal.sbatch
sbatch --account=karlstrom talapas_network_pressure.sbatch
```
Outputs go to `runs/lognormal_dt0.066_tf1e12/` and `runs/pressure_dt0.066_tf1e12/`.

## Post-processing and synthesis (after the runs)
```bash
sbatch --account=karlstrom --dependency=afterok:<id1>:<id2>:<id3>:<id4> talapas_synthesis.sbatch
```
runs `network_analysis.py` (identical multipanel figure for every run found, IET statistics) and
`network_synthesis.py` (cross-run comparison: `figures/synthesis_eruptions.png/.pdf`,
`figures/synthesis_eruption_stats.json/.csv`). Missing runs are skipped.

## Smooth dike threshold and timestep convergence (run after the current batch)
With the sharp threshold, subsurface dikes open in single-step pulses whose spacing scales with dt.
A narrow smooth opening ramp (`--dpdx-threshold-scale 5`, i.e. dikes partially open only within 1%
below dpdx_crit = 500 Pa/m) turns this into continuous leakage that is independent of dt (tested:
identical dike flow at dt = 0.066 and 0.033 yr; 1 Pa/m was still too sharp).

**Production with the smooth threshold** (elastic and viscoelastic, t_final = 1e12 s, dt = 0.066 yr):
```bash
sbatch --account=karlstrom talapas_network_smooth.sbatch
```
Outputs: `runs/elastic_smooth_dt0.066_tf1e12/`, `runs/viscoelastic_smooth_dt0.066_tf1e12/`.

**Convergence test** (needs the sharp elastic and viscoelastic production runs to be finished):
12 restarts from the production state nearest 25,000 yr, 3,000 yr each, for
{elastic, viscoelastic} x {sharp, smooth} x dt {0.066, 0.033, 0.0165} yr.
```bash
sbatch --account=karlstrom talapas_convergence.sbatch
# when all 12 tasks are done:
~/.conda/envs/magma/bin/python network_convergence.py --base /gpfs/projects/karlstrom/leif/magma_network
```
Outputs: `runs/convergence/<case>_<sharp|smooth>_dt<dt>/` and in `figures/`:
`convergence_stats.json/.csv`, `convergence_iet.png/.pdf` (IET CDFs per dt, mean/std/erupted
fraction/dike-flow episodes vs dt, KS distance to the finest dt). The sharp dt = 0.066 restart is
checked against the production run over the same window (should agree to round-off).
Options via environment variables: `RESTART_YEARS`, `SPAN_YEARS`, e.g.
`sbatch --export=ALL,SPAN_YEARS=5000 ...`.
