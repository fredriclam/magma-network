#!/usr/bin/env python3
"""
Timestep-convergence analysis of eruption statistics from the restart runs made by
talapas_convergence.sbatch (elastic / viscoelastic x sharp / smooth dike threshold x dt).

For every run in <base>/runs/convergence/<case>_<threshold>_dt<dt>/ it computes, after a transient
(--transient-years after the restart):
  - eruption IET statistics: count, mean, std, CV, 5th/95th percentiles, mass per eruption,
    pulses per eruption, erupted/injected;
  - the two-sample Kolmogorov-Smirnov distance of the IET distribution to the finest dt of the
    same case and threshold;
  - a dike-pulsing diagnostic for chamber 4 (deep, fed): fraction of steps with flow and number
    of separate flow episodes per year (step-locked pulsing shows as many short episodes whose
    number scales with 1/dt; continuous leakage as ~1 episode and a flowing fraction near 1).
For the sharp threshold at the production dt it also checks the restart against the production run
over the same window (should be identical).

Example
  python network_convergence.py --base /gpfs/projects/karlstrom/leif/magma_network
Outputs (in --fig-dir, default <base>/figures): convergence_stats.json/.csv, convergence_iet.png/.pdf
"""
import os, re, glob, json, csv, argparse
import matplotlib
matplotlib.use("Agg")
import numpy as np
import scipy.stats
import matplotlib.pyplot as plt

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--base", default=".")
p.add_argument("--conv-dir", default=None, help="default: <base>/runs/convergence")
p.add_argument("--fig-dir", default=None, help="default: <base>/figures")
p.add_argument("--transient-years", type=float, default=300, help="discarded after each restart")
p.add_argument("--event-gap-years", type=float, default=1.0)
p.add_argument("--pulse-node", type=int, default=4, help="chamber for the dike-pulsing diagnostic")
p.add_argument("--short-fraction", type=float, default=0.9,
               help="an IET shorter than this fraction of the median counts as 'short' (outlier)")
args = p.parse_args()

SPY = 365 * 24 * 3600
BASE = os.path.abspath(args.base)
CONV = args.conv_dir or os.path.join(BASE, "runs", "convergence")
FIG_DIR = args.fig_dir or os.path.join(BASE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def load(run_dir):
  f = sorted(glob.glob(os.path.join(run_dir, "*_reduced.npz")))
  if not f:
    return None
  with np.load(f[-1]) as z:
    d = {k: z[k] for k in ("t_vec", "m_hist", "m_erupted_out") if k in z.files}
    d["m_injected"] = z["m_injected"] if "m_injected" in z.files else None
  d["prefix"] = f[-1][:-len("_reduced.npz")]
  d["dt"] = d["t_vec"][1] - d["t_vec"][0]
  return d


def events(t, me, dt):
  dme = np.diff(me)
  s = np.where(dme > 0)[0] + 1
  if s.size == 0:
    return np.zeros(0), np.zeros(0), np.zeros(0, int)
  g = np.split(s, np.where(np.diff(t[s]) > max(args.event_gap_years * SPY, 3 * dt))[0] + 1)
  return (np.array([t[x[0]] for x in g]) / SPY, np.array([dme[x - 1].sum() for x in g]),
          np.array([len(x) for x in g]))


def pulse_diag(d, i0):
  m = d["m_hist"][i0:, args.pulse_node]
  dm = np.diff(m)
  dev = dm - np.median(dm)
  thr = 1e-3 * max(np.abs(dev).max(), 1e-30)
  act = np.abs(dev) > thr
  idx = np.where(act)[0]
  episodes = 0 if idx.size == 0 else 1 + int(np.sum(np.diff(idx) > 1))
  span_yr = (d["t_vec"][-1] - d["t_vec"][i0]) / SPY
  return float(act.mean()), episodes / span_yr


runs = {}
for rd in sorted(glob.glob(os.path.join(CONV, "*_dt*"))):
  mo = re.match(r"(elastic|viscoelastic)_(sharp|smooth)_dt([0-9.]+)$", os.path.basename(rd))
  if not mo:
    continue
  d = load(rd)
  if d is None:
    print(f"{os.path.basename(rd)}: no reduced output yet, skipped")
    continue
  case, thr, dt_yr = mo.group(1), mo.group(2), float(mo.group(3))
  t = d["t_vec"]
  t_cut = t[0] + args.transient_years * SPY
  i0 = np.searchsorted(t, t_cut)
  on, mass, pulses = events(t, d["m_erupted_out"], d["dt"])
  sel = on >= t_cut / SPY
  iet = np.diff(on)[sel[1:] & sel[:-1]] if on.size > 1 else np.zeros(0)
  inj = (d["m_injected"][-1] - d["m_injected"][i0]) if d["m_injected"] is not None else np.nan
  er = d["m_erupted_out"][-1] - d["m_erupted_out"][i0]
  frac_flow, episodes_per_yr = pulse_diag(d, i0)
  runs[(case, thr, dt_yr)] = dict(
    iet=iet, d=d,
    stats=dict(n_eruptions=int(sel.sum()), iet_mean_yr=float(iet.mean()) if iet.size else np.nan,
               iet_median_yr=float(np.median(iet)) if iet.size else np.nan,
               iet_iqr_yr=float(np.subtract(*np.percentile(iet, [75, 25]))) if iet.size else np.nan,
               iet_mad_yr=float(np.median(np.abs(iet - np.median(iet)))) if iet.size else np.nan,
               n_short=int(np.sum(iet < args.short_fraction * np.median(iet))) if iet.size else 0,
               frac_short=float(np.mean(iet < args.short_fraction * np.median(iet))) if iet.size else np.nan,
               iet_std_yr=float(iet.std()) if iet.size else np.nan,
               iet_cv=float(iet.std() / iet.mean()) if iet.size > 1 else np.nan,
               iet_p05_yr=float(np.percentile(iet, 5)) if iet.size else np.nan,
               iet_p95_yr=float(np.percentile(iet, 95)) if iet.size else np.nan,
               mass_mean_1e9kg=float(mass[sel].mean() / 1e9) if sel.any() else np.nan,
               pulses_mean=float(pulses[sel].mean()) if sel.any() else np.nan,
               erupted_over_injected=float(er / inj) if inj and inj > 0 else np.nan,
               dike_flow_fraction=frac_flow, dike_flow_episodes_per_yr=episodes_per_yr,
               window_yr=f"{t_cut/SPY:.0f}-{t[-1]/SPY:.0f}"))

if not runs:
  raise SystemExit(f"no convergence runs found in {CONV}")

# KS distance to the finest dt of each (case, threshold)
for (case, thr) in sorted({(c, h) for c, h, _ in runs}):
  dts = sorted(dt for c, h, dt in runs if (c, h) == (case, thr))
  ref = runs[(case, thr, dts[0])]["iet"]
  for dt in dts:
    x = runs[(case, thr, dt)]["iet"]
    ks = scipy.stats.ks_2samp(x, ref) if (x.size > 1 and ref.size > 1) else None
    runs[(case, thr, dt)]["stats"]["ks_vs_finest"] = float(ks.statistic) if ks else np.nan
    runs[(case, thr, dt)]["stats"]["ks_pvalue"] = float(ks.pvalue) if ks else np.nan

# restart vs production check (sharp threshold at the production dt)
for (case, thr, dt), r in runs.items():
  if thr != "sharp" or abs(dt - 0.066) > 1e-6:
    continue
  prod = load(os.path.join(BASE, "runs", f"{case}_dt0.066_tf1e12"))
  if prod is None:
    continue
  tr = r["d"]["t_vec"]
  j0 = int(np.argmin(np.abs(prod["t_vec"] - tr[0])))
  n = min(tr.size, prod["t_vec"].size - j0)
  diff = np.abs(r["d"]["m_hist"][:n] - prod["m_hist"][j0:j0 + n]).max() / prod["m_hist"].max()
  r["stats"]["restart_vs_production_max_rel_diff"] = float(diff)

# table
keys = ["n_eruptions", "iet_mean_yr", "iet_median_yr", "iet_iqr_yr", "iet_mad_yr", "n_short",
        "frac_short", "iet_std_yr", "iet_cv", "iet_p05_yr", "iet_p95_yr",
        "mass_mean_1e9kg", "pulses_mean", "erupted_over_injected", "ks_vs_finest", "ks_pvalue",
        "dike_flow_fraction", "dike_flow_episodes_per_yr"]
for (case, thr) in sorted({(c, h) for c, h, _ in runs}):
  dts = sorted((dt for c, h, dt in runs if (c, h) == (case, thr)), reverse=True)
  print(f"\n{case}, {thr} threshold   (window {runs[(case, thr, dts[0])]['stats']['window_yr']} yr)")
  print(f"{'':28s}" + "".join(f"{'dt=' + format(dt, 'g'):>14s}" for dt in dts))
  for k in keys:
    print(f"{k:28s}" + "".join(f"{runs[(case, thr, dt)]['stats'].get(k, np.nan):14.4g}" for dt in dts))
  for dt in dts:
    rv = runs[(case, thr, dt)]["stats"].get("restart_vs_production_max_rel_diff")
    if rv is not None:
      print(f"  restart at dt={dt:g} vs production run, same window: max relative mass difference {rv:.1e}")

out = {f"{c}_{h}_dt{dt:g}": r["stats"] for (c, h, dt), r in runs.items()}
json.dump(out, open(os.path.join(FIG_DIR, "convergence_stats.json"), "w"), indent=2)
with open(os.path.join(FIG_DIR, "convergence_stats.csv"), "w", newline="") as fh:
  w = csv.writer(fh)
  w.writerow(["case", "threshold", "dt_yr"] + keys)
  for (c, h, dt), r in sorted(runs.items()):
    w.writerow([c, h, dt] + [r["stats"].get(k, "") for k in keys])

# figure: IET CDFs per (case, threshold) + mean / std / episodes vs dt
fig, axs = plt.subplot_mosaic([["es", "ef", "vs", "vf"], ["m", "m", "q", "q"], ["p", "p", "e", "e"],
                               ["s", "s", "f", "f"]],
                              figsize=(14, 13), dpi=150, layout="constrained")
panel = {("elastic", "sharp"): "es", ("elastic", "smooth"): "ef",
         ("viscoelastic", "sharp"): "vs", ("viscoelastic", "smooth"): "vf"}
dt_all = sorted({dt for _, _, dt in runs}, reverse=True)
cols = {dt: c for dt, c in zip(dt_all, plt.cm.viridis(np.linspace(0.1, 0.85, len(dt_all))))}
mk = {("elastic", "sharp"): ("tab:blue", "o", "-"), ("elastic", "smooth"): ("tab:blue", "s", "--"),
      ("viscoelastic", "sharp"): ("tab:orange", "o", "-"), ("viscoelastic", "smooth"): ("tab:orange", "s", "--")}
for (c, h, dt), r in sorted(runs.items()):
  ax = axs[panel[(c, h)]]
  x = np.sort(r["iet"])
  if x.size:
    ax.step(x, np.arange(1, x.size + 1) / x.size, where="post", color=cols[dt], lw=1.6,
            label=f"dt={dt:g} yr (n={x.size})")
for key, name in panel.items():
  axs[name].set(title=f"{key[0]}, {key[1]}", xlabel="IET (yr)", ylabel="CDF")
  if axs[name].get_legend_handles_labels()[0]:
    axs[name].legend(fontsize=7)
for (c, h), (col, m, ls) in mk.items():
  dts = sorted(dt for cc, hh, dt in runs if (cc, hh) == (c, h))
  if not dts:
    continue
  S = [runs[(c, h, dt)]["stats"] for dt in dts]
  lab = f"{c}, {h}"
  axs["m"].plot(dts, [s["iet_mean_yr"] for s in S], m + ls, color=col, label=lab + " (mean)")
  axs["m"].plot(dts, [s["iet_median_yr"] for s in S], m + ":", color=col, mfc="none", label=lab + " (median)")
  axs["q"].plot(dts, [s["iet_iqr_yr"] for s in S], m + ls, color=col, label=lab)
  axs["f"].plot(dts, [s["frac_short"] for s in S], m + ls, color=col, label=lab)
  axs["s"].plot(dts, [s["iet_std_yr"] for s in S], m + ls, color=col, label=lab)
  axs["p"].plot(dts, [s["erupted_over_injected"] for s in S], m + ls, color=col, label=lab)
  axs["e"].plot(dts, [s["dike_flow_episodes_per_yr"] for s in S], m + ls, color=col, label=lab)
for name, ylab in [("m", "Mean (solid) and median (dotted) IET (yr)"), ("q", "IET interquartile range (yr)"),
                   ("s", "IET std (yr), outlier-sensitive"),
                   ("f", f"Fraction of IETs < {args.short_fraction:g} x median"), ("p", "Erupted / injected"),
                   ("e", f"Chamber {args.pulse_node} dike-flow episodes per yr")]:
  axs[name].set(xscale="log", xlabel="dt (yr)", ylabel=ylab)
  axs[name].invert_xaxis()
  if axs[name].get_legend_handles_labels()[0]:
    axs[name].legend(fontsize=7)
axs["e"].set_yscale("log")
for ext in ("png", "pdf"):
  fig.savefig(os.path.join(FIG_DIR, f"convergence_iet.{ext}"), dpi=200)
plt.close(fig)
print(f"\nconvergence results written to {FIG_DIR}")
