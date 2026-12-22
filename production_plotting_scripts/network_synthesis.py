#!/usr/bin/env python3
"""
Synthesis of the network production runs: compares inter-eruption times (IET) and eruption
statistics between the elastic, viscoelastic, lognormal-recharge and pressure-threshold runs.

Reads only the saved output of network_run.py (*_reduced.npz, optional *_meta.json).
Missing runs are skipped, so it can be run while some jobs are still going.

Examples
  python network_synthesis.py --base /gpfs/projects/karlstrom/leif/magma_network
  python network_synthesis.py --run elastic=runs/elastic_dt0.066_tf1e12 --run pressure=runs/pressure_dt0.066_tf1e12

Outputs (in --fig-dir, default <base>/figures):
  synthesis_eruption_stats.json / .csv   statistics per run and window
  synthesis_eruptions.png / .pdf         comparison figure
"""
import os, glob, json, csv, argparse
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--base", default=".", help="directory containing runs/")
p.add_argument("--run", action="append", default=None, metavar="LABEL=DIR",
               help="run to include (repeatable). Default: elastic, viscoelastic, lognormal, pressure "
                    "in <base>/runs/<label>_dt0.066_tf1e12")
p.add_argument("--fig-dir", default=None)
p.add_argument("--event-gap-years", type=float, default=1.0,
               help="eruption steps closer than this (or 3 steps) form one event")
p.add_argument("--last-fraction", type=float, default=0.5, help="window for 'last' statistics")
p.add_argument("--rolling-years", type=float, default=1000, help="window of the rolling IET median")
p.add_argument("--p-erupt", type=float, default=5e6, help="eruption threshold (Pa), for the overshoot check")
p.add_argument("--coords", default=None, help="graph_coordinates.npz (default <base>/graph_coordinates.npz)")
p.add_argument("--rho", type=float, default=2500.0, help="magma density in the dike flux law")
args = p.parse_args()

SPY = 365 * 24 * 3600
BASE = os.path.abspath(args.base)
LABELS = ["elastic", "viscoelastic", "lognormal", "pressure"]
DESCRIPTION = {
  "elastic": "elastic crust, constant recharge",
  "viscoelastic": "viscoelastic crust, constant recharge",
  "lognormal": "viscoelastic crust, lognormal recharge",
  "pressure": "viscoelastic crust, pressure-difference dike threshold",
}
COLORS = {"elastic": "tab:blue", "viscoelastic": "tab:orange", "lognormal": "tab:green",
          "pressure": "tab:red"}
if args.run:
  RUN_DIRS = dict(r.split("=", 1) for r in args.run)
else:
  RUN_DIRS = {k: os.path.join(BASE, f"runs/{k}_dt0.066_tf1e12") for k in LABELS}
FIG_DIR = args.fig_dir or os.path.join(BASE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
color_of = lambda c: COLORS.get(c, "tab:gray")


def load_run(run_dir):
  files = sorted(glob.glob(os.path.join(run_dir, "*_reduced.npz")))
  if not files:
    raise FileNotFoundError(f"no *_reduced.npz in {run_dir}")
  prefix = files[-1][:-len("_reduced.npz")]
  with np.load(files[-1]) as f:
    d = {k: f[k] for k in ("t_vec", "m_hist", "p_hist", "m_erupted_out", "Y_max", "p_ref0") if k in f.files}
    if "m_injected" in f.files:
      d["m_injected"] = f["m_injected"]
      d["inj_rate"] = f["inj_rate_total"]
  d["prefix"] = prefix
  d["dt"] = d["t_vec"][1] - d["t_vec"][0]
  if "m_injected" not in d:            # older constant-recharge runs: 8 fed chambers x 10/32 kg/s
    rate = 10.0 / d["m_hist"].shape[1] * 8
    d["m_injected"] = rate * d["t_vec"]
    d["inj_rate"] = np.full(d["t_vec"].size, rate)
  if os.path.exists(prefix + "_meta.json"):
    d["meta"] = json.load(open(prefix + "_meta.json"))
  return d


# reference single-dike conductance (one fully open 40-km dike), as in network_analysis.py
_coords = np.load(args.coords or os.path.join(BASE, "graph_coordinates.npz"))
_xyz = np.stack((_coords["x_coords"], 0 * _coords["x_coords"], _coords["z_coords"] - 40e3), axis=1)
_dist = np.sqrt(((_xyz[:, None, :] - _xyz[None, :, :])**2).sum(-1))
INJ = np.where(_xyz[:, 2] <= -40e3 + 0.001)[0]
OUT = _xyz.shape[0] - 1


def conductance_stats(d, i0):
  """Flux-based effective conductance over [i0, end], normalized by one open 40-km dike:
  C_Q / Y_ref = mean eruption rate / (rho Y_ref dp_bar), dp_bar = mean inlet - outlet overpressure.
  Also dp* = injection rate / (rho Y_ref), and the elastic-steady-state expectation dp*/dp_bar."""
  nan = float("nan")
  if "Y_max" not in d:
    return dict(cond_flux_norm=nan, dp_bar_MPa=nan, dp_star_MPa=nan, cond_expected_elastic=nan)
  Y_ref = np.max(d["Y_max"] * _dist) / 40e3
  p0 = d["p_ref0"] if "p_ref0" in d else d["p_hist"][0]
  pt = d["p_hist"][i0:] - p0
  dp_bar = np.mean(pt[:, INJ].mean(axis=1) - pt[:, OUT])
  span = d["t_vec"][-1] - d["t_vec"][i0]
  q_er = (d["m_erupted_out"][-1] - d["m_erupted_out"][i0]) / span
  q_in = (d["m_injected"][-1] - d["m_injected"][i0]) / span
  return dict(cond_flux_norm=float(q_er / (args.rho * Y_ref * dp_bar)) if dp_bar > 0 else nan,
              dp_bar_MPa=float(dp_bar / 1e6), dp_star_MPa=float(q_in / (args.rho * Y_ref) / 1e6),
              cond_expected_elastic=float(q_in / (args.rho * Y_ref * dp_bar)) if dp_bar > 0 else nan)


def eruption_events(d):
  t, me, dt = d["t_vec"], d["m_erupted_out"], d["dt"]
  dme = np.diff(me)
  steps = np.where(dme > 0)[0] + 1
  if steps.size == 0:
    return dict(t=np.zeros(0), mass=np.zeros(0), pulses=np.zeros(0, int))
  gap = max(args.event_gap_years * SPY, 3 * dt)
  groups = np.split(steps, np.where(np.diff(t[steps]) > gap)[0] + 1)
  return dict(t=np.array([t[g[0]] for g in groups]) / SPY,
              mass=np.array([dme[g - 1].sum() for g in groups]),
              pulses=np.array([len(g) for g in groups]))


def window_stats(d, t0_yr, t1_yr):
  """Statistics of eruptions with onset in [t0, t1] (yr); IETs need both onsets inside."""
  ev = d["events"]
  t_on = ev["t"]
  sel = (t_on >= t0_yr) & (t_on <= t1_yr)
  iet = np.diff(t_on)
  sel_iet = sel[1:] & sel[:-1]
  x = iet[sel_iet]
  t = d["t_vec"] / SPY
  i0, i1 = np.searchsorted(t, t0_yr), min(np.searchsorted(t, t1_yr), t.size - 1)
  inj = d["m_injected"][i1] - d["m_injected"][i0]
  er = d["m_erupted_out"][i1] - d["m_erupted_out"][i0]
  stored = d["m_hist"].sum(axis=1)
  nan = float("nan")
  return dict(
    window_yr=f"{t0_yr:.0f}-{t1_yr:.0f}",
    n_eruptions=int(sel.sum()),
    iet_mean_yr=float(x.mean()) if x.size else nan,
    iet_median_yr=float(np.median(x)) if x.size else nan,
    iet_cv=float(x.std() / x.mean()) if x.size > 1 else nan,
    iet_iqr_yr=float(np.subtract(*np.percentile(x, [75, 25]))) if x.size else nan,
    frac_short=float(np.mean(x < 0.9 * np.median(x))) if x.size else nan,
    iet_p05_yr=float(np.percentile(x, 5)) if x.size else nan,
    iet_p95_yr=float(np.percentile(x, 95)) if x.size else nan,
    mass_mean_1e9kg=float(ev["mass"][sel].mean() / 1e9) if sel.any() else nan,
    pulses_mean=float(ev["pulses"][sel].mean()) if sel.any() else nan,
    injected_1e12kg=float(inj / 1e12),
    erupted_over_injected=float(er / inj) if inj > 0 else nan,
    stored_over_injected=float((stored[i1] - stored[i0]) / inj) if inj > 0 else nan,
    eruption_rate_kg_s=float(er / ((t[i1] - t[i0]) * SPY)) if t[i1] > t[i0] else nan,
  )


def rolling_median(t_on, iet, window_yr):
  if iet.size < 3:
    return np.zeros(0), np.zeros(0)
  centers = np.linspace(t_on[1], t_on[-1], 200)
  med = np.full(centers.size, np.nan)
  for k, c in enumerate(centers):
    w = np.abs(t_on[1:] - c) <= window_yr / 2
    if w.sum() >= 3:
      med[k] = np.median(iet[w])
  return centers, med


# ---------------- load and compute ----------------
runs = {}
for label, run_dir in RUN_DIRS.items():
  try:
    d = load_run(run_dir)
  except FileNotFoundError as e:
    print(f"{label:13s} skipped ({e})")
    continue
  d["events"] = eruption_events(d)
  t_end = d["t_vec"][-1] / SPY
  first = d["events"]["t"][0] if d["events"]["t"].size else np.nan
  d["t_first_yr"] = first
  d["stats"] = {
    "last": window_stats(d, (1 - args.last_fraction) * t_end, t_end),
    "after_first": window_stats(d, first, t_end) if np.isfinite(first) else {},
  }
  d["stats"]["last"]["first_eruption_yr"] = float(first)
  d["stats"]["last"]["overshoot"] = float(d["p_hist"][:, -1].max() / args.p_erupt - 1)
  _i_half = np.searchsorted(d["t_vec"], (1 - args.last_fraction) * d["t_vec"][-1])
  d["stats"]["last"].update(conductance_stats(d, _i_half))
  runs[label] = d
  print(f"{label:13s} {os.path.basename(d['prefix'])}: t_final {t_end:,.0f} yr, "
        f"{d['events']['t'].size} eruptions, first at {first:,.0f} yr")

if not runs:
  raise SystemExit("no runs found")

# ---------------- table ----------------
keys = [k for k in runs[next(iter(runs))]["stats"]["last"] if k != "window_yr"]
print(f"\nStatistics over the last {args.last_fraction:.0%} of each run")
print(f"{'':24s}" + "".join(f"{c:>15s}" for c in runs))
for k in keys:
  print(f"{k:24s}" + "".join(f"{runs[c]['stats']['last'].get(k, np.nan):15.4g}" for c in runs))
if "viscoelastic" in runs:
  ref = runs["viscoelastic"]["stats"]["last"]
  print("\nRelative to viscoelastic (last window):")
  for c in runs:
    s = runs[c]["stats"]["last"]
    print(f"  {c:13s} mean IET x{s['iet_mean_yr']/ref['iet_mean_yr']:.2f}   "
          f"mass/eruption x{s['mass_mean_1e9kg']/ref['mass_mean_1e9kg']:.2f}   "
          f"erupted/injected {s['erupted_over_injected']:.2f} (visco {ref['erupted_over_injected']:.2f})   "
          f"first eruption {s['first_eruption_yr'] - ref['first_eruption_yr']:+,.0f} yr")
for c, d in runs.items():
  s = d["stats"]["last"]
  if s["pulses_mean"] > 1.5 or s["overshoot"] > 0.1:
    print(f"WARNING ({c}): eruptions look under-resolved (pulses/event {s['pulses_mean']:.2f}, "
          f"overshoot {s['overshoot']:.0%})")

out = {c: {"description": DESCRIPTION.get(c, ""), "run_prefix": os.path.basename(d["prefix"]),
           "meta": {k: d.get("meta", {}).get(k) for k in ("threshold", "dpdx_crit", "recharge", "dt_s")},
           **{w: s for w, s in d["stats"].items()}} for c, d in runs.items()}
json.dump(out, open(os.path.join(FIG_DIR, "synthesis_eruption_stats.json"), "w"), indent=2, default=str)
with open(os.path.join(FIG_DIR, "synthesis_eruption_stats.csv"), "w", newline="") as fh:
  w = csv.writer(fh)
  w.writerow(["run", "window", "statistic", "value"])
  for c, d in runs.items():
    for win, s in d["stats"].items():
      for k, v in s.items():
        w.writerow([c, win, k, v])

# ---------------- figure ----------------
fig, axs = plt.subplot_mosaic([["A", "B"], ["C", "D"], ["E", "F"]], figsize=(11, 11), dpi=150,
                              layout="constrained")
t_max = max(d["t_vec"][-1] for d in runs.values()) / SPY
for c, d in runs.items():
  col, ev = color_of(c), d["events"]
  t = d["t_vec"] / SPY
  # A: recharge (injection) rate
  axs["A"].plot(t, d["inj_rate"], color=col, lw=1.5, label=c)
  # B: IET vs time with rolling median
  if ev["t"].size > 1:
    iet = np.diff(ev["t"])
    axs["B"].plot(ev["t"][1:], iet, ".", ms=1.5, color=col, alpha=0.4)
    tc, med = rolling_median(ev["t"], iet, args.rolling_years)
    axs["B"].plot(tc, med, color=col, lw=2, label=c)
  # C, D: IET distribution in the last window
  t_half = (1 - args.last_fraction) * t[-1]
  sel = ev["t"] >= t_half
  x = np.diff(ev["t"])[sel[1:] & sel[:-1]] if ev["t"].size > 1 else np.zeros(0)
  if x.size:
    axs["C"].hist(x, bins=np.linspace(0, np.percentile(x, 99.5) * 1.05, 40), density=True,
                  histtype="step", lw=1.8, color=col, label=f"{c} (mean {x.mean():.0f} yr)")
    xs = np.sort(x)
    axs["D"].step(xs, np.arange(1, xs.size + 1) / xs.size, where="post", color=col, lw=1.8, label=c)
  # E: erupted vs injected cumulative
  axs["E"].plot(t, d["m_erupted_out"] / 1e12, color=col, lw=1.8, label=f"{c} erupted")
  axs["E"].plot(t, d["m_injected"] / 1e12, ":", color=col, lw=1.2)
  # F: mass per eruption over time
  if ev["t"].size:
    axs["F"].plot(ev["t"], ev["mass"] / 1e9, ".", ms=2, color=col, alpha=0.6, label=c)

axs["A"].set(xlabel="Time (yr)", ylabel="Recharge rate (kg/s)", title="Melt recharge (injection layer)",
             xlim=(0, t_max))
axs["A"].legend(fontsize=8)
axs["B"].set(xlabel="Time (yr)", ylabel="Inter-eruption time (yr)", xlim=(0, t_max), yscale="log",
             title=f"IET (dots) and {args.rolling_years:g}-yr rolling median")
axs["B"].legend(fontsize=8)
axs["C"].set(xlabel="IET (yr)", ylabel="Density", title=f"IET distribution, last {args.last_fraction:.0%}")
axs["C"].legend(fontsize=8)
axs["D"].set(xlabel="IET (yr)", ylabel="Cumulative fraction", title=f"IET CDF, last {args.last_fraction:.0%}")
axs["D"].legend(fontsize=8)
axs["E"].plot([], [], "k:", lw=1.2, label="injected")
axs["E"].set(xlabel="Time (yr)", ylabel="Mass ($10^{12}$ kg)", title="Cumulative erupted vs injected",
             xlim=(0, t_max))
axs["E"].legend(fontsize=7)
axs["F"].set(xlabel="Time (yr)", ylabel="Mass per eruption ($10^9$ kg)", title="Eruption size",
             xlim=(0, t_max))
axs["F"].legend(fontsize=8, markerscale=4)
for ext in ("png", "pdf"):
  fig.savefig(os.path.join(FIG_DIR, f"synthesis_eruptions.{ext}"), dpi=200)
plt.close(fig)
print(f"\nsynthesis written to {FIG_DIR}")
