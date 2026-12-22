#!/usr/bin/env python3
"""
Eruption-cycle synthesis of network transport, elastic vs viscoelastic (two panels).

All eruptions after a spin-up time are aligned at their onset, and time is expressed as a fraction
of the run's median inter-eruption time (phase 0 = eruption onset, 1 = next eruption).

  A  Upward mass flux crossing depth levels, normalized by the injection (supply) rate, median over
     cycles (symmetric-log axis: the steady inter-eruptive leak and the syn-eruptive cascade on one
     plot). 1 = the supply rate.
  B  Cumulative mass crossing each level since just before the eruption, normalized by the supply
     over one cycle (injection rate x median IET). The jump at phase 0 is the syn-eruptive cascade;
     the slope afterwards is inter-eruptive transport. The value at phase 1 is the fraction of the
     supply that crosses the level per cycle (1 elastic; < 1 where the viscoelastic crust stores mass).
     Annotated: the inter-eruptive fraction of the per-cycle crossing mass at each level.

Inter-eruptive fraction: for each cycle, mass crossing a level between (onset + syn_end) and
(next onset + syn_start) divided by the mass crossing between (onset + syn_start) and
(next onset + syn_start); median over cycles. Default syn-eruptive window: -0.5 to +1.0 yr.

Example
  python network_cycle.py --base /gpfs/projects/karlstrom/leif/magma_network
Outputs (in --fig-dir, default <base>/figures): fig_cycle_synthesis.png/.pdf, cycle_synthesis.json
"""
import os, glob, json, argparse
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--base", default=".")
p.add_argument("--run", action="append", default=None, metavar="LABEL=DIR",
               help="default: elastic=<base>/runs/elastic_smooth_dt0.066_tf1e12 and "
                    "viscoelastic=<base>/runs/viscoelastic_smooth_dt0.066_tf1e12")
p.add_argument("--coords", default=None)
p.add_argument("--fig-dir", default=None)
p.add_argument("--spinup-years", type=float, default=5000.0)
p.add_argument("--event-gap-years", type=float, default=1.0)
p.add_argument("--levels-km", type=float, nargs="+", default=[-30.0, -20.0, -10.0])
p.add_argument("--syn-window", type=float, nargs=2, default=[-0.5, 1.0],
               help="syn-eruptive window relative to eruption onset (yr)")
p.add_argument("--flux-smooth-years", type=float, default=0.25)
p.add_argument("--phase-range", type=float, nargs=2, default=[-0.1, 1.0])
args = p.parse_args()

SPY = 365 * 24 * 3600
Z_SCALE = 40e3
BASE = os.path.abspath(args.base)
FIG_DIR = args.fig_dir or os.path.join(BASE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
RUNS = dict(r.split("=", 1) for r in args.run) if args.run else {
  "elastic": os.path.join(BASE, "runs/elastic_smooth_dt0.066_tf1e12"),
  "viscoelastic": os.path.join(BASE, "runs/viscoelastic_smooth_dt0.066_tf1e12")}
coords = np.load(args.coords or os.path.join(BASE, "graph_coordinates.npz"))
Z = coords["z_coords"] - Z_SCALE
N = Z.size
INJ = np.where(Z <= -Z_SCALE + 0.001)[0]
LEVELS = sorted((z * 1e3 for z in args.levels_km))
STYLES = ["-", "--", ":", "-."]


def load_run(run_dir):
  f = sorted(glob.glob(os.path.join(run_dir, "*_reduced.npz")))
  if not f:
    raise FileNotFoundError(f"no *_reduced.npz in {run_dir}")
  with np.load(f[-1]) as z:
    d = {k: z[k] for k in ("t_vec", "m_hist", "m_erupted_out", "m_injected") if k in z.files}
  if "m_injected" not in d:
    d["m_injected"] = 10.0 / N * INJ.size * d["t_vec"]
  d["dt"] = d["t_vec"][1] - d["t_vec"][0]
  return d


def onsets(d):
  t, me, dt = d["t_vec"], d["m_erupted_out"], d["dt"]
  s = np.where(np.diff(me) > 0)[0] + 1
  if s.size == 0:
    return np.zeros(0, int)
  g = np.split(s, np.where(np.diff(t[s]) > max(args.event_gap_years * SPY, 3 * dt))[0] + 1)
  return np.array([x[0] for x in g])


def running_mean(x, n):
  return x if n <= 1 else np.convolve(x, np.ones(n) / n, mode="same")


results, curves = {}, {}
for label, rd in RUNS.items():
  try:
    d = load_run(rd)
  except FileNotFoundError as e:
    print(f"{label}: skipped ({e})")
    continue
  t, dt = d["t_vec"], d["dt"]
  ev = onsets(d)
  ev = ev[t[ev] >= args.spinup_years * SPY]
  if ev.size < 4:
    print(f"{label}: too few eruptions after {args.spinup_years:g} yr, skipped")
    continue
  iet = np.diff(t[ev])
  T = float(np.median(iet))
  # supply over the analysed span
  i_a, i_b = ev[0], ev[-1]
  supply = (d["m_injected"][i_b] - d["m_injected"][i_a]) / (t[i_b] - t[i_a])

  # cumulative mass crossing each level (and erupted), at every step
  cum = {}
  for zl in LEVELS:
    below = d["m_hist"][:, Z < zl].sum(axis=1)
    cum[f"{zl/1e3:.0f} km"] = d["m_injected"] - (below - below[0])
  cum["eruption"] = d["m_erupted_out"]
  n_sm = max(1, int(round(args.flux_smooth_years * SPY / dt)))

  # phase grid and aligned stacks
  ph = np.linspace(args.phase_range[0], args.phase_range[1], 400)
  a, b = args.syn_window[0] * SPY, args.syn_window[1] * SPY
  out = {"median_iet_yr": T / SPY, "supply_kg_s": supply, "n_cycles": int(ev.size - 1),
         "inter_eruptive_fraction": {}, "crossed_per_cycle_over_supply": {}}
  curves[label] = {}
  for key, c in cum.items():
    flux = running_mean(np.gradient(c, t), n_sm) / supply
    F, C = [], []
    fr, cr = [], []
    for k in range(ev.size - 1):
      t0 = t[ev[k]]
      tt = t0 + ph * T
      if tt[0] < t[0] or tt[-1] > t[-1]:
        continue
      F.append(np.interp(tt, t, flux))
      c_ref = np.interp(t0 + a, t, c)
      C.append((np.interp(tt, t, c) - c_ref) / (supply * T))
      # inter-eruptive fraction for this cycle
      t1 = t[ev[k + 1]]
      tot = np.interp(t1 + a, t, c) - c_ref
      inter = np.interp(t1 + a, t, c) - np.interp(t0 + b, t, c)
      if tot > 0:
        fr.append(inter / tot)
        cr.append(tot / (supply * (t1 - t0)))
    F, C = np.array(F), np.array(C)
    curves[label][key] = (ph, np.percentile(F, [25, 50, 75], axis=0), np.percentile(C, [25, 50, 75], axis=0))
    out["inter_eruptive_fraction"][key] = float(np.median(fr)) if fr else float("nan")
    out["crossed_per_cycle_over_supply"][key] = float(np.median(cr)) if cr else float("nan")
  results[label] = out
  print(f"{label}: {out['n_cycles']} cycles, median IET {out['median_iet_yr']:.1f} yr; "
        "inter-eruptive fraction " + ", ".join(f"{k} {v:.2f}" for k, v in out["inter_eruptive_fraction"].items()))

if not results:
  raise SystemExit("no runs found")

# ---------------- figure ----------------
keys = [f"{zl/1e3:.0f} km" for zl in LEVELS] + ["eruption"]
cols = {k: c for k, c in zip(keys, list(plt.cm.viridis(np.linspace(0.15, 0.85, len(keys) - 1))) + ["k"])}
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150, layout="constrained")
for (label, cv), ls in zip(curves.items(), STYLES):
  for key in keys:
    ph, F, C = cv[key]
    lab = "eruption rate" if key == "eruption" else f"crossing {key}"
    axs[0].plot(ph, F[1], color=cols[key], ls=ls, lw=1.6)
    axs[1].plot(ph, C[1], color=cols[key], ls=ls, lw=1.6)
    if ls == "-":
      axs[0].fill_between(ph, F[0], F[2], color=cols[key], alpha=0.12, lw=0)
      axs[1].fill_between(ph, C[0], C[2], color=cols[key], alpha=0.12, lw=0)
axs[0].axhline(1.0, color="0.5", lw=0.8, ls=":")
axs[0].set_yscale("symlog", linthresh=1.0)
axs[0].set(xlabel="Phase of eruption cycle (time since onset / median IET)",
           ylabel="Upward mass flux / supply rate", title="A. Transport across depth levels")
axs[1].set(xlabel="Phase of eruption cycle (time since onset / median IET)",
           ylabel="Cumulative mass crossed / supply per cycle",
           title="B. Cumulative transport since eruption")
for ax in axs:
  ax.axvline(0, color="0.3", lw=1)
  ax.set_xlim(*args.phase_range)
handles = [Line2D([], [], color=cols[k], lw=1.8, label=("eruption" if k == "eruption" else f"crossing {k}"))
           for k in keys]
handles += [Line2D([], [], color="0.3", ls=ls, lw=1.6,
                   label=f"{lab} (median IET {results[lab]['median_iet_yr']:.1f} yr)")
            for lab, ls in zip(curves, STYLES)]
axs[0].legend(handles=handles, fontsize=7.5, loc="upper right")
txt = "inter-eruptive fraction of\nper-cycle crossing mass\n" + "\n".join(
  f"{lab}: " + ", ".join(f"{k.replace(' km', '')} {v:.2f}" for k, v in r["inter_eruptive_fraction"].items()
                         if k != "eruption") for lab, r in results.items())
axs[1].text(0.98, 0.04, txt + "\n(levels in km)", transform=axs[1].transAxes, ha="right", va="bottom",
            fontsize=7.5, bbox=dict(boxstyle="round", fc="white", ec="0.7"))
for ext in ("png", "pdf"):
  fig.savefig(os.path.join(FIG_DIR, f"fig_cycle_synthesis.{ext}"), dpi=200)
plt.close(fig)
json.dump(results, open(os.path.join(FIG_DIR, "cycle_synthesis.json"), "w"), indent=2)
print(f"written to {FIG_DIR}/fig_cycle_synthesis.png")
