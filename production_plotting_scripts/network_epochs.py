#!/usr/bin/env python3
"""
Eruption-aligned (superposed-epoch) view of the network: how the network leads up to and responds to
an eruption. All eruptions after a spin-up time are aligned at t = 0 (eruption onset) and each
quantity is summarized over relative time by its median and interquartile range across eruptions.
One figure per run.

Panels
  A  Overpressure (relative to the initial lithostatic state) of the eruptible chamber, the mean of
     the injection chambers, and depth-band means.
  B  Upward mass flux crossing fixed depth levels, from the saved chamber masses at the full
     timestep (flux across z = injection rate - d/dt[mass below z]), plus the eruption rate.
  C  Effective conductance from the injection chambers to all chambers above a depth level, from the
     saved 1-yr block-averaged dike conductances, with the "independent" multi-inlet rule: the mean
     over the injection chambers of the individual inlet-to-level conductances (inlets that do not
     reach the level contribute 0). Each level is normalized by the
     conductance of a single fully open dike spanning the injection layer to that level, so 1 means
     "transports like one open dike from the injection layer to this depth". The shallowest curve
     (outlet only) is the end-to-end measure.
  D  Mass anomaly of each depth band (chamber masses minus their mean over the aligned window):
     where mass is stored and released over the cycle.

Run on the smooth-threshold runs (dike flow is resolved there; with the sharp threshold, dikes pulse
every ~25 steps and sub-cycle windows mostly show that artifact).

Example
  python network_epochs.py --base /gpfs/projects/karlstrom/leif/magma_network
  python network_epochs.py --base . --run elastic=runs/elastic_smooth_dt0.066_tf1e12
Outputs (in --fig-dir): fig_epochs_<label>.png/.pdf, epochs_<label>.npz
"""
import os, glob, argparse
import matplotlib
matplotlib.use("Agg")
import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import matplotlib.pyplot as plt

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--base", default=".")
p.add_argument("--run", action="append", default=None, metavar="LABEL=DIR",
               help="run(s) to process; default: elastic, viscoelastic and pressure smooth runs in "
                    "<base>/runs/<case>_smooth_dt0.066_tf1e12")
p.add_argument("--coords", default=None, help="default <base>/graph_coordinates.npz")
p.add_argument("--fig-dir", default=None, help="default <base>/figures/epochs")
p.add_argument("--window-years", type=float, default=25.0, help="aligned window: -W .. +W years")
p.add_argument("--spinup-years", type=float, default=5000.0, help="use eruptions after this time")
p.add_argument("--event-gap-years", type=float, default=1.0)
p.add_argument("--levels-km", type=float, nargs="+", default=[-30.0, -20.0, -10.0],
               help="depth levels (km) for crossing fluxes and conductance")
p.add_argument("--flux-smooth-years", type=float, default=0.5,
               help="running mean applied to the step-level crossing fluxes")
p.add_argument("--rho", type=float, default=2500.0)
p.add_argument("--c-scale", choices=["linear", "symlog"], default="linear", help="panel C y-axis")
args = p.parse_args()

SPY = 365 * 24 * 3600
Z_SCALE = 40e3
BASE = os.path.abspath(args.base)
FIG_DIR = args.fig_dir or os.path.join(BASE, "figures", "epochs")
os.makedirs(FIG_DIR, exist_ok=True)
if args.run:
  RUNS = dict(r.split("=", 1) for r in args.run)
else:
  RUNS = {c: os.path.join(BASE, f"runs/{c}_smooth_dt0.066_tf1e12")
          for c in ("elastic", "viscoelastic", "pressure")}

coords = np.load(args.coords or os.path.join(BASE, "graph_coordinates.npz"))
X = coords["x_coords"]
Z = coords["z_coords"] - Z_SCALE
N = Z.size
OUT = N - 1
INJ = np.where(Z <= -Z_SCALE + 0.001)[0]
XYZ = np.stack((X, 0 * X, Z), axis=1)
DIST = np.sqrt(((XYZ[:, None, :] - XYZ[None, :, :])**2).sum(-1))
LEVELS = sorted(z * 1e3 for z in args.levels_km)
IU = np.triu_indices(N, 1)


# ---------------- conductance to a set of chambers (grounded sink set) ----------------
def conductance_to_set(W, sink):
  """Conductance from the injection chambers to a sink set (sink chambers held at one pressure).
  Returns (combined, independent):
    combined    unit flux enters with 1/n at each injection chamber; zero if any has no path to the
                sink set (shared inlet, the model's uniform injection);
    independent mean over the n injection chambers of the individual inlet-to-sink conductances,
                0 for those without a path."""
  W = np.where(W > 1e-9 * W.max(), W, 0.0) if W.max() > 0 else W
  if not W.any():
    return 0.0, 0.0
  _, lab = scipy.sparse.csgraph.connected_components(scipy.sparse.csr_matrix(W), directed=False)
  sink_labels = set(lab[sink])
  conn = np.array([lab[i] in sink_labels for i in INJ])
  if not conn.any():
    return 0.0, 0.0
  nodes = np.where(np.isin(lab, list(sink_labels)))[0]           # components that reach the sink
  sink_set = set(int(k) for k in sink)
  free = np.array([n for n in nodes if int(n) not in sink_set])   # unknown potentials
  L = np.diag(W.sum(axis=1)) - W
  Linv = np.linalg.inv(L[np.ix_(free, free)])
  pos = {int(n): k for k, n in enumerate(free)}
  ii = np.array([pos[int(i)] for i in INJ[conn]])
  independent = float(np.sum(1.0 / np.diag(Linv)[ii]) / INJ.size)
  combined = float(1.0 / (Linv[np.ix_(ii, ii)].sum() / ii.size**2)) if conn.all() else 0.0
  return combined, independent


def load_run(run_dir):
  f = sorted(glob.glob(os.path.join(run_dir, "*_reduced.npz")))
  if not f:
    raise FileNotFoundError(f"no *_reduced.npz in {run_dir}")
  with np.load(f[-1]) as z:
    d = {k: z[k] for k in z.files if k in ("t_vec", "m_hist", "p_hist", "m_erupted_out", "m_injected",
                                              "Y_max", "Ybin_mean", "Ybin_cnt", "bin_steps", "p_ref0")}
  d["prefix"] = f[-1][:-len("_reduced.npz")]
  d["dt"] = d["t_vec"][1] - d["t_vec"][0]
  if "m_injected" not in d:
    d["m_injected"] = 10.0 / N * INJ.size * d["t_vec"]
  return d


def events(d):
  t, me, dt = d["t_vec"], d["m_erupted_out"], d["dt"]
  s = np.where(np.diff(me) > 0)[0] + 1
  if s.size == 0:
    return np.zeros(0, int)
  g = np.split(s, np.where(np.diff(t[s]) > max(args.event_gap_years * SPY, 3 * dt))[0] + 1)
  return np.array([x[0] for x in g])


def running_mean(x, n):
  if n <= 1:
    return x
  k = np.ones(n) / n
  return np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 0, x)


def epoch_stack(series, idx, w):
  """series (T, ...) -> (n_events, 2w+1, ...) aligned at idx."""
  ok = (idx - w >= 0) & (idx + w < series.shape[0])
  return np.stack([series[i - w:i + w + 1] for i in idx[ok]]), ok


def band_label(lo, hi):
  return f"{lo/1e3:.0f} to {hi/1e3:.0f} km"


for label, run_dir in RUNS.items():
  try:
    d = load_run(run_dir)
  except FileNotFoundError as e:
    print(f"{label}: skipped ({e})")
    continue
  t, dt = d["t_vec"], d["dt"]
  ev = events(d)
  ev = ev[t[ev] >= args.spinup_years * SPY]
  if ev.size < 3:
    print(f"{label}: fewer than 3 eruptions after {args.spinup_years:g} yr, skipped")
    continue
  iet = np.diff(t[ev]) / SPY
  med_iet = float(np.median(iet))
  w = int(round(args.window_years * SPY / dt))
  rel = np.arange(-w, w + 1) * dt / SPY

  # A: overpressures (MPa): outlet, injection mean, depth bands
  p0 = d["p_ref0"] if "p_ref0" in d else d["p_hist"][0]
  pt = (d["p_hist"] - p0) / 1e6
  bounds = [-Z_SCALE + 1.0] + LEVELS + [-1.0]          # bands between injection layer and outlet
  band_sel = [np.where((Z > lo) & (Z <= hi) & (np.arange(N) != OUT))[0]
              for lo, hi in zip(bounds[:-1], bounds[1:])]
  p_series = {"eruptible chamber": pt[:, OUT], "injection chambers (mean)": pt[:, INJ].mean(axis=1)}
  for (lo, hi), sel in zip(zip(bounds[:-1], bounds[1:]), band_sel):
    if sel.size:
      p_series[f"{band_label(lo, hi)} (mean)"] = pt[:, sel].mean(axis=1)

  # B: upward mass flux crossing depth levels (kg/s), step resolution, lightly smoothed
  inj_rate = np.gradient(d["m_injected"], t)
  n_sm = max(1, int(round(args.flux_smooth_years * SPY / dt)))
  f_series = {}
  for zl in LEVELS:
    below = Z < zl
    m_below = d["m_hist"][:, below].sum(axis=1)
    f_series[f"crossing {zl/1e3:.0f} km"] = running_mean(inj_rate - np.gradient(m_below, t), n_sm)
  f_series["eruption rate"] = running_mean(np.gradient(d["m_erupted_out"], t), n_sm)

  # D: mass anomaly per depth band (1e9 kg)
  m_series = {}
  for (lo, hi), sel in zip(zip(bounds[:-1], bounds[1:]), band_sel):
    if sel.size:
      m_series[band_label(lo, hi)] = d["m_hist"][:, sel].sum(axis=1)
  m_series["injection chambers"] = d["m_hist"][:, INJ].sum(axis=1)
  m_series["eruptible chamber"] = d["m_hist"][:, OUT]

  stats = {}
  for name, ser in (("p", p_series), ("f", f_series), ("m", m_series)):
    for key, s in ser.items():
      st, ok = epoch_stack(s, ev, w)
      if name == "m":
        st = (st - st.mean(axis=1, keepdims=True)) / 1e9
      stats[(name, key)] = np.percentile(st, [25, 50, 75], axis=0)

  # C: conductance to depth levels from 1-yr blocks
  cond = {}
  if "Ybin_mean" in d and int(np.sum(d["Ybin_cnt"])) > 0:
    Y_ref = np.max(d["Y_max"] * DIST) / Z_SCALE
    bs = int(d["bin_steps"])
    nb = d["Ybin_cnt"].size
    wb = int(round(args.window_years * SPY / (bs * dt)))
    blk_ev = ev // bs
    ok = (blk_ev - wb >= 0) & (blk_ev + wb < nb)
    need = np.unique((blk_ev[ok][:, None] + np.arange(-wb, wb + 1)[None, :]).ravel())
    sets = {"eruptible chamber (end-to-end)": np.array([OUT])}
    for zl in sorted(LEVELS, reverse=True):
      sets[f"above {zl/1e3:.0f} km"] = np.where(Z >= zl)[0]
    vals = {("independent", k): np.full(nb, np.nan) for k in sets}
    Wm = np.zeros((N, N))
    for b in need:
      if d["Ybin_cnt"][b] == 0:
        continue
      Wm[:] = 0.0
      Wm[IU] = d["Ybin_mean"][b]
      Wm = Wm + Wm.T
      for k, sink in sets.items():
        vals[("independent", k)][b] = conductance_to_set(Wm, sink)[1]
      Wm[:] = 0.0
    # normalize by one open dike from the injection layer to the level
    for k, sink in sets.items():
      span = (0.0 if k.startswith("eruptible") else float(k.split()[1]) * 1e3) + Z_SCALE
      norm = Y_ref * Z_SCALE / max(span, 1.0)
      for r in ("independent",):
        st = np.stack([vals[(r, k)][b - wb:b + wb + 1] for b in blk_ev[ok]]) / norm
        cond[(r, k)] = np.nanpercentile(st, [25, 50, 75], axis=0)
    rel_b = np.arange(-wb, wb + 1) * bs * dt / SPY
  else:
    print(f"{label}: no block conductances saved (older run); panel C left empty")

  # ---------------- figure ----------------
  fig, axs = plt.subplot_mosaic([["A", "B"], ["C", "D"]], figsize=(12, 8.5), dpi=150, layout="constrained")
  cm = plt.cm.viridis

  def draw(ax, x, series, colors, scale=1.0):
    for (key, q), col in zip(series.items(), colors):
      ax.fill_between(x, q[0] * scale, q[2] * scale, color=col, alpha=0.2, lw=0)
      ax.plot(x, q[1] * scale, color=col, lw=1.6, label=key)

  def prep(prefix):
    return {k[1]: v for k, v in stats.items() if k[0] == prefix}

  ps = prep("p")
  draw(axs["A"], rel, ps, ["k", "tab:red"] + [cm(v) for v in np.linspace(0.15, 0.85, len(ps) - 2)])
  axs["A"].set(ylabel="Overpressure (MPa)", title="A. Overpressure (median, IQR shaded)")
  fs = prep("f")
  draw(axs["B"], rel, fs, [cm(v) for v in np.linspace(0.15, 0.85, len(fs) - 1)] + ["k"])
  axs["B"].set(ylabel="Upward mass flux (kg/s)",
               title=f"B. Flux across depth levels ({args.flux_smooth_years:g}-yr running mean)")
  top = max(np.nanmax(q[1]) for k, q in fs.items() if k != "eruption rate")
  axs["B"].set_ylim(min(0, np.nanmin([q[0].min() for q in fs.values()])), 1.5 * max(top, 1e-9))
  if cond:
    ind = {k: cond[("independent", k)] for k in sets}
    draw(axs["C"], rel_b, ind, ["k"] + [cm(v) for v in np.linspace(0.15, 0.85, len(ind) - 1)])
    axs["C"].set(ylabel="Normalized conductance",
                 title="C. Conductance to depth levels (independent inlets, 1-yr blocks)")
    if args.c_scale == "symlog":
      axs["C"].set_yscale("symlog", linthresh=0.05)
  else:
    axs["C"].text(0.5, 0.5, "no block conductances in this run", ha="center", va="center",
                  transform=axs["C"].transAxes)
  ms = prep("m")
  draw(axs["D"], rel, ms, [cm(v) for v in np.linspace(0.15, 0.85, len(ms) - 2)] + ["tab:red", "k"])
  axs["D"].set(ylabel=r"Mass anomaly ($10^9$ kg)", title="D. Mass stored by depth band (minus window mean)")
  for ax in axs.values():
    ax.axvline(0, color="0.3", lw=1)
    for s in (-1, 1):
      ax.axvline(s * med_iet, color="0.6", lw=0.8, ls="--")
    ax.set_xlabel("Time relative to eruption onset (yr)")
    ax.set_xlim(-args.window_years, args.window_years)
    if ax.get_legend_handles_labels()[0]:
      ax.legend(fontsize=7, loc="upper left")
  fig.suptitle(f"{label}: {ev.size} eruptions after {args.spinup_years:g} yr, median IET "
               f"{med_iet:.1f} yr (dashed: +/- median IET)", fontsize=11)
  for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG_DIR, f"fig_epochs_{label}.{ext}"), dpi=200)
  plt.close(fig)
  np.savez(os.path.join(FIG_DIR, f"epochs_{label}.npz"), rel_years=rel,
           **{f"{a}_{k}": v for (a, k), v in stats.items()},
           **({f"cond_{r}_{k}": v for (r, k), v in cond.items()} | ({"rel_block_years": rel_b} if cond else {})))
  print(f"{label}: {ev.size} eruptions, median IET {med_iet:.2f} yr -> fig_epochs_{label}.png")
