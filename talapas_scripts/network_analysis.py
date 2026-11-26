#!/usr/bin/env python3
"""
Analysis of network_run.py output (elastic and viscoelastic): time to first eruption,
inter-eruption-time (IET) statistics over the last part of each run, and the multipanel
summary figure. Same code as network_analysis.ipynb.

Example
  python network_analysis.py --base /gpfs/projects/karlstrom/leif/magma_network
  python network_analysis.py --elastic-dir runs/elastic_dt0.066_tf1e12 \
      --viscoelastic-dir runs/viscoelastic_dt0.066_tf1e12 --coords graph_coordinates.npz \
      --zoom-years 5000 5050 --inset-years 5000 5050 --contour-stride-years 2000 \\
      --short-avg-years 10 --long-avg-years 100 --inset-avg-years 5
Outputs (in --fig-dir): iet_stats_last_half.json, iet_statistics_last_half.png/.pdf,
fig_network_<case>_<tag>.png/.pdf
"""
import os, glob, json, argparse
import matplotlib
matplotlib.use("Agg")
import numpy as np
import scipy.spatial
import matplotlib.pyplot as plt
import networkx as nx

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--base", default=".", help="directory with runs/ and graph_coordinates.npz")
p.add_argument("--run", action="append", default=None, metavar="LABEL=DIR",
               help="run to include (repeatable); default: elastic, viscoelastic, lognormal, pressure "
                    "under <base>/runs/<label>_dt0.066_tf1e12 (missing runs are skipped)")
p.add_argument("--elastic-dir", default=None, help="default: <base>/runs/elastic_dt0.066_tf1e12")
p.add_argument("--viscoelastic-dir", default=None, help="default: <base>/runs/viscoelastic_dt0.066_tf1e12")
p.add_argument("--coords", default=None, help="default: <base>/graph_coordinates.npz")
p.add_argument("--fig-dir", default=None, help="default: <base>/figures")
p.add_argument("--last-fraction", type=float, default=0.5, help="fraction of each run used for IET statistics")
p.add_argument("--event-gap-years", type=float, default=1.0)
p.add_argument("--zoom-years", type=float, nargs=2, default=[5000, 5050], help="panel E window (yr)")
p.add_argument("--main-xlim-years", type=float, default=None, help="panel A time limit (yr); default: end of run")
p.add_argument("--short-avg-years", type=float, default=10, help="grey conductance curve window (yr)")
p.add_argument("--long-avg-years", type=float, default=100, help="black conductance curve window (yr)")
p.add_argument("--inset-avg-years", type=float, default=5, help="inset conductance window (yr)")
p.add_argument("--cond-ylim", default="auto", help='panel A conductance axis: "auto", "long", or a number')
p.add_argument("--contour-xlim", type=float, default=None,
               help="panel C mass limit (1e9 kg); default: max mass transported by the end (all cases)")
p.add_argument("--contour-stride-years", type=float, default=2000, help="time between panel C contours (yr)")
p.add_argument("--inset-years", type=float, nargs=2, default=[5000, 5050], help="panel A inset window (yr)")
p.add_argument("--auto-inset", action="store_true", help="inset spans spin-up to steady state instead")
p.add_argument("--inset-cycles", type=int, default=6, help="steady-state cycles in the automatic inset")
p.add_argument("--no-inset", action="store_true")
args = p.parse_args()

seconds_per_year = 365 * 24 * 3600
BASE = os.path.abspath(args.base)
RUN_DIRS = {
  "elastic":      args.elastic_dir or os.path.join(BASE, "runs/elastic_dt0.066_tf1e12"),
  "viscoelastic": args.viscoelastic_dir or os.path.join(BASE, "runs/viscoelastic_dt0.066_tf1e12"),
  "lognormal":    os.path.join(BASE, "runs/lognormal_dt0.066_tf1e12"),
  "pressure":     os.path.join(BASE, "runs/pressure_dt0.066_tf1e12"),
}
if args.run:
  RUN_DIRS = dict(r.split("=", 1) for r in args.run)
COORDS = args.coords or os.path.join(BASE, "graph_coordinates.npz")
FIG_DIR = args.fig_dir or os.path.join(BASE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
Z_SCALE = 40e3
MASS_IN_RATE = 10.0
P_ERUPT = 5e6
EVENT_GAP_YEARS = args.event_gap_years
LAST_FRACTION = args.last_fraction
CASE_COLORS = {"elastic": "tab:blue", "viscoelastic": "tab:orange",
               "lognormal": "tab:green", "pressure": "tab:red"}
color_of = lambda c: CASE_COLORS.get(c, "tab:gray")
INJ_RULE = "node0"
FIG_OPTS = dict(zoom_years=tuple(args.zoom_years), main_xlim_years=args.main_xlim_years,
                short_years=args.short_avg_years, long_years=args.long_avg_years,
                inset_avg_years=args.inset_avg_years, inset_cycles=args.inset_cycles,
                cond_ylim=args.cond_ylim,
                contour_xlim=args.contour_xlim if args.contour_xlim is not None else "auto",
                contour_stride_years=args.contour_stride_years,
                inset_years=None if args.no_inset else ("auto" if args.auto_inset else tuple(args.inset_years)))
coords = np.load(COORDS)
x_nodes = coords["x_coords"]
z_nodes = coords["z_coords"] - Z_SCALE
y_nodes = 0.0 * x_nodes
N_chamber = x_nodes.size
OUT_NODE = N_chamber - 1                                   # eruptible chamber
INJ_NODES = np.where(z_nodes <= -Z_SCALE + 0.001)[0]       # fed chambers
known_mass_in_rate = MASS_IN_RATE / N_chamber * len(INJ_NODES)   # total injection (kg/s)


def load_run(run_dir):
  """Load the reduced output of one network_run.py run directory."""
  files = sorted(glob.glob(os.path.join(run_dir, "*_reduced.npz")))
  if not files:
    raise FileNotFoundError(f"no *_reduced.npz in {run_dir}")
  prefix = files[-1][:-len("_reduced.npz")]
  d = {"prefix": prefix, "run_dir": run_dir}
  with np.load(files[-1]) as f:
    for k in f.files:
      d[k] = f[k]
  if os.path.exists(prefix + "_meta.json"):
    d["meta"] = json.load(open(prefix + "_meta.json"))
  d["dt"] = d["t_vec"][1] - d["t_vec"][0]
  if "m_injected" not in d:            # runs with constant recharge saved before this was stored
    d["m_injected"] = known_mass_in_rate * d["t_vec"]
  return d


runs = {}
for case, run_dir in RUN_DIRS.items():
  try:
    runs[case] = load_run(run_dir)
    d = runs[case]
    print(f"{case:13s} {os.path.basename(d['prefix'])}: {d['t_vec'].size} steps, "
          f"dt = {d['dt']/seconds_per_year:.3f} yr, t_final = {d['t_vec'][-1]/seconds_per_year:,.0f} yr, "
          f"erupted {d['m_erupted_out'][-1]:.3e} kg")
  except FileNotFoundError as e:
    print(f"{case}: skipped ({e})")

def eruption_events(d):
  t, me, dt = d["t_vec"], d["m_erupted_out"], d["dt"]
  dme = np.diff(me)
  steps = np.where(dme > 0)[0] + 1
  if steps.size == 0:
    return dict(t=np.zeros(0), mass=np.zeros(0), pulses=np.zeros(0, int))
  gap = max(EVENT_GAP_YEARS * seconds_per_year, 3 * dt)
  groups = np.split(steps, np.where(np.diff(t[steps]) > gap)[0] + 1)
  return dict(t=np.array([t[g[0]] for g in groups]) / seconds_per_year,     # onset (yr)
              mass=np.array([dme[g - 1].sum() for g in groups]),            # kg
              pulses=np.array([len(g) for g in groups]))


for case, d in runs.items():
  d["events"] = ev = eruption_events(d)
  t_end = d["t_vec"][-1] / seconds_per_year
  t_half = (1 - LAST_FRACTION) * t_end
  d["t_half"] = t_half
  first = ev["t"][0] if ev["t"].size else np.nan
  d["t_first_yr"] = first
  print(f"{case:13s} time to first eruption: {first:,.1f} yr   ({ev['t'].size} eruptions in total)")

def last_half_stats(d):
  ev, t_half = d["events"], d["t_half"]
  t_on = ev["t"]
  iet = np.diff(t_on)
  sel_iet = t_on[1:] >= t_half                    # both onsets... the later onset in the last half
  sel_iet &= t_on[:-1] >= t_half                  # ...and the earlier one too (no cross-boundary IET)
  sel_ev = t_on >= t_half
  t = d["t_vec"] / seconds_per_year
  i_half = np.searchsorted(t, t_half)
  span_s = d["t_vec"][-1] - d["t_vec"][i_half]
  erupted = d["m_erupted_out"][-1] - d["m_erupted_out"][i_half]
  stored = d["m_hist"].sum(axis=1)
  dstored = stored[-1] - stored[i_half]
  overshoot = d["p_hist"][:, OUT_NODE].max() / P_ERUPT - 1
  x = iet[sel_iet]
  return dict(
    n_eruptions=int(sel_ev.sum()),
    iet_mean_yr=x.mean() if x.size else np.nan,
    iet_median_yr=np.median(x) if x.size else np.nan,
    iet_std_yr=x.std() if x.size else np.nan,
    iet_cv=x.std() / x.mean() if x.size else np.nan,
    iet_p05_yr=np.percentile(x, 5) if x.size else np.nan,
    iet_p95_yr=np.percentile(x, 95) if x.size else np.nan,
    mass_mean_1e9kg=ev["mass"][sel_ev].mean() / 1e9 if sel_ev.any() else np.nan,
    pulses_mean=ev["pulses"][sel_ev].mean() if sel_ev.any() else np.nan,
    erupted_over_injected=erupted / (d["m_injected"][-1] - d["m_injected"][i_half]),
    stored_over_injected=dstored / (d["m_injected"][-1] - d["m_injected"][i_half]),
    first_eruption_yr=d["t_first_yr"],
    overshoot=overshoot,
  ), x


stats = {}
for case, d in runs.items():
  stats[case], d["iet_last"] = last_half_stats(d)

keys = list(next(iter(stats.values())).keys()) if stats else []
print(f"Last {LAST_FRACTION:.0%} of each run")
print(f"{'':24s}" + "".join(f"{c:>15s}" for c in stats))
for k in keys:
  print(f"{k:24s}" + "".join(f"{stats[c][k]:15.4g}" for c in stats))
if "elastic" in stats and "viscoelastic" in stats:
  e, v = stats["elastic"], stats["viscoelastic"]
  print(f"\nviscoelastic / elastic:  mean IET x{v['iet_mean_yr']/e['iet_mean_yr']:.2f}, "
        f"erupted fraction x{v['erupted_over_injected']/e['erupted_over_injected']:.2f}, "
        f"first eruption {v['first_eruption_yr'] - e['first_eruption_yr']:+.0f} yr")
for c, s in stats.items():
  if s["pulses_mean"] > 1.5 or s["overshoot"] > 0.1:
    print(f"WARNING ({c}): eruptions look under-resolved (pulses/event {s['pulses_mean']:.2f}, "
          f"overshoot {s['overshoot']:.0%}); use a smaller timestep.")
json.dump({c: {k: float(v) for k, v in s.items()} for c, s in stats.items()},
          open(os.path.join(FIG_DIR, "iet_stats_last_half.json"), "w"), indent=2)

fig, axs = plt.subplot_mosaic([["A", "A", "B"], ["C", "D", "E"]], figsize=(11, 6.5), dpi=150,
                              layout="constrained")
for case, d in runs.items():
  ev, col = d["events"], color_of(case)
  # A: IET vs time (whole run), last half shaded
  axs["A"].plot(ev["t"][1:], np.diff(ev["t"]), ".", ms=2.5, color=col, label=case)
  # B: time to first eruption
  axs["B"].bar(case, d["t_first_yr"], color=col)
  x = d["iet_last"]
  if x.size:
    bins = np.linspace(0, np.percentile(np.concatenate([r["iet_last"] for r in runs.values()]), 99.5), 50)
    # C: histogram (last half)
    axs["C"].hist(x, bins=bins, histtype="stepfilled", alpha=0.45, color=col, label=case)
    axs["C"].axvline(x.mean(), color=col, ls="--", lw=1.2)
    # D: empirical CDF (last half)
    xs = np.sort(x)
    axs["D"].step(xs, np.arange(1, xs.size + 1) / xs.size, where="post", color=col, lw=1.8, label=case)
  # E: cumulative erupted mass vs time
  axs["E"].plot(d["t_vec"] / seconds_per_year, d["m_erupted_out"] / 1e12, color=col, label=case)
t_half_max = max(d["t_half"] for d in runs.values()) if runs else 0
axs["A"].axvspan(t_half_max, max(d["t_vec"][-1] for d in runs.values()) / seconds_per_year,
                 color="0.9", zorder=-1, label="last half (statistics)")
axs["A"].set(xlabel="Time (years)", ylabel="Inter-eruption time (yr)", title="IET of each eruption")
axs["A"].legend(fontsize=8, markerscale=3)
axs["B"].set(ylabel="Time to first eruption (yr)", title="Spin-up")
for c, d in runs.items():
  axs["B"].text(c, d["t_first_yr"], f"{d['t_first_yr']:,.0f}", ha="center", va="bottom", fontsize=9)
axs["C"].set(xlabel="IET (yr)", ylabel="Count", title="IET distribution, last half (dashed: mean)")
axs["C"].legend(fontsize=8)
axs["D"].set(xlabel="IET (yr)", ylabel="Cumulative fraction", title="IET CDF, last half")
for case, d in runs.items():
  axs["E"].plot(d["t_vec"] / seconds_per_year, d["m_injected"] / 1e12, ":", color=color_of(case), lw=1)
axs["E"].plot([], [], "k:", lw=1, label="injected")
axs["E"].set(xlabel="Time (years)", ylabel="Erupted mass ($10^{12}$ kg)", title="Cumulative eruption")
axs["E"].legend(fontsize=8)
fig.savefig(os.path.join(FIG_DIR, "iet_statistics_last_half.png"), dpi=200)
fig.savefig(os.path.join(FIG_DIR, "iet_statistics_last_half.pdf"))
plt.close(fig)

def derived_fields(d):
  """Fields needed by the summary figure (as in network_run.py); cached in d."""
  if "_derived" in d:
    return d["_derived"]
  t_vec, m_hist = d["t_vec"], d["m_hist"]
  z_samples = 400
  z_sample_mesh = np.linspace(z_nodes.min(), z_nodes.max(), z_samples)
  above = (z_sample_mesh[:, np.newaxis] > z_nodes).astype(float)
  dm = np.diff(m_hist, axis=0)
  m_cdfs = np.cumsum(np.diff(d["m_injected"])[:, np.newaxis] - dm @ above.T, axis=0)
  delta_m = m_hist.sum(axis=1) - m_hist.sum(axis=1)[0]
  xyz = np.stack((x_nodes, y_nodes, z_nodes), axis=1)
  Y_ref = np.max(d["Y_max"] * scipy.spatial.distance.cdist(xyz, xyz)) / Z_SCALE
  Y_select = 0.5 * (d["Y_mean"] + d["Y_mean"].T)
  G = nx.Graph(Y_select)
  w = np.array([e["weight"] for _, _, e in G.edges(data=True)])
  lw = np.log10(w)
  edge_colors = np.zeros((w.size, 4))
  edge_colors[:, 3] = (lw - lw.min()) / (lw.max() - lw.min())
  connectivity_output = []
  for n in (1, 10, 100):
    t_center = t_vec if n == 1 else 0.5 * (t_vec[:-n+1] + t_vec[n-1:])
    connectivity_output.append((n, n * d["dt"], t_center, d[f"cond_{n}"]))
  d["_derived"] = dict(z_sample_mesh=z_sample_mesh, m_cdfs=m_cdfs, delta_m=delta_m, Y_ref=Y_ref, G=G,
                       edge_colors=edge_colors, connectivity_output=connectivity_output)
  return d["_derived"]


pos = {i: (x_nodes[i] / 1e3, z_nodes[i] / 1e3) for i in range(N_chamber)}
depth_colors = matplotlib.cm.plasma((z_nodes - z_nodes.min()) / (z_nodes.max() - z_nodes.min()))


def effective_conductance(W, inj=None, out=None):
  """s-t effective conductance of the symmetric weighted graph W (see markdown above)."""
  inj = INJ_NODES if inj is None else inj
  out = OUT_NODE if out is None else out
  # Drop round-off residue from the running window sums (closed dikes have Y = 0 exactly)
  W = np.where(W > 1e-9 * W.max(), W, 0.0) if W.max() > 0 else W
  if not W.any():
    return 0.0
  _, labels = scipy.sparse.csgraph.connected_components(scipy.sparse.csr_matrix(W), directed=False)
  if INJ_RULE == "node0" and labels[inj[0]] != labels[out]:
    return 0.0
  inj_c = inj[labels[inj] == labels[out]]
  if inj_c.size == 0:
    return 0.0
  nodes = np.where(labels == labels[out])[0]
  Wc = W[np.ix_(nodes, nodes)]
  L = np.diag(Wc.sum(axis=1)) - Wc
  chi = np.zeros(nodes.size)
  chi[np.searchsorted(nodes, inj_c)] = 1.0 / inj_c.size
  k_out = np.searchsorted(nodes, out)
  chi[k_out] = -1.0
  keep = np.arange(nodes.size) != k_out
  try:
    v = np.linalg.solve(L[np.ix_(keep, keep)], chi[keep])
  except np.linalg.LinAlgError:
    v = np.linalg.lstsq(L[np.ix_(keep, keep)], chi[keep], rcond=None)[0]
  return 1.0 / np.dot(chi[keep], v)


def conductance_series(d, window_years):
  """Effective conductance averaged over window_years, as (t_years, conductance, kind).

  Graph-averaged (correct for relay transport): the dike conductances are averaged over the
  window first and the source-to-outlet conductance is computed for the averaged network. This
  needs the block-averaged conductances saved by network_run.py (Ybin_mean, Ybin_cnt), available
  for runs made with the updated script; windows are multiples of the block length. Otherwise
  falls back to the time mean of the instantaneous conductance (underestimates relay transport)."""
  cache = d.setdefault("_cond_cache", {})
  if window_years in cache:
    return cache[window_years]
  dt = d["dt"]
  if "Ybin_mean" in d and int(np.sum(d["Ybin_cnt"])) > 0:
    bin_steps = int(d["bin_steps"])
    cnt = d["Ybin_cnt"].astype(float)
    sums = d["Ybin_mean"].astype(float) * cnt[:, None]
    nb = max(1, int(round(window_years * seconds_per_year / (bin_steps * dt))))
    cs = np.vstack([np.zeros((1, sums.shape[1])), np.cumsum(sums, axis=0)])
    cc = np.concatenate([[0.0], np.cumsum(cnt)])
    missing = np.concatenate([[0], np.cumsum(cnt == 0)])
    iu = np.triu_indices(N_chamber, 1)
    n_win = cnt.size - nb + 1
    cond = np.full(max(n_win, 0), np.nan)
    W = np.zeros((N_chamber, N_chamber))
    for k in range(n_win):
      if missing[k + nb] - missing[k] > 0:
        continue
      W[iu] = (cs[k + nb] - cs[k]) / (cc[k + nb] - cc[k])
      cond[k] = effective_conductance(W + W.T)
    t_center = (np.arange(n_win) * bin_steps + 0.5 * nb * bin_steps) * dt / seconds_per_year
    result = (t_center, cond, "graph-averaged")
  else:
    n = max(1, int(round(window_years * seconds_per_year / dt)))
    c1 = d["cond_1"]
    csum = np.concatenate([[0.0], np.cumsum(c1)])
    cond = (csum[n:] - csum[:-n]) / n
    t_center = 0.5 * (d["t_vec"][:c1.size - n + 1] + d["t_vec"][n - 1:]) / seconds_per_year
    result = (t_center, cond, "time-mean of instantaneous")
  cache[window_years] = result
  return result

def auto_inset_window(d, n_cycles=6, lead_cycles=1.5):
  """Inset window from shortly before the first eruption through n_cycles steady-state IETs."""
  ev = d.get("events") or eruption_events(d)
  if ev["t"].size == 0:
    return None
  iet_last = d.get("iet_last", np.zeros(0))
  iet_ss = np.median(iet_last) if iet_last.size else (np.median(np.diff(ev["t"])) if ev["t"].size > 1 else 100.0)
  t0 = max(0.0, ev["t"][0] - lead_cycles * iet_ss)
  return (t0, ev["t"][0] + n_cycles * iet_ss)


def summary_figure(d, fig_name, zoom_years=(5000, 5050), main_xlim_years=None,
                   contour_xlim=None, contour_stride_years=2000, inset_years=(5000, 5050),
                   inset_cycles=6, short_years=10, long_years=100, inset_avg_years=5,
                   cond_ylim="auto", inset_box=(0.07, 0.542, 0.288, 0.378)):
  """Multipanel summary figure for one run.
  zoom_years: panel E window (yr); main_xlim_years: panel A time axis (yr), None = end of run;
  contour_xlim: panel C mass axis (1e9 kg), None = this run's final maximum;
  contour_stride_years: time between panel C contours (yr);
  short_years / long_years: averaging windows of the grey / black conductance curves (yr);
  inset_avg_years: averaging window of the inset conductance (yr);
  cond_ylim: panel A conductance axis: "auto" (fit the short-window curve), "long", or a number;
  inset_years: panel A inset window (yr), "auto" (first eruption -> inset_cycles steady IETs) or None;
  inset_box: inset position in panel-A axes fraction (x0, y0, width, height)."""
  t_vec, m_hist, m_erupted_out, dt = d["t_vec"], d["m_hist"], d["m_erupted_out"], d["dt"]
  total_traffic = d["total_traffic"]
  f = derived_fields(d)
  m_cdfs, delta_m, Y_ref, G = f["m_cdfs"], f["delta_m"], f["Y_ref"], f["G"]
  edge_colors, z_sample_mesh = f["edge_colors"], f["z_sample_mesh"]
  connectivity_output = f["connectivity_output"]
  effective_cond = connectivity_output[0][3]
  if contour_xlim is None:
    contour_xlim = m_cdfs[-1].max() / 1e9
  if isinstance(inset_years, str) and inset_years == "auto":
    inset_years = auto_inset_window(d, n_cycles=inset_cycles)
  """ Combined summary figure """

  # Options
  HIGHLIGHT_NODES = [24, 27, 25, 23, 26, 4]   # chambers shown in panel E (plus the eruptible one)
  ZOOM_YEARS = tuple(zoom_years)              # time window of panel E (years); moved to the
                                              # end of the run if the run is shorter
  ERUPT_BAR_KGS = None                        # panel E erupted-rate scale bar (kg/s); None = auto
  MAIN_XLIM_YEARS = main_xlim_years           # panel A time range (years)
  CONTOUR_STRIDE_YEARS = contour_stride_years # time between mass contours in panel C (years)
  MASS_YLIM = None                            # panel A mass axis top (1e12 kg); None = automatic
                                              # (the original viscoelastic figure used 0.6)
  CONTOUR_XLIM = contour_xlim                 # panel C mass axis (1e9 kg)

  layout = [['A', 'A'],
            ['B', 'C'],
            ['B', 'E']]
  fig, axes = plt.subplot_mosaic(layout, figsize=(7.5, 8.5), dpi=200,
    gridspec_kw={'height_ratios': [2, 1.2, 1.5], 'wspace': 0.38, 'hspace': 0.4})
  ax_main, ax_net, ax_contours, ax_zoom = axes["A"], axes["B"], axes["C"], axes["E"]

  """ A: effective conductance and stored/erupted mass """
  # conductance averaged over a short and a long window (graph-averaged when block data exist)
  t_s, c_s, avg_kind = conductance_series(d, short_years)
  t_l, c_l, _ = conductance_series(d, long_years)
  ax_main.plot(t_s, c_s / Y_ref, color=[0.72, 0.72, 0.72], lw=0.8, zorder=-11,
               label=f"{short_years:g}-yr average")
  ax_main.plot(t_l, c_l / Y_ref, color='k', label=f"{long_years:g}-yr average")
  ax_main.legend(title=avg_kind, title_fontsize=6, fontsize=7, loc="lower right", framealpha=0.9)
  if cond_ylim == "auto":            # fit the short-window curve inside the plotted time range
    _w = t_s <= (main_xlim_years or t_vec[-1] / seconds_per_year)
    _top = np.nanmax(c_s[_w]) / Y_ref if np.any(_w & np.isfinite(c_s)) else 1.0
    ax_main.set_ylim(0, 1.1 * max(_top, 1e-12))
  elif cond_ylim == "long":
    ax_main.set_ylim(0, 2.5 * max(np.nanmax(c_l) / Y_ref, 1e-12))
  else:
    ax_main.set_ylim(0, float(cond_ylim))
  ax_main.set_ylabel("Effective conductance, normalized", fontsize=9)
  ax_main.set_xlabel("Time (years)", fontsize=10)
  xlim_years = MAIN_XLIM_YEARS if MAIN_XLIM_YEARS else t_vec[-1] / seconds_per_year   # None: end of run
  ax_main.set_xlim(0, xlim_years)
  ax_main2x = ax_main.secondary_xaxis("top", functions=(
    lambda yr: yr * seconds_per_year / 1e9, lambda s: s * 1e9 / seconds_per_year))
  ax_main2x.set_xlabel("Time ($10^9$ s)")

  ax_main2 = ax_main.twinx()
  ax_main2.plot(t_vec / seconds_per_year, delta_m / 1e12, 'b', label="Stored")
  line_handle, = ax_main2.plot(t_vec / seconds_per_year, m_erupted_out / 1e12, 'r', label="Erupted")
  in_window = t_vec / seconds_per_year <= xlim_years
  mass_top = MASS_YLIM if MASS_YLIM is not None else 1.1 * max(
    delta_m[in_window].max(), m_erupted_out[in_window].max()) / 1e12
  ax_main2.set_ylim(0, mass_top)
  ax_main2.set_ylabel(r"Mass magma ($10^{12}$ kg)", fontsize=10)
  ax_main2.legend(fontsize=10, loc="upper right", framealpha=1.0)
  ax_main2.yaxis.label.set_color(line_handle.get_color())
  ax_main2.spines["right"].set_edgecolor(line_handle.get_color())
  ax_main2.tick_params(axis='y', colors=line_handle.get_color())

  """ A inset: zoom on an early time window (top-left white space of panel A) """
  t_years_all = t_vec / seconds_per_year
  if inset_years is not None and t_years_all[-1] > inset_years[0]:
    t_i, c_i, _ = conductance_series(d, inset_avg_years)
    w_i = (t_i >= inset_years[0]) & (t_i <= inset_years[1])
    axin = ax_main2.inset_axes(inset_box)
    axin.plot(t_i[w_i], c_i[w_i] / Y_ref, color="k", lw=0.9)
    axin.set_xlim(*inset_years)
    axin.set_ylim(bottom=0)
    axin.tick_params(labelsize=6, pad=1)
    axin.set_ylabel("Eff. cond.", fontsize=6, labelpad=1)
    axin.set_facecolor("white")
    ax_main.axvspan(*inset_years, color="0.88", zorder=-20)        # mark the window in panel A
    axin.set_title(f"{inset_avg_years:g}-yr average, {inset_years[0]:,.0f}-{inset_years[1]:,.0f} yr",
                   fontsize=6, pad=2)

  """ B: network graph """
  traffic_scale = np.sqrt(total_traffic / total_traffic[total_traffic > 0].min())
  nx.draw_networkx_edges(G, pos, edge_color=edge_colors, ax=ax_net)
  nx.draw_networkx_nodes(G, pos, node_color=depth_colors, node_size=20, linewidths=1,
                         edgecolors="k", ax=ax_net)
  nx.draw_networkx_nodes(G, pos, node_color=[0, 0, 0, 0], node_size=20 * traffic_scale,
                         edgecolors='red', linewidths=0.5, ax=ax_net)
  medium_colors = np.zeros((total_traffic.size, 4))
  for ind in HIGHLIGHT_NODES:
    medium_colors[ind, :] = depth_colors[ind]
  medium_colors[OUT_NODE, :] = [0, 0, 0, 1]
  nx.draw_networkx_nodes(G, pos, node_color=[0, 0, 0, 0], node_size=10 * traffic_scale,
                         edgecolors=medium_colors, linewidths=3, ax=ax_net)
  ax_net.annotate("red circle size", [6.5, -2], fontsize=8)
  ax_net.annotate(r"    $\propto$ traffic", [6.5, -3.8], fontsize=8)
  ax_net.set_ylim(-44, 4)
  ax_net.set_xlabel("$x$ (km)")
  ax_net.set_ylabel("$z$ (km)")
  ax_net.tick_params(left=True, bottom=True, labelleft=True, labelbottom=True)

  """ C: mass transport contours """
  stride = max(1, int(round(CONTOUR_STRIDE_YEARS * seconds_per_year / dt)))
  ax_contours.plot(m_cdfs[::stride, :-1].T / 1e9, z_sample_mesh[:-1] / 1e3, color='k')
  _stride_yr = stride * dt / seconds_per_year
  _stride_yr = CONTOUR_STRIDE_YEARS if abs(_stride_yr / CONTOUR_STRIDE_YEARS - 1) < 0.01 else _stride_yr
  ax_contours.set_title(f"{_stride_yr:.0f} years between each contour", fontsize=10)
  ax_contours.set_xlim(0, CONTOUR_XLIM)
  ax_contours.set_ylim(-41, 1)
  ax_contours.set_xlabel("Mass transported ($10^{9}$ kg)")
  ax_contours.set_ylabel("$z$ (km)")

  """ E: chamber mass rates in a short window """
  t_years = t_vec / seconds_per_year
  if ZOOM_YEARS[1] > t_years[-1]:
    ZOOM_YEARS = (t_years[-1] - (ZOOM_YEARS[1] - ZOOM_YEARS[0]), t_years[-1])
  irange = np.where((t_years >= ZOOM_YEARS[0]) & (t_years <= ZOOM_YEARS[1]))[0]
  scaling = 2e-4
  for k in HIGHLIGHT_NODES:
    ax_zoom.plot(t_years[irange[:-1]], np.diff(m_hist[irange, k]) / dt + scaling * z_nodes[k],
                 '.-', c=depth_colors[k], linewidth=1)
  erupt_rate = np.diff(m_erupted_out[irange]) / dt
  if ERUPT_BAR_KGS is None:   # round scale so the tallest spike is ~3 bar heights at most
    peak = max((np.diff(m_erupted_out) / dt).max(), 1e-12)   # whole run: same bar for any window
    ERUPT_BAR_KGS = 10 ** np.ceil(np.log10(peak / 3.0))
  erupt_scaling = 2.0 / ERUPT_BAR_KGS          # scale bar is 2 plot units tall
  ax_zoom.plot(t_years[irange[:-1]],
               erupt_scaling * np.diff(m_erupted_out[irange]) / dt - 0.5 * scaling * z_nodes[HIGHLIGHT_NODES[-1]],
               '.-', c='k', zorder=-1, linewidth=2)
  # scale bars (2 units tall: ERUPT_BAR_KGS erupted, 2 kg/s for chambers)
  w = ZOOM_YEARS[1] - ZOOM_YEARS[0]
  x_bar1, x_bar2 = ZOOM_YEARS[0] + 0.085 * w, ZOOM_YEARS[0] + 0.70 * w
  ax_zoom.set_yticks([])
  ax_zoom.plot([x_bar1, x_bar1], [1, 3], color='black', linewidth=2)
  ax_zoom.text(x_bar1 + 0.02 * w, 1.35, f'{ERUPT_BAR_KGS:g} kg/s erupted', color='black', ha='left', va='bottom', fontsize=9)
  ax_zoom.plot([x_bar2, x_bar2], [1, 3], color=depth_colors[HIGHLIGHT_NODES[2]], linewidth=1)
  ax_zoom.text(x_bar2 + 0.02 * w, 1.35, '2 kg/s', color='black', ha='left', va='bottom', fontsize=9)
  ax_zoom.set_xlabel("Time (years)", fontsize=10)
  ax_zoom.set_ylabel("$dm_i/dt$ (kg/s)", fontsize=10)

  try:
    fig.set_layout_engine("tight")
  except AttributeError:
    fig.set_tight_layout(True)

  for ext in ("png", "pdf"):
    fig.savefig(f"{fig_name}.{ext}", dpi=200)
  plt.close(fig)
  return fig


opts = dict(FIG_OPTS)
# panel C range "auto": shared by runs with the same total injected mass (e.g. all constant-
# recharge runs), set to the largest mass transported by the end of those runs
xlim_c = {}
if opts.get("contour_xlim") == "auto" and runs:
  for c, d in runs.items():
    group = [k for k, e in runs.items()
             if abs(e["m_injected"][-1] / d["m_injected"][-1] - 1) < 0.01]
    xlim_c[c] = max(derived_fields(runs[k])["m_cdfs"][-1].max() for k in group) / 1e9
    print(f"{c}: panel C mass axis 0 - {xlim_c[c]:,.0f} x 1e9 kg (shared with {group})")
for case, d in runs.items():
  tag = os.path.basename(d["prefix"]).replace("data_seg_", "")
  o = dict(opts)
  if case in xlim_c:
    o["contour_xlim"] = xlim_c[case]
  summary_figure(d, os.path.join(FIG_DIR, f"fig_network_{tag}"), **o)
print(f"figures and statistics written to {FIG_DIR}")
