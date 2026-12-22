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
p.add_argument("--conductance-rule", default="independent",
               choices=["combined", "independent", "connected", "node0", "single0"],
               help="multi-inlet effective conductance (see effective_conductance)")
p.add_argument("--zoom-years", type=float, nargs=2, default=[5000, 5050], help="panel E window (yr)")
p.add_argument("--main-xlim-years", type=float, default=6000,
               help="panel A time limit (yr); 0 = end of run (lognormal runs always show the whole run)")
p.add_argument("--panel-a-rule", default="combined", choices=["combined", "independent"],
               help="multi-inlet rule for the panel A conductance curves (combined = shared inlet; its "
                    "steady state is mdot/(rho dp_bar), ~0.6 for the elastic run)")
p.add_argument("--inset-last-years", type=float, default=100,
               help="inset shows the last N years of the run (constant-recharge runs)")
p.add_argument("--lognormal-inset-years", type=float, nargs=2, default=[5900, 6000],
               help="inset window for lognormal-recharge runs (yr)")
p.add_argument("--rate-window-years", type=float, default=500,
               help="lognormal runs: window for conductance / erupted fraction vs input rate")
p.add_argument("--short-avg-years", type=float, default=10, help="grey conductance curve window (yr)")
p.add_argument("--long-avg-years", type=float, default=100, help="black conductance curve window (yr)")
p.add_argument("--inset-avg-years", type=float, default=1, help="inset conductance window (yr)")
p.add_argument("--inset-levels-km", type=float, nargs="+", default=[-10, -20, -30],
               help="inset: also conductance to all chambers above these depths (km)")
p.add_argument("--epoch-spinup-years", type=float, default=None,
               help="panel E: eruptions after this time define the eruption cycle")
p.add_argument("--cond-ylim", default="auto", help='panel A conductance axis: "auto", "long", or a number')
p.add_argument("--contour-xlim", type=float, default=None,
               help="panel C mass limit (1e9 kg); default: max mass transported by the end (all cases)")
p.add_argument("--contour-stride-years", type=float, default=2000, help="time between panel C contours (yr)")
p.add_argument("--inset-years", type=float, nargs=2, default=None,
               help="panel A inset window (yr); default: the last --inset-last-years of the run")
p.add_argument("--auto-inset", action="store_true", help="inset spans spin-up to steady state instead")
p.add_argument("--inset-cycles", type=int, default=6, help="steady-state cycles in the automatic inset")
p.add_argument("--no-inset", action="store_true")
p.add_argument("--no-iet-figure", action="store_true",
               help="skip iet_statistics_last_half.png (the statistics are still printed and saved)")
args = p.parse_args()

seconds_per_year = 365 * 24 * 3600
BASE = os.path.abspath(args.base)
_R = lambda n: os.path.join(BASE, f"runs/{n}_dt0.066_tf1e12")
RUN_DIRS = {
  "elastic":             args.elastic_dir or _R("elastic_smooth"),
  "viscoelastic":        args.viscoelastic_dir or _R("viscoelastic_smooth"),
  "viscoelastic_td3e10": _R("viscoelastic_td3e10_smooth"),
  "pressure":            _R("pressure_smooth"),
  "lognormal":           _R("lognormal_smooth"),
  "lognormal_td3e10":    _R("lognormal_td3e10_smooth"),
}
if args.run:
  RUN_DIRS = dict(r.split("=", 1) for r in args.run)
COORDS = args.coords or os.path.join(BASE, "graph_coordinates.npz")
FIG_DIR = args.fig_dir or os.path.join(BASE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
Z_SCALE = 40e3
MASS_IN_RATE = 10.0
RHO = 2500.0
LONG_YEARS_STATS = args.long_avg_years
P_ERUPT = 5e6
EVENT_GAP_YEARS = args.event_gap_years
LAST_FRACTION = args.last_fraction
CASE_COLORS = {"elastic": "tab:blue", "viscoelastic": "tab:orange", "viscoelastic_td3e10": "tab:brown",
               "lognormal": "tab:green", "lognormal_td3e10": "tab:olive", "pressure": "tab:red",
               "pressure_elastic": "tab:pink"}
color_of = lambda c: CASE_COLORS.get(c, "tab:gray")
INJ_RULE = args.conductance_rule
FIG_OPTS = dict(zoom_years=tuple(args.zoom_years), main_xlim_years=(args.main_xlim_years or None),
                inset_levels_km=tuple(args.inset_levels_km), epoch_spinup_years=args.epoch_spinup_years,
                short_years=args.short_avg_years, long_years=args.long_avg_years,
                inset_avg_years=args.inset_avg_years, inset_cycles=args.inset_cycles,
                cond_ylim=args.cond_ylim,
                contour_xlim=args.contour_xlim if args.contour_xlim is not None else "auto",
                contour_stride_years=args.contour_stride_years,
                inset_years=None if args.no_inset else ("auto" if args.auto_inset else
                            (tuple(args.inset_years) if args.inset_years else "last")))
PANEL_A_RULE = args.panel_a_rule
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


def effective_conductance(W, inj=None, out=None, rule=None):
  """Effective conductance between the injection chambers and the eruptible chamber for the
  symmetric conductance matrix W. With several inlets the generalization is a choice (rule):
    "combined"    (default) unit flux enters with 1/n at each of the n inlets (the model's uniform
                  injection); zero if any inlet is disconnected from the outlet (a prescribed flux
                  into a disconnected inlet means infinite resistance).
    "independent" mean over the n inlets of the individual inlet-to-outlet conductances
                  (disconnected inlets contribute 0).
    "connected"   like "combined" but renormalized over the k <= n inlets connected to the
                  outlet (1/k each); not standard, kept for comparison.
    "node0"       legacy: "connected", but zero unless chamber 0 reaches the outlet.
    "single0"     single inlet: chamber inj[0] to outlet only (the definition used by older runs
                  with num_inj = 1).
  The problem is solved on the outlet's connected component with the outlet grounded, by a direct
  solve of the reduced (SPD) Laplacian; R_combined = chi^T L_r^{-1} chi, R_i = (L_r^{-1})_ii."""
  inj = INJ_NODES if inj is None else np.asarray(inj)
  out = OUT_NODE if out is None else out
  rule = INJ_RULE if rule is None else rule
  if rule == "single0":
    inj, rule = inj[:1], "combined"
  # drop round-off residue (closed dikes have exactly zero conductance)
  W = np.where(W > 1e-9 * W.max(), W, 0.0) if W.max() > 0 else W
  if not W.any():
    return 0.0
  _, labels = scipy.sparse.csgraph.connected_components(scipy.sparse.csr_matrix(W), directed=False)
  conn = labels[inj] == labels[out]
  if not conn.any():
    return 0.0
  if rule == "combined" and not conn.all():
    return 0.0
  if rule == "node0" and not conn[0]:
    return 0.0
  nodes = np.where(labels == labels[out])[0]
  Wc = W[np.ix_(nodes, nodes)]
  L = np.diag(Wc.sum(axis=1)) - Wc
  keep = nodes != out
  Lr = L[np.ix_(keep, keep)]
  try:
    Linv = np.linalg.inv(Lr)
  except np.linalg.LinAlgError:
    Linv = np.linalg.pinv(Lr)
  red = np.flatnonzero(keep)                                  # reduced index -> component index
  pos = {int(nodes[r]): k for k, r in enumerate(red)}         # global node -> reduced index
  ii = np.array([pos[int(i)] for i in inj[conn]])
  if rule == "independent":
    return float(np.sum(1.0 / np.diag(Linv)[ii]) / inj.size)
  return float(1.0 / (Linv[np.ix_(ii, ii)].sum() / ii.size**2))



def conductance_series(d, window_years, rule=None):
  """Effective conductance averaged over window_years, as (t_years, conductance, kind).

  Graph-averaged (correct for relay transport): the dike conductances are averaged over the
  window first and the source-to-outlet conductance is computed for the averaged network. This
  needs the block-averaged conductances saved by network_run.py (Ybin_mean, Ybin_cnt), available
  for runs made with the updated script; windows are multiples of the block length. Otherwise
  falls back to the time mean of the instantaneous conductance (underestimates relay transport)."""
  rule = INJ_RULE if rule is None else rule
  cache = d.setdefault("_cond_cache", {})
  if (window_years, rule) in cache:
    return cache[(window_years, rule)]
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
      cond[k] = effective_conductance(W + W.T, rule=rule)
    t_center = (d["t_vec"][0] + (np.arange(n_win) * bin_steps + 0.5 * nb * bin_steps) * dt) / seconds_per_year
    result = (t_center, cond, "graph-averaged")
  else:
    n = max(1, int(round(window_years * seconds_per_year / dt)))
    c1 = d["cond_1"]
    csum = np.concatenate([[0.0], np.cumsum(c1)])
    cond = (csum[n:] - csum[:-n]) / n
    t_center = 0.5 * (d["t_vec"][:c1.size - n + 1] + d["t_vec"][n - 1:]) / seconds_per_year
    result = (t_center, cond, "time-mean of instantaneous")
  cache[(window_years, rule)] = result
  return result


def is_lognormal(d):
  """True for a run with time-varying (lognormal) recharge."""
  if d.get("meta", {}).get("recharge") == "lognormal":
    return True
  r = d.get("inj_rate_total")
  return r is not None and np.std(r) > 0.05 * np.mean(r)


def rate_windows(d, window_years, rule):
  """Per window: mean input rate, mean eruption rate, and graph-averaged conductance (rule)."""
  t = d["t_vec"] / seconds_per_year
  edges = np.arange(t[0], t[-1] + 1e-9, window_years)
  have = "Ybin_mean" in d and int(np.sum(d["Ybin_cnt"])) > 0
  if have:
    cnt = d["Ybin_cnt"].astype(float)
    blk_t = (d["t_vec"][0] + (np.arange(cnt.size) + 0.5) * int(d["bin_steps"]) * d["dt"]) / seconds_per_year
  iu = np.triu_indices(N_chamber, 1)
  W = np.zeros((N_chamber, N_chamber))
  out = {"t": [], "q_in": [], "q_er": [], "cond": []}
  for a, b in zip(edges[:-1], edges[1:]):
    i0, i1 = np.searchsorted(t, a), min(np.searchsorted(t, b), t.size - 1)
    span = (t[i1] - t[i0]) * seconds_per_year
    if span <= 0:
      continue
    out["t"].append(0.5 * (a + b))
    out["q_in"].append((d["m_injected"][i1] - d["m_injected"][i0]) / span)
    out["q_er"].append((d["m_erupted_out"][i1] - d["m_erupted_out"][i0]) / span)
    c = np.nan
    if have:
      w = (blk_t >= a) & (blk_t < b) & (cnt > 0)
      if w.any():
        W[:] = 0.0
        W[iu] = (d["Ybin_mean"][w].astype(float) * cnt[w, None]).sum(axis=0) / cnt[w].sum()
        c = effective_conductance(W + W.T, rule=rule)
    out["cond"].append(c)
  return {k: np.array(v) for k, v in out.items()}



def overpressure(d):
  """Chamber overpressures relative to the initial (lithostatic) state, which drive the dike flux
  mdot_ij = RHO * Y_ij * (p_i - p_j) in cnetwork (checked against mass_rates to round-off)."""
  p0 = d["p_ref0"] if "p_ref0" in d else d["p_hist"][0]
  return d["p_hist"] - p0


def flux_conductance_series(d, window_years, basis="erupted"):
  """Flux-based effective conductance C_Q = mean flux / (RHO * (mean inlet overpressure - mean
  outlet overpressure)) over running windows; basis "erupted" uses the eruption rate (flux leaving
  the network), "injected" the injection rate. For the combined rule and a steady state with no
  correlation between dike conductance and pressure difference, C_Q equals the graph-averaged
  effective conductance exactly (elastic steady state: erupted = injected)."""
  key = ("flux", window_years, basis)
  cache = d.setdefault("_cond_cache", {})
  if key in cache:
    return cache[key]
  t, dt = d["t_vec"], d["dt"]
  n = max(1, int(round(window_years * seconds_per_year / dt)))
  pt = overpressure(d)
  dp = pt[:, INJ_NODES].mean(axis=1) - pt[:, OUT_NODE]
  cs = np.concatenate([[0.0], np.cumsum(dp)])
  dp_w = (cs[n:] - cs[:-n]) / n
  m = d["m_erupted_out"] if basis == "erupted" else d["m_injected"]
  q_w = (m[n - 1:] - m[:m.size - n + 1]) / (t[n - 1:] - t[:t.size - n + 1])
  cq = np.where(dp_w > 0, q_w / (RHO * np.where(dp_w > 0, dp_w, 1.0)), np.nan)
  t_c = 0.5 * (t[:t.size - n + 1] + t[n - 1:]) / seconds_per_year
  cache[key] = (t_c, cq)
  return cache[key]



def conductance_to_set_independent(W, sink):
  """Independent-rule conductance from the injection chambers to a sink set held at one pressure:
  mean over the n inlets of the individual inlet-to-sink conductances (0 for inlets without a path)."""
  W = np.where(W > 1e-9 * W.max(), W, 0.0) if W.max() > 0 else W
  if not W.any():
    return 0.0
  _, lab = scipy.sparse.csgraph.connected_components(scipy.sparse.csr_matrix(W), directed=False)
  sink_labels = set(lab[sink])
  conn = np.array([lab[i] in sink_labels for i in INJ_NODES])
  if not conn.any():
    return 0.0
  nodes = np.where(np.isin(lab, list(sink_labels)))[0]
  sset = set(int(k) for k in sink)
  free = np.array([n for n in nodes if int(n) not in sset])
  L = np.diag(W.sum(axis=1)) - W
  Linv = np.linalg.inv(L[np.ix_(free, free)])
  pos = {int(n): k for k, n in enumerate(free)}
  ii = np.array([pos[int(i)] for i in INJ_NODES[conn]])
  return float(np.sum(1.0 / np.diag(Linv)[ii]) / len(INJ_NODES))


def level_conductance_series(d, window_years, level_m=None):
  """Graph-averaged conductance (independent rule) from the injection chambers to all chambers above
  level_m (None: the eruptible chamber only), over running windows of whole blocks, normalized by one
  fully open dike spanning the injection layer to that level. Returns (t_years, normalized value)."""
  key = ("level", window_years, level_m)
  cache = d.setdefault("_cond_cache", {})
  if key in cache:
    return cache[key]
  Y_ref = derived_fields(d)["Y_ref"]
  span = Z_SCALE if level_m is None else (level_m + Z_SCALE)
  norm = Y_ref * Z_SCALE / max(span, 1.0)
  sink = np.array([OUT_NODE]) if level_m is None else np.where(z_nodes >= level_m)[0]
  if "Ybin_mean" not in d or int(np.sum(d["Ybin_cnt"])) == 0:
    cache[key] = (np.zeros(0), np.zeros(0))
    return cache[key]
  bin_steps, dt = int(d["bin_steps"]), d["dt"]
  cnt = d["Ybin_cnt"].astype(float)
  sums = d["Ybin_mean"].astype(float) * cnt[:, None]
  nb = max(1, int(round(window_years * seconds_per_year / (bin_steps * dt))))
  cs = np.vstack([np.zeros((1, sums.shape[1])), np.cumsum(sums, axis=0)])
  cc = np.concatenate([[0.0], np.cumsum(cnt)])
  iu = np.triu_indices(N_chamber, 1)
  n_win = cnt.size - nb + 1
  out = np.full(max(n_win, 0), np.nan)
  W = np.zeros((N_chamber, N_chamber))
  for k in range(n_win):
    if cc[k + nb] - cc[k] <= 0:
      continue
    W[iu] = (cs[k + nb] - cs[k]) / (cc[k + nb] - cc[k])
    out[k] = conductance_to_set_independent(W + W.T, sink) / norm
  t_c = (np.arange(n_win) * bin_steps + 0.5 * nb * bin_steps) * dt / seconds_per_year + d["t_vec"][0] / seconds_per_year
  cache[key] = (t_c, out)
  return cache[key]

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
  # conductance diagnostics over the same window (normalized by one open 40-km dike)
  Y_ref = derived_fields(d)["Y_ref"]
  t_g, c_g, _ = conductance_series(d, LONG_YEARS_STATS)
  t_f, c_f = flux_conductance_series(d, LONG_YEARS_STATS)
  g_sel, f_sel = (t_g >= t_half) & np.isfinite(c_g), (t_f >= t_half) & np.isfinite(c_f)
  pt = overpressure(d)
  dp_bar = np.mean(pt[i_half:, INJ_NODES].mean(axis=1) - pt[i_half:, OUT_NODE])
  inj_rate = (d["m_injected"][-1] - d["m_injected"][i_half]) / span_s
  x = iet[sel_iet]
  return dict(
    n_eruptions=int(sel_ev.sum()),
    iet_mean_yr=x.mean() if x.size else np.nan,
    iet_median_yr=np.median(x) if x.size else np.nan,
    iet_std_yr=x.std() if x.size else np.nan,
    iet_cv=x.std() / x.mean() if x.size else np.nan,
    iet_iqr_yr=np.subtract(*np.percentile(x, [75, 25])) if x.size else np.nan,
    frac_short=np.mean(x < 0.9 * np.median(x)) if x.size else np.nan,
    iet_p05_yr=np.percentile(x, 5) if x.size else np.nan,
    iet_p95_yr=np.percentile(x, 95) if x.size else np.nan,
    mass_mean_1e9kg=ev["mass"][sel_ev].mean() / 1e9 if sel_ev.any() else np.nan,
    pulses_mean=ev["pulses"][sel_ev].mean() if sel_ev.any() else np.nan,
    erupted_over_injected=erupted / (d["m_injected"][-1] - d["m_injected"][i_half]),
    stored_over_injected=dstored / (d["m_injected"][-1] - d["m_injected"][i_half]),
    first_eruption_yr=d["t_first_yr"],
    overshoot=overshoot,
    cond_graph_norm=float(np.mean(c_g[g_sel]) / Y_ref) if g_sel.any() else np.nan,
    cond_flux_norm=float(np.mean(c_f[f_sel]) / Y_ref) if f_sel.any() else np.nan,
    dp_bar_MPa=float(dp_bar / 1e6),
    dp_star_MPa=float(inj_rate / (RHO * Y_ref) / 1e6),
    cond_expected_elastic=float(inj_rate / (RHO * Y_ref) / dp_bar) if dp_bar > 0 else np.nan,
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
for case, d in (runs.items() if not args.no_iet_figure else []):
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
if not args.no_iet_figure:
  fig.savefig(os.path.join(FIG_DIR, "iet_statistics_last_half.png"), dpi=200)
  fig.savefig(os.path.join(FIG_DIR, "iet_statistics_last_half.pdf"))
plt.close(fig)

def auto_inset_window(d, n_cycles=6, lead_cycles=1.5):
  """Inset window from shortly before the first eruption through n_cycles steady-state IETs."""
  ev = d.get("events") or eruption_events(d)
  if ev["t"].size == 0:
    return None
  iet_last = d.get("iet_last", np.zeros(0))
  iet_ss = np.median(iet_last) if iet_last.size else (np.median(np.diff(ev["t"])) if ev["t"].size > 1 else 100.0)
  t0 = max(0.0, ev["t"][0] - lead_cycles * iet_ss)
  return (t0, ev["t"][0] + n_cycles * iet_ss)


def _matching_constant_run(d):
  """The constant-recharge run with the same crust (case, t_d) as lognormal run d, if loaded."""
  m = d.get("meta", {})
  for k, e in runs.items():
    em = e.get("meta", {})
    if e is d or is_lognormal(e) or not em:
      continue
    if (em.get("case") == m.get("case") and em.get("td_min") == m.get("td_min")
        and em.get("threshold", "gradient") == m.get("threshold", "gradient")):
      return k, e
  return None, None


def _rate_panels(d, axE, axF, Y_ref, case):
  """Lognormal runs: conductance and erupted fraction vs input rate (one point per window)."""
  w = rate_windows(d, args.rate_window_years, PANEL_A_RULE)
  ev = d.get("events") or eruption_events(d)
  t_first = ev["t"][0] if ev["t"].size else np.inf
  ok = (w["t"] - 0.5 * args.rate_window_years) >= t_first
  frac = np.where(w["q_in"] > 0, w["q_er"] / w["q_in"], np.nan)
  norm = plt.Normalize(0, d["t_vec"][-1] / seconds_per_year)
  for ax, y in ((axE, w["cond"] / Y_ref), (axF, frac)):
    ax.plot(w["q_in"][ok], y[ok], "-", color="0.6", lw=0.7, zorder=1)
    sc = ax.scatter(w["q_in"][ok], y[ok], c=w["t"][ok], cmap="viridis", norm=norm, s=16, zorder=2)
  # constant-sink model fitted to the windows with eruptions: q_er = q_in - S
  pos = ok & (w["q_er"] > 0)
  if pos.sum() >= 3:
    S = float(np.median(w["q_in"][pos] - w["q_er"][pos]))
    qq = np.geomspace(max(S * 1.01, w["q_in"][ok].min()), w["q_in"][ok].max(), 200)
    axF.plot(qq, 1 - S / qq, "k--", lw=1, label=rf"$1-S/\dot m_\mathrm{{in}}$, S = {S:.2f} kg/s")
  # reference: constant-recharge run with the same crust
  kref, e = _matching_constant_run(d)
  if e is not None:
    i0 = np.searchsorted(e["t_vec"], 0.5 * e["t_vec"][-1])
    span = e["t_vec"][-1] - e["t_vec"][i0]
    q_in = (e["m_injected"][-1] - e["m_injected"][i0]) / span
    q_er = (e["m_erupted_out"][-1] - e["m_erupted_out"][i0]) / span
    t_c, c_c, _ = conductance_series(e, args.long_avg_years, rule=PANEL_A_RULE)
    c_ref = np.nanmean(c_c[t_c >= 0.5 * e["t_vec"][-1] / seconds_per_year]) / derived_fields(e)["Y_ref"]
    axE.plot(q_in, c_ref, "D", mfc="white", mec="k", ms=7, zorder=3, label=f"{kref} (constant)")
    axF.plot(q_in, q_er / q_in, "D", mfc="white", mec="k", ms=7, zorder=3, label=f"{kref} (constant)")
  _rule_txt = "shared inlet" if PANEL_A_RULE == "combined" else "independent inlets"
  axE.set(xscale="log", xlabel="Input rate (kg/s)", ylabel="Effective conductance, normalized")
  axE.set_title(f"{args.rate_window_years:g}-yr windows ({_rule_txt})", fontsize=9)
  axF.set(xscale="log", xlabel="Input rate (kg/s)", ylabel="Erupted / injected", ylim=(0, 1.1))
  axF.set_title("Erupted fraction", fontsize=9)
  for ax in (axE, axF):
    if ax.get_legend_handles_labels()[0]:
      ax.legend(fontsize=6.5, loc="best")
  cb = plt.colorbar(sc, ax=[axE, axF], shrink=0.85, pad=0.02)
  cb.set_label("Window mid-time (yr)", fontsize=8)
  cb.ax.tick_params(labelsize=7)


def summary_figure(d, fig_name, zoom_years=(5000, 5050), main_xlim_years=6000,
                   contour_xlim=None, contour_stride_years=2000, inset_years="last",
                   inset_cycles=6, short_years=10, long_years=100, inset_avg_years=1,
                   inset_levels_km=(-10, -20, -30), epoch_spinup_years=None,
                   cond_ylim="auto", inset_box=(0.585, 0.47, 0.36, 0.38), case=None):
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
  INSET_FREE = 0.62           # fraction of panel A height used by the conductance curves
  if contour_xlim is None:
    contour_xlim = m_cdfs[-1].max() / 1e9
  lognormal = is_lognormal(d)
  t_end_yr = t_vec[-1] / seconds_per_year
  if lognormal:                       # whole run in panel A, fixed inset window
    main_xlim_years = None
    if isinstance(inset_years, str):            # "last"/"auto" -> fixed lognormal window
      inset_years = tuple(args.lognormal_inset_years)
  if isinstance(inset_years, str) and inset_years == "auto":
    inset_years = auto_inset_window(d, n_cycles=inset_cycles)
  elif isinstance(inset_years, str) and inset_years == "last":
    inset_years = (t_end_yr - args.inset_last_years, t_end_yr)
  if epoch_spinup_years is None:      # eruption cycle from the last half of the run
    epoch_spinup_years = 0.5 * t_end_yr
  """ Combined summary figure """

  # Options
  ZOOM_YEARS = tuple(zoom_years)              # time window of panel E (years); moved to the
                                              # end of the run if the run is shorter
  ERUPT_BAR_KGS = None                        # panel E erupted-rate scale bar (kg/s); None = auto
  MAIN_XLIM_YEARS = main_xlim_years           # panel A time range (years)
  CONTOUR_STRIDE_YEARS = contour_stride_years # time between mass contours in panel C (years)
  MASS_YLIM = None                            # panel A mass axis top (1e12 kg); None = automatic
                                              # (the original viscoelastic figure used 0.6)
  CONTOUR_XLIM = contour_xlim                 # panel C mass axis (1e9 kg)

  if lognormal:
    layout = [['A', 'A'], ['RE', 'RF']]   # conductance and erupted fraction vs input rate
    fig, axes = plt.subplot_mosaic(layout, figsize=(7.5, 6.6), dpi=200,
      gridspec_kw={'height_ratios': [2, 1.6], 'wspace': 0.38, 'hspace': 0.4})
    ax_main = axes["A"]
  else:
    layout = [['A', 'A'],
              ['B', 'C'],
              ['B', 'E']]       # E: mass anomaly by depth band over an eruption cycle
    fig, axes = plt.subplot_mosaic(layout, figsize=(7.5, 8.5), dpi=200,
      gridspec_kw={'height_ratios': [2, 1.2, 1.5], 'wspace': 0.38, 'hspace': 0.4})
    ax_main, ax_net, ax_contours, ax_zoom = axes["A"], axes["B"], axes["C"], axes["E"]

  """ A: effective conductance and stored/erupted mass """
  # conductance averaged over a short and a long window (graph-averaged when block data exist)
  t_s, c_s, avg_kind = conductance_series(d, short_years, rule=PANEL_A_RULE)
  t_l, c_l, _ = conductance_series(d, long_years, rule=PANEL_A_RULE)
  n_ref = len(INJ_NODES) if PANEL_A_RULE == "independent" else 1
  ax_main.plot(t_s, c_s / Y_ref, color=[0.72, 0.72, 0.72], lw=0.8, zorder=-11,
               label=f"{short_years:g}-yr average")
  ax_main.plot(t_l, c_l / Y_ref, color='k', label=f"{long_years:g}-yr average")
  # steady-state reference: mdot / (n rho dp_bar), mean erupted rate over mean inlet-outlet overpressure,
  # per injection chamber (the independent rule averages over the n inlets)
  _ev = d.get("events") or eruption_events(d)
  _t0 = (_ev["t"][0] if _ev["t"].size else 0.0) * seconds_per_year
  _i0 = np.searchsorted(t_vec, _t0)
  _pt = overpressure(d)[_i0:]
  _dp_bar = np.mean(_pt[:, INJ_NODES].mean(axis=1) - _pt[:, OUT_NODE])
  _mdot = (m_erupted_out[-1] - m_erupted_out[_i0]) / max(t_vec[-1] - t_vec[_i0], 1.0)
  ref_norm = _mdot / (n_ref * RHO * _dp_bar) / Y_ref if _dp_bar > 0 else np.nan
  _ref_lab = r"$\dot m/(n\rho\Delta\bar p)$" if n_ref > 1 else r"$\dot m/(\rho\Delta\bar p)$"
  if lognormal:                      # time-varying flux balance in the long-term windows
    t_q, c_q = flux_conductance_series(d, long_years)
    ax_main.plot(t_q, c_q / n_ref / Y_ref, color="tab:blue", lw=1.0, ls="--", zorder=-5,
                 label=_ref_lab + f", {long_years:g}-yr")
    ref_norm = np.nan
  elif np.isfinite(ref_norm):
    ax_main.axhline(ref_norm, color="tab:blue", lw=1.0, ls="--", zorder=-5,
                    label=_ref_lab + f" = {ref_norm:.3f}")
  _rule_txt = "shared inlet" if PANEL_A_RULE == "combined" else "independent inlets"
  ax_main.legend(title=f"{avg_kind} ({_rule_txt})", title_fontsize=6, fontsize=7,
                 loc="upper left", bbox_to_anchor=(0.17, 0.99), framealpha=0.9)
  if cond_ylim == "auto":            # fit the short-window curve inside the plotted time range
    _w = t_s <= (main_xlim_years or t_vec[-1] / seconds_per_year)
    _top = np.nanmax(c_s[_w]) / Y_ref if np.any(_w & np.isfinite(c_s)) else 1.0
    _top = max(_top, ref_norm if np.isfinite(ref_norm) else 0.0)
    # curves use the lower ~half of the panel, leaving the upper part free for the inset and legends
    ax_main.set_ylim(0, 1.05 * max(_top, 1e-12) / INSET_FREE)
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
  ax_main2.set_ylim(0, mass_top / INSET_FREE)
  ax_main2.set_ylabel(r"Mass magma ($10^{12}$ kg)", fontsize=10)
  ax_main2.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0.005, 0.99), framealpha=1.0)
  ax_main2.yaxis.label.set_color(line_handle.get_color())
  ax_main2.spines["right"].set_edgecolor(line_handle.get_color())
  ax_main2.tick_params(axis='y', colors=line_handle.get_color())

  """ A inset: zoom on an early time window (top-left white space of panel A) """
  t_years_all = t_vec / seconds_per_year
  if inset_years is not None and t_years_all[-1] > inset_years[0]:
    axin = ax_main2.inset_axes(inset_box)
    _lev = sorted(inset_levels_km, reverse=True)          # shallow to deep
    _cols = ["k"] + list(plt.cm.viridis(np.linspace(0.15, 0.85, len(_lev))))
    for (name, lev), col in zip([("eruptible chamber", None)] +
                                [(f"above {z:g} km", z * 1e3) for z in _lev], _cols):
      t_i, c_i = level_conductance_series(d, inset_avg_years, lev)
      w_i = (t_i >= inset_years[0]) & (t_i <= inset_years[1])
      axin.plot(t_i[w_i], c_i[w_i], color=col, lw=0.9, label=name)
    axin.legend(fontsize=5, loc="upper right", framealpha=0.8, handlelength=1.2)
    axin.set_xlim(*inset_years)
    axin.set_ylim(bottom=0)
    axin.tick_params(labelsize=6, pad=1)
    axin.set_ylabel("Eff. cond.\n(normalized)", fontsize=6, labelpad=1)
    axin.set_facecolor("white")
    ax_main.axvspan(*inset_years, color="0.88", zorder=-20)        # mark the window in panel A
    axin.set_title(f"{inset_avg_years:g}-yr average (independent inlets), "
                   f"{inset_years[0]:,.0f}-{inset_years[1]:,.0f} yr", fontsize=6, pad=2)

  if lognormal:
    _rate_panels(d, axes["RE"], axes["RF"], Y_ref, case)
    try:
      fig.set_layout_engine("tight")
    except AttributeError:
      fig.set_tight_layout(True)
    for ext in ("png", "pdf"):
      fig.savefig(f"{fig_name}.{ext}", dpi=200)
    plt.close(fig)
    return fig

  """ B: network graph """
  traffic_scale = np.sqrt(total_traffic / total_traffic[total_traffic > 0].min())
  nx.draw_networkx_edges(G, pos, edge_color=edge_colors, ax=ax_net)
  nx.draw_networkx_nodes(G, pos, node_color=depth_colors, node_size=20, linewidths=1,
                         edgecolors="k", ax=ax_net)
  nx.draw_networkx_nodes(G, pos, node_color=[0, 0, 0, 0], node_size=20 * traffic_scale,
                         edgecolors='red', linewidths=0.5, ax=ax_net)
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

  """ E: mass anomaly by depth band over an eruption cycle (eruption-aligned median, IQR shaded) """
  _ev = d.get("events") or eruption_events(d)
  _on = _ev["t"][_ev["t"] >= epoch_spinup_years]
  if _on.size < 3:
    _on = _ev["t"][1:]
  if _on.size >= 3:
    _T = float(np.median(np.diff(_on)))
    _rel = np.arange(-1.3 * _T, 1.3 * _T, max(dt / seconds_per_year, _T / 400))   # previous, this and next eruption
    _bounds = [-Z_SCALE + 1.0, -30e3, -20e3, -10e3, -1.0]
    _bands = {"injection chambers": INJ_NODES}
    for lo, hi in zip(_bounds[:-1], _bounds[1:]):
      _sel = np.where((z_nodes > lo) & (z_nodes <= hi) & (np.arange(N_chamber) != OUT_NODE))[0]
      if _sel.size:
        _bands[f"{lo/1e3:.0f} to {hi/1e3:.0f} km"] = _sel
    _bands["eruptible chamber"] = np.array([OUT_NODE])
    _tyr = t_vec / seconds_per_year
    _cols = ["tab:red"] + list(plt.cm.viridis(np.linspace(0.15, 0.85, len(_bands) - 2))) + ["k"]
    for (name, sel), col in zip(_bands.items(), _cols):
      _m = m_hist[:, sel].sum(axis=1)
      _st = []
      for t0 in _on:
        if t0 + _rel[0] < _tyr[0] or t0 + _rel[-1] > _tyr[-1]:
          continue
        _x = np.interp(t0 + _rel, _tyr, _m)
        _st.append(_x - _x.mean())
      if _st:
        _q = np.percentile(np.array(_st) / 1e9, [25, 50, 75], axis=0)
        ax_zoom.fill_between(_rel / _T, _q[0], _q[2], color=col, alpha=0.18, lw=0)
        ax_zoom.plot(_rel / _T, _q[1], color=col, lw=1.3, label=name)
    for _x in (-1, 0, 1):
      ax_zoom.axvline(_x, color="0.3" if _x == 0 else "0.6", lw=0.8, ls="-" if _x == 0 else "--")
    ax_zoom.set_xlim(-1.3, 1.3)
    ax_zoom.set_title(f"Eruption cycle (median IET {_T:.1f} yr)", fontsize=9)
    ax_zoom.legend(fontsize=5.5, loc="lower left", framealpha=0.85, ncol=2)
  ax_zoom.set_xlabel("Time since eruption / median IET", fontsize=10)
  ax_zoom.set_ylabel(r"Mass anomaly ($10^9$ kg)", fontsize=10)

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
  summary_figure(d, os.path.join(FIG_DIR, f"fig_network_{tag}"), case=case, **o)
print(f"figures and statistics written to {FIG_DIR}")
