#!/usr/bin/env python3
"""
Case comparison figures from the saved output of network_run.py (*_reduced.npz).

  fig_compare_cases (four panels, one curve per case):
    A  effective conductance (graph-averaged over --avg-years, shared-inlet rule), normalized by one
       fully open 40-km dike, to --a-xlim-years; arrows mark when the top chamber starts to
       pressurize and the first eruption
    B  intruded / erupted mass counted from the first eruption, m_in / m_out =
       (dM_inj - dM_erupt) / dM_erupt since the first eruption (the spin-up storage is excluded),
       with each case's steady value (last half of the run) dashed and printed
    C  inter-eruption time (IET) of each eruption (dots) and the mean IET of the last half of the
       run (dashed), to --xlim-years
    D  mass transported past each depth by the end of the run (time printed)
  fig_storage_last_half where the non-erupted mass is stored over the steady window (onset to onset in
                        the last half): per-chamber mass change and overpressure change vs depth, and
                        the cumulative stored fraction (= 1 - Gamma at the surface)
  fig_compare_traffic   network differences vs the reference, one panel per pair in DIFFS (one row):
                        nodes and shared edges coloured by log10(case / reference) of normalized
                        traffic / mean conductance; edges used only in the case (violet) or only in
                        the reference (dashed grey) drawn separately.

Eruptions are grouped into events (steps less than --event-gap-years or 3 steps apart).
Edit CASES and DIFFS below. Missing runs are skipped.

Example
  python network_compare.py --base /gpfs/projects/karlstrom/leif/magma_network
Outputs (in --fig-dir, default <base>/figures/comparison):
  fig_compare_cases, fig_storage_last_half, fig_compare_traffic (.png/.pdf), compare_cases.json
"""
import os, glob, json, argparse
import matplotlib
matplotlib.use("Agg")
import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import matplotlib.pyplot as plt
import networkx as nx

SPY = 365 * 24 * 3600
Z_SCALE = 40e3

# ---------------------------------------------------------------------------------------------
# Cases: key -> (legend label, [candidate folders under <base>/runs, first finished one is used])
CASES = {
  "elastic":          ("elastic", ["elastic_smooth_dt0.066_tf1e12"]),
  "visco":            (r"viscoelastic, $t_d=10^{11}$ s", ["viscoelastic_smooth_dt0.066_tf1e12"]),
  "visco_td3e10":     (r"viscoelastic, $t_d=3\times10^{10}$ s", ["viscoelastic_td3e10_smooth_dt0.066_tf1e12"]),
  "pressure":         (r"pressure threshold (viscoelastic, $t_d=10^{11}$ s)", ["pressure_smooth_dt0.066_tf1e12"]),
}
# Network difference panels: (reference case, compared case)
DIFFS = [("elastic", "visco"), ("elastic", "visco_td3e10"), ("elastic", "pressure")]
ONLY_IN_CASE_COLOR = "#b300ff"     # edges used only in the compared case: saturated violet, distinct from
                                   # the red-blue ramp (e.g. "#00b050" for green instead)
# ---------------------------------------------------------------------------------------------

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--base", default=".")
p.add_argument("--coords", default=None, help="default <base>/graph_coordinates.npz")
p.add_argument("--fig-dir", default=None, help="default <base>/figures/comparison")
p.add_argument("--case", nargs=2, action="append", metavar=("KEY", "LABEL=DIR"),
               help="add or replace a case (DIR relative to <base>/runs or absolute)")
p.add_argument("--a-xlim-years", type=float, default=5000, help="panel A time axis (yr)")
p.add_argument("--b-xlim-years", type=float, default=None, help="panel B time axis (yr; default end of run)")
p.add_argument("--xlim-years", type=float, default=10000, help="panel C time axis (yr)")
p.add_argument("--b-quantity", default="ratio", choices=["ratio", "retained"],
               help="panel B: ratio = intruded/erupted m_in/m_out; retained = intruded/injected (1 - Gamma), "
                    "Gamma = erupted/injected, both counted from the first eruption")
p.add_argument("--ss-tol", type=float, default=0.1,
               help="panel B: steady value marked '(not reached)' if the end-of-run curve differs from it by "
                    "more than this fraction")
p.add_argument("--pressurize-frac", type=float, default=0.01,
               help="panel A: 'top chamber pressurizes' when its overpressure first exceeds this fraction of "
                    "its maximum")
p.add_argument("--no-annotations", action="store_true", help="no arrows / text labels in A and C")
p.add_argument("--label-first", type=float, nargs=2, default=(0.50, 0.68), metavar=("X", "Y"),
               help="panel A: position of the '1st eruption' label (axes fraction)")
p.add_argument("--label-press", type=float, nargs=2, default=(0.10, 0.58), metavar=("X", "Y"),
               help="panel A: position of the 'top chamber pressurizes' label (axes fraction)")
p.add_argument("--avg-years", type=float, default=100, help="conductance averaging window (yr)")
p.add_argument("--rule", default="combined", choices=["combined", "independent"],
               help="multi-inlet conductance rule for panel A (combined = shared inlet)")
p.add_argument("--steady-fraction", type=float, default=0.5,
               help="last fraction of each run used for the steady values (B, C)")
p.add_argument("--event-gap-years", type=float, default=1.0)
p.add_argument("--edge-present-frac", type=float, default=1e-3,
               help="traffic figure: an edge counts as used if its mean conductance exceeds this "
                    "fraction of the case's largest edge conductance")
p.add_argument("--log-ratio-range", type=float, default=2.0,
               help="traffic figure: colour range of log10(case/reference), +/- this value")
args = p.parse_args()

BASE = os.path.abspath(args.base)
FIG_DIR = args.fig_dir or os.path.join(BASE, "figures", "comparison")
os.makedirs(FIG_DIR, exist_ok=True)
for key, spec in (args.case or []):
  lab, folder = spec.split("=", 1)
  CASES[key] = (lab, [folder])

coords = np.load(args.coords or os.path.join(BASE, "graph_coordinates.npz"))
X = coords["x_coords"]
Z = coords["z_coords"] - Z_SCALE
N = Z.size
OUT = N - 1
INJ = np.where(Z <= -Z_SCALE + 0.001)[0]
XYZ = np.stack((X, 0 * X, Z), axis=1)
DIST = np.sqrt(((XYZ[:, None, :] - XYZ[None, :, :])**2).sum(-1))
IU = np.triu_indices(N, 1)


def run_path(d):
  return d if os.path.isabs(d) else os.path.join(BASE, "runs", d)


def load_run(run_dir):
  f = sorted(glob.glob(os.path.join(run_dir, "*_reduced.npz")))
  if not f:
    raise FileNotFoundError(f"no *_reduced.npz in {run_dir}")
  with np.load(f[-1]) as z:
    d = {k: z[k] for k in z.files}
  d["dt"] = d["t_vec"][1] - d["t_vec"][0]
  if "m_injected" not in d:
    d["m_injected"] = 10.0 / N * INJ.size * d["t_vec"]
  d["Y_ref"] = np.max(d["Y_max"] * DIST) / Z_SCALE
  return d


def effective_conductance(W, rule="combined"):
  """Inlet-to-outlet effective conductance. combined: unit flux enters with 1/n at every injection
  chamber (zero if any is disconnected); independent: mean of the individual inlet conductances."""
  W = np.where(W > 1e-9 * W.max(), W, 0.0) if W.max() > 0 else W
  if not W.any():
    return 0.0
  _, lab = scipy.sparse.csgraph.connected_components(scipy.sparse.csr_matrix(W), directed=False)
  conn = lab[INJ] == lab[OUT]
  if not conn.any() or (rule == "combined" and not conn.all()):
    return 0.0
  nodes = np.where(lab == lab[OUT])[0]
  free = nodes[nodes != OUT]
  L = np.diag(W.sum(axis=1)) - W
  Linv = np.linalg.inv(L[np.ix_(free, free)])
  pos = {int(n): k for k, n in enumerate(free)}
  ii = np.array([pos[int(i)] for i in INJ[conn]])
  if rule == "independent":
    return float(np.sum(1.0 / np.diag(Linv)[ii]) / INJ.size)
  return float(1.0 / (Linv[np.ix_(ii, ii)].sum() / ii.size**2))


def conductance_series(d, window_years, t_max_years=None):
  """Graph-averaged conductance (--rule) over running windows of whole blocks."""
  if "Ybin_mean" not in d or int(np.sum(d["Ybin_cnt"])) == 0:
    return np.zeros(0), np.zeros(0)
  bs, dt = int(d["bin_steps"]), d["dt"]
  cnt = d["Ybin_cnt"].astype(float)
  sums = d["Ybin_mean"].astype(float) * cnt[:, None]
  nb = max(1, int(round(window_years * SPY / (bs * dt))))
  cs = np.vstack([np.zeros((1, sums.shape[1])), np.cumsum(sums, axis=0)])
  cc = np.concatenate([[0.0], np.cumsum(cnt)])
  n_win = cnt.size - nb + 1
  if t_max_years is not None:          # only windows needed for the plotted time range
    n_win = min(n_win, int(np.ceil((t_max_years * SPY - d["t_vec"][0]) / (bs * dt))) + 1)
  out = np.full(max(n_win, 0), np.nan)
  W = np.zeros((N, N))
  for k in range(n_win):
    if cc[k + nb] - cc[k] <= 0:
      continue
    W[IU] = (cs[k + nb] - cs[k]) / (cc[k + nb] - cc[k])
    out[k] = effective_conductance(W + W.T, args.rule)
  t_c = d["t_vec"][0] / SPY + (np.arange(n_win) * bs + 0.5 * nb * bs) * dt / SPY
  return t_c, out


def events(d):
  t, me, dt = d["t_vec"], d["m_erupted_out"], d["dt"]
  s = np.where(np.diff(me) > 0)[0] + 1
  if s.size == 0:
    return np.zeros(0), np.zeros(0)
  g = np.split(s, np.where(np.diff(t[s]) > max(args.event_gap_years * SPY, 3 * dt))[0] + 1)
  return (np.array([t[x[0]] for x in g]) / SPY, np.array([np.diff(me)[x - 1].sum() for x in g]))


def mass_transported_profile(d, nz=400):
  z_mesh = np.linspace(Z.min(), Z.max(), nz)
  above = (z_mesh[:, None] > Z[None, :]).astype(float)
  m_below_change = (d["m_hist"][-1] - d["m_hist"][0]) @ above.T     # mass stored below each depth
  return z_mesh, d["m_injected"][-1] - d["m_injected"][0] - m_below_change


def steady_window(d):
  """Step indices (i_a, i_b) of the steady window: from the first eruption onset in the last
  --steady-fraction of the run to the last onset, each taken just before the onset, so both ends are
  at the same phase of the eruption cycle and cyclic (elastic) storage cancels."""
  t = d["t_vec"] / SPY
  on = d["t_on"][d["t_on"] >= (1 - args.steady_fraction) * t[-1]]
  if on.size >= 2:
    i = np.clip(np.searchsorted(t, on[[0, -1]]) - 1, 0, t.size - 1)
    return int(i[0]), int(i[1]), int(on.size - 1)
  return int(np.searchsorted(t, (1 - args.steady_fraction) * t[-1])), t.size - 1, 0


def storage_last_part(d):
  """Mass budget over the steady window, per chamber."""
  i_a, i_b, n_cyc = steady_window(d)
  d_inj = d["m_injected"][i_b] - d["m_injected"][i_a]
  d_er = d["m_erupted_out"][i_b] - d["m_erupted_out"][i_a]
  dm = d["m_hist"][i_b] - d["m_hist"][i_a]
  p0 = d["p_ref0"] if "p_ref0" in d else d["p_hist"][0]
  ptil = d["p_hist"] - p0
  return dict(i_a=i_a, i_b=i_b, n_cycles=n_cyc, t_a=d["t_vec"][i_a] / SPY, t_b=d["t_vec"][i_b] / SPY,
              d_inj=d_inj, d_er=d_er, dm=dm, dp=ptil[i_b] - ptil[i_a],
              residual=(d_inj - d_er - dm.sum()) / d_inj if d_inj > 0 else np.nan)


# ---------------- load ----------------
data = {}
for key, (label, folders) in CASES.items():
  for folder in folders:
    try:
      d = load_run(run_path(folder))
    except FileNotFoundError:
      continue
    d["label"], d["folder"] = label, folder
    d["t_on"], d["m_ev"] = events(d)
    d["iet"] = np.diff(d["t_on"])
    data[key] = d
    print(f"{key:16s} {folder}: {d['t_on'].size} eruptions")
    break
  else:
    print(f"{key:16s} skipped (no finished run in {folders})")
if not data:
  raise SystemExit("no runs found")
_palette = {"elastic": "tab:blue", "visco": "tab:orange", "visco_td3e10": "tab:green", "pressure": "tab:red",
            "pressure_elastic": "tab:brown"}
_spare = iter(["tab:purple", "tab:pink", "tab:olive", "tab:cyan"])
colors = {k: _palette.get(k) or next(_spare) for k in data}
summary = {k: {"label": d["label"], "folder": d["folder"]} for k, d in data.items()}

# ---------------- figure 1: four panels ----------------
fig, axes = plt.subplot_mosaic([["A", "B"], ["C", "D"]], figsize=(8.0, 6.6), dpi=150,
                               gridspec_kw={"wspace": 0.42, "hspace": 0.45, "top": 0.86})
xa, xc = args.a_xlim_years, args.xlim_years
t_ends, marks = [], {}
for k, d in data.items():
  c = colors[k]
  t = d["t_vec"] / SPY
  t_ends.append(t[-1])
  st = d["storage"] = storage_last_part(d)
  t_first = float(d["t_on"][0]) if d["t_on"].size else np.nan
  # A: conductance
  t_c, g = conductance_series(d, args.avg_years, t_max_years=xa + args.avg_years)
  gn = g / d["Y_ref"]
  axes["A"].plot(t_c, gn, color=c, lw=1.0)
  p_top = d["p_hist"][:, OUT] - (d["p_ref0"][OUT] if "p_ref0" in d else d["p_hist"][0, OUT])
  i_p = int(np.argmax(p_top > args.pressurize_frac * p_top.max())) if p_top.max() > 0 else None
  t_press = float(t[i_p]) if i_p is not None else np.nan
  at = lambda x: float(np.interp(x, t_c, np.nan_to_num(gn))) if t_c.size else 0.0
  marks[k] = dict(first=(t_first, at(t_first)), press=(t_press, at(t_press)))
  # B: since the first eruption
  d_in, d_out = st["d_inj"], st["d_er"]
  steady_ratio = (d_in - d_out) / d_out if d_out > 0 else np.nan
  steady_ret = (d_in - d_out) / d_in if d_in > 0 else np.nan
  steady = steady_ratio if args.b_quantity == "ratio" else steady_ret
  reached = False
  if d["t_on"].size:
    i0 = np.searchsorted(t, t_first)
    sl = slice(i0, None, max(1, (t.size - i0) // 20000))
    inj = d["m_injected"][sl] - d["m_injected"][i0]
    er = d["m_erupted_out"][sl] - d["m_erupted_out"][i0]
    with np.errstate(divide="ignore", invalid="ignore"):
      y = np.where(er > 0, (inj - er) / er, np.nan) if args.b_quantity == "ratio" \
          else np.where(inj > 0, (inj - er) / inj, np.nan)
    axes["B"].plot(t[sl], y, color=c, lw=1.4)
    end = y[np.isfinite(y)][-1] if np.isfinite(y).any() else np.nan
    reached = bool(abs(end - steady) <= args.ss_tol * max(abs(steady), 0.05))
  axes["B"].axhline(steady, color=c, ls="--", lw=0.9)
  summary[k].update(m_in_over_m_out_steady=float(steady_ratio), retained_fraction_steady=float(steady_ret),
                    erupted_over_injected_steady=float(d_out / d_in) if d_in > 0 else float("nan"),
                    steady_reached_by_end=reached, first_eruption_yr=t_first,
                    top_chamber_pressurizes_yr=t_press, steady_window_yr=[st["t_a"], st["t_b"]],
                    steady_window_cycles=st["n_cycles"], chamber_storage_change_kg=float(st["dm"].sum()),
                    mass_balance_residual=float(st["residual"]))
  # C: IET of each eruption, mean of the last half
  if d["iet"].size:
    t_iet = d["t_on"][1:]
    axes["C"].plot(t_iet, d["iet"], ".", ms=3, color=c, zorder=2, rasterized=True)
    last = t_iet >= (1 - args.steady_fraction) * t[-1]
    mean = float(np.mean(d["iet"][last])) if last.any() else np.nan
    axes["C"].axhline(mean, color=c, ls="--", lw=0.9, zorder=1)
    win = t_iet <= xc
    summary[k].update(iet_mean_last_yr=mean,
                      iet_median_last_yr=float(np.median(d["iet"][last])) if last.any() else None,
                      iet_at_xlim_yr=float(np.median(d["iet"][win][-15:])) if win.sum() else None)
  # D: mass transported by the end of the run
  zm, mt = mass_transported_profile(d)
  axes["D"].plot(mt / 1e9, zm / 1e3, color=c)

# A
axes["A"].set(xlabel="Time (years)", xlim=(0, xa))
_rt = "" if args.rule == "combined" else ", independent inlets"
axes["A"].set_ylabel(f"Effective conductance,\nnormalized ({args.avg_years:g}-yr{_rt})")
if not args.no_annotations:
  def _arrows(key, txt, xy_txt, start, color, ha, va):
    pts = [(k, m[key]) for k, m in marks.items() if np.isfinite(m[key][0]) and m[key][0] <= xa]
    if not pts:
      return
    axes["A"].text(*xy_txt, txt, transform=axes["A"].transAxes, ha=ha, va=va, color=color, fontsize=10)
    for k, (x, y) in pts:
      axes["A"].annotate("", xy=(x, y), xycoords="data", xytext=start, textcoords="axes fraction",
                         arrowprops=dict(arrowstyle="->", color=colors[k], lw=0.8, shrinkA=0, shrinkB=1))
  _x, _y = args.label_first
  _arrows("first", "1st eruption", (_x, _y), (_x + 0.03, _y - 0.05), "k", "left", "center")
  _x, _y = args.label_press
  _arrows("press", "top chamber\npressurizes", (_x, _y), (_x + 0.10, _y - 0.17), "0.45", "left", "top")
# B
xb = args.b_xlim_years or max(t_ends)
axes["B"].set(xlim=(0, xb), ylim=(-0.1, 4) if args.b_quantity == "ratio" else (0, 1.05), xlabel="Time (years)")
if args.b_quantity == "ratio":
  axes["B"].set_ylabel("intruded / erupted mass, " + r"$(1-\Gamma)/\Gamma$" + "\nsince 1st eruption")
else:
  axes["B"].set_ylabel("fraction of injected mass\nretained at depth " + r"$(1-\Gamma)$")
_y = 0.97
_bt = r"steady $(1-\Gamma)/\Gamma$" if args.b_quantity == "ratio" else r"steady $1-\Gamma$"
axes["B"].text(0.97, _y, _bt, transform=axes["B"].transAxes, ha="right", va="top", fontsize=8.5, zorder=6,
               bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
for k in data:
  _y -= 0.075
  v = summary[k]["m_in_over_m_out_steady" if args.b_quantity == "ratio" else "retained_fraction_steady"]
  axes["B"].text(0.97, _y, f"{v:.2f}" + ("" if summary[k]["steady_reached_by_end"] else " (not reached)"),
                 transform=axes["B"].transAxes, ha="right", va="top", fontsize=9, color=colors[k],
                 fontweight="bold", zorder=6, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
axes["B"].text(0.97, _y - 0.075, r"$\Gamma$ = erupted fraction of input", transform=axes["B"].transAxes,
               ha="right", va="top", fontsize=7.5, color="0.3", zorder=6,
               bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
# C: y-range covers the IETs shown in the time window
vis = np.concatenate([d["iet"][d["t_on"][1:] <= xc] for d in data.values() if d["iet"].size] or [np.ones(1)])
means = [s["iet_mean_last_yr"] for s in summary.values() if s.get("iet_mean_last_yr") is not None]
top = max(np.percentile(vis, 99.5) if vis.size else 1, max(means or [1])) * 1.08
bot = max(0.0, min(np.percentile(vis, 0.5) if vis.size else 0, min(means or [0])) * 0.85)
axes["C"].set(xlim=(0, xc), ylim=(bot, top), xlabel="Time (years)", ylabel="Inter-eruption period (years)")
if not args.no_annotations and means:
  k_hi = max((k for k in data if summary[k].get("iet_mean_last_yr") is not None),
             key=lambda k: summary[k]["iet_mean_last_yr"])
  axes["C"].annotate(f"average IET\n{1 - args.steady_fraction:.0%}–100% of run" if args.steady_fraction != 0.5
                     else "average IET\n2nd half of run",
                     xy=(0.04 * xc, summary[k_hi]["iet_mean_last_yr"]), xycoords="data",
                     xytext=(0.03, 0.93), textcoords="axes fraction", ha="left", va="top", fontsize=10,
                     arrowprops=dict(arrowstyle="->", color="k", lw=0.8, relpos=(0.25, 0.0)))
# D
axes["D"].set(xlabel=r"Mass transported ($10^{9}$ kg)", ylabel="$z$ (km)")
_te = sorted(set(round(x) for x in t_ends))
axes["D"].set_title("profile at t = " + ", ".join(f"{x:,} yr" for x in _te) + " (end of run)", fontsize=9)
for k in "ABCD":
  axes[k].text(-0.02, 1.03, k, transform=axes[k].transAxes, fontweight="bold", ha="right", va="bottom",
               fontsize=12)
fig.legend(handles=[plt.Line2D([], [], color=colors[k], lw=2.5, label=d["label"]) for k, d in data.items()],
           loc="upper center", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.985))
for ext in ("png", "pdf"):
  fig.savefig(os.path.join(FIG_DIR, f"fig_compare_cases.{ext}"), dpi=200, bbox_inches="tight")
plt.close(fig)
for k in data:
  s_ = summary[k]
  print(f"{k:16s} top chamber pressurizes {s_['top_chamber_pressurizes_yr']:,.0f} yr, 1st eruption "
        f"{s_['first_eruption_yr']:,.0f} yr; steady m_in/m_out {s_['m_in_over_m_out_steady']:.2f} "
        f"(1-Gamma {s_['retained_fraction_steady']:.2f}, reached by end: {s_['steady_reached_by_end']}); "
        f"IET mean last half {s_.get('iet_mean_last_yr', float('nan')):.1f} yr, "
        f"median {s_.get('iet_median_last_yr') or float('nan'):.1f} yr, at {xc:g} yr "
        f"{s_.get('iet_at_xlim_yr') or float('nan'):.1f} yr")

# ---------------- figure 3: where the non-erupted mass goes (steady window) ----------------
fig, ax = plt.subplots(1, 3, figsize=(11, 4.6), dpi=150, layout="constrained", sharey=True)
for j, (k, d) in enumerate(data.items()):
  st, c = d["storage"], colors[k]
  if not st["d_inj"] > 0:
    continue
  f = st["dm"] / st["d_inj"]
  jit = (j - (len(data) - 1) / 2) * 0.35                       # small vertical offset per case
  ax[0].scatter(100 * f, Z / 1e3 + jit, s=16, color=c, alpha=0.85, edgecolor="none")
  zz = np.linspace(Z.min(), Z.max(), 400)
  cum = (zz[:, None] >= Z[None, :]).astype(float) @ f                 # stored at or below each depth
  ax[1].plot(100 * cum, zz / 1e3, color=c, lw=1.5,
             label=f"{100 * cum[-1]:.1f}% stored, $1-\\Gamma$ = {100 * (1 - st['d_er'] / st['d_inj']):.1f}%")
  ax[2].scatter(st["dp"] / 1e6, Z / 1e3 + jit, s=16, color=c, alpha=0.85, edgecolor="none")
for a in ax:
  a.axvline(0, color="0.6", lw=0.6)
ax[0].set(xlabel="mass change of each chamber\n(% of mass injected in window)", ylabel="$z$ (km)")
ax[1].set(xlabel="mass stored below depth $z$\n(% of mass injected in window)")
ax[1].legend(fontsize=7.5, loc="lower right", frameon=False)
ax[2].set(xlabel="overpressure change of each chamber (MPa)\n(steady: ~0 if storage is not elastic)")
_w = "; ".join(f"{k}: {d['storage']['t_a']:,.0f}–{d['storage']['t_b']:,.0f} yr ({d['storage']['n_cycles']} cycles)"
               for k, d in data.items())
fig.suptitle("Storage over the steady window (onset to onset, last half of run)\n" + _w, fontsize=8.5)
fig.legend(handles=[plt.Line2D([], [], color=colors[k], lw=2.5, label=d["label"]) for k, d in data.items()],
           loc="outside lower center", ncol=len(data), fontsize=8, frameon=False)
for ext in ("png", "pdf"):
  fig.savefig(os.path.join(FIG_DIR, f"fig_storage_last_half.{ext}"), dpi=200)
plt.close(fig)
print("\nStorage over the steady window (per cent of mass injected in the window):")
for k, d in data.items():
  st = d["storage"]
  if not st["d_inj"] > 0:
    continue
  f = 100 * st["dm"] / st["d_inj"]
  bands = [("z>-10", Z > -10e3), ("-10..-20", (Z <= -10e3) & (Z > -20e3)), ("-20..-30", (Z <= -20e3) & (Z > -30e3)),
           ("-30..-40", (Z <= -30e3) & (Z > -40e3 + 1)), ("inlets", Z <= -40e3 + 1)]
  print(f"  {k:16s} erupted {100 * st['d_er'] / st['d_inj']:5.1f}%, stored {f.sum():5.1f}% "
        f"[" + ", ".join(f"{b} {f[m].sum():.1f}" for b, m in bands) + f"], balance residual "
        f"{100 * st['residual']:.2f}%, max |dp| {np.abs(st['dp']).max() / 1e6:.2f} MPa")
  summary[k]["storage_by_chamber_frac"] = [float(x) for x in st["dm"] / st["d_inj"]]
  summary[k]["overpressure_change_by_chamber_Pa"] = [float(x) for x in st["dp"]]
  summary[k]["storage_by_depth_band_pct"] = {b: float(f[m].sum()) for b, m in bands}

# ---------------- figure 2: network (traffic) differences ----------------
# Shared edges and nodes: log10 ratio case / reference of the normalized quantity (each case divided
# by its own maximum). Edges used in only one of the two cases are drawn separately, so "absent in
# the reference" is not confused with "little change".
from matplotlib.lines import Line2D
pairs = [(a, b) for a, b in DIFFS if a in data and b in data]
if pairs:
  fig, axs = plt.subplots(1, len(pairs), figsize=(3.6 * len(pairs) + 1.2, 4.9), dpi=150,
                          layout="constrained", squeeze=False)
  axs = axs[0]
  cmap = matplotlib.cm.coolwarm
  R = args.log_ratio_range
  norm = plt.Normalize(-R, R)
  pos = {i: (X[i] / 1e3, Z[i] / 1e3) for i in range(N)}
  for ax, (a, b) in zip(axs, pairs):
    d1, d2 = data[a], data[b]
    Y1 = 0.5 * (d1["Y_mean"] + d1["Y_mean"].T); Y1 = Y1 / Y1.max()
    Y2 = 0.5 * (d2["Y_mean"] + d2["Y_mean"].T); Y2 = Y2 / Y2.max()
    eps = args.edge_present_frac
    in1, in2 = Y1 > eps, Y2 > eps
    shared = [(i, j) for i, j in zip(*IU) if in1[i, j] and in2[i, j]]
    only2 = [(i, j) for i, j in zip(*IU) if in2[i, j] and not in1[i, j]]
    only1 = [(i, j) for i, j in zip(*IU) if in1[i, j] and not in2[i, j]]
    G = nx.Graph(); G.add_nodes_from(range(N))
    lr = np.array([np.log10(Y2[i, j] / Y1[i, j]) for i, j in shared])
    # draw weak edges faintly: alpha from the larger normalized conductance (log scale)
    def alpha_of(v):
      return np.clip(0.25 + 0.75 * (np.log10(np.maximum(v, eps)) - np.log10(eps)) / -np.log10(eps), 0.25, 1.0)
    if shared:
      nx.draw_networkx_edges(G, pos, edgelist=shared, edge_color=cmap(norm(np.clip(lr, -R, R))), width=1.0,
                             alpha=None, ax=ax)
    if only2:
      a2 = alpha_of(np.array([Y2[i, j] for i, j in only2]))
      nx.draw_networkx_edges(G, pos, edgelist=only2, edge_color=[matplotlib.colors.to_rgba(ONLY_IN_CASE_COLOR, x) for x in a2],
                             width=1.6, style="-", ax=ax)
    if only1:
      a1 = alpha_of(np.array([Y1[i, j] for i, j in only1]))
      nx.draw_networkx_edges(G, pos, edgelist=only1, edge_color=[(0.2, 0.2, 0.2, x) for x in a1],
                             width=1.0, style="--", ax=ax)
    t1 = d1["total_traffic"] / d1["total_traffic"].max()
    t2 = d2["total_traffic"] / d2["total_traffic"].max()
    tiny = 1e-12
    n_lr = np.log10((t2 + tiny) / (t1 + tiny))
    nx.draw_networkx_nodes(G, pos, node_color=cmap(norm(np.clip(n_lr, -R, R))), node_size=55,
                           edgecolors="0.3", linewidths=0.5, ax=ax)
    ax.set_title(f"{d2['label']}\nvs {d1['label']}", fontsize=9)
    ax.set(xlabel="$x$ (km)", ylabel="$z$ (km)")
    ax.tick_params(left=True, bottom=True, labelleft=True, labelbottom=True)
    ax.legend(handles=[Line2D([], [], color=ONLY_IN_CASE_COLOR, lw=1.5, label=f"only in {b} ({len(only2)})"),
                       Line2D([], [], color="0.2", lw=1.0, ls="--", label=f"only in {a} ({len(only1)})")],
              fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=1, frameon=False)
    summary[b][f"edges_only_in_case_vs_{a}"] = len(only2)
    summary[b][f"edges_only_in_{a}"] = len(only1)
    summary[b][f"edges_shared_with_{a}"] = len(shared)
  sm = matplotlib.cm.ScalarMappable(cmap=cmap, norm=norm)
  sm.set_array([])
  cbar = fig.colorbar(sm, ax=list(axs), shrink=0.8)
  ticks = np.arange(-R, R + 0.5, 1)
  cbar.set_ticks(ticks)
  cbar.set_ticklabels([("1" if t == 0 else (f"{10**t:g}x more" if t > 0 else f"{10**-t:g}x less")) for t in ticks])
  cbar.ax.tick_params(labelsize=7)
  cbar.set_label("case / reference (normalized): node traffic and shared-edge mean conductance",
                 fontsize=7)
  for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG_DIR, f"fig_compare_traffic.{ext}"), dpi=200)
  plt.close(fig)
json.dump(summary, open(os.path.join(FIG_DIR, "compare_cases.json"), "w"), indent=2)
print(f"written to {FIG_DIR}: fig_compare_cases, fig_storage_last_half, fig_compare_traffic, compare_cases.json")
