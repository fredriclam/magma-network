#!/usr/bin/env python3
"""
How do magma pathways change over a lognormal (time-varying recharge) run?

One network panel per run, in the style of panel B of the multipanel figures:
  dikes coloured by the change in their share of the network's net transport between a window
  centred on the peak of the recharge (--peak recharge, default) or of the eruption rate (--peak
  eruption) and an equally long window at the end of the run (the low-flux tail): log2 of tail/peak
  share; red = carries more of the transport in the tail, grey = unchanged, blue = less;
  faded where the dike carries little in both windows;
  red circles at chambers, area proportional to the change in the chamber's share of the mass passing
  through the network (filled = more in the tail, open = less).
Using shares (each window normalized by its own total) asks whether the *pattern* of transport changes,
not just its amount (recharge falls ~30x from peak to tail); with --absolute the change in mass is used.

Both windows are --window-years long (default 2000). The log warns when the peak window starts before
the first eruption (spin-up). Net transport through each dike is recomputed from the saved pressures
with the model's own flux law (network_provenance.pair_fluxes), which reproduces the saved chamber
masses to round-off.

Requires network_provenance.py in the same folder.

Example
  python network_pathway_change.py --base /gpfs/projects/karlstrom/leif/magma_network \
      --fig-dir /gpfs/projects/karlstrom/leif/magma_network/figures/v5
Output: fig_pathway_change_lognormal.png/.pdf, pathway_change_lognormal.json
"""
import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import network_provenance as npv

SPY = npv.SPY
RUNS = [  # (key, panel title, folder)
  ("lognormal", r"lognormal recharge, $t_d = 10^{11}$ s", "lognormal_smooth_dt0.066_tf1e12"),
  ("lognormal_td3e10", r"lognormal recharge, $t_d = 3\times10^{10}$ s", "lognormal_td3e10_smooth_dt0.066_tf1e12"),
]


def net_transport(d, geo, periods, chunk=4000):
  """Net mass (kg) carried by every chamber pair (signed I -> J) in each period [(t0, t1) in yr]."""
  meta = d["meta"]
  threshold = meta.get("threshold", "gradient")
  crit = float(meta.get("dpdx_crit", 5e2 if threshold == "gradient" else 5e6))
  ramp = float(meta.get("dpdx_threshold_scale", 0.0))
  t, p = d["t_vec"], d["p_hist"]
  ty = t[:-1] / SPY
  Q = np.zeros((len(periods), geo.I.size))
  dt = np.diff(t)
  for c0 in range(0, t.size - 1, chunk):
    c1 = min(c0 + chunk, t.size - 1)
    sel = [(ty[c0:c1] >= a) & (ty[c0:c1] < b) for a, b in periods]
    if not any(s.any() for s in sel):
      continue
    q = npv.pair_fluxes(p[c0:c1], p[c0 + 1:c1 + 1] - d["p_ref0"], geo, threshold, crit, ramp) * dt[c0:c1, None]
    for k, s in enumerate(sel):
      if s.any():
        Q[k] += q[s].sum(axis=0)
  return Q


def node_throughput(Q, geo, inj):
  """Mass entering each chamber through dikes (net per dike) plus injection."""
  into = np.zeros(geo.N)
  np.add.at(into, geo.J, np.maximum(Q, 0))
  np.add.at(into, geo.I, np.maximum(-Q, 0))
  into[geo.INJ] += inj / geo.INJ.size
  return into


def main():
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  from matplotlib.collections import LineCollection
  from matplotlib.lines import Line2D
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--base", default=".")
  ap.add_argument("--coords", default=None)
  ap.add_argument("--fig-dir", default=None, help="default <base>/figures/v5")
  ap.add_argument("--window-years", type=float, default=2000.0, help="length of both windows (yr)")
  ap.add_argument("--peak", choices=["recharge", "eruption"], default="recharge",
                  help="centre the first window on the peak of the recharge or of the eruption rate")
  ap.add_argument("--absolute", action="store_true", help="change in transported mass instead of in shares")
  ap.add_argument("--log2-range", type=float, default=2.0, help="edge colour range, +/- log2(tail/peak)")
  ap.add_argument("--min-share", type=float, default=0.002,
                  help="dikes carrying less than this share in both parts are not drawn")
  ap.add_argument("--run", action="append", metavar="KEY=TITLE=DIR", help="replace the default runs")
  args = ap.parse_args()

  base = os.path.abspath(args.base)
  fig_dir = args.fig_dir or os.path.join(base, "figures", "v5")
  os.makedirs(fig_dir, exist_ok=True)
  geo = npv.Geometry(args.coords or os.path.join(base, "graph_coordinates.npz"))
  runs = RUNS if not args.run else [(r.split("=", 1)[0], *r.split("=", 1)[1].rsplit("=", 1)) for r in args.run]

  res, summary = [], {}
  for key, title, folder in runs:
    path = folder if os.path.isabs(folder) else os.path.join(base, "runs", folder)
    try:
      d = npv.load_run(path)
    except (FileNotFoundError, KeyError) as e:
      print(f"{key}: skipped ({e})"); continue
    m = d["meta"]
    print(f"{key:18s} case={m.get('case')} td_min={m.get('td_min')} recharge={m.get('recharge')}", flush=True)
    ty = d["t_vec"] / SPY
    er = d["m_erupted_out"]
    first = ty[np.argmax(er > 0)] if (er > 0).any() else 0.0
    W = args.window_years
    grid = np.arange(0.5 * W, ty[-1] - 0.5 * W + 1e-9, max(W / 20, 10.0))      # candidate window centres
    series = d["m_injected"] if args.peak == "recharge" else d["m_erupted_out"]
    mass_in = (np.interp((grid + 0.5 * W) * SPY, d["t_vec"], series)
               - np.interp((grid - 0.5 * W) * SPY, d["t_vec"], series))
    tp = float(grid[np.argmax(mass_in)])
    windows = [(max(0.0, tp - 0.5 * W), tp + 0.5 * W), (ty[-1] - W, ty[-1])]
    if windows[0][1] > windows[1][0]:
      raise SystemExit(f"{key}: peak and tail windows overlap; use a shorter --window-years")
    if windows[0][0] < first:
      print(f"  note: peak window starts at {windows[0][0]:,.0f} yr, before the first eruption ({first:,.0f} yr)")
    periods = [windows[0], (windows[1][0], windows[1][1] + 1)]
    Q = net_transport(d, geo, periods)
    inj = [np.interp(b * SPY, d["t_vec"], d["m_injected"]) - np.interp(a * SPY, d["t_vec"], d["m_injected"])
           for a, b in windows]
    rate = [inj[k] / ((windows[k][1] - windows[k][0]) * SPY) for k in range(2)]
    t0, t1, t2 = windows[0][0], windows[0][1], windows[1][0]
    A = np.abs(Q)                                              # net mass per dike, peak / tail window
    T = np.array([node_throughput(Q[k], geo, inj[k]) for k in range(2)])
    if args.absolute:
      E, N_ = A, T
    else:
      E = A / A.sum(axis=1, keepdims=True)
      N_ = T / T.sum(axis=1, keepdims=True)
    tiny = 1e-12
    edge_change = np.log2((E[1] + tiny) / (E[0] + tiny))
    node_change = N_[1] - N_[0]
    res.append(dict(key=key, title=title, E=E, edge_change=edge_change, node_change=node_change,
                    periods=(t0, t1, t2, ty[-1]), rate=rate))
    keep = np.maximum(E[0], E[1]) >= (args.min_share if not args.absolute else args.min_share * E.max())
    summary[key] = dict(peak_by=args.peak, first_eruption_yr=float(first), peak_window_yr=[t0, t1],
                        tail_window_yr=[t2, float(ty[-1])], recharge_kg_s=rate,
                        shares_peak=E[0].tolist(), shares_tail=E[1].tolist(),
                        node_share_change=node_change.tolist(),
                        overlap_peak_tail=float(np.minimum(E[0] / E[0].sum(), E[1] / E[1].sum()).sum()))
    print(f"{key:18s} peak window {t0:,.0f}-{t1:,.0f} yr ({rate[0]:.2f} kg/s), tail {t2:,.0f}-{ty[-1]:,.0f} yr "
          f"({rate[1]:.2f} kg/s): pathway overlap peak vs tail {summary[key]['overlap_peak_tail']:.2f}; "
          f"{keep.sum()} dikes drawn")
  if not res:
    raise SystemExit("no runs found")

  from matplotlib.colors import LinearSegmentedColormap
  cmap = LinearSegmentedColormap.from_list("bgr", ["#2166ac", "#9e9e9e", "#b2182b"])   # unchanged = grey
  R = args.log2_range
  nmax = max(np.abs(r["node_change"]).max() for r in res) or 1.0
  fig, axs = plt.subplots(1, len(res), figsize=(5.2 * len(res) + 0.8, 6.0), dpi=150, squeeze=False)
  fig.subplots_adjust(left=0.08, right=0.88, bottom=0.12, top=0.86, wspace=0.25)
  x, z = geo.x / 1e3, geo.z / 1e3
  depth_colors = plt.cm.plasma((geo.z - geo.z.min()) / (geo.z.max() - geo.z.min()))
  for k, (r, ax) in enumerate(zip(res, axs[0])):
    E = r["E"]
    big = np.maximum(E[0], E[1])
    keep = big >= (args.min_share if not args.absolute else args.min_share * E.max())
    order = np.argsort(big[keep])
    idx = np.nonzero(keep)[0][order]
    segs = [[(x[geo.I[e]], z[geo.I[e]]), (x[geo.J[e]], z[geo.J[e]])] for e in idx]
    col = cmap(0.5 + 0.5 * np.clip(r["edge_change"][idx] / R, -1, 1))
    col[:, 3] = 0.35 + 0.65 * np.sqrt(big[idx] / big.max())        # faint where little transport
    ax.add_collection(LineCollection(segs, colors=col, linewidths=0.6 + 2.6 * np.sqrt(big[idx] / big.max()),
                                     zorder=2))
    ax.scatter(x, z, s=20, c=depth_colors, edgecolor="k", linewidth=0.8, zorder=3)
    nc = r["node_change"]
    size = 900 * np.abs(nc) / nmax
    show = np.abs(nc) >= 0.02 * nmax                                  # skip negligible changes
    inc = (nc > 0) & show
    dec = (nc < 0) & show
    ax.scatter(x[inc], z[inc], s=size[inc], facecolor=(1, 0, 0, 0.35), edgecolor="red", linewidth=0.8, zorder=4)
    ax.scatter(x[dec], z[dec], s=size[dec], facecolor="none", edgecolor="red", linewidth=0.8, zorder=4)
    t0, t1, t2, t3 = r["periods"]
    ax.set_title(f"{r['title']}\npeak {t0/1e3:.1f}–{t1/1e3:.1f} kyr ({r['rate'][0]:.1f} kg/s) → "
                 f"tail {t2/1e3:.1f}–{t3/1e3:.1f} kyr ({r['rate'][1]:.2f} kg/s)", fontsize=9)
    ax.set_xlim(-23, 23); ax.set_ylim(-44, 4); ax.set_aspect("equal")
    ax.set_xlabel("$x$ (km)"); ax.set_ylabel("$z$ (km)" if k == 0 else "")
    ax.text(-0.02, 1.01, f"({'abcd'[k]})", transform=ax.transAxes, ha="right", va="bottom", fontsize=11)
  cax = fig.add_axes([0.905, 0.25, 0.015, 0.5])
  sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-R, R))
  cb = fig.colorbar(sm, cax=cax)
  what = "net transport" if args.absolute else "share of net transport"
  cb.set_label(f"dike: change in {what}, log$_2$(tail / peak)\n(red: more in tail, grey: unchanged, blue: less)",
               fontsize=8)
  cb.ax.tick_params(labelsize=7)
  ref = 0.5 * nmax
  hd = [Line2D([], [], marker="o", ls="", markersize=np.sqrt(900 * ref / nmax), markerfacecolor=(1, 0, 0, 0.35),
               markeredgecolor="red", label=f"chamber throughput share up in tail {100 * ref:.1f} pts"),
        Line2D([], [], marker="o", ls="", markersize=np.sqrt(900 * ref / nmax), markerfacecolor="none",
               markeredgecolor="red", label=f"down {100 * ref:.1f} pts")]
  if args.absolute:
    hd[0].set_label("chamber throughput up in tail (size ∝ change)"); hd[1].set_label("down")
  fig.legend(handles=hd, loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.48, 0.0))
  fig.suptitle(f"Magma pathways at peak {args.peak} vs the low-flux tail of the lognormal-recharge runs",
               fontsize=11)
  for ext in ("png", "pdf"):
    fig.savefig(os.path.join(fig_dir, f"fig_pathway_change_lognormal.{ext}"), dpi=200)
  json.dump(summary, open(os.path.join(fig_dir, "pathway_change_lognormal.json"), "w"), indent=2)
  print(f"written to {fig_dir}: fig_pathway_change_lognormal.png/.pdf, pathway_change_lognormal.json")


if __name__ == "__main__":
  main()
