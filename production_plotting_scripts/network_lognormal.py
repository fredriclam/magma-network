#!/usr/bin/env python3
"""
Lognormal-recharge synthesis: how network conductance, eruption frequency and eruption size respond
to a time-varying melt input rate. Reads the saved output of network_run.py (*_reduced.npz).

The run is cut into consecutive windows (--window-years). In each window:
  input rate      mean injection rate (kg/s)
  eruption rate   mean erupted rate (kg/s);  erupted fraction = eruption rate / input rate
  IET             median inter-eruption time of eruptions with onset in the window (panels C-D also
                  show every individual eruption)
  conductance     graph-averaged effective conductance over the window (--rule, default shared inlet),
                  normalized by one fully open 40-km dike
Constant-recharge runs (2.5 kg/s) are added as reference points.

Figure fig_lognormal_synthesis (one colour per lognormal run; markers coloured by time in panels D-F
so that rising and falling limbs of the recharge pulse can be told apart):
  A  input rate and eruption rate vs time
  B  IET vs time
  C  conductance vs time
  D  IET vs input rate (log-log), with the constant-sink model IET = dM / (input - S)
  E  conductance vs input rate
  F  erupted fraction vs input rate, with the model f = 1 - S / input
  G  lag analysis: misfit of the sink model vs lag, for a pure delay (input taken at t - tau) and
     for a first-order (exponential) response with time constant tau
  H  IET observed / predicted vs time, without lag and with the best lag

Constant-sink model (fitted per run, eruption by eruption, not by window): each eruption removes the
same mass dM, and a constant mass rate S is lost to the crust, so the eruption frequency is
  1 / IET = (input_eff - S) / dM,
with input_eff the input rate at the IET midpoint, optionally delayed (input at t - tau) or passed
through a first-order filter (d input_eff/dt = (input - input_eff) / tau). For each tau the fit is
linear in input_eff (slope 1/dM, intercept -S/dM); the reported tau minimizes the rms of
log(IET_obs / IET_pred). Note: on a slowly decaying input, a delay and a change of dM partly trade
off; the rising limb of the pulse and the late, low-input tail carry most of the lag information.

Example
  python network_lognormal.py --base /gpfs/projects/karlstrom/leif/magma_network
Outputs (in --fig-dir, default <base>/figures/lognormal): fig_lognormal_synthesis.png/.pdf,
lognormal_windows_<label>.csv, lognormal_synthesis.json
"""
import os, glob, json, csv, argparse
import matplotlib
matplotlib.use("Agg")
import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import matplotlib.pyplot as plt
import matplotlib.ticker

SPY = 365 * 24 * 3600
Z_SCALE = 40e3

# label -> folder under <base>/runs  (edit as needed; missing runs are skipped)
LOGNORMAL = {
  r"lognormal, $t_d=10^{11}$ s": "lognormal_smooth_dt0.066_tf1e12",
  r"lognormal, $t_d=3\times10^{10}$ s": "lognormal_td3e10_smooth_dt0.066_tf1e12",
}
REFERENCE = {   # constant recharge (2.5 kg/s), plotted as single points
  "elastic (constant)": "elastic_smooth_dt0.066_tf1e12",
  r"viscoelastic $t_d=10^{11}$ s (constant)": "viscoelastic_smooth_dt0.066_tf1e12",
  r"viscoelastic $t_d=3\times10^{10}$ s (constant)": "viscoelastic_td3e10_smooth_dt0.066_tf1e12",
}

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--base", default=".")
p.add_argument("--coords", default=None, help="default <base>/graph_coordinates.npz")
p.add_argument("--fig-dir", default=None, help="default <base>/figures/lognormal")
p.add_argument("--run", action="append", default=None, metavar="LABEL=DIR",
               help="lognormal run(s) to use instead of the defaults")
p.add_argument("--ref", action="append", default=None, metavar="LABEL=DIR",
               help="constant-recharge reference run(s) instead of the defaults")
p.add_argument("--window-years", type=float, default=500, help="window length (yr)")
p.add_argument("--event-gap-years", type=float, default=1.0)
p.add_argument("--min-eruptions", type=int, default=3, help="IET needs at least this many eruptions")
p.add_argument("--skip-eruptions", type=int, default=5,
               help="lag/sink fit: ignore the first N eruptions (spin-up)")
p.add_argument("--max-lag-years", type=float, default=3000, help="lag/sink fit: largest lag tested (yr)")
p.add_argument("--lag-step-years", type=float, default=20, help="lag/sink fit: lag grid spacing (yr)")
p.add_argument("--rule", default="combined", choices=["combined", "independent"],
               help="multi-inlet conductance rule (combined = shared inlet, as in the multipanel figures)")
p.add_argument("--full", action="store_true",
               help="eight-panel version (adds IET and conductance vs time, lag misfit, residuals); "
                    "default is the four-panel summary: rates, IET, conductance and erupted fraction")
args = p.parse_args()

BASE = os.path.abspath(args.base)
FIG_DIR = args.fig_dir or os.path.join(BASE, "figures", "lognormal")
os.makedirs(FIG_DIR, exist_ok=True)
if args.run:
  LOGNORMAL = dict(r.split("=", 1) for r in args.run)
if args.ref:
  REFERENCE = dict(r.split("=", 1) for r in args.ref)

coords = np.load(args.coords or os.path.join(BASE, "graph_coordinates.npz"))
X = coords["x_coords"]
Z = coords["z_coords"] - Z_SCALE
N = Z.size
OUT = N - 1
INJ = np.where(Z <= -Z_SCALE + 0.001)[0]
XYZ = np.stack((X, 0 * X, Z), axis=1)
DIST = np.sqrt(((XYZ[:, None, :] - XYZ[None, :, :])**2).sum(-1))
IU = np.triu_indices(N, 1)


def path(d):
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


def effective_conductance(W, rule=None):
  """combined: unit flux enters with 1/n at every injection chamber (zero if any is disconnected);
  independent: mean of the individual inlet-to-outlet conductances."""
  rule = rule or args.rule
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


def onsets(d):
  t, me, dt = d["t_vec"], d["m_erupted_out"], d["dt"]
  dme = np.diff(me)
  s = np.where(dme > 0)[0] + 1
  if s.size == 0:
    return np.zeros(0), np.zeros(0)
  g = np.split(s, np.where(np.diff(t[s]) > max(args.event_gap_years * SPY, 3 * dt))[0] + 1)
  return np.array([t[x[0]] for x in g]) / SPY, np.array([dme[x - 1].sum() for x in g])


def window_table(d):
  """Per-window statistics (one row per window)."""
  t = d["t_vec"] / SPY
  t_on, m_ev = onsets(d)
  edges = np.arange(t[0], t[-1] + 1e-9, args.window_years)
  have_blocks = "Ybin_mean" in d and int(np.sum(d["Ybin_cnt"])) > 0
  if have_blocks:
    bs = int(d["bin_steps"])
    cnt = d["Ybin_cnt"].astype(float)
    blk_t = (d["t_vec"][0] + (np.arange(cnt.size) + 0.5) * bs * d["dt"]) / SPY
  rows = []
  W = np.zeros((N, N))
  for a, b in zip(edges[:-1], edges[1:]):
    i0, i1 = np.searchsorted(t, a), min(np.searchsorted(t, b), t.size - 1)
    span = (t[i1] - t[i0]) * SPY
    if span <= 0:
      continue
    q_in = (d["m_injected"][i1] - d["m_injected"][i0]) / span
    q_er = (d["m_erupted_out"][i1] - d["m_erupted_out"][i0]) / span
    sel = (t_on >= a) & (t_on < b)
    iet = np.diff(t_on[sel])
    row = dict(t_mid_yr=0.5 * (a + b), input_rate=q_in, eruption_rate=q_er,
               erupted_fraction=q_er / q_in if q_in > 0 else np.nan,
               n_eruptions=int(sel.sum()),
               iet_median_yr=float(np.median(iet)) if sel.sum() >= args.min_eruptions else np.nan,
               mass_per_eruption_1e9kg=float(m_ev[sel].mean() / 1e9) if sel.any() else np.nan,
               conductance=np.nan)
    if have_blocks:
      w = (blk_t >= a) & (blk_t < b) & (cnt > 0)
      if w.any():
        W[IU] = (d["Ybin_mean"][w].astype(float) * cnt[w, None]).sum(axis=0) / cnt[w].sum()
        row["conductance"] = effective_conductance(W + W.T) / d["Y_ref"]
        W[:] = 0.0
    rows.append(row)
  return rows, t_on


# ---------------- reference (constant recharge) points ----------------
refs = {}
for label, folder in REFERENCE.items():
  try:
    d = load_run(path(folder))
  except FileNotFoundError:
    print(f"reference {label}: skipped")
    continue
  rows, _ = window_table(d)
  half = [r for r in rows if r["t_mid_yr"] >= 0.5 * d["t_vec"][-1] / SPY]
  refs[label] = {k: float(np.nanmedian([r[k] for r in half])) for k in
                 ("input_rate", "eruption_rate", "erupted_fraction", "iet_median_yr", "conductance",
                  "mass_per_eruption_1e9kg")}
  print(f"reference {label}: input {refs[label]['input_rate']:.2f} kg/s, IET {refs[label]['iet_median_yr']:.1f} yr, "
        f"conductance {refs[label]['conductance']:.3f}, erupted fraction {refs[label]['erupted_fraction']:.2f}")

# ---------------- lognormal runs ----------------
runs = {}
for label, folder in LOGNORMAL.items():
  try:
    d = load_run(path(folder))
  except FileNotFoundError as e:
    print(f"{label}: skipped ({e})")
    continue
  rows, t_on = window_table(d)
  runs[label] = dict(d=d, rows=rows, t_on=t_on)
  slug = folder.replace("_dt0.066_tf1e12", "")
  with open(os.path.join(FIG_DIR, f"lognormal_windows_{slug}.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  print(f"{label}: {len(rows)} windows of {args.window_years:g} yr, {t_on.size} eruptions")
if not runs:
  raise SystemExit("no lognormal runs found")

# ---------------- eruption-resolved sink + lag fit ----------------
def filtered_input(t_s, rate, tau_s, kind):
  """Input rate seen by the network: delayed (kind 'delay') or first-order filtered ('exp')."""
  if tau_s <= 0:
    return rate
  if kind == "delay":
    return np.interp(t_s - tau_s, t_s, rate, left=rate[0])
  dt = t_s[1] - t_s[0]
  a = np.exp(-dt / tau_s)
  out = np.empty_like(rate)
  out[0] = rate[0]
  for k in range(1, rate.size):            # exact discrete first-order filter
    out[k] = a * out[k - 1] + (1 - a) * rate[k]
  return out


def fit_sink(d, t_on):
  """Fit 1/IET = (input_eff - S)/dM for each lag; return dict with the best fits and misfit curves."""
  t_s = d["t_vec"]
  rate = d["inj_rate_total"] if "inj_rate_total" in d else np.gradient(d["m_injected"], t_s)
  sl = slice(args.skip_eruptions, None)
  ton = t_on[sl] * SPY
  if ton.size < 6:
    return None
  t_mid = 0.5 * (ton[1:] + ton[:-1])
  iet = np.diff(ton)
  nu = 1.0 / iet
  lags = np.arange(0, args.max_lag_years + 1e-9, args.lag_step_years) * SPY
  res = {"lags_yr": lags / SPY, "t_mid_yr": t_mid / SPY, "iet_yr": iet / SPY}
  # downsample the input for the filter (keeps the first-order filter cheap)
  stride = max(1, int(round(0.25 * SPY / (t_s[1] - t_s[0]))))
  ts, rs = t_s[::stride], rate[::stride]
  for kind in ("delay", "exp"):
    mis, fits = [], []
    for tau in lags:
      x = np.interp(t_mid, ts, filtered_input(ts, rs, tau, kind))
      A = np.vstack([x, np.ones_like(x)]).T
      (a, b), *_ = np.linalg.lstsq(A, nu, rcond=None)
      pred = a * x + b
      ok = pred > 0
      m = np.sqrt(np.mean(np.log(nu[ok] / pred[ok])**2)) if ok.sum() > 3 else np.inf
      m += 0.0 if ok.all() else 1.0 * (1 - ok.mean())      # penalize predicted non-eruption
      mis.append(m)
      fits.append((a, b, x))
    k = int(np.argmin(mis))
    a, b, x = fits[k]
    res[kind] = dict(misfit=np.array(mis), tau_yr=float(lags[k] / SPY), dM=float(1 / a), S=float(-b / a),
                     iet_pred_yr=(1 / np.maximum(a * x + b, 1e-30)) / SPY, x=x)
    a0, b0, x0 = fits[0]
    res["nolag"] = dict(misfit=float(mis[0]), dM=float(1 / a0), S=float(-b0 / a0),
                        iet_pred_yr=(1 / np.maximum(a0 * x0 + b0, 1e-30)) / SPY, x=x0)
  return res


for label, r in runs.items():
  r["fit"] = fit_sink(r["d"], r["t_on"])
  if r["fit"]:
    f0, fe, fd = r["fit"]["nolag"], r["fit"]["exp"], r["fit"]["delay"]
    print(f"{label}: no lag      dM {f0['dM']/1e9:.2f}e9 kg, S {f0['S']:.2f} kg/s, misfit {f0['misfit']:.3f}")
    print(f"{' ' * len(label)}  exp response tau {fe['tau_yr']:.0f} yr, dM {fe['dM']/1e9:.2f}e9 kg, S {fe['S']:.2f} kg/s, "
          f"misfit {fe['misfit'].min():.3f}")
    print(f"{' ' * len(label)}  pure delay   tau {fd['tau_yr']:.0f} yr, dM {fd['dM']/1e9:.2f}e9 kg, S {fd['S']:.2f} kg/s, "
          f"misfit {fd['misfit'].min():.3f}")

# ---------------- figure ----------------
run_cols = dict(zip(runs, ["tab:green", "tab:purple", "tab:brown"]))
ref_marks = dict(zip(refs, ["o", "s", "D"]))
cmap = plt.cm.viridis
t_max = max(r["d"]["t_vec"][-1] for r in runs.values()) / SPY
norm = plt.Normalize(0, t_max)
markers = dict(zip(runs, ["o", "^", "s"]))

if args.full:
  fig, axs = plt.subplot_mosaic([["A", "D"], ["B", "E"], ["C", "F"], ["G", "H"]], figsize=(11, 14.5), dpi=150,
                                layout="constrained")
  SHOWN = "ABCDEFGH"
else:                                  # four-panel summary; unused panels drawn on a scratch figure
  fig, axs = plt.subplot_mosaic([["A", "D"], ["E", "F"]], figsize=(11, 8.2), dpi=150, layout="constrained")
  _scratch, _sax = plt.subplot_mosaic([["B", "C", "G", "H"]])
  axs = dict(axs, **_sax)
  SHOWN = "ADEF"
_letter = {k: k for k in "ABCDEFGH"} if args.full else {"A": "A", "D": "B", "E": "C", "F": "D"}
for label, r in runs.items():
  d, rows, col, fit = r["d"], r["rows"], run_cols[label], r.get("fit")
  tw = np.array([x["t_mid_yr"] for x in rows])
  qi = np.array([x["input_rate"] for x in rows])
  qe = np.array([x["eruption_rate"] for x in rows])
  iet = np.array([x["iet_median_yr"] for x in rows])
  g = np.array([x["conductance"] for x in rows])
  fr = np.array([x["erupted_fraction"] for x in rows])
  t = d["t_vec"] / SPY
  if "inj_rate_total" in d:
    axs["A"].plot(t[::50], d["inj_rate_total"][::50], color="0.5", lw=1)
  axs["A"].step(tw, qe, where="mid", color=col, lw=1.5, label=f"eruption rate, {label}")
  if r["t_on"].size > 1:
    axs["B"].plot(r["t_on"][1:], np.diff(r["t_on"]), ".", ms=2, color=col, alpha=0.5, label=f"{label}")
  axs["C"].plot(tw, g, "-", color=col, lw=1.8, label=label)
  t_first = r["t_on"][0] if r["t_on"].size else np.inf
  ok = (tw - 0.5 * args.window_years) >= t_first
  for ax, y in (("D", iet), ("E", g), ("F", fr)):
    axs[ax].plot(qi[ok], y[ok], "-", color=col, lw=0.8, alpha=0.6)
    axs[ax].scatter(qi[ok], y[ok], c=tw[ok], cmap=cmap, norm=norm, s=22, marker=markers[label],
                    edgecolors=col, linewidths=0.8, zorder=3)
  if fit:
    f0, fe = fit["nolag"], fit["exp"]
    # individual eruptions in D (faint), coloured like the run
    axs["D"].plot(f0["x"], fit["iet_yr"], ".", ms=1.5, color=col, alpha=0.25, zorder=1)
    qq = np.geomspace(max(f0["S"] * 1.02, np.nanmin(qi[qi > 0])), np.nanmax(qi), 200)
    axs["D"].plot(qq, f0["dM"] / (qq - f0["S"]) / SPY, "--", color=col, lw=1.3,
                  label=rf"$\Delta M/(\dot m_\mathrm{{in}}-S)$, no lag: $\Delta M$={f0['dM']/1e9:.2f}e9 kg, S={f0['S']:.2f} kg/s")
    qf = np.geomspace(max(f0["S"] * 1.02, np.nanmin(qi[qi > 0])), np.nanmax(qi), 200)
    axs["F"].plot(qf, 1 - f0["S"] / qf, "--", color=col, lw=1.3, label=rf"$1-S/\dot m_\mathrm{{in}}$ (no lag), {label}")
    # B: predicted IET without and with the best (exponential) lag
    _m0 = f0["x"] > f0["S"]; _me = fe["x"] > fe["S"]      # no eruptions predicted where input <= S
    axs["B"].plot(fit["t_mid_yr"][_m0], f0["iet_pred_yr"][_m0], "-", color="k", lw=0.8, alpha=0.7)
    axs["B"].plot(fit["t_mid_yr"][_me], fe["iet_pred_yr"][_me], "-", color=col, lw=1.6)
    # G: misfit vs lag
    axs["G"].plot(fit["lags_yr"], fit["exp"]["misfit"], "-", color=col, lw=1.6,
                  label=rf"{label}, exponential: $\tau$={fe['tau_yr']:.0f} yr, S={fe['S']:.2f} kg/s, "
                        rf"$\Delta M$={fe['dM']/1e9:.2f}e9 kg")
    axs["G"].plot(fit["lags_yr"], fit["delay"]["misfit"], "--", color=col, lw=1.2,
                  label=rf"{label}, delay: $\tau$={fit['delay']['tau_yr']:.0f} yr")
    axs["G"].plot(fe["tau_yr"], fe["misfit"].min(), "o", color=col)
    # H: observed / predicted
    axs["H"].plot(fit["t_mid_yr"][_m0], (fit["iet_yr"] / f0["iet_pred_yr"])[_m0], ".", ms=2, color="0.6", alpha=0.6)
    axs["H"].plot(fit["t_mid_yr"][_me], (fit["iet_yr"] / fe["iet_pred_yr"])[_me], ".", ms=2, color=col, alpha=0.7,
                  label=rf"{label}, $\tau$={fe['tau_yr']:.0f} yr")
axs["A"].plot([], [], color="0.5", lw=1, label="input (recharge) rate")
axs["B"].plot([], [], color="k", lw=0.8, label="sink model, no lag")
axs["B"].plot([], [], color="0.4", lw=1.6, label="sink model, best exponential lag (run colour)")
axs["H"].plot([], [], ".", color="0.6", label="no lag")
axs["H"].axhline(1, color="k", lw=0.8)
for lab, rv in refs.items():
  axs["A"].axhline(rv["input_rate"], color="0.8", lw=0.8, ls=":")
  for ax, key in (("D", "iet_median_yr"), ("E", "conductance"), ("F", "erupted_fraction")):
    axs[ax].plot(rv["input_rate"], rv[key], ref_marks[lab], color="k", mfc="white", ms=7, zorder=4, label=lab)
axs["A"].set(xlabel="Time (yr)", ylabel="Mass rate (kg/s)", title=f"{_letter['A']}. Input and eruption rates", xlim=(0, t_max))
axs["B"].set(xlabel="Time (yr)", ylabel="Inter-eruption time (yr)", yscale="log", xlim=(0, t_max),
             title="B. IET of each eruption and sink-model prediction")
axs["C"].set(xlabel="Time (yr)", ylabel="Normalized conductance", xlim=(0, t_max),
             title=f"C. Conductance ({args.window_years:g}-yr graph average, {'shared inlet' if args.rule == 'combined' else 'independent inlets'})")
axs["D"].set(xlabel="Input rate (kg/s)", ylabel="IET (yr)", xscale="log", yscale="log",
             title=f"{_letter['D']}. IET vs input rate (symbols: {args.window_years:g}-yr median; dots: eruptions)")
_rt = "shared inlet" if args.rule == "combined" else "independent inlets"
axs["E"].set(xlabel="Input rate (kg/s)", ylabel="Normalized conductance", xscale="log",
             title=f"{_letter['E']}. Conductance vs input rate ({args.window_years:g}-yr, {_rt})")
axs["F"].set(xlabel="Input rate (kg/s)", ylabel="Erupted / injected", xscale="log", ylim=(0, 1.15),
             title=f"{_letter['F']}. Erupted fraction vs input rate")
axs["G"].set(xlabel=r"Lag $\tau$ (yr)", ylabel="rms log misfit of IET",
             title="G. Response lag of eruption frequency to input")
axs["H"].set(xlabel="Time (yr)", ylabel=r"IET$_\mathrm{obs}$ / IET$_\mathrm{model}$", xlim=(0, t_max),
             yscale="log", title="H. Model residual (grey: no lag; colour: best lag)")
axs["H"].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
axs["H"].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
for k in SHOWN:
  if axs[k].get_legend_handles_labels()[0]:
    axs[k].legend(fontsize=6.3, loc="best")
fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=[axs["D"], axs["E"], axs["F"]],
             shrink=0.6, label="Window mid-time (yr)")
for ext in ("png", "pdf"):
  fig.savefig(os.path.join(FIG_DIR, f"fig_lognormal_synthesis.{ext}"), dpi=200)
plt.close("all")

# ---------------- summary ----------------
summary = {"window_years": args.window_years, "references": refs, "runs": {}}
for label, r in runs.items():
  fit = r.get("fit")
  if not fit:
    continue
  summary["runs"][label] = {
    "no_lag": {k: fit["nolag"][k] for k in ("dM", "S", "misfit")},
    "exponential_lag": {"tau_yr": fit["exp"]["tau_yr"], "dM": fit["exp"]["dM"], "S": fit["exp"]["S"],
                        "misfit": float(fit["exp"]["misfit"].min())},
    "delay_lag": {"tau_yr": fit["delay"]["tau_yr"], "dM": fit["delay"]["dM"], "S": fit["delay"]["S"],
                  "misfit": float(fit["delay"]["misfit"].min())},
  }
json.dump(summary, open(os.path.join(FIG_DIR, "lognormal_synthesis.json"), "w"), indent=2, default=float)
print(f"written to {FIG_DIR}/fig_lognormal_synthesis.png")
