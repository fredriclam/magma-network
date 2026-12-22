#!/usr/bin/env python3
"""
Magma provenance in the production runs: where does the erupted magma come from?

Reproduces the "Particle co-simulation" plots of fig_network_prod_viscoelastic.ipynb from the
saved output of network_run.py (*_reduced.npz + *_meta.json), without the full model state.

Method
  The dike mass fluxes are not saved, but they are a function of the chamber pressures, which are
  saved at every step (p_hist). For every pair of chambers (i, j) at distance L,
      dp/dx   = (p_i - p_j)/L + rho g (z_i - z_j)/L                      (hydrostatic correction)
      f       = smoother(|dp/dx| - G_c, ramp)          gradient threshold
              = smoother(|dp/dx| L - P_c, ramp)        pressure-difference threshold
      mdot_ij = rho f r^2 / (8 mu L) * (pt_i - pt_j),   pt = p - p_ref0  (as in cnetwork.mass_rates)
  with the opening factor f from the pressures at the start of each step and the pressure difference
  at its end (the model's backward-Euler step with the dike matrix assembled at the start). With
  this choice the saved chamber masses are reproduced to round-off.
  Injection (m_injected) enters the 8 deepest chambers equally, eruptions (m_erupted_out) leave
  the top chamber. With these fluxes the composition of every chamber is advanced in time assuming
  each chamber is well mixed: the mass in chamber n that started in chamber k (or was injected during
  the run) is tracked for every k. This is the expected value of the notebook's random walk of
  1000 particles per chamber (no sampling noise, no particles needed). Fluxes in both directions
  are included and exit rates use the actual mass of the source chamber.

  The reconstructed fluxes are checked against the saved chamber masses (mass-balance residual is
  printed and saved); the tracked compositions are rescaled each step to the saved chamber masses.

Outputs (in --fig-dir)
  fig_provenance.png/.pdf    one column per run.
                             Top: time that the magma injected during the run had spent in the network
                             when it erupted, as simulated (250-yr injection cohorts): erupted mass per
                             500-yr age bin, left axis; % of the mass injected during the run, right axis.
                             Bottom: which chambers the erupted magma samples - the share of its time in
                             the network spent in each chamber (steady state; same-depth chambers
                             stacked). Inset: where the magma in each chamber came from, at the end of the
                             run. Outlined sector from 12 o'clock = magma injected during the run
                             (hatched, coloured by the inlet chamber it entered; plain grey in the inlet
                             chambers); the rest is the chamber's initial magma by chamber of origin.
                             Steady state = the network held at its mean state over the second half of the
                             run (--steady-from-years): well-mixed chambers, mean dike flows and eruption
                             rate, magma injected equally into the inlet chambers.
  provenance_<key>.npz       erupted mass by origin, chamber contents, check values (cached: rerun
                             with --recompute to redo the transport)
  provenance.json            summary

Example
  python network_provenance.py --base /gpfs/projects/karlstrom/leif/magma_network \
      --fig-dir /gpfs/projects/karlstrom/leif/magma_network/figures/v5
"""
import os, json, argparse, time
import numpy as np

SPY = 365 * 24 * 3600
Z_SCALE = 40e3
RHO, R_HYDR, MU, G = 2500.0, 5.0, 1e6, 10.0          # as in network_run.py / cnetwork.py

RUNS = [  # key, panel title, folder under <base>/runs
  ("elastic", "Case I (elastic)", "elastic_smooth_dt0.066_tf1e12"),
  ("visco", r"Case II (viscoelastic, $t_d=10^{11}$ s)", "viscoelastic_smooth_dt0.066_tf1e12"),
  ("visco_td3e10", r"Case II (viscoelastic, $t_d=3\times10^{10}$ s)", "viscoelastic_td3e10_smooth_dt0.066_tf1e12"),
]


def smoother(x, scale):
  """cnetwork.smoother: 0 below -scale, 1 at and above 0, smooth in between."""
  if scale == 0:
    return (x >= 0).astype(float)
  u = np.clip(x / scale + 1, 0, 1)
  with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
    f0 = np.exp(-1 / np.where(u == 0, 1, u))
    f1 = np.exp(-1 / np.where(u == 1, 1, 1 - u))
    s = f0 / (f0 + f1)
  return np.where(u >= 1, 1.0, np.where(u <= 0, 0.0, s))


class Geometry:
  def __init__(self, coords_file):
    c = np.load(coords_file)
    self.x = c["x_coords"]
    self.z = c["z_coords"] - Z_SCALE
    self.N = self.x.size
    self.OUT = self.N - 1
    self.INJ = np.where(self.z <= -Z_SCALE + 0.001)[0]
    self.I, self.J = np.triu_indices(self.N, 1)
    self.L = np.hypot(self.x[self.I] - self.x[self.J], self.z[self.I] - self.z[self.J])


def load_run(folder):
  red = [f for f in os.listdir(folder) if f.endswith("_reduced.npz")]
  if not red:
    raise FileNotFoundError(f"no *_reduced.npz in {folder}")
  with np.load(os.path.join(folder, red[0])) as f:
    d = {k: f[k] for k in ("t_vec", "p_hist", "m_hist", "m_erupted_out") if k in f.files}
    for k in ("m_injected", "p_ref0"):
      if k in f.files:
        d[k] = f[k]
  meta_f = [f for f in os.listdir(folder) if f.endswith("_meta.json")]
  d["meta"] = json.load(open(os.path.join(folder, meta_f[0]))) if meta_f else {}
  if "p_ref0" not in d:
    d["p_ref0"] = d["p_hist"][0]
  if "m_injected" not in d:
    if d["meta"].get("recharge", "constant") != "constant":
      raise KeyError(f"{folder}: m_injected missing (rerun network_run.py --plot-only once to add it)")
    d["m_injected"] = 2.5 * (d["t_vec"] - d["t_vec"][0])       # constant recharge: 10 kg/s / 32 x 8 inlets
  return d


def pair_fluxes(p, pt, geo, threshold, crit, ramp):
  """Mass flux (kg/s) from I to J for every pair over a block of steps: opening factor from the
  pressures p[T, N] at the start of each step, pressure difference from pt[T, N] at its end."""
  I, J, L = geo.I, geo.J, geo.L
  dpdx = (p[:, I] - p[:, J]) / L + RHO * G * (geo.z[I] - geo.z[J]) / L
  if threshold == "absdiff":
    f = smoother(np.abs(dpdx) * L - crit, ramp)
  else:
    f = smoother(np.abs(dpdx) - crit, ramp)
  return RHO * f * R_HYDR**2 / (8 * MU * L) * (pt[:, I] - pt[:, J])


CACHE_VERSION = 5.0
AGE_EDGES = np.arange(0.0, 100000.0 + 1, 500.0)  # age bins (yr), linear (runs are ~32 kyr)


def transport(d, geo, t_start_yr=0.0, t_end_yr=None, chunk=4000, verbose=True, cohort_years=250.0,
              steady_from_years=None):
  """Advance the origin composition of every chamber. Origins: each chamber's contents at the start of
  the window, and magma injected during the window in cohorts of --cohort-years (for its age at
  eruption). Also accumulates the dike flows averaged over the steady window (default last half)."""
  meta = d["meta"]
  threshold = meta.get("threshold", "gradient")
  crit = float(meta.get("dpdx_crit", 5e2 if threshold == "gradient" else 5e6))
  ramp = float(meta.get("dpdx_threshold_scale", 0.0))
  t = d["t_vec"]; p = d["p_hist"]; m = d["m_hist"]
  N = geo.N
  i0 = int(np.searchsorted(t, t_start_yr * SPY))
  i1 = t.size - 1 if t_end_yr is None else int(min(np.searchsorted(t, t_end_yr * SPY), t.size - 1))
  w = cohort_years * SPY
  n_coh = max(1, int(np.ceil((t[i1] - t[i0]) / w)))
  coh_mid = t[i0] + (np.arange(n_coh) + 0.5) * w                # cohort injection time (s)
  K = N + n_coh
  X = np.zeros((N, K)); X[np.arange(N), np.arange(N)] = m[i0]
  U = m[i0].copy()                                            # own magma that has never left its chamber
  V = np.diag(m[i0]).astype(float)                            # V[a, n]: mass in a that has been in n
  erupted = np.zeros(K)
  erupted_visited = np.zeros(N)                               # erupted mass that passed through n
  age_hist = np.zeros(AGE_EDGES.size - 1)                     # erupted injected mass by age (kg)
  E_ca = np.zeros((n_coh, AGE_EDGES.size - 1))                # erupted mass by injection cohort and age
  Z = np.zeros((N, geo.INJ.size))                             # injected magma by the inlet it entered
  I_c = np.zeros(n_coh)                                       # injected mass per cohort
  d_inj = np.diff(d["m_injected"]) / geo.INJ.size
  d_er = np.diff(d["m_erupted_out"])
  t_ss = (0.5 * (t[i0] + t[i1]) if steady_from_years is None else steady_from_years * SPY)
  i_ss = int(np.searchsorted(t, t_ss))
  F_ss = np.zeros((N, N)); T_ss = 0.0
  resid_num, resid_den, resid_max = 0.0, 0.0, 0.0
  pt_ref = d["p_ref0"]
  tic = time.time()
  for c0 in range(i0, i1, chunk):
    c1 = min(c0 + chunk, i1)
    q = pair_fluxes(p[c0:c1], p[c0 + 1:c1 + 1] - pt_ref, geo, threshold, crit, ramp)   # [T, pairs], I -> J
    Fp = np.zeros((c1 - c0, N, N))                           # [T, dst, src] >= 0
    Fp[:, geo.J, geo.I] = np.maximum(q, 0)
    Fp[:, geo.I, geo.J] = np.maximum(-q, 0)
    for k, i in enumerate(range(c0, c1)):
      dt = t[i + 1] - t[i]
      F = Fp[k]
      out = F.sum(axis=0)
      mass = X.sum(axis=1)
      c = X / mass[:, None]
      dm_model = dt * (F.sum(axis=1) - out)
      dm_model[geo.INJ] += d_inj[i]
      dm_model[geo.OUT] -= d_er[i]
      e = np.abs(dm_model - (m[i + 1] - m[i]))
      resid_num += e.sum(); resid_den += np.abs(m[i + 1] - m[i]).sum()
      resid_max = max(resid_max, float(e.max()))
      X += dt * (F @ c - out[:, None] * c)
      ci = min(int((t[i] - t[i0]) // w), n_coh - 1)
      X[geo.INJ, N + ci] += d_inj[i]
      I_c[ci] += d_inj[i] * geo.INJ.size
      cz = Z / mass[:, None]
      Z += dt * (F @ cz - out[:, None] * cz)
      Z[geo.INJ, np.arange(geo.INJ.size)] += d_inj[i]
      U -= dt * out * U / mass
      cv = V / mass[:, None]
      V += dt * (F @ cv - out[:, None] * cv)
      if d_er[i] > 0:
        ce = d_er[i] * c[geo.OUT]
        erupted += ce
        X[geo.OUT] -= ce
        erupted_visited += d_er[i] * cv[geo.OUT]
        V[geo.OUT] -= d_er[i] * cv[geo.OUT]
        U[geo.OUT] -= d_er[i] * U[geo.OUT] / mass[geo.OUT]
        Z[geo.OUT] -= d_er[i] * cz[geo.OUT]
        ages = (t[i + 1] - coh_mid) / SPY
        ok = (ages > 0) & (ages < AGE_EDGES[-1]) & (ce[N:] > 0)
        if ok.any():
          kb = np.searchsorted(AGE_EDGES, ages[ok], side="right") - 1
          np.add.at(age_hist, kb, ce[N:][ok])
          np.add.at(E_ca, (np.nonzero(ok)[0], kb), ce[N:][ok])
      if i >= i_ss:
        F_ss += F * dt; T_ss += dt
      scale = m[i + 1] / X.sum(axis=1)
      X *= scale[:, None]                                    # keep the saved chamber masses
      U *= scale
      Z *= scale[:, None]
      V *= scale[:, None]
      V[np.arange(N), np.arange(N)] = m[i + 1]               # everything in n has been in n
    if verbose:
      print(f"    t = {t[c1] / SPY:9,.0f} yr  ({time.time() - tic:5.0f} s)", flush=True)
  i_ss = min(i_ss, i1)
  span_ss = max(t[i1] - t[i_ss], 1.0)
  ss = dict(
    F=F_ss / max(T_ss, 1.0),
    M=m[i_ss:i1 + 1].mean(axis=0),
    erupt_rate=float((d["m_erupted_out"][i1] - d["m_erupted_out"][i_ss]) / span_ss),
    inject_rate=float((d["m_injected"][i1] - d["m_injected"][i_ss]) / span_ss),
    t0_yr=float(t[i_ss] / SPY))
  contents = np.concatenate([X[:, :N], X[:, N:].sum(axis=1, keepdims=True)], axis=1)
  return dict(erupted_by_origin=np.concatenate([erupted[:N], [erupted[N:].sum()]]), contents=contents,
              unmoved=U, erupted_visited=erupted_visited, injected_by_inlet=Z,
              age_hist=age_hist, age_edges=AGE_EDGES, cohort_years=cohort_years,
              erupted_cohort_age=E_ca, injected_cohort=I_c, cohort_start_yr=(t[i0] + np.arange(n_coh) * w) / SPY,
              t_start_yr=t[i0] / SPY, t_end_yr=t[i1] / SPY,
              erupted_total=float(d["m_erupted_out"][i1] - d["m_erupted_out"][i0]),
              injected_total=float(d["m_injected"][i1] - d["m_injected"][i0]),
              ss_F=ss["F"], ss_M=ss["M"], ss_erupt_rate=ss["erupt_rate"], ss_inject_rate=ss["inject_rate"],
              ss_t0_yr=ss["t0_yr"],
              mass_residual_rel=resid_num / max(resid_den, 1e-30), mass_residual_max_kg=resid_max,
              threshold=threshold, crit=crit, ramp=ramp)


def steady_ages(res, geo, t_max_yr=1e8, n_grid=600):
  """Transit-time distribution of erupted magma for the network held at its steady-window state:
  well-mixed chambers of the mean steady-window mass, the mean steady-window dike flows, eruption at
  the mean rate from the top chamber, and a unit pulse injected equally into the inlet chambers.
  Returns the age grid (yr), cumulative erupted fraction of the pulse, and summary statistics."""
  from scipy.linalg import expm
  N = geo.N
  F, M = res["ss_F"], res["ss_M"]
  A = np.zeros((N + 1, N + 1))                                 # last state: cumulative erupted
  A[:N, :N] = F / M[None, :]
  A[np.arange(N), np.arange(N)] = -(F.sum(axis=0) / M)
  k_er = res["ss_erupt_rate"] / M[geo.OUT]
  A[geo.OUT, geo.OUT] -= k_er
  A[N, geo.OUT] = k_er
  x = np.zeros(N + 1); x[geo.INJ] = 1.0 / geo.INJ.size
  tg = np.concatenate([[0.0], np.logspace(0, np.log10(t_max_yr), n_grid)])
  E = np.zeros(tg.size)
  for k in range(1, tg.size):
    x = expm(A * (tg[k] - tg[k - 1]) * SPY) @ x
    E[k] = x[N]
  E_inf = E[-1]
  if not E_inf > 0:
    return dict(t=tg, cdf=E, erupted_fraction=0.0, mean=np.nan, median=np.nan, p10=np.nan, p90=np.nan)
  cdf = E / E_inf
  q = lambda f: float(np.interp(f, cdf, tg))
  mean = float(np.trapezoid(1 - cdf, tg)) if hasattr(np, "trapezoid") else float(np.trapz(1 - cdf, tg))
  return dict(t=tg, cdf=cdf, erupted_fraction=float(E_inf), mean=mean, median=q(0.5), p10=q(0.1), p90=q(0.9))


def run_transit(res, from_years=None):
  """Distribution of the time injected magma spends in the network before it erupts, from the run.
  For each age bin only the injection cohorts that had been in the network for at least the bin's upper
  age by the end of the run are used, so the cut-off at the run length does not bias it:
      f_k = sum_c erupted(c, k) / sum_c injected(c)     over those cohorts
  f_k is the fraction of injected magma that erupts at an age in bin k (creep storage and slow,
  intermittent transport both lower it). Returns the bin edges, f (fraction per bin; NaN where no cohort
  qualifies) and the cumulative fraction erupted."""
  edges = res["age_edges"]
  E, I = res["erupted_cohort_age"], res["injected_cohort"]
  c0 = res["cohort_start_yr"]; w = float(res["cohort_years"])
  t_end = float(res["t_end_yr"])
  use = np.ones(c0.size, bool) if from_years is None else (c0 >= from_years)
  f = np.full(edges.size - 1, np.nan)
  for k in range(edges.size - 1):
    ok = use & (c0 + w + edges[k + 1] <= t_end) & (I > 0)
    if ok.any():
      f[k] = E[ok, k].sum() / I[ok].sum()
  return dict(edges=edges, f=f, cum=np.nancumsum(np.nan_to_num(f)))


def steady_occupancy(res, geo):
  """Where erupted magma spends its time, network held at its steady-window state (well-mixed chambers,
  mean dike flows, mean eruption rate, magma injected equally into the inlet chambers). Returns the
  expected time (yr) that a parcel which eventually erupts spends in each chamber; their sum is the
  mean transit time. Chambers without outflow are treated as traps (parcels there never erupt)."""
  N = geo.N
  F, M = res["ss_F"], res["ss_M"]
  R = (F / M[None, :]).T                                       # R[m, n]: rate from m to n (1/s)
  np.fill_diagonal(R, 0.0)
  k_er = res["ss_erupt_rate"] / M[geo.OUT]
  lam = R.sum(axis=1); lam[geo.OUT] += k_er
  T = np.where((lam > 0))[0]
  Ri = R[np.ix_(T, T)]
  L = np.diag(lam[T]) - Ri                                     # L h = k_er e_OUT ; L^T G = x0
  b = np.zeros(T.size); b[T == geo.OUT] = k_er
  h = np.linalg.solve(L, b)                                    # eventual eruption probability
  x0 = np.zeros(N); x0[geo.INJ] = 1.0 / geo.INJ.size
  G = np.linalg.solve(L.T, x0[T])                              # expected time in each chamber (s)
  P = float(x0[T] @ h)
  tau = np.zeros(N)
  if P > 0:
    tau[T] = G * h / P / SPY
  return dict(time_yr=tau, erupt_probability=P, mean_yr=float(tau.sum()))


def chamber_colors(N):
  import matplotlib
  return matplotlib.cm.Spectral(np.linspace(0, 1, N, endpoint=False))


INJECTED_COLOR = (0.82, 0.82, 0.82, 1.0)     # magma injected during the window


def plot_panel(ax, res, geo, title, show_injected=True, xmax=None, inset=True, pie_radius=1.5,
               bar_height=2.0, occ=None, inset_pos=None, depth_offset_km=0.0):
  """Bars: share of the time that erupted magma spends in the network that it spends in each chamber
  (steady state), i.e. which chambers the erupted magma samples, weighted by time. Chambers at the
  same depth are stacked. Inset: where the magma in each chamber started, at the end of the window."""
  N = geo.N
  colors = chamber_colors(N)
  occ = occ or steady_occupancy(res, geo)
  share = 100 * occ["time_yr"] / max(occ["time_yr"].sum(), 1e-30)
  zk = -geo.z / 1e3 + depth_offset_km       # depth below the surface (km), positive down
  left = np.zeros(N)
  for zz in np.unique(np.round(zk, 3)):     # chambers at the same depth are stacked
    idx = np.where(np.round(zk, 3) == zz)[0]
    idx = idx[np.argsort(-share[idx])]
    left[idx] = np.concatenate([[0], np.cumsum(share[idx])[:-1]])
  over = np.zeros(N, bool)                     # bars whose depth bands overlap another depth's bar
  for i_ in range(N):
    d_ = np.abs(zk - zk[i_])
    over[i_] = np.any((d_ > 1e-3) & (d_ < bar_height) & (share > 0)) and share[i_] > 0
  for i_ in range(N):
    ax.barh(zk[i_], share[i_], left=left[i_], height=bar_height, color=colors[i_],
            alpha=0.55 if over[i_] else 1.0, edgecolor=colors[i_] if over[i_] else "none",
            linewidth=0.8, zorder=3 if over[i_] else 2)
  ax.set_xlabel("Share of erupted magma's time in the network\nspent in each chamber (%, steady state)")
  ax.set_ylabel("Chamber depth (km)")
  ax.set_xlim(0, xmax or max(10, 1.1 * (share + left).max()))
  ax.set_ylim(42 + depth_offset_km, min(-2, depth_offset_km - 2))   # surface at the top
  if title:
    ax.set_title(title, fontsize=11)
  ins = None
  if inset:
    from matplotlib.patches import Wedge, Circle, Patch
    if inset_pos is None:                           # top of the inset at ~5 km depth on the bar axis
      y0, y1 = ax.get_ylim()
      top = (y0 - (5.0 + depth_offset_km)) / (y0 - y1)
      inset_pos = (0.14, top - 0.47, 0.84, 0.47)
    ins = ax.inset_axes(list(inset_pos))
    ins.set_xlim(-22, 22); ins.set_ylim(-43, 2)         # made isotropic by equalize_inset()
    ins.set_xticks([]); ins.set_yticks([])
    ins.set_title(f"Where the magma in each chamber came from (at {res['t_end_yr']:,.0f} yr)",
                  fontsize=8.5, pad=3)
    import matplotlib as mpl
    inlet_cols = [colors[j] for j in geo.INJ]
    hatch_kw = dict(hatch="////", edgecolor=(1, 1, 1, 0.9), lw=0)
    with mpl.rc_context({"hatch.linewidth": 0.6}):
      for n in range(N):
        pre = np.clip(res["contents"][n, :N].copy(), 0, None)
        inj = np.clip(res["injected_by_inlet"][n].copy(), 0, None) if show_injected else np.zeros(geo.INJ.size)
        total = pre.sum() + inj.sum()
        xc, zc = geo.x[n] / 1e3, geo.z[n] / 1e3
        ins.add_patch(Circle((xc, zc), pie_radius * 1.1, facecolor="k", edgecolor="none"))
        if total <= 0:
          continue
        a0 = 90.0                                        # injected sector first, from 12 o'clock
        a_inj = 360.0 * inj.sum() / total
        if inj.sum() > 0:
          if n in geo.INJ:                               # inlet chambers: injected magma uniformly grey
            ins.add_patch(Wedge((xc, zc), pie_radius, a0, a0 + a_inj, facecolor=INJECTED_COLOR, lw=0))
          else:                                          # elsewhere: by the inlet it entered, hatched
            e = a0 + 360.0 * np.concatenate([[0], np.cumsum(inj)]) / total
            for j in np.nonzero(inj)[0]:
              ins.add_patch(Wedge((xc, zc), pie_radius, e[j], e[j + 1], facecolor=inlet_cols[j], **hatch_kw))
          if a_inj < 359.9:
            ins.add_patch(Wedge((xc, zc), pie_radius, a0, a0 + a_inj, facecolor="none", edgecolor="k", lw=0.7))
        e = a0 + a_inj + 360.0 * np.concatenate([[0], np.cumsum(pre)]) / total
        for k in np.nonzero(pre)[0]:
          ins.add_patch(Wedge((xc, zc), pie_radius, e[k], e[k + 1], facecolor=colors[k], lw=0))
      if show_injected:
        hd = [Patch(facecolor=inlet_cols[2], label="injected (by inlet)", **hatch_kw),
              Patch(facecolor=INJECTED_COLOR, label="injected (in inlet)")]
        ins.legend(handles=hd, fontsize=6.5, loc="upper left", frameon=False, handlelength=1.4,
                   borderaxespad=0.2)
  return share, ins


def equalize_inset(ins, x=(-22, 22), z=(-43, 2)):
  """Expand the inset's limits so one km is the same length in x and z (round pies)."""
  ins.figure.canvas.draw()
  bb = ins.get_window_extent()
  s = max((x[1] - x[0]) / bb.width, (z[1] - z[0]) / bb.height)
  xc, zc = 0.5 * (x[0] + x[1]), 0.5 * (z[0] + z[1])
  ins.set_xlim(xc - 0.5 * s * bb.width, xc + 0.5 * s * bb.width)
  ins.set_ylim(zc - 0.5 * s * bb.height, zc + 0.5 * s * bb.height)


def plot_ages(ax, res, geo, from_years=None):
  """Top panel: time that the magma injected during the run had spent in the network when it erupted,
  as simulated: erupted mass per age bin (left axis) and the same as % of the mass injected during the
  run (right axis). Ages near the run length are under-represented, since only magma injected early in
  the run could reach them."""
  edges = res["age_edges"]
  h = np.array(res["age_hist"], float)
  inj = max(float(res["injected_total"]), 1e-30)
  ax.stairs(h, edges / 1e3, fill=True, color="0.45")
  ax.set_yscale("log")
  ax.set_xlim(0, (res["t_end_yr"] - res["t_start_yr"]) / 1e3)
  ax.set_xlabel("Time in the network before eruption (kyr)", fontsize=9)
  ax.set_ylabel(f"Erupted mass per {edges[1] - edges[0]:g}-yr bin (kg)", fontsize=9)
  ax.tick_params(labelsize=8)
  sec = ax.secondary_yaxis("right", functions=(lambda kg: 100 * kg / inj, lambda pc: pc * inj / 100))
  sec.tick_params(direction="in", labelsize=8, which="both", pad=-4)
  for lab in sec.get_yticklabels():
    lab.set_horizontalalignment("right")
  sec.set_ylabel("% of injected magma", fontsize=8, labelpad=-38)
  ax.text(0.03, 0.95, f"magma injected during the run that erupted: {100 * h.sum() / inj:.2g}%",
          transform=ax.transAxes, ha="left", va="top", fontsize=7.5)
  return dict(age_hist=h, edges=edges, injected=inj, sec=sec)


def make_figure(results, geo, show_injected=True, xmax=None, ages=True, age_from_years=None,
                depth_offset_km=0.0):
  """One column per run: age panel on top (optional), origin bars with composition inset below."""
  import matplotlib.pyplot as plt
  n = len(results)
  rows = 2 if ages else 1
  fig = plt.figure(figsize=(4.6 * n, 10.4 if ages else 8.2), dpi=150)
  gs = fig.add_gridspec(rows, n, height_ratios=[1, 3.3] if ages else [1], hspace=0.2, wspace=0.12,
                        left=0.07, right=0.98, bottom=0.07, top=0.95)
  insets, stats, ax0, age_axes = [], {}, None, []
  for k, (key, title, res) in enumerate(results):
    ax = fig.add_subplot(gs[rows - 1, k], sharey=ax0)
    ax0 = ax0 or ax
    if ages:
      axa = fig.add_subplot(gs[0, k])
      stats[key] = dict(transit=plot_ages(axa, res, geo, from_years=age_from_years))
      age_axes.append(axa)
      axa.set_title(title, fontsize=11)
      axa.text(-0.02, 1.02, f"({'abcdefgh'[k]})", transform=axa.transAxes, ha="right", va="bottom", fontsize=13)
      if k:
        axa.set_ylabel("")
    occ = steady_occupancy(res, geo)
    if key in stats:
      stats[key]["occupancy"] = occ
    else:
      stats[key] = dict(occupancy=occ)
    insets.append(plot_panel(ax, res, geo, "" if ages else title, show_injected=show_injected, xmax=xmax,
                             occ=occ, depth_offset_km=depth_offset_km)[1])
    if not ages:
      ax.text(-0.02, 1.01, f"({'abcdefgh'[k]})", transform=ax.transAxes, ha="right", va="bottom", fontsize=13)
    if k:
      ax.set_ylabel(""); ax.tick_params(labelleft=False)
  if age_axes:                                   # same scale in every column
    vals = np.concatenate([st["transit"]["age_hist"] for st in stats.values()])
    vals = vals[vals > 0]
    if vals.size:
      for a in age_axes:
        a.set_ylim(vals.min() / 2, vals.max() * 30)      # headroom for the label
  for ins in insets:
    if ins is not None:
      equalize_inset(ins)
  return fig, stats


def main():
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--base", default=".")
  p.add_argument("--coords", default=None, help="default <base>/graph_coordinates.npz")
  p.add_argument("--fig-dir", default=None, help="default <base>/figures/provenance")
  p.add_argument("--run", action="append", metavar="KEY=TITLE=DIR",
                 help="replace the default runs (DIR relative to <base>/runs or absolute)")
  p.add_argument("--t-start-years", type=float, default=0.0)
  p.add_argument("--t-end-years", type=float, default=None,
                 help="end of the tracking window (default end of run; the notebook used 15,850 yr)")
  p.add_argument("--hide-injected", action="store_true",
                 help="leave magma injected during the run out of the inset pies")
  p.add_argument("--recompute", action="store_true", help="ignore cached provenance_<key>.npz")
  p.add_argument("--xmax", type=float, default=None, help="bar axis limit (%%), same for all panels")
  p.add_argument("--cohort-years", type=float, default=250.0,
                 help="injected magma is tracked in cohorts of this length (age resolution, yr)")
  p.add_argument("--steady-from-years", type=float, default=None,
                 help="start of the steady window for the steady-state age model (default: second half)")
  p.add_argument("--no-ages", action="store_true", help="omit the age panels")
  p.add_argument("--age-from-years", type=float, default=None,
                 help="age panel: use only magma injected after this time (default: all of the run)")
  p.add_argument("--depth-offset-km", type=float, default=0.0,
                 help="add to the model depths on the bar axis (the model puts the top chamber at z = 0)")
  args = p.parse_args()

  base = os.path.abspath(args.base)
  fig_dir = args.fig_dir or os.path.join(base, "figures", "provenance")
  os.makedirs(fig_dir, exist_ok=True)
  geo = Geometry(args.coords or os.path.join(base, "graph_coordinates.npz"))
  runs = RUNS if not args.run else [(r.split("=", 1)[0], *r.split("=", 1)[1].rsplit("=", 1)) for r in args.run]

  results, summary = [], {}
  for key, title, folder in runs:
    path = folder if os.path.isabs(folder) else os.path.join(base, "runs", folder)
    cache = os.path.join(fig_dir, f"provenance_{key}.npz")
    tag = (CACHE_VERSION, args.t_start_years, -1.0 if args.t_end_years is None else args.t_end_years,
           args.cohort_years, -1.0 if args.steady_from_years is None else args.steady_from_years)
    res = None
    if os.path.exists(cache) and not args.recompute:
      with np.load(cache, allow_pickle=True) as f:
        if f["window"].shape == np.shape(tag) and np.allclose(f["window"], tag):
          res = {k: (f[k] if f[k].ndim else f[k].item()) for k in f.files if k != "window"}
          print(f"{key}: cached ({cache})")
    if res is None:
      try:
        d = load_run(path)
      except (FileNotFoundError, KeyError) as e:
        print(f"{key}: skipped ({e})")
        continue
      print(f"{key}: {path}\n  threshold {d['meta'].get('threshold', 'gradient')}, "
            f"{d['t_vec'].size} steps", flush=True)
      res = transport(d, geo, args.t_start_years, args.t_end_years, cohort_years=args.cohort_years,
                      steady_from_years=args.steady_from_years)
      np.savez(cache, window=np.array(tag), **res)
    er = res["erupted_by_origin"]
    N = geo.N
    pre = er[:N]
    top = float(100 * pre[geo.OUT] / pre.sum()) if pre.sum() > 0 else float("nan")
    print(f"  window {res['t_start_yr']:,.0f}-{res['t_end_yr']:,.0f} yr: erupted {res['erupted_total']:.3e} kg, "
          f"{100 * er[N] / max(er.sum(), 1e-30):.1f}% of it injected after the start of the window; of the "
          f"rest {top:.1f}% was in the top chamber at the start; mass-balance residual "
          f"{100 * res['mass_residual_rel']:.2f}% (max {res['mass_residual_max_kg']:.2e} kg/step)")
    summary[key] = dict(title=title, folder=folder, t_start_yr=float(res["t_start_yr"]),
                        t_end_yr=float(res["t_end_yr"]), erupted_kg=float(res["erupted_total"]),
                        injected_kg=float(res["injected_total"]),
                        erupted_injected_fraction=float(er[N] / max(er.sum(), 1e-30)),
                        erupted_preexisting_pct_by_chamber=[float(x) for x in 100 * pre / max(pre.sum(), 1e-30)],
                        erupted_passed_through_pct_by_chamber=[float(x) for x in
                                                               100 * res["erupted_visited"] / max(res["erupted_total"], 1e-30)],
                        never_moved_fraction_by_chamber=[float(x) for x in res["unmoved"] / res["contents"].sum(axis=1)],
                        chamber_z_km=[float(z) for z in geo.z / 1e3],
                        mass_residual_rel=float(res["mass_residual_rel"]))
    results.append((key, title, res))
  if not results:
    raise SystemExit("no runs found")

  fig, stats = make_figure(results, geo, show_injected=not args.hide_injected, xmax=args.xmax, ages=not args.no_ages,
                           age_from_years=args.age_from_years, depth_offset_km=args.depth_offset_km)
  for key, st in stats.items():
    occ = st.get("occupancy")
    res = dict((k, r) for k, _, r in results)[key]
    if occ is not None:
      summary[key].update(steady_time_share_pct_by_chamber=[float(x) for x in 100 * occ["time_yr"] / occ["time_yr"].sum()],
                          steady_time_yr_by_chamber=[float(x) for x in occ["time_yr"]],
                          steady_mean_transit_yr=occ["mean_yr"],
                          steady_erupt_probability=occ["erupt_probability"])
      top3 = np.argsort(-occ["time_yr"])[:3]
      print(f"{key:14s} steady state: mean time in network {occ['mean_yr']:,.0f} yr; most time in chambers "
            + ", ".join(f"{n} ({-geo.z[n] / 1e3:.0f} km, {100 * occ['time_yr'][n] / occ['time_yr'].sum():.0f}%)"
                        for n in top3))
    rt = st.get("transit")
    if rt is not None:
      summary[key].update(age_bin_edges_yr=[float(x) for x in rt["edges"]],
                          erupted_kg_per_age_bin=[float(x) for x in rt["age_hist"]],
                          injected_kg=float(rt["injected"]),
                          injected_erupted_pct=float(100 * rt["age_hist"].sum() / rt["injected"]),
                          injected_share_of_erupted=float(res["age_hist"].sum() / max(res["erupted_total"], 1e-30)))
      print(f"{key:14s} in run: {100 * rt['age_hist'].sum() / rt['injected']:.3g}% of the magma injected during "
            f"the run erupted")
  for ext in ("png", "pdf"):
    fig.savefig(os.path.join(fig_dir, f"fig_provenance.{ext}"), dpi=200)
  json.dump(summary, open(os.path.join(fig_dir, "provenance.json"), "w"), indent=2)
  print(f"written to {fig_dir}: fig_provenance.png/.pdf, provenance.json, provenance_<run>.npz")


if __name__ == "__main__":
  main()
