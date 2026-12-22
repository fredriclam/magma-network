#!/usr/bin/env python3
"""
Production run of the 32-chamber magma network (segmented, resolved timestep), batch version.

Runs the network simulation in restartable segments, keeps per-step reduced data, computes
eruption statistics and effective conductance, and saves data and figures:

  {prefix}_segXXX.npz      per-segment data + restart state (resume after interruption)
  {prefix}_reduced.npz     per-step chamber masses/pressures, erupted mass, conductance
  {prefix}_eruptions.npz   eruption events and statistics
  {prefix}_meta.json       run configuration, timings, statistics
  {prefix}_state.npz       (optional) full model state every --save-state-every steps
  data_synthesis_{case}_{tag}.npz   reduced output for the elastic/viscoelastic synthesis figure
  fig_network_{case}_{tag}.png/.pdf/.eps, *_eruption_stats.png, *_td_profile.png

Examples
  python network_run.py --case elastic --outdir runs/elastic_dt0.066          # production default
  python network_run.py --case viscoelastic --outdir runs/viscoelastic_dt0.066
  python network_run.py --case viscoelastic --dt-years 0.132 --outdir runs/v132  # coarser comparison
  python network_run.py --case elastic --quick --outdir runs/test      # few-minute check
  python network_run.py --case elastic --plot-only --outdir runs/elastic   # redo figures

Requires cnetwork.py (repo) and graph_coordinates.npz.
"""
import os, sys, glob, json, time, argparse, functools, subprocess
import matplotlib
matplotlib.use("Agg")

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--case", choices=["viscoelastic", "elastic"], required=True,
                    help="crust: viscoelastic (depth-dependent Maxwell time) or elastic")
parser.add_argument("--name", default=None,
                    help="run label used in output names (default: --case), e.g. lognormal, pressure")
parser.add_argument("--threshold", choices=["gradient", "absdiff"], default="gradient",
                    help="dike opening criterion: pressure gradient (Pa/m) or pressure difference (Pa)")
parser.add_argument("--dpdx-crit", type=float, default=None,
                    help="opening threshold: Pa/m for gradient (default 5e2), Pa for absdiff (default 5e6)")
parser.add_argument("--dpdx-threshold-scale", type=float, default=0.0,
                    help="width of the smooth dike-opening ramp below the threshold (same units as "
                         "--dpdx-crit). 0 = sharp. Dikes are closed below crit-scale, partially open in "
                         "[crit-scale, crit), fully open above. 5 (Pa/m, 1%% of 5e2) removes the "
                         "step-locked dike pulsing")
parser.add_argument("--restart-from", default=None,
                    help="start from a saved state: a *_segXXX.npz file, or a run directory (the segment "
                         "ending closest to --restart-years is used)")
parser.add_argument("--restart-years", type=float, default=25000,
                    help="with a run directory for --restart-from: target restart time (yr)")
parser.add_argument("--span-years", type=float, default=None,
                    help="with --restart-from: simulated duration after the restart (yr); "
                         "default runs to --t-final")
parser.add_argument("--td-min", type=float, default=1e11,
                    help="viscoelastic case: shear Maxwell time of the lower crust (s)")
parser.add_argument("--td-max", type=float, default=1e15,
                    help="shear Maxwell time of the upper (effectively elastic) crust (s)")
parser.add_argument("--td-cutoff-km", type=float, default=-20.0,
                    help="viscoelastic case: depth (km, negative) of the lower/upper crust transition")
parser.add_argument("--td-width-km", type=float, default=1.0, help="width of the transition (km)")
parser.add_argument("--recharge", choices=["constant", "lognormal"], default="constant",
                    help="melt recharge history of the injection layer")
parser.add_argument("--lognormal-median", type=float, default=2e11,
                    help="lognormal recharge: median time exp(mu) (s)")
parser.add_argument("--lognormal-sigma", type=float, default=1.0, help="lognormal recharge: sigma")
parser.add_argument("--lognormal-tnorm", type=float, default=1.5e12,
                    help="lognormal recharge: mean rate over [0, tnorm] equals the constant rate (s)")
parser.add_argument("--t-final", type=float, default=1e12, help="simulated time (s)")
parser.add_argument("--dt-years", type=float, default=0.066,
                    help="timestep (yr); default 0.066 (half of the converged-elastic 0.132)")
parser.add_argument("--seg-steps", type=int, default=20000, help="steps per segment (memory ~ 30 kB/step)")
parser.add_argument("--nr", type=int, default=40, help="radial points per chamber shell")
parser.add_argument("--outdir", default=".", help="output directory (created if needed)")
parser.add_argument("--repo", default=os.path.dirname(os.path.abspath(__file__)),
                    help="directory containing cnetwork.py")
parser.add_argument("--coords", default=None,
                    help="graph_coordinates.npz (default: <repo>/graph_coordinates.npz)")
parser.add_argument("--quick", action="store_true", help="short coarse test run (t_final=1e11 s, dt=1.06 yr)")
parser.add_argument("--no-resume", action="store_true", help="ignore finished segments on disk")
parser.add_argument("--plot-only", action="store_true", help="skip simulation; use existing _reduced.npz")
parser.add_argument("--no-figures", action="store_true")
parser.add_argument("--no-synthesis", action="store_true")
parser.add_argument("--save-state-every", type=int, default=0,
                    help="also save the full model state every N steps (0 = only segment ends)")
parser.add_argument("--conductance-rule", "--inj-rule", dest="inj_rule", default="independent",
                    choices=["combined", "independent", "connected", "node0", "single0"],
                    help="multi-inlet effective conductance: independent (mean of inlet-to-outlet "
                         "conductances; default), combined (1/n flux at every inlet, zero if "
                         "any inlet is disconnected), connected (1/k over connected inlets), node0 (legacy), single0 (chamber 0 only, as older runs)")
parser.add_argument("--bin-years", type=float, default=1.0,
                    help="block length (yr) for saved block-averaged dike conductances; the analysis "
                         "script builds graph-averaged conductance for any window that is a multiple")
parser.add_argument("--spinup-years", type=float, default=None, help="default 5000 (2000 with --quick)")
parser.add_argument("--event-gap-years", type=float, default=1.0)
args = parser.parse_args()

print = functools.partial(print, flush=True)
sys.path.insert(0, os.path.abspath(args.repo))
coords_path = os.path.abspath(args.coords or os.path.join(args.repo, "graph_coordinates.npz"))
if args.restart_from:
  args.restart_from = os.path.abspath(args.restart_from)
os.makedirs(args.outdir, exist_ok=True)
os.chdir(args.outdir)
wall_start = time.time()

import numpy as np
import scipy
import scipy.sparse
import scipy.sparse.csgraph
import scipy.spatial
import scipy.special
import matplotlib.pyplot as plt
import networkx as nx
try:
  import cnetwork
except ModuleNotFoundError:
  _repo = os.path.abspath(args.repo)
  _py = sorted(p for p in os.listdir(_repo) if p.endswith(".py")) if os.path.isdir(_repo) else []
  sys.exit(f"ERROR: cnetwork.py not found in --repo {_repo}\n"
           f"  .py files there: {_py}\n"
           f"  Put cnetwork.py next to network_run.py, or pass --repo <dir> (REPO=<dir> for sbatch).")

# ---------------- configuration ----------------
CASE = args.case
RUN_NAME = args.name or CASE
DPDX_CRIT = args.dpdx_crit if args.dpdx_crit is not None else (5e2 if args.threshold == "gradient" else 5e6)
QUICK_TEST = args.quick
RESUME = not args.no_resume
SAVE_SYNTHESIS = not args.no_synthesis
INJ_RULE = args.inj_rule
seconds_per_year = 365 * 24 * 3600
if QUICK_TEST:
  t_final, DT_YEARS, SEG_STEPS = 1e11, 1.06, 1000
else:
  t_final, DT_YEARS, SEG_STEPS = args.t_final, args.dt_years, args.seg_steps
# ---- optional restart from a saved state ----
T_START, Q_START, RESTART_FILE = 0.0, None, None
if args.restart_from:
  _src = os.path.abspath(args.restart_from)
  if os.path.isdir(_src):
    _cands = []
    for _fn in sorted(glob.glob(os.path.join(_src, "*_seg[0-9][0-9][0-9].npz"))):
      with np.load(_fn) as _f:
        _cands.append((abs(float(_f["t"][-1]) / seconds_per_year - args.restart_years), _fn))
    if not _cands:
      sys.exit(f"--restart-from: no segment files in {_src}")
    RESTART_FILE = min(_cands)[1]
  else:
    RESTART_FILE = _src
  with np.load(RESTART_FILE) as _f:
    T_START = float(_f["t"][-1])
    Q_START = np.array(_f["q_end"]).reshape(-1, 1)
    _dt_src = float(_f["t"][-1] - _f["t"][-2])
  # use exact integer fractions of the source run's timestep (dt_src / k), so a restart at the
  # source dt reproduces the source run and refinements are exact halvings etc.
  _k = max(1, int(round(_dt_src / (DT_YEARS * seconds_per_year))))
  _dt_use = _dt_src / _k
  _span = (args.span_years * seconds_per_year) if args.span_years is not None else (t_final - T_START)
  N_T = int(round(_span / _dt_use)) + 1
  t_final = T_START + (N_T - 1) * _dt_use
  DT_YEARS = _dt_use / seconds_per_year
  print(f"restart from {RESTART_FILE} at t = {T_START/seconds_per_year:,.1f} yr; "
        f"dt = source dt / {_k} = {DT_YEARS:.5f} yr")
else:
  N_T = int(round(t_final / (DT_YEARS * seconds_per_year))) + 1
_ = None
tag = (f"dt{DT_YEARS:.4g}yr_tf{t_final:.0e}" if RESTART_FILE else f"dt{DT_YEARS:g}yr_tf{t_final:.0e}") \
      + ("_quick" if QUICK_TEST else "") + (f"_rs{T_START/seconds_per_year:.0f}" if RESTART_FILE else "")
DATA_PREFIX = f"data_seg_{RUN_NAME}_{tag}"
FIG_NAME = f"fig_network_{RUN_NAME}_{tag}"
EVENT_GAP_YEARS = args.event_gap_years
SPINUP_YEARS = args.spinup_years if args.spinup_years is not None else (
  T_START / seconds_per_year + 300 if RESTART_FILE else (2000 if QUICK_TEST else 5000))
WINDOWS = (1, 10, 100)
print(f"[{RUN_NAME}: {CASE} crust (lower-crust t_d {args.td_min:.0e} s below {args.td_cutoff_km:g} km), "
      f"{args.threshold} threshold {DPDX_CRIT:g} (ramp {args.dpdx_threshold_scale:g}), {args.recharge} recharge] N_T = {N_T} steps, dt = {(t_final-T_START)/(N_T-1)/seconds_per_year:.4f} yr, "
      f"{-(-(N_T-1)//SEG_STEPS)} segments of <= {SEG_STEPS} steps, output in {os.getcwd()}")

# ---------------- model setup ----------------
x_scale = 40e3
z_scale = 40e3
mass_in_rate = 10.0   # kg/s, divided equally among all chambers; only the deepest layer is fed

# Chamber geometry (not in the repo; keep graph_coordinates.npz next to this notebook)
loaded = np.load(coords_path)
N_chamber = len(loaded["x_coords"])

crust_props = cnetwork.default_props(
  t_b_default = 1e17,         # Maxwell time, isotropic strain (s)
  t_d_default = 5e12,         # Maxwell time, deviatoric strain (s); overwritten per node below
  K_crust_default = 10e9,     # crust bulk modulus (Pa)
  G_crust_default = 10e9,     # crust shear modulus (Pa)
  K_f_default = 10e9,         # magma bulk modulus (Pa)
  r_hydr_default = 5,         # hydraulic radius of dikes (m)
  mu_default = 1e6,           # magma viscosity in dikes (Pa s)
)

other_props = dict(
  R_min = 500, R_max = 500,   # chamber radius range (m); equal -> no randomness
  N_chamber = N_chamber,
  x_scale = x_scale,
  z_scale = z_scale,
  mass_in_rate = mass_in_rate,
  p_erupt = 5e6,              # eruption overpressure at the top chamber (Pa)
  dpdx_crit = DPDX_CRIT,      # dike opening threshold: Pa/m ("gradient") or Pa ("absdiff")
  dpdx_threshold_scale = args.dpdx_threshold_scale,   # smooth-opening ramp width (0 = sharp)
  mu_erupt = 1e5,             # magma viscosity in the eruptive conduit (Pa s)
  r_conduit_erupt = 50,       # eruptive conduit radius (m)
  rhoref = 2500,              # reference magma density (kg/m^3)
)

numerics = cnetwork.default_numerics()
numerics["Nr"] = args.nr
# Chambers
np.random.seed(0)
x_nodes = loaded["x_coords"]
y_nodes = 0.0 * x_nodes
z_nodes = loaded["z_coords"] - z_scale
V_min = (4/3) * np.pi * other_props["R_min"]**3
V_max = (4/3) * np.pi * other_props["R_max"]**3
V_nodes = V_min + (V_max - V_min) * np.random.rand(N_chamber)

list_nodes = [cnetwork.MagmaChamber(x=x, y=y, z=z, p_setting=None,
                                    vref=1.0/other_props["rhoref"],
                                    T_setting=1000+273.15, V_setting=V)
              for (x, y, z, V) in zip(x_nodes, y_nodes, z_nodes, V_nodes)]

# Crustal Maxwell time: sigmoid from 1e11 s (deep) to 1e15 s (shallow) around z = -20 km
def t_d_curve(z, z_center=args.td_cutoff_km * 1e3, z_width=args.td_width_km * 1e3,
              a_min=args.td_min, a_max=args.td_max):
  return a_min + 0.5 * (a_max - a_min) * (1 + np.tanh(0.5 * (z - z_center) / z_width))

for node in list_nodes:
  node.t_d = t_d_curve(node.z) if CASE == "viscoelastic" else t_d_curve(0.0)
  node.t_b = 1e16

fig, ax = plt.subplots(figsize=(3, 3))
ax.semilogx([node.t_d for node in list_nodes], z_nodes / 1e3, "k.")
ax.set_xlabel("$t_d$ (s)"); ax.set_ylabel("$z$ (km)"); ax.set_title(CASE, fontsize=10)
plt.savefig(f"{FIG_NAME}_td_profile.png", dpi=150, bbox_inches="tight")
plt.close(fig)
global_sys = cnetwork.GlobalSystemThreshold(list_nodes, **crust_props, **numerics,
  dpdx_crit=other_props["dpdx_crit"], threshold=args.threshold,
  dpdx_threshold_scale=other_props["dpdx_threshold_scale"],
  max_edge_dist=np.inf)

t_vec = np.linspace(T_START, t_final, N_T)
dt = t_vec[1] - t_vec[0]

f_erupt = global_sys.create_eruptible_layer(
  z_min=-z_scale*0.001, z_max=0.0,
  p_erupt_min=other_props["p_erupt"], p_erupt_max=other_props["p_erupt"],
  mu_erupt=other_props["mu_erupt"], r_conduit=other_props["r_conduit_erupt"])

injection_z_max = -z_scale + 0.001
MDOT_NODE = other_props["mass_in_rate"] / N_chamber          # constant rate per injection chamber


def recharge_factor(t):
  """Recharge history multiplying MDOT_NODE: 1 (constant) or a truncated-lognormal pulse whose
  mean over [0, tnorm] is 1. Defaults (median 2e11 s, tnorm 1.5e12 s) are the original lognormal
  run (median 4e11 s, tnorm 3e12 s, run to 2e12 s) compressed in time by 2: same shape and peak
  rate, ending at 1e12 s."""
  t = np.asarray(t, dtype=float)
  if args.recharge == "constant":
    return np.ones_like(t)
  mu, sig, tn = np.log(args.lognormal_median), args.lognormal_sigma, args.lognormal_tnorm
  out = np.zeros_like(t)
  pos = t > 0
  out[pos] = np.exp(-0.5 * ((np.log(t[pos]) - mu) / sig)**2) / (t[pos] * sig * np.sqrt(2 * np.pi))
  cdf_end = 0.5 * (1 + scipy.special.erf((np.log(tn) - mu) / (np.sqrt(2) * sig)))
  return out * tn / cdf_end


if args.recharge == "constant":
  f_inj = global_sys.create_mass_injection_layer(
    fn_z=None, mdot_inj=MDOT_NODE, z_max=injection_z_max)
else:
  f_inj = global_sys.create_mass_injection_layer(
    fn_z=lambda t, q, z: MDOT_NODE * float(recharge_factor(t)) * float(z <= injection_z_max),
    mdot_inj=None, z_max=None)

INJ_NODES = np.where(z_nodes <= injection_z_max)[0]     # fed chambers (deepest layer)
OUT_NODE = global_sys.num_blocks - 1                    # eruptible chamber
print(f"{len(INJ_NODES)} injection chambers {INJ_NODES.tolist()}, outlet chamber {OUT_NODE}, dt = {dt/seconds_per_year:.2f} yr")
# ---------------- effective conductance ----------------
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


# ---------------- simulation (segmented) or load ----------------
if not args.plot_only:
  n_nodes = global_sys.num_blocks
  W_MAX = max(WINDOWS)
  seg_bounds = list(range(0, N_T - 1, SEG_STEPS)) + [N_T - 1]
  n_seg = len(seg_bounds) - 1

  def seg_file(s):
    return f"{DATA_PREFIX}_seg{s:03d}.npz"

  # physical/numerical settings that must match for a saved segment to be reused on resume
  RUN_FINGERPRINT = json.dumps(dict(
    case=CASE, td_min=args.td_min, td_max=args.td_max, td_cutoff_km=args.td_cutoff_km,
    td_width_km=args.td_width_km, threshold=args.threshold, dpdx_crit=DPDX_CRIT,
    dpdx_threshold_scale=args.dpdx_threshold_scale, recharge=args.recharge,
    lognormal=[args.lognormal_median, args.lognormal_sigma, args.lognormal_tnorm],
    nr=args.nr, dt=float(dt), t_final=float(t_final), seg_steps=SEG_STEPS), sort_keys=True)

  q_state = global_sys.q0.copy() if Q_START is None else Q_START.copy()
  BIN_STEPS = max(1, int(round(args.bin_years * seconds_per_year / dt)))   # steps per conductance block
  IU = np.triu_indices(n_nodes, 1)                                        # edge list (upper triangle)
  Y_tail = np.zeros((0, n_nodes, n_nodes))      # last W_MAX-1 symmetric conductance matrices
  for s in range(n_seg):
    i0, i1 = seg_bounds[s], seg_bounds[s + 1]
    if RESUME and os.path.exists(seg_file(s)):
      with np.load(seg_file(s)) as f:
        saved = str(f["fingerprint"]) if "fingerprint" in f.files else None
        if saved != RUN_FINGERPRINT:
          sys.exit(f"ERROR: {seg_file(s)} in {os.getcwd()} was made with different settings than this "
                   f"run, so it cannot be resumed.\n  saved:   {saved}\n  current: {RUN_FINGERPRINT}\n"
                   f"Move or delete the old segment files (or use a new --outdir / --name), or pass "
                   f"--no-resume to recompute all segments.")
        q_state = f["q_end"].reshape(-1, 1)
        Y_tail = f["Y_tail"]
      print(f"segment {s+1}/{n_seg}: loaded")
      continue
    seg_wall0 = time.time()
    t_seg = t_vec[i0:i1 + 1]
    q_out, me_seg = global_sys.simulation(q_state, t_seg, f_inj, f_erupt)
    m_seg, p_seg, _ = global_sys.compute_m_p_u(q_out)
    rows = slice(0 if s == 0 else 1, None)        # first row repeats the previous segment's last
    # per-step conductance matrices and accumulated statistics
    q_new = q_out[rows]
    Y_new = np.zeros((q_new.shape[0], n_nodes, n_nodes))
    Y_sum = np.zeros((n_nodes, n_nodes)); Y_max_seg = np.zeros((n_nodes, n_nodes))
    traffic = np.zeros(n_nodes)
    for k in range(q_new.shape[0]):
      Y = global_sys.mass_rates(q_new[k], return_format="Y")
      Y_new[k] = np.maximum(Y, Y.T)
      Y_sum += Y
      Y_max_seg = np.maximum(Y_max_seg, Y)
      M = scipy.sparse.coo_matrix(global_sys.mass_rates(q_new[k]))
      traffic += np.array(np.abs(M).sum(axis=0) + np.abs(M).sum(axis=1).T).squeeze()
    # effective conductance for windows ending in this segment (indexed by window start)
    Y_buf = np.concatenate([Y_tail, Y_new], axis=0)
    first_new = i0 + (0 if s == 0 else 1)          # global index of Y_new[0]
    buf_start = first_new - Y_tail.shape[0]        # global index of Y_buf[0]
    # block-averaged dike conductances (sums and step counts per block touched by this segment)
    b_glob = np.arange(first_new, i1 + 1) // BIN_STEPS
    b_idx, b_loc = np.unique(b_glob, return_inverse=True)
    b_sum = np.zeros((b_idx.size, IU[0].size))
    np.add.at(b_sum, b_loc, Y_new[:, IU[0], IU[1]])
    b_cnt = np.bincount(b_loc, minlength=b_idx.size)
    cond = {}
    for n in WINDOWS:
      starts = np.arange(max(buf_start, first_new - n + 1), i1 - n + 2)
      starts = starts[starts >= 0]
      vals = np.array([effective_conductance(Y_buf[j - buf_start:j - buf_start + n].sum(axis=0) / n)
                       for j in starts])
      cond[f"cond_start_{n}"], cond[f"cond_{n}"] = starts, vals
    cond.update(bin_idx=b_idx, bin_sum=b_sum, bin_cnt=b_cnt)
    Y_tail = Y_buf[-(W_MAX - 1):] if W_MAX > 1 else np.zeros((0, n_nodes, n_nodes))
    q_state = np.array(q_out[-1]).reshape(-1, 1)
    if args.save_state_every > 0:
      gidx = np.arange(i0 if s == 0 else i0 + 1, i1 + 1)
      keep = gidx % args.save_state_every == 0
      state_extra = dict(state_idx=gidx[keep], state_q=np.asarray(q_new)[keep])
    else:
      state_extra = {}
    np.savez(seg_file(s), i0=i0, i1=i1, t=t_seg[rows], m=m_seg[rows], p=p_seg[rows],
             me=me_seg[rows], Y_sum=Y_sum, Y_max=Y_max_seg, traffic=traffic,
             q_end=q_state, Y_tail=Y_tail, wall_s=time.time() - seg_wall0,
             fingerprint=RUN_FINGERPRINT, **cond, **state_extra)
    del q_out, Y_new, Y_buf
    print(f"segment {s+1}/{n_seg}: steps {i0}-{i1}, t = {t_seg[-1]/seconds_per_year:,.0f} yr, "
          f"erupted in segment {me_seg[-1]:.3e} kg", flush=True)
  # Assemble the reduced run
  m_hist = np.zeros((N_T, n_nodes)); p_hist = np.zeros((N_T, n_nodes))
  m_erupted_out = np.zeros(N_T)
  Y_mean = np.zeros((n_nodes, n_nodes)); Y_max = np.zeros((n_nodes, n_nodes))
  total_traffic = np.zeros(n_nodes)
  cond_all = {n: np.zeros(N_T - n + 1) for n in WINDOWS}
  offset = 0.0
  sim_wall_s = 0.0
  n_bins = (N_T - 1) // BIN_STEPS + 1
  Ybin_sum = np.zeros((n_bins, IU[0].size)); Ybin_cnt = np.zeros(n_bins, dtype=np.int64)
  for s in range(n_seg):
    with np.load(seg_file(s)) as f:
      i0, i1 = int(f["i0"]), int(f["i1"])
      r = slice(i0 if s == 0 else i0 + 1, i1 + 1)
      m_hist[r] = f["m"]; p_hist[r] = f["p"]
      m_erupted_out[r] = offset + f["me"]
      offset = m_erupted_out[i1]
      Y_mean += f["Y_sum"]; Y_max = np.maximum(Y_max, f["Y_max"])
      total_traffic += f["traffic"]
      sim_wall_s += float(f["wall_s"]) if "wall_s" in f else 0.0
      if "bin_idx" in f:
        Ybin_sum[f["bin_idx"]] += f["bin_sum"]; Ybin_cnt[f["bin_idx"]] += f["bin_cnt"]
      for n in WINDOWS:
        cond_all[n][f[f"cond_start_{n}"]] = f[f"cond_{n}"]
  Y_mean /= N_T
  connectivity_output = []
  for n in WINDOWS:
    t_center = t_vec if n == 1 else 0.5 * (t_vec[:-n+1] + t_vec[n-1:])
    connectivity_output.append((n, n * dt, t_center, cond_all[n]))
  n, dt_window, t_avg_range, effective_cond = connectivity_output[0]
  if args.save_state_every > 0:
    st_idx, st_q = [], []
    for s in range(n_seg):
      with np.load(seg_file(s)) as f:
        if "state_idx" in f:
          st_idx.append(f["state_idx"]); st_q.append(f["state_q"])
    if st_idx:
      np.savez_compressed(f"{DATA_PREFIX}_state.npz", t=t_vec[np.concatenate(st_idx)],
                          idx=np.concatenate(st_idx), q=np.concatenate(st_q))
  np.savez_compressed(f"{DATA_PREFIX}_reduced.npz", t_vec=t_vec, m_hist=m_hist, p_hist=p_hist,
    m_erupted_out=m_erupted_out, bin_steps=BIN_STEPS, Ybin_cnt=Ybin_cnt, Ybin_mean=(Ybin_sum / np.maximum(Ybin_cnt, 1)[:, None]).astype(np.float32), Y_mean=Y_mean, Y_max=Y_max, total_traffic=total_traffic,
    **{f"cond_{n}": cond_all[n] for n in WINDOWS})
  print(f"{N_T} steps to {t_vec[-1]/seconds_per_year:,.0f} yr; erupted {m_erupted_out[-1]:.3e} kg")
else:

  reduced_file = f"{DATA_PREFIX}_reduced.npz"
  if not os.path.exists(reduced_file):
    sys.exit(f"--plot-only: {reduced_file} not found in {os.getcwd()}")
  with np.load(reduced_file) as f:
    t_vec = f["t_vec"]; m_hist = f["m_hist"]; p_hist = f["p_hist"]; m_erupted_out = f["m_erupted_out"]
    Y_mean = f["Y_mean"]; Y_max = f["Y_max"]; total_traffic = f["total_traffic"]
    cond_all = {n: f[f"cond_{n}"] for n in WINDOWS}
    sim_wall_s = float(f["sim_wall_s"]) if "sim_wall_s" in f else float("nan")
  dt = t_vec[1] - t_vec[0]
  connectivity_output = []
  for n in WINDOWS:
    t_center = t_vec if n == 1 else 0.5 * (t_vec[:-n+1] + t_vec[n-1:])
    connectivity_output.append((n, n * dt, t_center, cond_all[n]))
  n, dt_window, t_avg_range, effective_cond = connectivity_output[0]
  print(f"loaded {reduced_file}")

# ---------------- derived fields ----------------
# Mass transported upward across each depth level (cumulative), without numerical drift
z_samples = 400
z_sample_mesh = np.linspace(z_nodes.min(), z_nodes.max(), z_samples)
known_mass_in_rate = other_props["mass_in_rate"] / N_chamber * len(INJ_NODES)   # constant-recharge rate
inj_rate_total = MDOT_NODE * len(INJ_NODES) * recharge_factor(t_vec)               # kg/s, all fed chambers
m_injected = np.concatenate([[0.0], np.cumsum(0.5 * (inj_rate_total[1:] + inj_rate_total[:-1]) * np.diff(t_vec))])
above = (z_sample_mesh[:, np.newaxis] > z_nodes).astype(float)        # (z_samples, N)
dm = np.diff(m_hist, axis=0)                                           # (T-1, N)
m_cdfs = np.cumsum(np.diff(m_injected)[:, np.newaxis] - dm @ above.T, axis=0)

# Storage and eruption totals
delta_m = m_hist.sum(axis=1) - m_hist.sum(axis=1)[0]

# Reference single-edge conductance (normalizes the effective conductance)
dist_table = scipy.spatial.distance.cdist(np.stack((x_nodes, y_nodes, z_nodes), axis=1),
                                          np.stack((x_nodes, y_nodes, z_nodes), axis=1))
Y_ref = np.max(Y_max * dist_table) / z_scale

# Graph for plotting: time-averaged, symmetrized conductance; edge alpha ~ log weight
pos = {i: (node.x / 1e3, node.z / 1e3) for i, node in enumerate(global_sys.nodes)}
Y_select = 0.5 * (Y_mean + Y_mean.T)
G = nx.Graph(Y_select)
edge_intensity = np.array([d["weight"] for _, _, d in G.edges(data=True)])
log_intensity = np.log10(edge_intensity)
edge_colors = np.zeros((edge_intensity.size, 4))
edge_colors[:, 3] = (log_intensity - log_intensity.min()) / (log_intensity.max() - log_intensity.min())

depth_colors = matplotlib.cm.plasma((z_nodes - z_nodes.min()) / (z_nodes.max() - z_nodes.min()))

# Eruption times (steps with positive erupted mass)
m_erupt_indices = np.where(np.diff(m_erupted_out) > 0)[0] + 1
print(f"{m_erupt_indices.size} eruption steps; Y_ref = {Y_ref:.3e}")
# store the injected-mass history with the reduced output (used by the analysis scripts)
with np.load(f"{DATA_PREFIX}_reduced.npz") as _f:
  _red = {k: _f[k] for k in _f.files}
if "m_injected" not in _red or "p_ref0" not in _red:
  _red.update(m_injected=m_injected, inj_rate_total=inj_rate_total,
              p_ref0=np.asarray(global_sys.pressure(global_sys.q0)).ravel())
  np.savez_compressed(f"{DATA_PREFIX}_reduced.npz", **_red)
del _red
# ---------------- eruption statistics ----------------
dme = np.diff(m_erupted_out)
erupt_steps = np.where(dme > 0)[0] + 1
if erupt_steps.size:
  gap = max(EVENT_GAP_YEARS * seconds_per_year, 3 * dt)   # always group pulses 1-2 steps apart
  groups = np.split(erupt_steps, np.where(np.diff(t_vec[erupt_steps]) > gap)[0] + 1)
else:
  groups = []
ev_t = np.array([t_vec[g[0]] for g in groups]) / seconds_per_year          # event onset (yr)
ev_mass = np.array([dme[g - 1].sum() for g in groups])                     # kg
ev_pulses = np.array([len(g) for g in groups])
ev_iet = np.diff(ev_t)                                                     # yr, before each event
sel = ev_t > SPINUP_YEARS
sel_iet = sel[1:] & sel[:-1] if ev_t.size > 1 else np.zeros(0, bool)

i_spin = np.searchsorted(t_vec, SPINUP_YEARS * seconds_per_year)
span = t_vec[-1] - t_vec[min(i_spin, N_T - 1)]
erupted_after = m_erupted_out[-1] - m_erupted_out[min(i_spin, N_T - 1)]
injected_after = m_injected[-1] - m_injected[min(i_spin, N_T - 1)]           # kg
stored_after = delta_m[-1] - delta_m[min(i_spin, N_T - 1)]
overshoot = p_hist[:, OUT_NODE].max() / other_props["p_erupt"] - 1

eruption_stats = dict(
  n_events=int(sel.sum()),
  iet_mean_yr=float(ev_iet[sel_iet].mean()) if sel_iet.any() else np.nan,
  iet_median_yr=float(np.median(ev_iet[sel_iet])) if sel_iet.any() else np.nan,
  iet_cv=float(ev_iet[sel_iet].std() / ev_iet[sel_iet].mean()) if sel_iet.any() else np.nan,
  mass_mean_kg=float(ev_mass[sel].mean()) if sel.any() else np.nan,
  pulses_mean=float(ev_pulses[sel].mean()) if sel.any() else np.nan,
  erupted_over_injected=float(erupted_after / injected_after) if injected_after > 0 else np.nan,
  stored_over_injected=float(stored_after / injected_after) if injected_after > 0 else np.nan,
  first_eruption_yr=float(ev_t[0]) if ev_t.size else np.nan,
  overshoot=float(overshoot),
)
print(f"Eruption statistics ({RUN_NAME}, after {SPINUP_YEARS} yr):")
for k, v in eruption_stats.items():
  print(f"  {k:24s} {v:.4g}")
if eruption_stats["pulses_mean"] > 1.5 or overshoot > 0.1:
  print("WARNING: eruption cycle looks under-resolved (multi-pulse events or large threshold "
        "overshoot); reduce DT_YEARS.")
np.savez(f"{DATA_PREFIX}_eruptions.npz", ev_t=ev_t, ev_mass=ev_mass, ev_pulses=ev_pulses,
         spinup_years=SPINUP_YEARS, **eruption_stats)

fig, axs = plt.subplots(1, 3, figsize=(10, 3), dpi=150, layout="constrained")
axs[0].plot(ev_t[1:], ev_iet, ".", ms=3, color="k")
axs[0].axvline(SPINUP_YEARS, color="0.6", ls="--", lw=1)
axs[0].set_xlabel("Time (years)"); axs[0].set_ylabel("Inter-eruption time (yr)")
if sel_iet.any():
  axs[1].hist(ev_iet[sel_iet], bins=30, color="0.4")
axs[1].set_xlabel("Inter-eruption time (yr)"); axs[1].set_ylabel("Count")
if sel.any():
  axs[2].hist(ev_mass[sel] / 1e9, bins=30, color="tab:red")
axs[2].set_xlabel("Mass per eruption ($10^9$ kg)"); axs[2].set_ylabel("Count")
fig.suptitle(f"{RUN_NAME}: {eruption_stats['n_events']} eruptions after {SPINUP_YEARS} yr, "
             f"mean IET {eruption_stats['iet_mean_yr']:.1f} yr, erupted/injected "
             f"{eruption_stats['erupted_over_injected']:.2f}", fontsize=10)
plt.savefig(f"{FIG_NAME}_eruption_stats.png", dpi=200)
plt.close(fig)
# ---------------- summary figure ----------------
# The multipanel figure is made by network_analysis.py (identical for every run); it is called here
# for this run. Falls back to the built-in (legacy) figure if network_analysis.py is not found.
traffic_scale = np.sqrt(total_traffic / total_traffic[total_traffic > 0].min())
_, _, t_avg_range_100, effective_cond_100 = connectivity_output[2]
if not args.no_figures:
  _ana = os.path.join(os.path.abspath(args.repo), "network_analysis.py")
  if os.path.exists(_ana):
    _cmd = [sys.executable, _ana, "--run", f"{RUN_NAME}={os.getcwd()}", "--coords", coords_path,
            "--fig-dir", os.getcwd(), "--conductance-rule", INJ_RULE]
    print("summary figure:", " ".join(_cmd))
    _res = subprocess.run(_cmd, capture_output=True, text=True)
    print(_res.stdout[-3000:])
    if _res.returncode != 0:
      print("network_analysis.py failed:\n" + _res.stderr[-3000:])
  else:
    """ Combined summary figure """

    # Options
    HIGHLIGHT_NODES = [24, 27, 25, 23, 26, 4]   # chambers shown in panel E (plus the eruptible one)
    ZOOM_YEARS = (4596, 4702)                   # time window of panel E (years); moved to the
                                                # end of the run if the run is shorter
    ERUPT_BAR_KGS = None                        # panel E erupted-rate scale bar (kg/s); None = auto
    MAIN_XLIM_YEARS = 10000                     # panel A time range (years)
    CONTOUR_STRIDE_YEARS = 2100                 # time between mass contours in panel C (years)
    MASS_YLIM = None                            # panel A mass axis top (1e12 kg); None = automatic
                                                # (the original viscoelastic figure used 0.6)
    CONTOUR_XLIM = 4000                         # panel C mass axis (1e9 kg)

    layout = [['A', 'A'],
              ['B', 'C'],
              ['B', 'E']]
    fig, axes = plt.subplot_mosaic(layout, figsize=(7.5, 8.5), dpi=200,
      gridspec_kw={'height_ratios': [2, 1.2, 1.5], 'wspace': 0.38, 'hspace': 0.4})
    ax_main, ax_net, ax_contours, ax_zoom = axes["A"], axes["B"], axes["C"], axes["E"]

    """ A: effective conductance and stored/erupted mass """
    _, _, t_avg_range_100, effective_cond_100 = connectivity_output[2]
    ax_main.plot(t_vec / seconds_per_year, effective_cond / Y_ref, color=[0.8, 0.8, 0.8], zorder=-11)
    ax_main.plot(t_avg_range_100 / seconds_per_year, effective_cond_100 / Y_ref, color='k')
    ax_main.set_ylabel("Effective conductance, normalized", fontsize=9)
    ax_main.set_xlabel("Time (years)", fontsize=10)
    xlim_years = min(MAIN_XLIM_YEARS, t_vec[-1] / seconds_per_year)
    ax_main.set_xlim(0, xlim_years)
    ax_main.set_ylim(bottom=0)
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
    ax_contours.set_title(f"{stride * dt / seconds_per_year:.0f} years between each contour", fontsize=10)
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
      peak = max(erupt_rate.max(), 1e-12)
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

    plt.savefig(f"{FIG_NAME}.png", dpi=200)
    plt.savefig(f"{FIG_NAME}.pdf")
    plt.savefig(f"{FIG_NAME}.eps")
    plt.close(fig)
# ---------------- synthesis output ----------------
if SAVE_SYNTHESIS:
  np.savez(
    f"data_synthesis_{RUN_NAME}_{tag}.npz",
    t_vec=t_vec,
    conductance_0=effective_cond / Y_ref,
    Y_ref=Y_ref,
    t_avg_range_100=t_avg_range_100,
    conductance_100=effective_cond_100 / Y_ref,
    m_cdfs_reduced=m_cdfs[::100, :-1].T,
    t_vec_reduced=t_vec[::100],
    z_sample_mesh=z_sample_mesh,
    pos_index=np.arange(len(global_sys.nodes)),
    pos_x=x_nodes / 1e3,
    pos_z=z_nodes / 1e3,
    Y_edge=Y_select,
    traffic_radii=20 * traffic_scale,
    total_traffic=total_traffic,
    m_erupt_indices=m_erupt_indices,
    t_erupt=t_vec[m_erupt_indices],
    m_per_eruption=np.diff(m_erupted_out)[m_erupt_indices - 1],
    m_erupted_out=m_erupted_out,
    m_hist=m_hist,
    ev_t=ev_t, ev_mass=ev_mass, ev_pulses=ev_pulses,
    **{f"stat_{k}": v for k, v in eruption_stats.items()},
  )

meta = dict(case=CASE, name=RUN_NAME, dpdx_threshold_scale=args.dpdx_threshold_scale,
            td_min=args.td_min, td_max=args.td_max, td_cutoff_km=args.td_cutoff_km,
            restart_file=RESTART_FILE, t_start_s=T_START, threshold=args.threshold, dpdx_crit=DPDX_CRIT,
            recharge=args.recharge, args=vars(args), N_T=N_T, dt_s=float(dt), t_final_s=float(t_final),
            n_segments=int(-(-(N_T - 1) // SEG_STEPS)), tag=tag, data_prefix=DATA_PREFIX,
            eruption_stats={k: (None if (isinstance(v, float) and np.isnan(v)) else v)
                            for k, v in eruption_stats.items()},
            simulation_wall_s=sim_wall_s, this_invocation_wall_s=time.time() - wall_start)
try:
  meta["cnetwork_git"] = subprocess.run(["git", "-C", os.path.abspath(args.repo), "rev-parse", "HEAD"],
                                        capture_output=True, text=True).stdout.strip()
except Exception:
  pass
with open(f"{DATA_PREFIX}_meta.json", "w") as fh:
  json.dump(meta, fh, indent=2, default=float)
print(f"[{RUN_NAME}] done (simulation {sim_wall_s/3600:.2f} h total); outputs in {os.getcwd()}")
