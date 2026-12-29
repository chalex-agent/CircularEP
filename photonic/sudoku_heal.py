"""Healing runs of Track 2a: one fault on the healthy mesh Sudoku model, then one
recovery method for a fixed budget of EP updates.

Hardware model. The four ring matrices are meshes (photonic.mesh); the stem, biases,
Wy and the readout are digital and frozen during healing, for every method. A mesh
output y = x W passes the detector (`_det`: compressed tanh, then shot noise) when the
fault turns those on; a digital rank-r patch adds (x A) B^T after detection. Settling is
the recipe's Anderson free phase and heavy-ball nudged phase; with shot noise every sweep
(every evaluation of the sweep map or of the energy) draws fresh noise.

Faults (--fault; all on every ring mesh unless noted, realised by photonic.mesh):
    fab        hidden fabrication error sigma = 0.05 (phase offsets, modulator gains)
    drift      phase random walk during the window, --drift_rate rad per update
    xtalk5/10/20  thermal crosstalk kappa = 0.05 / 0.10 / 0.20
    dead15/25  focal dead heaters, 15% / 25% of the heaters of the Wc1 mesh (U and V)
    shot       shot noise at --ppr photons per rail per tick (at the mesh's healthy
               output rms) plus compressed tanh at --sat_mult x the healthy output rms

Methods (--method):
    none       do nothing (with drift: the drift runs for the whole window)
    settle2x   do nothing, evaluated with twice the free-phase iterations
    twin       digital twin: measure each mesh's matrix, fit per-phase offsets and
               modulator gains of a nominal mesh model to it, command healthy - offset;
               recalibrated every --twin_every updates (needs the healthy commands: SRAM)
    patch      fair local-EP rank-8 patch: A, B learn from the EP contrast at their own
               layer only (free and nudged states), Adam; no weight copy, no backprop
    static_patch  the same patch trained for the first --static_frac of the window,
               then frozen (tested under ongoing drift)
    oracle     rank-8 patch trained by backprop (implicit gradient at the free
               equilibrium of the exact faulty chip): the upper bound, full SRAM counted
    insitu     in-situ photonic EP: the EP contrast in phase space (adjoint gradient of
               the realised phases) applied directly to the commanded phases and
               modulators, an elementwise-clipped step, no optimiser state
    b2         insitu with leaky smoothing m <- (1 - alpha) m + alpha g (B2-photonic)
    burst      b2 plus the localized burst: the learning rate of the single mesh with the
               highest relative error spike (nudged-phase residual after the fault over
               its healthy level) is multiplied by --burst_mult, annealed linearly to 1x
               over the first 2% of the updates

Recovery = (healed - faulted) / (healthy - faulted), faulted = "none" at the end of the
window. Every run reports healthy, faulted and healed accuracy on validation (and on
test unless --tune), the settled fraction with accuracy split by settled / unsettled,
updates, sweeps, detections, photons and every digital byte it holds.

    python -m photonic.sudoku_heal --ckpt runs/.../best.pkl --fault fab --method b2 --seed 0
"""
import argparse
import functools
import json
import math
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from core.nn import apply_act
from core.solvers import flatten_state, unflatten_state
from photonic import mesh as MS
from photonic import sudoku as PS
from recursive import model as M
from sudoku import data as SD

jax.config.update("jax_default_matmul_precision", "highest")

MIX = M.MIX_MATS
FAULTS = ("fab", "drift", "xtalk5", "xtalk10", "xtalk20", "dead15", "dead25", "shot")
METHODS = ("none", "settle2x", "twin", "patch", "static_patch", "oracle", "insitu", "b2",
           "burst")
DEAD_MESH = "Wc1"
F32 = 4
_HEALTHY = {}


# ------------------------------- hardware forward -------------------------------
def _act(x):
    return apply_act(M.ACT, x)


def _det(hw, k, y, key, det):
    """Detector on mesh output y: compressed tanh (det[0]), shot noise (det[1]); the
    noise is a sample, not differentiated."""
    sat_on, shot_on = det
    if sat_on:
        y = hw["sat"][k] * jnp.tanh(y / hw["sat"][k])
    if shot_on:
        y0 = jax.lax.stop_gradient(y)
        sd = jnp.sqrt(jnp.abs(y0) * hw["rms"][k] / hw["ppr"] + 1e-12)
        y = y + sd * jax.random.normal(key, y.shape, y.dtype)
    return y


def _mm(hw, k, x, key, det):
    y = _det(hw, k, x @ hw["W"][k], key, det)
    if hw.get("A") is not None:
        y = y + (x @ hw["A"][k]) @ hw["B"][k].T
    return y


def _keys(key):
    return (None,) * 4 if key is None else tuple(jax.random.split(key, 4))


def preds(th, hw, z, x_inj, key, det):
    """The four predictions of the value nodes from their predecessors (model.energy)."""
    h_t, t, h_c, s = z
    k1, k2, k3, k4 = _keys(key)
    return (_act(_mm(hw, "Wt1", M._norm(s).transpose(0, 2, 1), k1, det) + th["bt1"]),
            (_mm(hw, "Wt2", h_t, k2, det) + th["bt2"]).transpose(0, 2, 1),
            _act(_mm(hw, "Wc1", M._norm(t), k3, det) + th["bc1"]),
            _mm(hw, "Wc2", h_c, k4, det) + th["bc2"] + x_inj)


def sweep(th, hw, z, x_inj, key, det):
    """One Gauss-Seidel sweep (model.block_sweep) through the hardware."""
    k1, k2, k3, k4 = _keys(key)
    h_t = _act(_mm(hw, "Wt1", M._norm(z[3]).transpose(0, 2, 1), k1, det) + th["bt1"])
    t = (_mm(hw, "Wt2", h_t, k2, det) + th["bt2"]).transpose(0, 2, 1)
    h_c = _act(_mm(hw, "Wc1", M._norm(t), k3, det) + th["bc1"])
    s = _mm(hw, "Wc2", h_c, k4, det) + th["bc2"] + x_inj
    return (h_t, t, h_c, s)


def energy(th, hw, z, x_inj, key, det):
    return 0.5 * sum(jnp.sum((a - p) ** 2) for a, p in zip(z, preds(th, hw, z, x_inj, key, det)))


def layer_errors(th, hw, z, x_inj, key, det):
    """Per-mesh squared prediction residual per row: the local EP error signal of the
    node each ring matrix predicts (Wt1 -> h_t, Wt2 -> t, Wc1 -> h_c, Wc2 -> s)."""
    B = z[0].shape[0]
    return jnp.stack([jnp.sum((a - p) ** 2) / B
                      for a, p in zip(z, preds(th, hw, z, x_inj, key, det))])


# ------------------------------- settling -------------------------------
def anderson_k(g, x0, m, max_iter, lam=1e-2):
    """core.solvers.anderson (default variant, beta = 1) with the iteration index passed
    to g(x, i), so a noisy sweep can draw fresh noise per sweep. Also returns the
    per-iteration batch-mean relative residual ||g(x) - x|| / ||x||."""
    B, D = x0.shape
    e0 = jnp.zeros((B, m + 1, 1), x0.dtype).at[:, 0, 0].set(1.0)
    eye = jnp.eye(m, dtype=x0.dtype)[None]
    n = max(max_iter, m + 1)
    rel = lambda x, f: jnp.mean(jnp.linalg.norm(f - x, axis=1) / (jnp.linalg.norm(x, axis=1) + 1e-20))
    X = jnp.zeros((B, m, D), x0.dtype).at[:, 0, :].set(x0)
    f0 = g(x0, 0)
    F = jnp.zeros((B, m, D), x0.dtype).at[:, 0, :].set(f0)
    tr = jnp.zeros((n,)).at[0].set(rel(x0, f0))

    def warm(i, c):
        X, F, tr = c
        xi = F[:, i - 1, :]
        fi = g(xi, i)
        return X.at[:, i, :].set(xi), F.at[:, i, :].set(fi), tr.at[i].set(rel(xi, fi))

    X, F, tr = jax.lax.fori_loop(1, m, warm, (X, F, tr))

    def body(k, c):
        X, F, tr = c
        G = F - X
        gram = jnp.einsum("bmd,bnd->bmn", G, G)
        scale = jnp.mean(jnp.einsum("bmd,bmd->bm", G, G), axis=1)[:, None, None]
        H = jnp.zeros((B, m + 1, m + 1), x0.dtype)
        H = H.at[:, 0, 1:].set(1.0).at[:, 1:, 0].set(1.0)
        H = H.at[:, 1:, 1:].set(gram + lam * (scale + 1e-12) * eye)
        alpha = jnp.linalg.solve(H, e0)[:, 1:, 0]
        xk = jnp.einsum("bm,bmd->bd", alpha, F)
        fk = g(xk, k)
        s = k % m
        return X.at[:, s, :].set(xk), F.at[:, s, :].set(fk), tr.at[k].set(rel(xk, fk))

    X, F, tr = jax.lax.fori_loop(m, n, body, (X, F, tr))
    return F[jnp.arange(B), (n - 1) % m, :], tr


def relax_free(th, hw, x_inj, z_warm, key, *, T, m, det, cold):
    if cold:
        z_warm = tuple(jnp.zeros_like(a) for a in z_warm)
    v0, shapes = flatten_state(z_warm)

    def g(v, i):
        k = None if key is None else jax.random.fold_in(key, i)
        return flatten_state(sweep(th, hw, unflatten_state(v, shapes), x_inj, k, det))[0]

    v, tr = anderson_k(g, v0, m, T)
    return unflatten_state(v, shapes), tr


def relax_nudged_pm(th, psi, hw, x_inj, z_free, y_lab, key, c, det):
    """recursive.solvers.relax_nudged_pm through the hardware (noise per step)."""
    beta, T, lr_h, mom = c["beta"], c["T_nudg"], c["lr_h"], c["mom"]
    B = x_inj.shape[0]
    tile2 = lambda a: jnp.concatenate([a, a], axis=0)
    bvec = jnp.concatenate([jnp.full((B,), beta), jnp.full((B,), -beta)])
    x2, y2 = tile2(x_inj), tile2(y_lab)
    v0, shapes = flatten_state(tuple(tile2(a) for a in z_free))
    gE = jax.grad(lambda zz, k: energy(th, hw, zz, x2, k, det))
    gC = jax.grad(lambda zz: M.cost_sum(psi, zz, y2))

    def body(i, carry):
        v, mo = carry
        zz = unflatten_state(v, shapes)
        k = None if key is None else jax.random.fold_in(key, i)
        ge, _ = flatten_state(gE(zz, k))
        gc, _ = flatten_state(gC(zz))
        mo = mom * mo - lr_h * (ge + bvec[:, None] * gc)
        return v + mo, mo

    v, _ = jax.lax.fori_loop(0, T, body, (v0, jnp.zeros_like(v0)))
    zn = unflatten_state(v, shapes)
    return tuple(a[:B] for a in zn), tuple(a[B:] for a in zn)


def stage(th, psi, hw, puz, y_lab, y_carry, z_warm, key, *, cold, c, det):
    """One supervised energy minimisation on the chip: free phase, fused nudged pair and
    the centred EP contrast (dE/dhw(z+) - dE/dhw(z-)) / (2 beta B) for every hardware
    leaf (W, and the patch A, B when present). Returns (G, z_free, y_new, logs)."""
    noisy = det[1]
    kf, kn, kp, km = jax.random.split(key, 4) if noisy else (None,) * 4
    x_inj = M.embed(th, puz, y_carry)
    T = c["T_free"] if cold else c["T_free_warm"]
    z_free, _ = relax_free(th, hw, x_inj, z_warm, kf, T=T, m=c["m"], det=det, cold=cold)
    zp, zm = relax_nudged_pm(th, psi, hw, x_inj, z_free, y_lab, kn, c, det)
    B = puz.shape[0]
    gE = jax.grad(lambda h, z, k: energy(th, h, z, x_inj, k, det))
    s = 1.0 / (2.0 * c["beta"] * B)
    G = jax.tree_util.tree_map(lambda a, b: (a - b) * s, gE(hw, zp, kp), gE(hw, zm, km))
    logs = dict(loss=M.ce_loss(psi, z_free, y_lab),
                err=layer_errors(th, hw, zp, x_inj, None, (det[0], False)))
    return G, z_free, x_inj, z_free[-1], logs


def oracle_grad(th, psi, hw, x_inj, z, y_lab, det, n_iter=40):
    """Implicit (recurrent-backprop) gradient of the mean CE at the free fixed point z of
    the noise-free chip, for every hardware leaf: u = dC/dz + J^T u (Neumann series),
    then u . df/dhw."""
    detn = (det[0], False)
    v, shapes = flatten_state(z)
    f = lambda vv, h: flatten_state(sweep(th, h, unflatten_state(vv, shapes), x_inj, None, detn))[0]
    dC = flatten_state(jax.grad(lambda zz: M.ce_loss(psi, zz, y_lab))(z))[0]
    _, vz = jax.vjp(lambda vv: f(vv, hw), v)
    u = jax.lax.fori_loop(0, n_iter, lambda _, u: dC + vz(u)[0], dC)
    _, vh = jax.vjp(lambda h: f(v, h), hw)
    return vh(u)[0]


# ------------------------------- evaluation -------------------------------
@functools.partial(jax.jit, static_argnames=("stages", "Tf", "Tw", "m", "det"))
def _chain(th, psi, hw, puz, key, *, stages, Tf, Tw, m, det):
    """The free chain on the chip: stage 0 cold (Tf iterations), then stages - 1 warm
    ones (Tw), the answer state carried. Returns (per-stage argmax (stages, B, P), the
    last state's one-sweep residual (B,), stage 0's free-phase residual trace)."""
    B, C = puz.shape[0], th["Ws"].shape[1]
    y = jnp.zeros((B, M.P, C))
    z = M.init_state(th, y)
    noisy = det[1]

    def one(y, z, st, T, cold):
        k = jax.random.fold_in(key, st) if noisy else None
        x_inj = M.embed(th, puz, y)
        z, tr = relax_free(th, hw, x_inj, z, k, T=T, m=m, det=det, cold=cold)
        return z, x_inj, tr

    z, x_inj, trace = one(y, z, 0, Tf, True)
    p0 = jnp.argmax(M.readout(psi, z[-1]), -1)

    def body(carry, st):
        z, _ = carry
        z, x_inj, _ = one(z[-1], z, st, Tw, False)
        return (z, x_inj), jnp.argmax(M.readout(psi, z[-1]), -1)

    (z, x_inj), ps = jax.lax.scan(body, (z, x_inj), jnp.arange(1, stages))
    preds_ = jnp.concatenate([p0[None], ps])
    kr = jax.random.fold_in(key, 10_000) if noisy else None
    z1 = sweep(th, hw, z, x_inj, kr, det)
    d, _ = flatten_state(tuple(a - b for a, b in zip(z1, z)))
    vv, _ = flatten_state(z)
    res = jnp.linalg.norm(d, axis=1) / (jnp.linalg.norm(vv, axis=1) + 1e-20)
    return preds_, res, trace


def evaluate(th, psi, hw, puzzles, solutions, c, det, key, mult=1, chunk=1000):
    """Board / cell accuracy at the last stage, settled fraction (one-sweep residual on
    the chip < 1e-3) with board accuracy split by settled / unsettled, and the
    first-stage free-phase residual trace of the first chunk (convergence, ringing)."""
    labels = np.asarray(solutions) - 1
    ok_all, res_all, trace = [], [], None
    for i in range(0, puzzles.shape[0], chunk):
        p, r, tr = _chain(th, psi, hw, jnp.asarray(puzzles[i:i + chunk]),
                          jax.random.fold_in(key, i), stages=int(c["eval_stages"]),
                          Tf=int(c["T_free"]) * mult, Tw=int(c["T_free_warm"]) * mult,
                          m=int(c["m"]), det=det)
        ok_all.append(np.asarray(p[-1]) == labels[i:i + chunk])
        res_all.append(np.asarray(r))
        trace = np.asarray(tr) if trace is None else trace
    ok, res = np.concatenate(ok_all), np.concatenate(res_all)
    board = ok.all(1)
    settled = res < PS.RES_TOL
    half = trace[len(trace) // 2:]
    return dict(board=float(board.mean()), cell=float(ok.mean()), settled=float(settled.mean()),
                board_settled=float(board[settled].mean()) if settled.any() else None,
                board_unsettled=float(board[~settled].mean()) if (~settled).any() else None,
                res_median=float(np.median(res)),
                trace_final=float(trace[-1]), trace_min=float(trace.min()),
                ringing=float(np.mean(np.diff(half) > 0)) if len(half) > 1 else 0.0,
                flag_unsettled=bool((1 - settled.mean()) > 0.10))


# ------------------------------- faults -------------------------------
def make_faults(key, theta, fault):
    kw = dict(fab=dict(fab=0.05), xtalk5=dict(xtalk=0.05), xtalk10=dict(xtalk=0.10),
              xtalk20=dict(xtalk=0.20)).get(fault, {})
    out = {}
    for i, k in enumerate(MIX):
        kk = jax.random.fold_in(key, i)
        if fault in ("dead15", "dead25"):
            frac = 0.15 if fault == "dead15" else 0.25
            out[k] = MS.make_fault(kk, theta[k], PS.SHAPES[k],
                                   dead_frac=frac if k == DEAD_MESH else 0.0)
        else:
            out[k] = MS.make_fault(kk, theta[k], PS.SHAPES[k], **kw)
    return out


@jax.jit
def chip_W(theta, faults):
    return {k: MS.build_faulty(theta[k], faults[k], PS.SHAPES[k]) for k in MIX}


# ------------------------------- SRAM -------------------------------
def sram(method, theta, bs, rank, state_dim):
    """Every digital byte a method holds, by component (float32)."""
    n_mesh = sum(MS.count_params(PS.SHAPES[k]) for k in MIX)
    n_dense = sum(int(np.prod(PS.SHAPES[k])) for k in MIX)
    n_patch = sum(rank * (a + b) for a, b in PS.SHAPES.values())
    # rows the patch's (x A) multiplies per sample: tokens transposed for Wt1/Wt2
    C = int(theta["Ws"].shape[1])
    rows = {"Wt1": C, "Wt2": C, "Wc1": M.P, "Wc2": M.P}
    act_buf = sum(bs * rows[k] * rank for k in MIX)
    comp = {}
    if method in ("patch", "static_patch"):
        comp = dict(patch=n_patch, adam_m=n_patch, adam_v=n_patch, contrast_buffer=n_patch,
                    patch_activations=act_buf)
    elif method == "oracle":
        comp = dict(patch=n_patch, adam_m=n_patch, adam_v=n_patch, chip_model_W=n_dense,
                    free_state=bs * state_dim, adjoint=bs * state_dim, dC_dz=bs * state_dim,
                    patch_activations=act_buf)
    elif method == "twin":
        comp = dict(healthy_commands=n_mesh, offsets=n_mesh, adam_m=n_mesh, adam_v=n_mesh,
                    measured_W=n_dense)
    elif method == "b2":
        comp = dict(smoothing=n_mesh)
    elif method == "burst":
        comp = dict(smoothing=n_mesh, healthy_errors=4, burst_state=4)
    return {k: v * F32 for k, v in comp.items()} | {"total": sum(comp.values()) * F32}


# ------------------------------- the run -------------------------------
def burst_layer(err_fault, err_healthy):
    """Index (into MIX) of the single mesh with the highest relative error spike."""
    return int(np.argmax(np.asarray(err_fault) / (np.asarray(err_healthy) + 1e-30)))


def burst_multipliers(layer, step, n_updates, mult, frac=0.02):
    """Per-mesh learning-rate multipliers at `step`: `mult` on `layer` only, annealed
    linearly to 1x at frac * n_updates; 1x on every other mesh."""
    span = max(1.0, frac * n_updates)
    b = 1.0 + (mult - 1.0) * max(0.0, 1.0 - step / span)
    return np.array([b if i == layer else 1.0 for i in range(len(MIX))], np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fault", choices=FAULTS, required=True)
    ap.add_argument("--methods", required=True,
                    help="comma list of method specs name[:lr[:alpha]], e.g. none,b2:0.01:0.1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_dir", default=SD.RRN_DIR)
    ap.add_argument("--updates", type=int, default=400)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--loops", type=int, default=4, help="deep-supervision loops per batch")
    ap.add_argument("--alpha", type=float, default=0.1, help="B2 smoothing")
    ap.add_argument("--max_step", type=float, default=0.02, help="in-situ elementwise step clip")
    ap.add_argument("--burst_mult", type=float, default=5.0)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--static_frac", type=float, default=0.25)
    ap.add_argument("--twin_every", type=int, default=100)
    ap.add_argument("--twin_steps", type=int, default=400)
    ap.add_argument("--drift_rate", type=float, default=0.005)
    ap.add_argument("--ppr", type=float, default=30.0)
    ap.add_argument("--sat_mult", type=float, default=2.0)
    ap.add_argument("--tune", action="store_true", help="validation only, no test")
    ap.add_argument("--n_eval", type=int, default=1000)
    a = ap.parse_args(argv)
    PS.assert_precision()
    t0 = time.time()

    params, cfg, mode, meta = PS.load(a.ckpt)
    assert mode == "mesh"
    PS.configure(cfg)
    c = {k: cfg[k] for k in PS.EP_KEYS} | {"eval_stages": cfg["eval_stages"]}
    (PTR, STR), (PVA, SVA), (PTE, STE) = PS.load_data(a.data_dir)
    PVA, SVA, PTE, STE = PVA[:a.n_eval], SVA[:a.n_eval], PTE[:a.n_eval], STE[:a.n_eval]
    th_h, psi = params["theta"], params["psi"]
    th_dig = PS.realise(th_h, "mesh")            # digital leaves + healthy dense W
    key = jax.random.PRNGKey(1000 + a.seed)
    k_fault, k_drift, k_data, k_eval, k_ini = jax.random.split(key, 5)
    rng = np.random.default_rng(a.seed)          # calibration batch only
    augment = jax.jit(functools.partial(SD.augment_batch, N=cfg["N"]))
    ct = tuple(sorted(c.items()))

    # ---- healthy reference: output rms per mesh and per-mesh nudged errors ----
    W_h = {k: th_dig[k] for k in MIX}
    idx0 = rng.choice(PTR.shape[0], a.bs, replace=False)
    px0, sx0 = jnp.asarray(PTR[idx0]), jnp.asarray(STR[idx0])
    det_off = (False, False)
    hw_h = dict(W=W_h, A=None, B=None, sat=None, rms=None, ppr=None)
    y0 = jnp.zeros((a.bs, M.P, int(cfg["C"])))
    z0 = M.init_state(th_dig, y0)
    _, zf0, _, _, lg0 = _stage_jit(th_dig, psi, hw_h, px0, sx0 - 1, y0, z0, k_ini, cold=True,
                                   ct=ct, det=det_off)
    err_healthy = np.asarray(lg0["err"])
    x_inj0 = M.embed(th_dig, px0, y0)
    ins = (M._norm(zf0[3]).transpose(0, 2, 1), zf0[0], M._norm(zf0[1]), zf0[2])
    rms = {k: float(jnp.sqrt(jnp.mean((x @ W_h[k]) ** 2))) for k, x in zip(MIX, ins)}

    det = (True, True) if a.fault == "shot" else det_off
    hw_extra = dict(sat={k: a.sat_mult * rms[k] for k in MIX}, rms=rms, ppr=a.ppr) \
        if a.fault == "shot" else dict(sat=None, rms=None, ppr=None)
    faults0 = make_faults(k_fault, th_h, a.fault)
    hw_f0 = dict(W=chip_W(th_h, faults0), A=None, B=None, **hw_extra)
    _, _, _, _, lgf = _stage_jit(th_dig, psi, hw_f0, px0, sx0 - 1, y0, z0, k_ini, cold=True,
                                 ct=ct, det=det)
    err_fault = np.asarray(lgf["err"])

    def ev(theta_cmd, faults, patch, split, mult=1, d=det):
        hw = dict(W=chip_W(theta_cmd, faults), A=None if patch is None else patch["A"],
                  B=None if patch is None else patch["B"], **hw_extra)
        P, S = (PVA, SVA) if split == "val" else (PTE, STE)
        return evaluate(th_dig, psi, hw, P, S, c, d,
                        jax.random.fold_in(k_eval, 0 if split == "val" else 1), mult=mult)

    splits = ["val"] if a.tune else ["val", "test"]
    out = dict(fault=a.fault, seed=a.seed, args=vars(a), ckpt=a.ckpt, rms=rms,
               err_healthy=err_healthy.tolist(), err_fault=err_fault.tolist(),
               rel_spike=(err_fault / err_healthy).tolist(), ckpt_val=meta.get("val"))
    ck = (a.ckpt, a.n_eval, tuple(splits))    # the healthy chip is noise-free: same every run
    if ck not in _HEALTHY:
        _HEALTHY[ck] = {s: evaluate(th_dig, psi, hw_h | dict(sat=None, rms=None, ppr=None),
                                    *((PVA, SVA) if s == "val" else (PTE, STE)), c, det_off,
                                    k_eval) for s in splits}
    out["healthy"] = _HEALTHY[ck]

    def drift(f, step):
        """The drift path: the same random walk for every method of this seed."""
        if a.fault != "drift":
            return f
        kk = jax.random.fold_in(k_drift, step)
        return {k: MS.drift_step(jax.random.fold_in(kk, i), f[k], a.drift_rate)
                for i, k in enumerate(MIX)}

    # faulted = do nothing at the end of the window
    f_end = faults0
    if a.fault == "drift":
        for t in range(a.updates):
            f_end = drift(f_end, t)
    out["faulted"] = {s: ev(th_h, f_end, None, s) for s in splits}
    print(f"[{a.fault} s{a.seed}] setup {time.time() - t0:.0f}s healthy val cell "
          f"{out['healthy']['val']['cell']:.4f} faulted {out['faulted']['val']['cell']:.4f}",
          flush=True)
    det_per_sweep = sum(PS.SHAPES[k][1] * r for k, r in
                        zip(MIX, (int(cfg["C"]), int(cfg["C"]), M.P, M.P)))
    state_dim = int(flatten_state(z0)[0].shape[1])
    out["runs"] = []
    for spec in a.methods.split(","):
        name, *hp = spec.split(":")
        assert name in METHODS, name
        lr = float(hp[0]) if hp else None
        alpha = float(hp[1]) if len(hp) > 1 else a.alpha
        tm = time.time()
        if name == "none":
            r = dict(method="none", spec="none", healed=out["faulted"], log=[],
                     counters=dict(updates=0, sweeps=0, calib_detections=0))
        else:
            r = _run_method(name, lr, alpha, a, cfg, c, ct, th_h, th_dig, psi, faults0, f_end,
                            hw_extra, det, drift, ev, splits, PTR, STR, augment, key, k_data,
                            err_fault, err_healthy)
        r["counters"]["detections"] = (r["counters"]["sweeps"] * det_per_sweep
                                       + r["counters"]["calib_detections"])
        r["counters"]["photons"] = (r["counters"]["detections"] * a.ppr
                                    if a.fault == "shot" else None)
        r["sram_bytes"] = sram(name, th_dig, a.bs, a.rank, state_dim)
        for sp in splits:
            for met in ("cell", "board"):
                h = out["healthy"][sp][met]
                f = out["faulted"][sp][met]
                v = r["healed"][sp][met]
                r[f"recovery_{met}_{sp}"] = (v - f) / (h - f) if abs(h - f) > 1e-9 else None
        r["wall_s"] = time.time() - tm
        print(f"[{a.fault} s{a.seed}] {r['spec']}: val cell {r['healed']['val']['cell']:.4f} "
              f"(healthy {out['healthy']['val']['cell']:.4f}, faulted "
              f"{out['faulted']['val']['cell']:.4f}) {r['wall_s']:.0f}s", flush=True)
        out["runs"].append(r)
    for sp in splits:
        out[f"drop_cell_{sp}"] = out["healthy"][sp]["cell"] - out["faulted"][sp]["cell"]
    out["summary"] = dict(fault=a.fault, seed=a.seed, drop_cell_val=out["drop_cell_val"],
                          runs={r["spec"]: dict(cell_val=r["healed"]["val"]["cell"],
                                                rec_val=r["recovery_cell_val"],
                                                rec_test=r.get("recovery_cell_test"))
                                for r in out["runs"]})
    out["wall_s"] = time.time() - t0
    return out


def _run_method(name, lr, alpha, a, cfg, c, ct, th_h, th_dig, psi, faults0, f_end, hw_extra,
                det, drift, ev, splits, PTR, STR, augment, key, k_data, err_fault, err_healthy):
    """One recovery method on the faulted chip; every method of a run sees the same
    fault, drift path and batch order."""
    r = dict(method=name, spec=name + (f":{lr}" if lr is not None else "")
             + (f":{alpha}" if name in ("b2", "burst") else ""), lr=lr, alpha=alpha)
    counters = dict(updates=0, sweeps=0, calib_detections=0)   # sweeps: sample-sweeps
    r["counters"] = counters
    log = []
    r["log"] = log
    if name == "settle2x":
        r["healed"] = {s: ev(th_h, f_end, None, s, mult=2) for s in splits}
        return r
    n_up = a.updates if name != "twin" or a.fault == "drift" else 0
    sweeps_per_update = lambda cold: (c["T_free"] if cold else c["T_free_warm"]) * a.bs \
        + c["T_nudg"] * 2 * a.bs + 2 * a.bs
    rng = np.random.default_rng(a.seed + 1)
    theta, faults, patch = dict(th_h), faults0, None
    if name in ("patch", "static_patch", "oracle"):
        kA = jax.random.split(jax.random.fold_in(key, 77), len(MIX))
        patch = dict(A={k: jnp.zeros((PS.SHAPES[k][0], a.rank)) for k in MIX},
                     B={k: jax.random.normal(kk, (PS.SHAPES[k][1], a.rank)) / math.sqrt(a.rank)
                        for k, kk in zip(MIX, kA)})
        lr = lr or 1e-3
        opt = optax.adam(lr)
        ost = opt.init(patch)
    elif name in ("insitu", "b2", "burst"):
        lr = lr or 1e-2
        smooth = {k: jax.tree_util.tree_map(jnp.zeros_like, th_h[k]) for k in MIX}
    r["lr"] = lr
    b_layer = None
    if name == "burst":
        b_layer = burst_layer(err_fault, err_healthy)
        r["burst"] = dict(layer=MIX[b_layer], mult=a.burst_mult, anneal_updates=0.02 * n_up)
    if name == "twin":
        theta = _twin_calibrate(th_h, theta, faults, a, hw_extra, counters, key, 0)
    step, lg = 0, None
    while step < n_up:
        idx = rng.choice(PTR.shape[0], a.bs, replace=False)
        px, sx = augment(jax.random.fold_in(k_data, step), jnp.asarray(PTR[idx]),
                         jnp.asarray(STR[idx]))
        y_c = jnp.zeros((a.bs, M.P, int(cfg["C"])))
        z_w = M.init_state(th_dig, y_c)
        for n in range(a.loops):
            if step >= n_up:
                break
            faults = drift(faults, step)
            if name == "twin":
                if step > 0 and step % a.twin_every == 0:
                    theta = _twin_calibrate(th_h, theta, faults, a, hw_extra, counters, key, step)
                step += 1
                continue
            frozen = name == "static_patch" and step >= a.static_frac * n_up
            if frozen:                      # the patch is fixed: only the drift goes on
                step += 1
                continue
            hw = dict(W=chip_W(theta, faults), A=None if patch is None else patch["A"],
                      B=None if patch is None else patch["B"], **hw_extra)
            ks = jax.random.fold_in(k_data, 10_000 + step)
            G, z_w, x_inj, y_c, lg = _stage_jit(th_dig, psi, hw, px, sx - 1, y_c, z_w, ks,
                                                cold=(n == 0), ct=ct, det=det)
            counters["sweeps"] += sweeps_per_update(n == 0)
            if name in ("patch", "static_patch"):
                u, ost = opt.update(dict(A=G["A"], B=G["B"]), ost, patch)
                patch = optax.apply_updates(patch, u)
            elif name == "oracle":
                g = _oracle_jit(th_dig, psi, hw, x_inj, z_w, sx - 1, det=det)
                u, ost = opt.update(dict(A=g["A"], B=g["B"]), ost, patch)
                patch = optax.apply_updates(patch, u)
            elif name in ("insitu", "b2", "burst"):
                gp = _phase_grads(theta, faults, G["W"])
                if step % 50 == 0:
                    log.append(dict(step=step, gnorm_phase=float(optax.global_norm(gp)),
                                    gmax_phase=float(max(jnp.max(jnp.abs(x)) for x in
                                                         jax.tree_util.tree_leaves(gp)))))
                if name in ("b2", "burst"):
                    smooth = jax.tree_util.tree_map(lambda m_, g_: (1 - alpha) * m_ + alpha * g_,
                                                    smooth, gp)
                    gp = smooth
                mult = burst_multipliers(b_layer, step, n_up, a.burst_mult) \
                    if name == "burst" else np.ones(len(MIX), np.float32)
                if name == "burst" and step < max(1, 0.02 * n_up) + 2:
                    log.append(dict(step=step, mult=mult.tolist()))
                theta = _apply_phase(theta, gp, lr, a.max_step, mult, cfg["cap"])
            counters["updates"] += 1
            step += 1
        if lg is not None and (step % 50 == 0 or step >= n_up):
            log.append(dict(step=step, loss=float(lg["loss"])))
    r["healed"] = {s: ev(theta, faults, patch, s) for s in splits}
    return r


@functools.partial(jax.jit, static_argnames=("cold", "ct", "det"))
def _stage_jit(th, psi, hw, puz, y_lab, y_carry, z_warm, key, *, cold, ct, det):
    return stage(th, psi, hw, puz, y_lab, y_carry, z_warm, key, cold=cold, c=dict(ct), det=det)


@functools.partial(jax.jit, static_argnames=("det",))
def _oracle_jit(th, psi, hw, x_inj, z, y_lab, *, det):
    return oracle_grad(th, psi, hw, x_inj, z, y_lab, det)


@jax.jit
def _phase_grads(theta, faults, GW):
    """Adjoint (in-situ) gradient with respect to the realised phases and modulators of
    each mesh, at the dense EP contrast GW; applied to the commanded ones."""
    out = {}
    for k in MIX:
        eff = MS.effective(theta[k], faults[k])
        _, pull = jax.vjp(lambda e: MS.build(e, PS.SHAPES[k]), eff)
        out[k] = pull(GW[k])[0]
    return out


@functools.partial(jax.jit, static_argnames=("lr", "max_step", "cap"))
def _apply_phase(theta, gp, lr, max_step, mult, cap):
    th = dict(theta)
    for i, k in enumerate(MIX):
        step = jax.tree_util.tree_map(lambda g: jnp.clip(lr * mult[i] * g, -max_step, max_step),
                                      gp[k])
        th[k] = MS.spectral_clip(jax.tree_util.tree_map(lambda p, s: p - s, theta[k], step), cap)
    return th


def _twin_calibrate(th_h, theta, faults, a, hw_extra, counters, key, step):
    """Measure each mesh's matrix at the current commands (shot noise if on, 16 probe
    repeats), fit per-phase offsets and modulator gains of a nominal mesh to it, and
    command healthy - offset (modulators healthy / (1 + gain))."""
    new = dict(theta)
    for i, k in enumerate(MIX):
        shape = PS.SHAPES[k]
        W = MS.build_faulty(theta[k], faults[k], shape)
        if hw_extra["ppr"] is not None:
            reps = 16
            sd = jnp.sqrt(jnp.abs(W) * hw_extra["rms"][k] / (hw_extra["ppr"] * reps) + 1e-12)
            W = W + sd * jax.random.normal(jax.random.fold_in(key, 50_000 + 10 * step + i), W.shape)
            counters["calib_detections"] += int(np.prod(shape)) * reps
        else:
            counters["calib_detections"] += int(np.prod(shape))
        off = _twin_fit(theta[k], W, shape, a.twin_steps)
        new[k] = {"tu": th_h[k]["tu"] - off["tu"], "tv": th_h[k]["tv"] - off["tv"],
                  "s": th_h[k]["s"] / (1.0 + off["s"])}
    return new


@functools.partial(jax.jit, static_argnames=("shape", "steps"))
def _twin_fit(cmd, W_meas, shape, steps):
    off0 = jax.tree_util.tree_map(jnp.zeros_like, cmd)
    opt = optax.adam(0.01)

    def loss(off):
        q = {"tu": cmd["tu"] + off["tu"], "tv": cmd["tv"] + off["tv"], "s": cmd["s"] * (1 + off["s"])}
        return jnp.sum((MS.build(q, shape) - W_meas) ** 2)

    def body(_, c):
        off, st = c
        g = jax.grad(loss)(off)
        u, st = opt.update(g, st)
        return optax.apply_updates(off, u), st

    off, _ = jax.lax.fori_loop(0, steps, body, (off0, opt.init(off0)))
    return off


if __name__ == "__main__":
    print(json.dumps(main(), default=str))
