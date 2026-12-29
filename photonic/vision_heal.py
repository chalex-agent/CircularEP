"""Track 2b: the circular CIFAR-10 model on beam-splitter meshes, faults on its phases and
modulators, and the healing methods, one run per (fault, method, seed).

Chip. Every meshed tensor (photonic.vision_mesh.MESHED: the five convolution kernels and
the readout matrix V) is tiled into N x N blocks, each programmed exactly from the
trained dense weights as W = g U(tu) diag(s) V(tv)^T (photonic.mesh, Clements meshes;
g one digital gain per tensor, |s| <= 1). Biases, GroupNorm parameters and the readout
bias stay digital. The realised weights are build(effective(commanded, fault)).

Settling. The physical free phase is plain block sweeps (--sweeps, default 40, the
recipe's T_free), each reading the detectors once: with shot noise every sweep draws
fresh noise. A sample is settled when the noiseless relative residual of one more sweep
on the realised chip is below GATE_TOL = 1e-3 (chip.converge's gate). Ringing: the share
of the second-half sweeps whose batch residual rose by more than 5%.

Faults (--fault; seed = fault draw and data order):
    fab      hidden fabrication error, phase offset N(0, 0.05^2) and relative modulator
             gain error N(0, 0.05^2) on every mesh
    drift    random-walk phase drift on every mesh during the recovery window, at
             --drift_rate rad per training step (starts at zero)
    xtalk    thermal crosstalk kappa = --severity (0.05 / 0.10 / 0.20) on every mesh
    dead     focal dead heaters, --severity of the heaters (0.15 / 0.25) of every block
             of one tensor (--layer), in U and V
    shot     optical shot noise at --photons per rail per tick on every detector, per
             settling sweep, plus the compressed tanh of a saturating detector at --sat
             times the healthy rms of each tensor's outputs

Methods (--method):
    none     do nothing; also reports 2x settling (settle2x is its own method name for
             the table, evaluated in the same run)
    twin     digital twin: measure every block's realised matrix with N probes (averaged
             up to one training window's photon budget under shot noise), fit
             per-phase offsets and modulator gains to it (vmapped Adam on the mesh
             model), reprogram commanded = target - offsets; fixed afterwards
    static   static rank-8 patch: rank-8 truncated SVD of (target - measured) per tensor,
             computed once, evaluated under ongoing drift at --drift_rate
    fairpatch  rank-8 digital patch W + U V^T trained from local EP signals only:
             dU = G V, dV = G^T U with G the layer's EP gradient (free and nudged states at
             that layer); no healthy-weight copy, no backprop; Adam on the patch
    oracle   rank-8 patch trained by backprop through the realised chip (K sweeps at the
             chip's fixed point, straight-through encoder): upper bound, counts the
             full digital copy of the realised weights and the stored activations
    insitu   in-situ photonic EP: the EP gradient G at each tensor is read as the
             gradient of the realised phases and modulators (the adjoint measurement,
             jax.vjp of mesh.build), and applied directly to the commanded settings
             with a per-tensor step gain set on the healthy chip
    b2       insitu plus leaky smoothing of the noisy updates in the heater driver:
             a <- (1 - leak) a + d, setting += leak * a
    burst    b2 plus the localized burst (burst_schedule): the single tensor with the
             largest relative error spike gets --burst_gain x the step, annealed
             linearly to 1x by 2% of the update budget

Digital tensors (biases, GroupNorm, readout bias) train with Adam at --lr in every
training method. Every method reports its SRAM bytes (sram), photons and updates.

    python -m photonic.vision_heal --ckpt PKL --fault fab --method insitu --seed 0
                                   [--N 16] [--epochs 2] [--calib] [--smoke]
"""
import argparse
import math
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from photonic import mesh as MS
from photonic import vision_mesh as VM
from photonic import vision_train as PT
from vision import data as D
from vision import model as M
from vision import train as VT

jax.config.update("jax_default_matmul_precision", "highest")

_tl = jax.tree_util
_tmap = _tl.tree_map
sg = jax.lax.stop_gradient

FAULTS = ("none", "fab", "drift", "xtalk", "dead", "shot")
METHODS = ("none", "twin", "static", "fairpatch", "oracle", "insitu", "b2", "burst")
GATE_TOL = 1e-3


# ================================ detectors ================================
@_tl.register_pytree_node_class
class Det:
    """A meshed weight read through detectors: conv / matmul by w, then mesh.detect
    with this key (shot noise at photons, compressed tanh at sat; None = off)."""

    def __init__(self, w, key, photons=None, sat=None):
        self.w, self.key, self.photons, self.sat = w, key, photons, sat

    def tree_flatten(self):
        return (self.w, self.key, self.sat), self.photons

    @classmethod
    def tree_unflatten(cls, photons, ch):
        return cls(ch[0], ch[1], photons, ch[2])


_conv0, _head0 = M.conv, M._head


def _conv(x, w, b, stride, pad):
    if isinstance(w, Det):
        y = MS.detect(w.key, _conv0(x, w.w, None, stride, pad), w.photons, w.sat)
        return y if b is None else y + b
    return _conv0(x, w, b, stride, pad)


def _head(h, g, bn, V, c):
    if isinstance(V, Det):
        y = M.groupnorm(h, g, bn).mean(axis=(1, 2)) @ V.w
        return MS.detect(V.key, y, V.photons, V.sat) + c
    return _head0(h, g, bn, V, c)


M.conv, M._head = _conv, _head          # vision.model reads them at trace time


def attach(params, W, key, det):
    """params with every meshed tensor replaced by W[name] read through detectors
    (det: {"photons", "sat": name -> level} or None for noiseless arrays)."""
    if det is None:
        return VM.with_tensors(params, W)
    names = sorted(W)
    ks = dict(zip(names, jax.random.split(key, len(names))))
    return VM.with_tensors(params, {n: Det(W[n], ks[n], det["photons"], det["sat"][n])
                                    for n in names})


# ================================ mesh state ================================
def _complete(Q, r):
    """Q (nb, N, N) with orthonormal columns :r -> columns r: replaced by modified
    Gram-Schmidt of the identity columns e_0, e_1, ... in order (a fixed completion)."""
    nb, N, _ = Q.shape
    out = Q.copy()
    for b in range(nb):
        cols = [out[b, :, k] for k in range(r)]
        for j in range(N):
            if len(cols) == N:
                break
            v = np.zeros(N)
            v[j] = 1.0
            for c in cols:
                v -= (c @ v) * c
            nv = np.linalg.norm(v)
            if nv > 1e-6:
                cols.append(v / nv)
        out[b] = np.stack(cols, axis=1)
    return out


def canonical(U, s, V):
    """A host-independent choice among the SVDs of the same blocks: each singular pair
    (U[:, k], V[:, k]) signed so the largest |entry| of U[:, k] is positive, and the
    null space of a rank-deficient block (zero padding) replaced by a fixed completion.
    LAPACK builds differ in these choices; every choice realises the same healthy
    weights, but faults on the phases act differently on each."""
    U, V = U.copy(), V.copy()
    idx = np.argmax(np.abs(U), axis=1)                         # (nb, N): row per column
    sg_ = np.sign(np.take_along_axis(U, idx[:, None, :], axis=1))[:, 0, :]
    sg_[sg_ == 0] = 1.0
    U *= sg_[:, None, :]
    V *= sg_[:, None, :]
    tol = 1e-9 * max(float(np.abs(s).max()), 1e-30)
    ranks = (s > tol).sum(axis=1)
    for r in np.unique(ranks):
        if r < U.shape[-1]:
            m = ranks == r
            U[m], V[m] = _complete(U[m], int(r)), _complete(V[m], int(r))
            s[m, int(r):] = 0.0
    return U, s, V


def program(params, N):
    """Commanded mesh settings that realise params' meshed tensors exactly (float64 SVD
    of every block in canonical form, mesh.decompose): name -> {"tu", "tv", "s"} with a
    leading block axis, |s| <= 1, and meta name -> (shape, block-grid shape, gain g =
    the largest singular value of the tensor's blocks). A rotation with det -1 has its
    last column flipped and the matching modulator takes the sign."""
    cmd, meta = {}, {}
    for n, w in VM.tensors(params).items():
        B = np.asarray(VM.to_blocks(w, N), np.float64)
        grid = B.shape[:3]
        U, s, Vt = np.linalg.svd(B.reshape((-1, N, N)))
        U, s, V = canonical(U, s, np.swapaxes(Vt, -1, -2))
        du, dv = np.sign(np.linalg.det(U)), np.sign(np.linalg.det(V))
        U[:, :, -1] *= du[:, None]
        V[:, :, -1] *= dv[:, None]
        s[:, -1] *= du * dv
        g = float(np.abs(s).max()) + 1e-30
        cmd[n] = {"tu": jnp.asarray(MS.decompose(U), jnp.float32),
                  "tv": jnp.asarray(MS.decompose(V), jnp.float32),
                  "s": jnp.asarray(s / g, jnp.float32)}
        meta[n] = (tuple(w.shape), tuple(grid), g)
    return cmd, meta


def save_program(ckpt, N, path):
    """Program the chip once from a checkpoint and save {"N", "cmd", "meta"}."""
    with open(ckpt, "rb") as fh:
        params = _tmap(jnp.asarray, pickle.load(fh)["params"])
    cmd, meta = program(params, N)
    with open(path, "wb") as fh:
        pickle.dump({"N": N, "cmd": _tmap(np.asarray, cmd), "meta": meta}, fh)
    return float(sum(np.abs(np.asarray(q["tu"])).sum() + np.abs(np.asarray(q["tv"])).sum()
                     for q in cmd.values()))


def realise(cmd, flt, meta, N):
    """name -> realised tensor build(effective(cmd, fault)) (flt None: healthy)."""
    out = {}
    for n, p in cmd.items():
        shape, grid, g = meta[n]
        if flt is None:
            Bk = jax.vmap(lambda q: MS.build(q, (N, N)))(p)
        else:
            Bk = jax.vmap(lambda q, f: MS.build_faulty(q, f, (N, N)))(p, flt[n])
        out[n] = g * VM.from_blocks(Bk.reshape(grid + (N, N)), shape)
    return out


def phase_grads(cmd, flt, meta, N, G):
    """The gradient of the realised settings (tu, tv, s) of every block, read from the
    tensor gradients G (name -> dL/dW): vjp of build at the realised settings; dead
    heaters read zero."""
    out = {}
    for n, p in cmd.items():
        shape, grid, g = meta[n]
        eff = jax.vmap(MS.effective)(p, flt[n])
        _, vjp = jax.vjp(jax.vmap(lambda q: MS.build(q, (N, N))), eff)
        gB = g * VM.to_blocks(G[n], N).reshape((-1, N, N))
        (gp,) = vjp(gB)
        gp = {**gp, "tu": gp["tu"] * (1 - flt[n]["dead_u"]),
              "tv": gp["tv"] * (1 - flt[n]["dead_v"])}
        out[n] = gp
    return out


def make_faults(cmd, N, kind, severity, layer, key):
    """name -> batched fault state (mesh.make_fault per block)."""
    out = {}
    for i, (n, p) in enumerate(sorted(cmd.items())):
        nb = p["s"].shape[0]
        ks = jax.random.split(jax.random.fold_in(key, i), nb)
        kw = dict(fab=severity if kind == "fab" else 0.0,
                  xtalk=severity if kind == "xtalk" else 0.0)
        out[n] = jax.vmap(lambda k, q: MS.make_fault(k, q, (N, N), **kw))(ks, p)
        if kind == "dead" and n == layer:
            du = np.stack([np.asarray(MS.focal_dead_mask(jax.random.fold_in(k, 1), N, severity))
                           for k in ks])
            dv = np.stack([np.asarray(MS.focal_dead_mask(jax.random.fold_in(k, 2), N, severity))
                           for k in ks])
            out[n] = {**out[n], "dead_u": jnp.asarray(du), "dead_v": jnp.asarray(dv)}
    return out


def drift(flt, key, rate):
    """One drift step on every mesh (mesh.drift_step per block)."""
    return {n: jax.vmap(lambda k, f: MS.drift_step(k, f, rate))(
                jax.random.split(jax.random.fold_in(key, i), f["fab_s"].shape[0]), f)
            for i, (n, f) in enumerate(sorted(flt.items()))}


def n_settings(cmd):
    """Active phases and modulators of the chip (the update counter's unit)."""
    tot = 0
    for p in cmd.values():
        nb, N = p["s"].shape
        tot += nb * (2 * MS.n_phases(N) + N)
    return tot


# ================================ settling ================================
def _rel(a, b):
    """Batch-mean relative change ||a - b|| / ||a|| over the state tuple."""
    num = sum(jnp.sum((x - y) ** 2, axis=tuple(range(1, x.ndim))) for x, y in zip(a, b))
    den = sum(jnp.sum(x ** 2, axis=tuple(range(1, x.ndim))) for x in a)
    return jnp.mean(jnp.sqrt(num / (den + 1e-30)))


def settle(params, W, x, T, key, det):
    """Physical free phase: the encoder forward pass, then T plain block sweeps, sweep t
    reading the detectors with key fold_in(key, t + 1). Returns (hs, z, x_inj, trace),
    trace[t] the batch-mean relative change of sweep t."""
    th0 = attach(params, W, jax.random.fold_in(key, 0), det)["theta"]
    hs = VT.stem_forward(th0, x)
    x_inj = hs[-1]
    z0 = M.init_state(params["theta"], x_inj)

    def body(t, carry):
        z, tr = carry
        th = attach(params, W, jax.random.fold_in(key, t + 1), det)["theta"]
        zn = M.block_sweep(th, z, x_inj)
        return zn, tr.at[t].set(_rel(zn, z))

    z, tr = jax.lax.fori_loop(0, T, body, (z0, jnp.zeros((T,))))
    return hs, z, x_inj, tr


def ringing(tr):
    """Share of the second-half sweeps whose batch residual rose by more than 5%."""
    h = tr.shape[0] // 2
    return jnp.mean((tr[h + 1:] > 1.05 * tr[h:-1]).astype(jnp.float32))


def make_eval(X, Y, T, det, key, chunk=1000):
    """ev(params, W) -> dict(acc, settled, acc_settled, acc_unsettled, ring) over (X, Y)
    with T sweeps; chunk i reads detector draws from fold_in(key, i), the same for every
    call. Settled: noiseless residual of one more sweep on W below GATE_TOL."""
    @jax.jit
    def one(params, W, x, y, k):
        hs, z, x_inj, tr = settle(params, W, x, T, k, det)
        thc = VM.with_tensors(params, W)["theta"]
        r = _sample_res(thc, z, x_inj)
        psi = attach(params, W, jax.random.fold_in(k, 7), det)["psi"]
        ok = jnp.argmax(M.readout_z(psi, z), -1) == y
        cv = r < GATE_TOL
        return jnp.stack([ok.sum(), cv.sum(), (ok & cv).sum(), (ok & ~cv).sum()]), ringing(tr)

    def ev(params, W):
        tot, rings = np.zeros(4), []
        for i, j in enumerate(range(0, X.shape[0], chunk)):
            c, rg = one(params, W, X[j:j + chunk], Y[j:j + chunk], jax.random.fold_in(key, i))
            tot += np.asarray(c, np.float64)
            rings.append(float(rg))
        n = X.shape[0]
        ns = tot[1]
        return dict(acc=tot[0] / n, settled=ns / n,
                    acc_settled=tot[2] / ns if ns else None,
                    acc_unsettled=tot[3] / (n - ns) if n - ns else None,
                    ring=float(np.mean(rings)))

    return ev


def _sample_res(theta, z, x_inj):
    """Per-sample relative residual of one noiseless block sweep."""
    z1 = M.block_sweep(theta, z, x_inj)
    num = sum(jnp.sum((a - b) ** 2, axis=tuple(range(1, a.ndim))) for a, b in zip(z1, z))
    den = sum(jnp.sum(a ** 2, axis=tuple(range(1, a.ndim))) for a in z)
    return jnp.sqrt(num / (den + 1e-30))


# ================================ EP gradient ================================
def ep_grads(cfg, params, W, x, y, key, det, T_free):
    """The EP gradient on the realised chip W (chip.train.grads_on with the physical free
    phase): G (name -> dL/dW of every meshed tensor), the digital gradient (params tree,
    meshed tensors zero) and aux (z_free, trace, loss, acc). The free phase, every nudged
    sweep and the readout read their own detector draws."""
    beta, T_n = cfg["beta"], int(cfg["nudge"]["T"])
    damp = float(cfg["nudge"].get("damp", 1.0))
    k_free, k_nudge, k_read = (jax.random.fold_in(key, i) for i in (1, 2, 3))
    hs_free, z_free, x_inj, tr = settle(params, W, x, T_free, k_free, det)
    L = len(hs_free)
    sign = jnp.where(jax.random.bernoulli(key, 0.5), 1.0, -1.0)
    chip_at = lambda i: attach(params, W, jax.random.fold_in(k_nudge, i), det)

    def body(i, carry):
        s, e = carry
        p = chip_at(i)
        s_new, e_new, _, _ = VT.gs_step(M, p["theta"], p["psi"], x, y, s, e, sign * beta)
        return _tmap(lambda o, n: (1.0 - damp) * o + damp * n, (s, e), (s_new, e_new))

    e0 = tuple(jnp.zeros_like(h) for h in hs_free) + tuple(jnp.zeros_like(v) for v in z_free)
    s, e = jax.lax.fori_loop(0, T_n, body, (z_free[-1], e0))
    zv = VT.reconstruct(M, chip_at(T_n - 1)["theta"], x, s, e)
    hs, (u, s) = zv[:L], zv[L:]

    th_plain = VM.with_tensors(params, W)["theta"]
    meshed = lambda th: {k: v for k, v in VM.tensors({"theta": th, "psi": params["psi"]}).items()
                         if k != "V"}

    def pred(th):
        tv = attach({"theta": th, "psi": params["psi"]}, meshed(th), k_read, det)["theta"]
        return VT.stem_preds(tv, x, hs) + (M.u_hat(tv, s), M.s_hat(tv, u, hs[-1]))

    _, vjp = jax.vjp(pred, th_plain)
    w = 1.0 / (sign * beta * x.shape[0])
    (gt,) = vjp(tuple(w * a for a in e))
    gt = _tmap(lambda t: -t, gt)
    if cfg.get("var_pen", 0.0) > 0.0:
        def pen(th):
            tv = attach({"theta": th, "psi": params["psi"]}, meshed(th), k_read, det)["theta"]
            return cfg["var_pen"] * M.var_penalty(tv, z_free, sg(x_inj), cfg["var_target"])
        gt = _tmap(jnp.add, gt, jax.grad(pen)(th_plain))
    psi_plain = {**params["psi"], "V": W["V"]}

    def ce(ps):
        pv = attach({"theta": th_plain, "psi": ps}, {"V": ps["V"]},
                    jax.random.fold_in(k_read, 9), det)["psi"]
        return M.ce_loss(pv, z_free, y)

    loss, gpsi = jax.value_and_grad(ce)(psi_plain)
    grads = {"theta": gt, "psi": gpsi}
    G = VM.tensors(grads)
    zero = {k: jnp.zeros_like(v) for k, v in G.items()}
    aux = dict(z_free=z_free, trace=tr, loss=loss,
               acc=M.accuracy(attach(params, W, k_read, None)["psi"], z_free, y))
    return G, VM.with_tensors(grads, zero), aux


# ================================ burst ================================
def burst_schedule(spike, step, total, gain, frac=0.02):
    """Per-tensor step multipliers: only the tensor with the largest relative error
    spike (spike: name -> error after the fault / healthy error) gets gain x, annealed
    linearly to 1x at step frac * total; every other tensor, and every step after that,
    1x."""
    top = max(spike, key=spike.get)
    a = max(0.0, 1.0 - step / max(1.0, frac * total))
    return {n: (1.0 + (gain - 1.0) * a if n == top else 1.0) for n in spike}


# ================================ patches ================================
def init_patch(W, rank, key):
    """name -> {"U": (fan_in, r) zeros, "V": (C_out, r) N(0, 1/r)} per meshed tensor."""
    ks = dict(zip(sorted(W), jax.random.split(key, len(W))))
    return {n: {"U": jnp.zeros((int(np.prod(w.shape[:-1])), rank)),
                "V": jax.random.normal(ks[n], (w.shape[-1], rank)) / math.sqrt(rank)}
            for n, w in W.items()}


def add_patch(W, P):
    """W + U V^T per tensor (P None: W)."""
    if P is None:
        return W
    return {n: w + (P[n]["U"] @ P[n]["V"].T).reshape(w.shape) for n, w in W.items()}


def svd_patch(D_, rank):
    """Rank-r truncated SVD of every tensor of D_ as a patch."""
    out = {}
    for n, d in D_.items():
        m = np.asarray(d, np.float64).reshape(-1, d.shape[-1])
        u, s, vt = np.linalg.svd(m, full_matrices=False)
        out[n] = {"U": jnp.asarray(u[:, :rank] * s[:rank], jnp.float32),
                  "V": jnp.asarray(vt[:rank].T, jnp.float32)}
    return out


def _nbytes(tree):
    return int(sum(4 * np.prod(t.shape) for t in _tl.tree_leaves(tree)))


# ================================ helpers ================================
POSITIONS = {"stem0": 32 * 32, "stem1": 16 * 16, "stem2": 8 * 8, "conv1": 64, "conv2": 64,
             "V": 1}


def rails(meta, N):
    """Input rails one sample drives through each tensor's meshes per use."""
    return {n: int(np.prod(grid)) * N * POSITIONS[n] for n, (_, grid, _) in meta.items()}


def output_rms(params, W, x, T):
    """Healthy rms of each meshed tensor's output (pre-bias), for the detector
    saturation level."""
    th = VM.with_tensors(params, W)["theta"]
    out, h = {}, x
    pads = M.stem_pads(len(th["stem"]))
    for i, l in enumerate(th["stem"]):
        out[f"stem{i}"] = jnp.sqrt(jnp.mean(_conv0(h, l["w"], None, M.STEM_STRIDES[i], pads[i]) ** 2))
        h = M.stem_layer(l, M.STEM_STRIDES[i], pads[i], h)
    hs, z, x_inj, _ = settle(params, W, x, T, jax.random.PRNGKey(0), None)
    u, s = z
    out["conv1"] = jnp.sqrt(jnp.mean(_conv0(s, th["conv1"], None, 1, M.PAD) ** 2))
    out["conv2"] = jnp.sqrt(jnp.mean(_conv0(u, th["conv2"], None, 1, M.PAD) ** 2))
    hh = M.groupnorm(0.5 * (u + s), params["psi"]["g_head"], params["psi"]["bn_head"]).mean((1, 2))
    out["V"] = jnp.sqrt(jnp.mean((hh @ W["V"]) ** 2))
    return {k: float(v) for k, v in out.items()}


def ep_buffer_bytes(params, bs):
    """Digital buffers EP holds beyond inference: the error of every value node and the
    free-phase copy of every value node (h1..h3, u, s), fp32, for one batch."""
    per = 32 * 32 * 64 + 16 * 16 * 128 + 3 * 8 * 8 * 256
    return 2 * 4 * per * bs


def measure_blocks(cmd, flt, meta, N, key, det):
    """The digital twin's calibration: every block's realised matrix probed column by
    column (unit inputs), read through the detectors (shot noise and compression at the
    tensor's level when det is set). Returns name -> (nb, N, N)."""
    out = {}
    for i, (n, p) in enumerate(sorted(cmd.items())):
        g = meta[n][2]
        Bk = jax.vmap(lambda q, f: MS.build_faulty(q, f, (N, N)))(p, flt[n]) * g
        if det is not None:
            Bk = MS.detect(jax.random.fold_in(key, i), Bk, det["photons"], det["sat"][n])
        out[n] = Bk / g
    return out


def fit_offsets(cmd, Bmeas, N, steps=400, lr=1e-2):
    """Twin system identification: per-phase offsets (du, dv) and modulator gain errors
    es with build(tu + du, tv + dv, s (1 + es)) ~ Bmeas, Adam over every block at once.
    Returns (offsets name -> {"tu", "tv", "s"}, final rms misfit)."""
    out, mis = {}, {}
    for n, p in cmd.items():
        z = {k: jnp.zeros_like(v) for k, v in p.items()}

        def loss(o):
            q = {"tu": p["tu"] + o["tu"], "tv": p["tv"] + o["tv"], "s": p["s"] * (1 + o["s"])}
            Bk = jax.vmap(lambda r: MS.build(r, (N, N)))(q)
            return jnp.mean((Bk - Bmeas[n]) ** 2)

        opt = optax.adam(lr)

        @jax.jit
        def run(o, st):
            def body(_, c):
                o, st = c
                g = jax.grad(loss)(o)
                u, st = opt.update(g, st)
                return optax.apply_updates(o, u), st
            return jax.lax.fori_loop(0, steps, body, (o, st))

        o, _ = run(z, opt.init(z))
        out[n], mis[n] = o, float(jnp.sqrt(loss(o)))
    return out, mis


# ================================ training steps ================================
def make_step(method, c, meta, N, det, T, opt, gains=None, leak=None, rate=0.0, K=5):
    """The jitted step (state, x, y, key, mult) -> (state, logs) of a training method.
    state: {"cmd", "flt", "params", "opt"} plus "acc" (b2, burst) or "P" (patches).
    Drift (rate > 0) moves the fault state before every step."""
    def realised(st, key):
        flt = drift(st["flt"], jax.random.fold_in(key, 5), rate) if rate > 0 else st["flt"]
        return flt, realise(st["cmd"], flt, meta, N)

    def digital_update(st, gd, gP=None):
        tree = {"params": gd} if gP is None else {"params": gd, "P": gP}
        cur = {"params": st["params"]} if gP is None else {"params": st["params"], "P": st["P"]}
        u, o = opt.update(tree, st["opt"], cur)
        return optax.apply_updates(cur, u), o

    @jax.jit
    def step(st, x, y, key, mult):
        flt, W = realised(st, key)
        new = {**st, "flt": flt}
        if method in ("insitu", "b2", "burst"):
            G, gd, aux = ep_grads(c, st["params"], W, x, y, key, det, T)
            gp = phase_grads(st["cmd"], flt, meta, N, G)
            d = {n: {k: -gains[n][k] * mult[n] * v for k, v in q.items()} for n, q in gp.items()}
            if leak is not None:
                acc = _tmap(lambda a, u: (1.0 - leak) * a + u, st["acc"], d)
                d = _tmap(lambda a: leak * a, acc)
                new["acc"] = acc
            cmd = _tmap(jnp.add, st["cmd"], d)
            new["cmd"] = {n: {**q, "s": jnp.clip(q["s"], -1.0, 1.0)} for n, q in cmd.items()}
            n_upd = sum(jnp.sum(jnp.abs(v) > 0) for v in _tl.tree_leaves(d))
            cur, new["opt"] = digital_update(st, gd)
        elif method == "fairpatch":
            G, gd, aux = ep_grads(c, st["params"], add_patch(W, st["P"]), x, y, key, det, T)
            gP = {}
            for n, P in st["P"].items():
                G2 = G[n].reshape(-1, G[n].shape[-1])
                gP[n] = {"U": G2 @ P["V"], "V": G2.T @ P["U"]}
            cur, new["opt"] = digital_update(st, gd, gP)
            new["P"] = cur["P"]
            n_upd = sum(v.size for v in _tl.tree_leaves(gP))
        else:                                               # oracle
            Wp = add_patch(W, st["P"])
            hs_c, z_c, _, tr = settle(st["params"], Wp, x, T, jax.random.fold_in(key, 1), det)
            hs_c, z_c = sg(hs_c), sg(z_c)

            def surrogate(tr_):
                pn = VM.with_tensors(tr_["params"], add_patch(W, tr_["P"]))
                th = pn["theta"]
                h = x
                for l, f in enumerate(VT.stem_fns(th)):
                    hn = f(h)
                    h = hn + sg(hs_c[l] - hn)
                z = z_c
                for _ in range(K):
                    zn = M.block_sweep(th, z, h)
                    z = tuple(a + sg(b - a) for a, b in zip(zn, z_c))
                return M.ce_loss(pn["psi"], z, y)

            loss, g = jax.value_and_grad(surrogate)({"params": st["params"], "P": st["P"]})
            zero = {k: jnp.zeros_like(v) for k, v in VM.tensors(g["params"]).items()}
            cur, new["opt"] = digital_update(st, VM.with_tensors(g["params"], zero), g["P"])
            new["P"] = cur["P"]
            aux = dict(loss=loss, acc=M.accuracy(VM.with_tensors(st["params"], Wp)["psi"], z_c, y),
                       trace=tr)
            n_upd = sum(v.size for v in _tl.tree_leaves(g["P"]))
        new["params"] = cur["params"]
        return new, dict(loss=aux["loss"], acc=aux["acc"], n_upd=n_upd,
                         last_res=aux["trace"][-1], ring=ringing(aux["trace"]))

    return step


# ===================================== main =====================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--program", default=None,
                    help="saved programming (save_program): every run loads the same chip "
                         "settings; else program() here")
    ap.add_argument("--fault", required=True, choices=FAULTS)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--severity", type=float, default=0.05)
    ap.add_argument("--layer", default="conv1")
    ap.add_argument("--photons", type=float, default=10.0)
    ap.add_argument("--sat", type=float, default=3.0)
    ap.add_argument("--drift_rate", type=float, default=0.0)
    ap.add_argument("--sweeps", type=int, default=40)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--patch_lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--rate", type=float, default=3e-4,
                    help="in-situ methods: mean |step| per setting on the healthy chip")
    ap.add_argument("--leak", type=float, default=0.1)
    ap.add_argument("--burst_gain", type=float, default=5.0)
    ap.add_argument("--twin_steps", type=int, default=400)
    ap.add_argument("--calib", action="store_true", help="validation only, no test")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    prec = PT.check_precision()
    t_start = time.time()

    _, cfg = VT.build_preset("cifar10", args.seed, 1)
    c = {**VT.DEFAULTS, **cfg}
    with open(args.ckpt, "rb") as fh:
        params = _tmap(jnp.asarray, pickle.load(fh)["params"])
    Xtr, Ytr, Xval, Yval, Xte, Yte = PT.split(D.get_cifar10(args.data_dir or D.DEFAULT_ROOT))
    if args.smoke:
        Xtr, Ytr, Xval, Yval, Xte, Yte = Xtr[:256], Ytr[:256], Xval[:64], Yval[:64], Xte[:64], Yte[:64]
        c["bs"] = 8
    bs, N, T = c["bs"], args.N, args.sweeps
    spe = Xtr.shape[0] // bs
    total = int(round(args.epochs * spe))

    if args.program:
        with open(args.program, "rb") as fh:
            saved = pickle.load(fh)
        assert saved["N"] == N, (saved["N"], N)
        cmd0 = _tmap(jnp.asarray, saved["cmd"])
        meta = {n: (tuple(a), tuple(b), float(g)) for n, (a, b, g) in saved["meta"].items()}
    else:
        cmd0, meta = program(params, N)
    W_t = realise(cmd0, None, meta, N)
    prog_err = {n: float(jnp.max(jnp.abs(W_t[n] - w))) for n, w in VM.tensors(params).items()}
    assert max(prog_err.values()) < 1e-4, prog_err
    key = jax.random.PRNGKey(1000 + args.seed)
    k_fault, k_data, k_eval, k_det, k_twin = jax.random.split(key, 5)
    flt0 = make_faults(cmd0, N, args.fault, args.severity, args.layer, k_fault)
    det = None
    if args.fault == "shot":
        rms = output_rms(params, W_t, Xval[:256], T)
        det = {"photons": args.photons, "sat": {n: args.sat * v for n, v in rms.items()}}
    rate_fault = args.drift_rate if args.fault == "drift" else 0.0
    chunk = min(1000, Xval.shape[0])
    evs = {"val": make_eval(Xval, Yval, T, det, jax.random.fold_in(k_eval, 0), chunk)}
    if not args.calib:
        evs["test"] = make_eval(Xte, Yte, T, det, jax.random.fold_in(k_eval, 1), chunk)
    ev_clean = {s: make_eval(X, Y, T, None, jax.random.fold_in(k_eval, 2), chunk)
                for s, X, Y in (("val", Xval, Yval), ("test", Xte, Yte))
                if s == "val" or not args.calib}

    def measure(p, W, splits=None, evals=None):
        evals = evals or evs
        return {s: e(p, W) for s, e in evals.items() if splits is None or s in splits}

    R = rails(meta, N)
    R_stem = sum(R[f"stem{i}"] for i in range(3))
    R_loop = R["conv1"] + R["conv2"]
    T_n = int(c["nudge"]["T"])
    rail_uses_step = bs * ((R_stem + T * R_loop) + 2 * T_n * (R_stem + R_loop)
                           + 2 * (R_stem + R_loop) + 2 * R["V"])
    photon_level = args.photons if det is not None else 1.0
    rec = dict(args=vars(args), matmul_precision=prec, N=N, sweeps=T, steps_per_epoch=spe,
               budget_steps=total, n_settings=n_settings(cmd0),
               mesh_cost={n: VM.mesh_cost(s, N) for n, (s, _, _) in meta.items()},
               det=det, commit=None, split=PT.SPLIT, program=args.program,
               prog_max_err=prog_err)
    rec["healthy"] = measure(params, W_t, evals=ev_clean)
    W_f = realise(cmd0, flt0, meta, N)
    rec["checksum"] = {n: float(jnp.sum(jnp.abs(w))) for n, w in W_f.items()}
    rec["prog_checksum"] = float(sum(jnp.sum(jnp.abs(q["tu"])) + jnp.sum(jnp.abs(q["tv"]))
                                     for q in cmd0.values()))
    rec["faulted"] = measure(params, W_f)
    print(f"[heal {args.fault}/{args.method}] healthy={rec['healthy']} faulted={rec['faulted']}",
          flush=True)

    def drift_only(flt, steps, r, k):
        f = jax.jit(lambda fl, kk: drift(fl, kk, r))
        for i in range(steps):
            flt = f(flt, jax.random.fold_in(k, i))
        return flt

    # ------------------------------ one-shot methods ------------------------------
    if args.method in ("none", "twin", "static"):
        sram, chip_updates, patch = {"total": 0}, 0, None
        cmd = cmd0
        # Calibration probes (N unit inputs per block) average repeats up to the photon
        # budget of one training window, so the calibration and the training methods
        # spend the same photons.
        cal_uses = int(sum(p["s"].size * N for p in cmd0.values()))
        det_cal = None
        if det is not None:
            rep = max(1.0, total * rail_uses_step / cal_uses)
            det_cal = {**det, "photons": det["photons"] * rep}
            rec["calib_repeats"] = rep
        if args.method == "twin":
            Bm = measure_blocks(cmd0, flt0, meta, N, k_twin, det_cal)
            off, mis = fit_offsets(cmd0, Bm, N, steps=args.twin_steps)
            cmd = {n: {"tu": cmd0[n]["tu"] - off[n]["tu"], "tv": cmd0[n]["tv"] - off[n]["tv"],
                       "s": jnp.clip(cmd0[n]["s"] / (1 + off[n]["s"]), -1, 1)} for n in cmd0}
            nb = _nbytes(Bm)
            sram = dict(measured_blocks=nb, target_blocks=nb, offsets=_nbytes(off),
                        fit_adam=2 * _nbytes(off))
            sram["total"] = sum(sram.values())
            chip_updates = n_settings(cmd0)
            rec["twin_misfit"] = mis
            rec["calib_rail_uses"] = cal_uses
        if args.method == "static":
            Bm = measure_blocks(cmd0, flt0, meta, N, k_twin, det_cal)
            Wm = {n: meta[n][2] * VM.from_blocks(Bm[n].reshape(meta[n][1] + (N, N)), meta[n][0])
                  for n in Bm}
            patch = svd_patch({n: W_t[n] - Wm[n] for n in W_t}, args.rank)
            sram = dict(patch_fp32=_nbytes(patch), target_copy_peak=_nbytes(W_t),
                        measured_copy_peak=_nbytes(Wm))
            sram["total"] = sum(sram.values())
            sram["resident"] = sram["patch_fp32"]
            rec["calib_rail_uses"] = cal_uses
        W0 = add_patch(realise(cmd, flt0, meta, N), patch)
        rec["t0"] = measure(params, W0)
        if args.method == "none":
            rec["settle2x_t0"] = {s: make_eval(X, Y, 2 * T, det, jax.random.fold_in(k_eval, i), chunk)(params, W0)
                                  for i, (s, X, Y) in enumerate((("val", Xval, Yval), ("test", Xte, Yte)))
                                  if s == "val" or not args.calib}
        r = rate_fault if args.method != "static" else (rate_fault or args.drift_rate)
        flt = flt0
        if r > 0:
            flt = drift_only(flt0, total, r, jax.random.fold_in(k_data, 99))
        W1 = add_patch(realise(cmd, flt, meta, N), patch)
        rec["final"] = measure(params, W1) if r > 0 else rec["t0"]
        if args.method == "none" and r > 0:
            rec["settle2x_final"] = {s: make_eval(X, Y, 2 * T, det, jax.random.fold_in(k_eval, i), chunk)(params, W1)
                                     for i, (s, X, Y) in enumerate((("val", Xval, Yval), ("test", Xte, Yte)))
                                     if s == "val" or not args.calib}
        rec.update(sram=sram, chip_updates=chip_updates, drift_rate_applied=r,
                   photons=0.0, wall_s=time.time() - t_start)
        return rec

    # ------------------------------ training methods ------------------------------
    warm = lambda lr: (lambda k: lr * jnp.minimum(1.0, (k + 1) / 50))
    adam = lambda lr: optax.chain(optax.add_decayed_weights(c["wd"]), optax.adam(warm(lr)))
    dig_n = sum(int(v.size) for v in _tl.tree_leaves(params)) - sum(
        int(v.size) for v in VM.tensors(params).values())
    sram = dict(digital_adam=8 * dig_n)
    aug = jax.jit(lambda k, idx: (D.augment(k, Xtr[idx]), Ytr[idx]))
    st = {"cmd": cmd0, "flt": flt0, "params": params}
    gains, leak, spike, mult_log = None, None, None, []
    if args.method in ("insitu", "b2", "burst"):
        opt = optax.chain(optax.clip_by_global_norm(1.0), adam(args.lr))
        st["opt"] = opt.init({"params": params})
        gfn = jax.jit(lambda f, x, y, k: (lambda W: phase_grads(
            cmd0, f, meta, N, ep_grads(c, params, W, x, y, k, det, T)[0]))(realise(cmd0, f, meta, N)))
        nf = no_fault_like(flt0)
        lev_h, lev_f, gsum = [], [], None
        nb = min(8, spe)
        for i in range(nb):
            x, y = Xtr[i * bs:(i + 1) * bs], Ytr[i * bs:(i + 1) * bs]
            gh = gfn(nf, x, y, jax.random.fold_in(k_data, 10_000 + i))
            gsum = _tmap(jnp.abs, gh) if gsum is None else _tmap(lambda a, b: a + jnp.abs(b), gsum, gh)
            lev_h.append({n: float(jnp.mean(jnp.abs(jnp.concatenate([q["tu"].ravel(), q["tv"].ravel()]))))
                          for n, q in gh.items()})
            if args.method == "burst":
                gf = gfn(flt0, x, y, jax.random.fold_in(k_data, 20_000 + i))
                lev_f.append({n: float(jnp.mean(jnp.abs(jnp.concatenate([q["tu"].ravel(), q["tv"].ravel()]))))
                              for n, q in gf.items()})
        gains = {}
        for n, q in gsum.items():
            mph = float(jnp.mean(jnp.concatenate([q["tu"].ravel(), q["tv"].ravel()]))) / nb
            ms = float(jnp.mean(q["s"])) / nb
            gains[n] = {"tu": args.rate / (mph + 1e-30), "tv": args.rate / (mph + 1e-30),
                        "s": args.rate / (ms + 1e-30)}
        rec["gains"] = gains
        sram.update(step_gains=4 * 2 * len(gains), ep_buffers=ep_buffer_bytes(params, bs))
        if args.method in ("b2", "burst"):
            leak = args.leak
            st["acc"] = _tmap(jnp.zeros_like, cmd0)
            rec["accumulator_bytes_if_digital"] = _nbytes(cmd0)
        if args.method == "burst":
            hl = {n: np.mean([d[n] for d in lev_h]) for n in lev_h[0]}
            fl = {n: np.mean([d[n] for d in lev_f]) for n in lev_f[0]}
            spike = {n: fl[n] / (hl[n] + 1e-30) for n in hl}
            rec["burst"] = dict(healthy_err=hl, faulted_err=fl, spike=spike,
                                fired=max(spike, key=spike.get), gain=args.burst_gain)
            sram["burst_state"] = 4 * 3 * len(spike)
        rec["calib_rail_uses"] = int(nb * (2 if spike else 1) * rail_uses_step)
    else:
        P = init_patch(W_t, args.rank, jax.random.fold_in(k_data, 7))
        st["P"] = P
        lab = {"params": _tmap(lambda _: "d", params), "P": _tmap(lambda _: "p", P)}
        opt = optax.chain(optax.clip_by_global_norm(1.0),
                          optax.multi_transform({"d": adam(args.lr), "p": adam(args.patch_lr)}, lab))
        st["opt"] = opt.init({"params": params, "P": P})
        sram.update(patch_fp32=_nbytes(P), patch_adam=2 * _nbytes(P))
        if args.method == "fairpatch":
            sram["ep_buffers"] = ep_buffer_bytes(params, bs)
        else:
            sram["realised_copy"] = _nbytes(W_t)
            sram["backprop_activations"] = 4 * bs * (32 * 32 * 64 + 16 * 16 * 128 + 8 * 8 * 256
                                                     + (5 + 1) * 2 * 8 * 8 * 256)
    sram["total"] = sum(v for k, v in sram.items() if k != "total")
    rec["sram"] = sram
    step = make_step(args.method, c, meta, N, det, T, opt, gains, leak, rate_fault)
    ones = {n: 1.0 for n in meta}

    evals = sorted({max(1, round(0.01 * total))} | {min(total, spe * e) for e in range(1, math.ceil(args.epochs) + 1)})
    hist, n_upd, diverged = [], 0, None
    t0 = time.time()
    s = 0
    while s < total:
        k_ep = jax.random.fold_in(k_data, s // spe)
        perm = jax.random.permutation(k_ep, Xtr.shape[0])
        for i in range(spe):
            if s >= total:
                break
            ka, ks = jax.random.split(jax.random.fold_in(k_ep, 1 + i))
            x, y = aug(ka, perm[i * bs:(i + 1) * bs])
            mult = burst_schedule(spike, s, total, args.burst_gain) if spike else ones
            if spike and s % max(1, total // 200) == 0:
                mult_log.append([s, mult])
            st, logs = step(st, x, y, ks, mult)
            n_upd += int(logs["n_upd"])
            s += 1
            if s not in evals:
                continue
            row = dict(step=s, budget_frac=s / total, loss=float(logs["loss"]),
                       train_acc=float(logs["acc"]), last_res=float(logs["last_res"]),
                       ring=float(logs["ring"]), train_sec=time.time() - t0, updates=n_upd)
            if not math.isfinite(row["loss"]):
                diverged = s
                hist.append(row)
                break
            Wc = realise(st["cmd"], st["flt"], meta, N)
            row["val"] = measure(st["params"], add_patch(Wc, st.get("P")), splits=("val",))["val"]
            hist.append(row)
            print(f"[heal {args.fault}/{args.method}] {row}", flush=True)
        if diverged:
            break
    Wc = add_patch(realise(st["cmd"], st["flt"], meta, N), st.get("P"))
    rec.update(hist=hist, diverged_step=diverged, train_sec=time.time() - t0,
               final=measure(st["params"], Wc), chip_updates=n_upd if args.method in
               ("insitu", "b2", "burst") else 0, digital_updates=n_upd if "P" in st else 0,
               steps=s, rail_uses=s * rail_uses_step,
               photons=s * rail_uses_step * photon_level if det is not None else None,
               burst_log=mult_log or None, wall_s=time.time() - t_start)
    return rec


def no_fault_like(flt):
    """A healthy fault state with the shapes of flt."""
    return _tmap(jnp.zeros_like, flt)


if __name__ == "__main__":
    import json
    print(json.dumps(main(), indent=1, default=str))
