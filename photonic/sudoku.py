"""The recursive Sudoku model (recursive/model.py, 105k parameters) with its four ring
matrices Wt1, Wt2, Wc1, Wc2 programmed as beam-splitter meshes, and its healthy training.

Modes. "dense": the ring matrices are ordinary weights (the recursive recipe). "mesh":
each ring matrix is a photonic.mesh parameter set {"tu", "tv", "s"} of the matrix's
stored (fan_in, fan_out) shape; `realise` builds the dense matrices, and every other
leaf (stem, biases, Wy, readout) stays digital. Both modes train with the same loop:
recursive.ep.stage_grads computes the EP gradient with respect to the dense ring
matrices, and in mesh mode it is pulled back to phases and modulators through the mesh
(jax.vjp of photonic.mesh.build). The contrast is linear in dE/dW and the mesh Jacobian
is the same at z+ and z-, so this is exactly the EP gradient in phase space. The
spectral cap of the recipe is |s| <= cap on the modulators (the spectral norm of a mesh),
weight decay acts on the modulators but not on phases.

Split. Validation is a fixed slice of the training puzzles (VAL_SLICE), never trained
on; training draws from the remaining 178,000 boards. Test is a fixed slice of the
official test split (TEST_SLICE), scored once per final configuration.

    python -m photonic.sudoku --mode mesh --seed 0 --out runs/photonic/sudoku/mesh_s0 \
        [--set epochs=1 ep_size=256 ...]
"""
import argparse
import functools
import json
import math
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from photonic import mesh as MS
from recursive import ep as EP
from recursive import model as M
from recursive import optimizers as OPT
from recursive import pipeline as PL
from sudoku import data as SD

# vision.recipes is never imported here, but every entry point still sets and asserts
# full fp32 matmuls after its imports (runbook hygiene rule 2).
jax.config.update("jax_default_matmul_precision", "highest")

MIX = M.MIX_MATS
VAL_SLICE = (178000, 180000)        # rows of train.npz held out as validation
TEST_SLICE = (0, 2000)              # rows of test.npz scored as test
RES_TOL = 1e-3                      # settling criterion (recursive.evaluate)

# The shortened recipe shared by the dense and the mesh model (the paper recipe takes
# ~7 h per run on an H100). Keys not listed keep recursive.pipeline.DEFAULTS.
# Fixed before any mesh result: 12 epochs (~45 min on an L40S), so the primary metric is
# per-cell accuracy at the last stage (a short-trained model solves few whole boards);
# board accuracy is reported alongside.
SHORT = dict(epochs=12, ep_size=8000, T_free=200, T_free_warm=40, T_nudg=250,
             n_sup_min=2, n_sup_max=8, prune_sched="", eval_stages=8, report_every=3,
             n_valid=2000)

SHAPES = {}


def assert_precision():
    """Runbook rule 2: every run checks full-precision matmuls before computing."""
    p = jax.config.jax_default_matmul_precision
    assert p == "highest", f"matmul precision is {p!r}, not 'highest'"


def configure(cfg):
    """recursive.model.configure plus the ring-matrix shapes (fan_in, fan_out)."""
    M.configure(cfg)
    C = int(cfg["C"])
    SHAPES.update(Wt1=(M.P, M.D_T), Wt2=(M.D_T, M.P), Wc1=(C, M.D_C), Wc2=(M.D_C, C))


EXTRA = dict(phase_lr_scale=1.0)    # mesh-only key: the phases' learning-rate multiplier


def make_cfg(over=None, seed=0):
    over = over or {}
    cfg = PL.merge_cfg({**PL.DEFAULTS, **SHORT, **over, "seed": seed})
    return {**cfg, **{k: over.get(k, v) for k, v in EXTRA.items()}}


def load_data(data_dir):
    """(train, val, test) as (puzzles, solutions) int32 pairs, per VAL_SLICE / TEST_SLICE."""
    tp, ts = SD.load_split("train", data_dir)
    te_p, te_s = SD.load_split("test", data_dir)
    a, b = VAL_SLICE
    keep = np.r_[0:a, b:tp.shape[0]]
    return ((tp[keep], ts[keep]), (tp[a:b], ts[a:b]),
            (te_p[TEST_SLICE[0]:TEST_SLICE[1]], te_s[TEST_SLICE[0]:TEST_SLICE[1]]))


# ------------------------------- params -------------------------------
def init_params(key, cfg, mode):
    """recursive.model.init_params capped at cfg["cap"]; in mesh mode the ring matrices
    are replaced by meshes whose modulators carry the singular values of the same
    1/sqrt(fan_in) * gain draw, clipped to the cap."""
    p = M.project_spectral(M.init_params(key, cfg), cap=cfg["cap"], n_iter=8)
    if mode == "mesh":
        th = dict(p["theta"])
        for k, kk in zip(MIX, jax.random.split(jax.random.fold_in(key, 7), len(MIX))):
            th[k] = MS.spectral_clip(MS.init_mesh(kk, *SHAPES[k], gain=cfg["gain"]),
                                     cfg["cap"])
        p = {**p, "theta": th}
    return p


def realise(theta, mode, faults=None):
    """Dense theta: in mesh mode every ring matrix is built from its (faulty) mesh."""
    if mode == "dense":
        return theta
    th = dict(theta)
    for k in MIX:
        q = theta[k] if faults is None else MS.effective(theta[k], faults[k])
        th[k] = MS.build(q, SHAPES[k])
    return th


def cap_params(params, mode, cap):
    if mode == "dense":
        return M.project_spectral(params, cap=cap, n_iter=8)
    th = dict(params["theta"])
    for k in MIX:
        th[k] = MS.spectral_clip(th[k], cap)
    return {**params, "theta": th}


def count(params, mode):
    """Scalars a model holds: digital leaves plus the active mesh parameters."""
    n = 0
    for k, v in params["theta"].items():
        n += (MS.count_params(SHAPES[k]) if (mode == "mesh" and k in MIX) else v.size)
    return int(n + sum(a.size for a in jax.tree_util.tree_leaves(params["psi"])))


def build_optimizer(cfg, total_steps, params, mode):
    """recursive.optimizers.build_optimizer with weight decay masked off the phases."""
    sched, _ = OPT.build_schedule(cfg, total_steps)
    mask = jax.tree_util.tree_map_with_path(
        lambda path, _: not any(getattr(p, "key", None) in ("tu", "tv") for p in path), params)
    return optax.chain(optax.clip_by_global_norm(1.0),
                       optax.add_decayed_weights(cfg["wd"], mask=mask),
                       optax.adam(sched, b1=0.9))


EP_KEYS = ("T_free", "T_free_warm", "T_nudg", "m", "lr_h", "mom", "beta", "var_pen",
           "var_target", "prune_keep", "y_rate")


@functools.partial(jax.jit, static_argnames=("opt", "cold", "prune_k", "cfgt", "mode"))
def _train_step(params, opt_state, x, y_lab, y_carry, z_warm, key, *, opt, cold, prune_k,
                cfgt, mode):
    c = dict(cfgt)
    th = params["theta"]
    if mode == "mesh":
        dense_mix, pull = jax.vjp(lambda m: {k: MS.build(m[k], SHAPES[k]) for k in MIX},
                                  {k: th[k] for k in MIX})
        dense_th = {**th, **dense_mix}
    else:
        dense_th = th
    grads, z_free, y_new, logs = EP.stage_grads(
        {"theta": dense_th, "psi": params["psi"]}, x, y_lab, y_carry, z_warm, key,
        cold=cold, prune_k=prune_k, cfg={k: c[k] for k in EP_KEYS})
    if mode == "mesh":
        gmix = pull({k: grads["theta"][k] for k in MIX})[0]
        grads = {**grads, "theta": {**grads["theta"], **gmix}}
    updates, opt_state = opt.update(grads, opt_state, params)
    new = optax.apply_updates(params, updates)
    thn = dict(new["theta"])
    for scale, leaves in ((c["tok_lr_scale"], M.TOK_LEAVES), (c["chan_lr_scale"], M.CHAN_LEAVES)):
        for k in leaves:
            thn[k] = jax.tree_util.tree_map(lambda o, n: o + scale * (n - o), th[k], thn[k])
    if mode == "mesh" and c["phase_lr_scale"] != 1.0:
        for k in MIX:
            thn[k] = {**thn[k], **{q: th[k][q] + c["phase_lr_scale"] * (thn[k][q] - th[k][q])
                                   for q in ("tu", "tv")}}
    new = cap_params({**new, "theta": thn}, mode, c["cap"])
    logs["gnorm_theta"] = optax.global_norm(grads["theta"])
    return new, opt_state, y_new, z_free, logs


def evaluate(params, mode, puzzles, solutions, cfg, stages=None, chunk=1000):
    """Noise-free free chain on the (healthy) chip: per-stage (cell, board) accuracy and,
    at the last stage, the settled fraction (one-sweep residual < RES_TOL) and the board
    accuracy of settled and unsettled boards."""
    stages = stages or int(cfg["eval_stages"])
    p = {"theta": realise(params["theta"], mode), "psi": params["psi"]}
    labels = np.asarray(solutions) - 1
    cell, board, res = [], [], []
    for i in range(0, puzzles.shape[0], chunk):
        out = PL.chain(p, jnp.asarray(puzzles[i:i + chunk]), stages, cfg)
        pred = np.asarray(out["probs"]).argmax(-1)
        ok = pred == labels[i:i + chunk][None]
        cell.append(ok.mean(2))
        board.append(ok.all(2))
        res.append(np.asarray(out["res"]))
    cell, board, res = (np.concatenate(a, 1) for a in (cell, board, res))
    settled = res[-1] < RES_TOL
    return dict(cell=float(cell[-1].mean()), board=float(board[-1].mean()),
                stage_board=[round(float(v), 4) for v in board.mean(1)],
                settled=float(settled.mean()),
                board_settled=float(board[-1][settled].mean()) if settled.any() else None,
                board_unsettled=float(board[-1][~settled].mean()) if (~settled).any() else None)


def save(path, params, cfg, mode, **meta):
    d = {"params": jax.tree_util.tree_map(np.asarray, params), "cfg": cfg, "mode": mode, **meta}
    with open(path + ".tmp", "wb") as f:
        pickle.dump(d, f)
    os.replace(path + ".tmp", path)


def load(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    return jax.tree_util.tree_map(jnp.asarray, d["params"]), d["cfg"], d["mode"], d


def train(cfg, mode, data, outdir, log=print):
    """The recursive deep-supervision loop (recursive.pipeline.train) in either mode, on
    the training rows only; the checkpoint is banked on validation cell accuracy."""
    assert_precision()
    configure(cfg)
    os.makedirs(outdir, exist_ok=True)
    (PTR, STR), (PVA, SVA), _ = data
    PTR, STR = jnp.asarray(PTR), jnp.asarray(STR)
    PVA, SVA = PVA[:int(cfg["n_valid"])], SVA[:int(cfg["n_valid"])]
    BS = int(cfg["bs"])
    spe = min(PTR.shape[0], int(cfg["ep_size"])) // BS
    total = int(round(cfg["epochs"] * spe * (cfg["n_sup_min"] + cfg["n_sup_max"]) / 2.0))
    params = init_params(jax.random.PRNGKey(int(cfg["seed"])), cfg, mode)
    opt = build_optimizer(cfg, total, params, mode)
    opt_state = opt.init(params)
    cfgt = tuple(sorted((k, v) for k, v in cfg.items()))
    y0 = jnp.zeros((BS, M.P, int(cfg["C"])))
    z0 = M.init_state(realise(params["theta"], mode), y0)
    rng = np.random.default_rng(int(cfg["seed"]))
    key = jax.random.PRNGKey(int(cfg["seed"]) + 1)
    ema = OPT.EMA(cfg["ema"]) if cfg["ema"] > 0 else None
    augment = functools.partial(SD.augment_batch, N=cfg["N"])
    hist, bank, t0 = [], -1.0, time.time()
    s_trains = []
    log(f"[{mode}] params={count(params, mode)} steps={total} cfg={json.dumps(cfg)}")
    for ep in range(int(cfg["epochs"])):
        key, kp = jax.random.split(key)
        perm = jax.random.permutation(kp, PTR.shape[0])
        te, logs_ep = time.time(), []
        for i in range(spe):
            idx = perm[i * BS:(i + 1) * BS]
            key, ka = jax.random.split(key)
            px, sx = augment(ka, PTR[idx], STR[idx])
            y_c, z_w = y0, z0
            for n in range(PL.draw_n_loops(cfg, rng)):
                key, ks = jax.random.split(key)
                params, opt_state, y_c, z_w, lg = _train_step(
                    params, opt_state, px, sx - 1, y_c, z_w, ks, opt=opt, cold=(n == 0),
                    prune_k=0, cfgt=cfgt, mode=mode)
                if ema is not None:
                    ema.update(params)
                logs_ep.append(lg)
        lg = {k: float(np.mean([float(d[k]) for d in logs_ep])) for k in logs_ep[0]}
        s_train = time.time() - te
        s_trains.append(round(s_train, 1))
        log(f"[{mode}] ep{ep+1} train {s_train:.1f}s loss {lg['loss']:.4f}")
        if not math.isfinite(lg["loss"]):
            log(f"[{mode}] ep{ep+1} non-finite loss, stop")
            break
        if (ep + 1) % int(cfg["report_every"]) == 0 or ep == 0 or ep + 1 == cfg["epochs"]:
            ev_p = cap_params(ema.corrected(), mode, cfg["cap"]) if ema else params
            ev = evaluate(ev_p, mode, PVA, SVA, cfg)
            row = dict(ep=ep + 1, **ev, loss=round(lg["loss"], 4), s_train=round(s_train, 1),
                       s_ep=round(time.time() - te, 1),
                       t_wall=round(time.time() - t0, 1))
            hist.append(row)
            if ev["cell"] > bank:
                bank = ev["cell"]
                save(os.path.join(outdir, "best.pkl"), ev_p, cfg, mode, ep=ep + 1, val=ev)
            log(f"[{mode}] {json.dumps(row)}")
    out = dict(mode=mode, cfg=cfg, hist=hist, best_val_cell=bank, n_params=count(params, mode),
               wall_s=time.time() - t0, s_train_per_epoch=s_trains)
    with open(os.path.join(outdir, "log.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dense", "mesh"), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_dir", default=SD.RRN_DIR)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="+", action="extend", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    over = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            over[k] = json.loads(v)
        except ValueError:
            over[k] = v
    cfg = make_cfg(over, a.seed)
    return train(cfg, a.mode, load_data(a.data_dir), a.out, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
