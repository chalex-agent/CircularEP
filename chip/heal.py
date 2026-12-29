"""Healing runs of runbook step 5: one damage event on a trained chip, then one recovery
method for a fixed budget, with recovery measured along the way.

Data. The last 45k CIFAR-10 training images train; the first 5k (--val) are held out
for tuning and early stopping, and the test set is only reported. (The healthy
checkpoint was trained on all 50k, so its validation accuracy is training accuracy:
the held-out images are new to the healing run, not to the model.)

Methods (--method), all from the same checkpoint and the same batch order:

    none    do nothing: the damaged chip with normal settling, and with 2x settling
            (Anderson 80 iterations instead of 40), both measured before any training
    A       Mode A healing: master copy + Adam on every tensor, spectral projection
            (chip.train.make_train_step)
    B1, B2  Mode B healing (chip.devices): device pulses only on the crossbar, the
            local penalty instead of the projection; the digital tensors keep Adam.
            The per-tensor pulse gains are set on the healthy chip before the damage
            (mean |dk| = --b_rate over 8 healthy batches), a hardware setting the
            damage does not retune. --burst adds the error-triggered burst (Burst)
    patch   rank-r digital low-rank patch per crossbar tensor, W_chip + U V^T (U zero,
            V random at the start), devices fixed; trained physics-aware: the forward
            pass (free phase) runs on the damaged chip plus patch, the gradient is
            backpropagated through the nominal weights (the healthy deployed chip plus
            patch) at the chip's activations: straight-through through the encoder,
            and --pat_sweeps block sweeps of the loop at the chip's fixed point (a
            truncated implicit gradient). The digital tensors train with it.

Schedule. Fine-tuning, no restart to a full learning rate: Adam with a 50-step linear
warmup to a constant rate, --lr for the digital tensors (and the master copy in Mode
A), --patch_lr for the patch.

Budget and measurements. --epochs of the 45k images. Accuracy and the convergence
fraction (share of samples whose free phase passes the 1e-3 residual gate,
chip.converge) are measured on the validation and test sets at 1% of the budget and
after every epoch; every evaluation reads the same per-chunk chip noise draws. The run
stops early once the validation recovery (acc - acc_damaged) / (acc_healthy -
acc_damaged) reaches --stop_frac. Pulses (chip.devices counters) and SRAM bytes are
reported per run.

    python -m chip.heal --init_ckpt PKL --mismatch 0.3 --branches 0 --wq_bits 3
                        --dyn_noise 0.01 --damage focal --severity 0.2 --method B1
                        --b_rate 1e-5 [--burst] [--epochs 10] [--calib]
"""
import argparse
import dataclasses
import math
import pickle
import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax

from core import ep as E
from vision import data as D
from vision import model as M
from vision import train as VT
from chip import devices as DV
from chip import train as CT
from chip.damage import KINDS, DamageConfig, make_damage, drift_rate, fault_stats, xbar_names
from chip.devices import ModeBConfig
from chip.sim import ChipConfig, init_mask, phys_map, dyn, is_xbar

_tl = jax.tree_util
_tmap = _tl.tree_map
sg = jax.lax.stop_gradient

METHODS = ("none", "A", "B1", "B2", "patch")
# Direct neighbours of each crossbar tensor: x -> stem0 -> h1 -> stem1 -> h2 -> stem2 ->
# h3 -> conv2 (s_hat, reads u and h3) <-> conv1 (u_hat, reads s).
NEIGHBOURS = {"stem0": ("stem1",), "stem1": ("stem0", "stem2"), "stem2": ("stem1", "conv2"),
              "conv1": ("conv2",), "conv2": ("conv1", "stem2")}
GATE_TOL = 1e-3


def adjacency(names):
    """0/1 neighbour matrix of the crossbar tensors in `names` order (xbar_names)."""
    return tuple(tuple(int(b in NEIGHBOURS[a]) for b in names) for a in names)


@dataclass(frozen=True)
class Burst:
    """Error-triggered burst: pulse strength x gain on a tensor whose running local
    error (EMA with rate alpha of its mean |EP gradient|) exceeds its healthy threshold,
    and on its neighbours (adj, see adjacency); x lock on the others (0: calm tensors
    stay locked)."""
    adj: tuple
    gain: float = 5.0
    lock: float = 0.0
    alpha: float = 0.02


def merge_xbar(theta, W):
    """theta's digital tensors with W's crossbar tensors."""
    return _tmap(lambda t, w: w if is_xbar(t) else t, theta, W)


def digital(tree):
    return _tmap(lambda u: jnp.zeros_like(u) if is_xbar(u) else u, tree)


def init_patch(theta, rank, key):
    """[{"U": (fan_in, r) zeros, "V": (C_out, r) N(0, 1/r)}] per crossbar tensor."""
    xb = [t for t in _tl.tree_leaves(theta) if is_xbar(t)]
    ks = jax.random.split(key, len(xb))
    return [{"U": jnp.zeros((int(np.prod(t.shape[:-1])), rank)),
             "V": jax.random.normal(k, (t.shape[-1], rank)) / math.sqrt(rank)}
            for t, k in zip(xb, ks)]


def add_patch(W, P):
    """W with U V^T added to every crossbar tensor (P None: W)."""
    if P is None:
        return W
    leaves, tdef = _tl.tree_flatten(W)
    out, j = [], 0
    for t in leaves:
        if is_xbar(t):
            t = t + (P[j]["U"] @ P[j]["V"].T).reshape(t.shape)
            j += 1
        out.append(t)
    return _tl.tree_unflatten(tdef, out)


def make_patch_step(cfg, opt, cc, W_chip, W_nom, K):
    """Physics-aware training step of the patch (see the module docstring); params =
    {"theta" (digital tensors used), "psi", "P"}."""
    free_cfg = cfg["free"]

    @jax.jit
    def step(params, opt_state, x, y, key):
        theta, psi, P = params["theta"], params["psi"], params["P"]
        th_f = add_patch(dyn(merge_xbar(theta, W_chip), jax.random.fold_in(key, 1), cc,
                             "free"), P)
        hs_c = VT.stem_forward(th_f, x)
        z_c = E.free_phase(M, th_f, hs_c[-1], free_cfg)
        hs_c, z_c = sg(hs_c), sg(z_c)

        def surrogate(tr):
            Wn = add_patch(merge_xbar(tr["theta"], W_nom), tr["P"])
            h = x
            for l, f in enumerate(VT.stem_fns(Wn)):
                hn = f(h)
                h = hn + sg(hs_c[l] - hn)
            z = z_c
            for _ in range(K):
                zn = M.block_sweep(Wn, z, h)
                z = tuple(a + sg(b - a) for a, b in zip(zn, z_c))
            return M.ce_loss(tr["psi"], z, y)

        loss, g = jax.value_and_grad(surrogate)(params)
        g = {**g, "theta": digital(g["theta"])}
        updates, opt_state = opt.update(g, opt_state, params)
        updates = {**updates, "theta": digital(updates["theta"])}
        params = optax.apply_updates(params, updates)
        return params, opt_state, {"loss": loss, "acc": M.accuracy(psi, z_c, y)}

    return step


def make_evaluator(cc, mask, X, Y, chunk=1000):
    """(acc, convergence fraction) over (X, Y) of chip weights W (+ digital patch P),
    with free phase free_cfg; chunk i reads the chip draw fold_in(base, i), the same for
    every call."""
    base = jax.random.fold_in(jax.random.PRNGKey(cc.seed), 104729)

    def one(W, P, psi, x, y, k, T):
        th = add_patch(dyn(W, k, cc, "eval"), P)
        x_inj = M.embed(th, x)
        z = E.free_phase(M, th, x_inj, dict(solver="anderson", reduced=True, m=9, T=T))
        _, r = E.free_phase_mask(M, th, z, x_inj, 1.0)
        ok, conv = jnp.argmax(M.readout_z(psi, z), -1) == y, r < GATE_TOL
        return jnp.sum(ok), jnp.sum(conv), jnp.sum(ok & conv)

    one = jax.jit(one, static_argnums=6)

    def ev(W, P, psi, T=40):
        n_ok = n_conv = n_both = 0
        for i, j in enumerate(range(0, X.shape[0], chunk)):
            a, c, b = one(W, P, psi, X[j:j + chunk], Y[j:j + chunk], jax.random.fold_in(base, i), T)
            n_ok, n_conv, n_both = n_ok + int(a), n_conv + int(c), n_both + int(b)
        return n_ok / X.shape[0], n_conv / X.shape[0], n_both / X.shape[0]

    return ev


def _gains(dev, grads, W, mask, cc, bc, key):
    """Pulse gains averaged over healthy gradients (one DV.update per gradient, levels
    discarded)."""
    upd = jax.jit(lambda d, g, k: DV.update(d, g, W, mask, cc, bc, k)[0]["gain"])
    gs = [upd({**dev, "cal": jnp.zeros(())}, g, jax.random.fold_in(key, i))
          for i, g in enumerate(grads)]
    gain = _tmap(lambda *a: sum(a) / len(a), *gs)
    return {**dev, "gain": gain, "cal": jnp.ones(())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--init_ckpt", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--mismatch", type=float, default=0.0)
    ap.add_argument("--mm_dist", default="gauss", choices=("gauss", "uniform"))
    ap.add_argument("--branches", type=float, default=-1.0)
    ap.add_argument("--wq_bits", type=int, default=0)
    ap.add_argument("--dyn_noise", type=float, default=0.0)
    ap.add_argument("--chip_seed", type=int, default=0)
    ap.add_argument("--damage", default="none", choices=KINDS)
    ap.add_argument("--severity", type=float, default=0.0)
    ap.add_argument("--focal_layer", default="conv1")
    ap.add_argument("--damage_seed", type=int, default=0)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--val", type=int, default=5000)
    ap.add_argument("--stop_frac", type=float, default=0.9)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--patch_lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--b_rate", type=float, default=1e-5)
    ap.add_argument("--b_leak", type=float, default=ModeBConfig.leak)
    ap.add_argument("--b_thresh", type=float, default=ModeBConfig.thresh)
    ap.add_argument("--b_pen", type=float, default=ModeBConfig.pen)
    ap.add_argument("--burst", action="store_true")
    ap.add_argument("--burst_gain", type=float, default=Burst.gain)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--pat_sweeps", type=int, default=5)
    ap.add_argument("--calib", action="store_true",
                    help="tuning run: validation only, no test evaluation")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    t_start = time.time()

    _, cfg = VT.build_preset("cifar10", args.seed, args.epochs)
    c = {**VT.DEFAULTS, **cfg}
    with open(args.init_ckpt, "rb") as fh:
        params = _tmap(jnp.asarray, pickle.load(fh)["params"])
    cc = ChipConfig(mismatch=args.mismatch, mm_dist=args.mm_dist, branches=args.branches,
                    wq_bits=args.wq_bits, dyn_noise=args.dyn_noise, seed=args.chip_seed)
    dc = DamageConfig(kind=args.damage, severity=args.severity, layer=args.focal_layer,
                      seed=args.damage_seed)
    Xtr, Ytr, Xte, Yte = D.get_cifar10(args.data_dir or D.DEFAULT_ROOT)
    if args.smoke:
        Xtr, Ytr, Xte, Yte = Xtr[:args.val + 128], Ytr[:args.val + 128], Xte[:64], Yte[:64]
        c["bs"] = 8
    Xval, Yval, Xtr, Ytr = Xtr[:args.val], Ytr[:args.val], Xtr[args.val:], Ytr[args.val:]
    bs = c["bs"]
    spe = Xtr.shape[0] // bs
    total = args.epochs * spe

    theta0 = params["theta"]
    mask = init_mask(theta0, cc)
    dmg = make_damage(theta0, cc, dc)
    rate = drift_rate(dc, spe)
    W_h = phys_map(theta0, mask, cc)
    W_d = phys_map(theta0, mask, cc, dmg, rate, 0)
    ev_val = make_evaluator(cc, mask, Xval, Yval, chunk=min(1000, args.val))
    ev_te = None if args.calib else make_evaluator(cc, mask, Xte, Yte,
                                                   chunk=min(1000, Xte.shape[0]))

    def measure(W, P, psi, T=40):
        out = {}
        out["val_acc"], out["val_conv"], out["val_ok_conv"] = ev_val(W, P, psi, T)
        if ev_te is not None:
            out["test_acc"], out["test_conv"], out["test_ok_conv"] = ev_te(W, P, psi, T)
        return out

    rec = dict(args=vars(args), chip=dataclasses.asdict(cc), damage=dataclasses.asdict(dc),
               faults=fault_stats(dmg), steps_per_epoch=spe, budget_steps=total,
               commit=None)
    rec["healthy"] = measure(W_h, None, params["psi"])
    rec["damaged"] = measure(W_d, None, params["psi"]) if dmg is not None else rec["healthy"]
    if args.method == "none":
        rec["settle2x"] = measure(W_d, None, params["psi"], T=80)
        rec["settle5x"] = measure(W_d, None, params["psi"], T=200)
        rec["sigma"] = CT._sigmas(W_d)
        rec["sram_bytes"], rec["pulses"] = 0, 0
        rec["wall_s"] = time.time() - t_start
        return rec

    def recovered(acc, split):
        h, d = rec["healthy"][f"{split}_acc"], rec["damaged"][f"{split}_acc"]
        return (acc - d) / (h - d) if h - d > 1e-9 else None

    sched = lambda lr: (lambda k: lr * jnp.minimum(1.0, (k + 1) / args.warmup))
    adam = lambda lr: optax.chain(optax.add_decayed_weights(c["wd"]), optax.adam(sched(lr)))
    stats = CT.RunStats()
    key = jax.random.PRNGKey(args.seed + 1)
    key, kinit = jax.random.split(key)
    proj = lambda p: p
    P_of = lambda p: None
    burst_on = None
    if args.method == "A":
        opt = optax.chain(optax.clip_by_global_norm(1.0), adam(args.lr))
        step = CT.make_train_step(M, c, opt, cc, mask, dmg, rate, stats)
        proj = jax.jit(lambda p: M.project_spectral(p, cap=c["cap"]))
        W_of = lambda p, t: phys_map(p["theta"], mask, cc, dmg, rate, t)
        sram = DV.sram_bytes(params, "A")
    elif args.method in ("B1", "B2"):
        bc = ModeBConfig(mode=args.method, rate=args.b_rate, leak=args.b_leak,
                         thresh=args.b_thresh, pen=args.b_pen)
        dev = DV.set_refs(DV.init_dev(theta0, cc), W_h)
        nb = 100 if args.burst else 8                  # healthy batches, before the damage
        gfn = jax.jit(lambda x, y, k: CT.grads_on(M, c, cc, W_h, params["psi"], x, y, k)[0])
        grads, err = [], []
        for i in range(min(nb, spe)):
            G = gfn(Xtr[i * bs:(i + 1) * bs], Ytr[i * bs:(i + 1) * bs], jax.random.fold_in(kinit, i))
            err.append([float(jnp.mean(jnp.abs(g))) for g in _tl.tree_leaves(G) if is_xbar(g)])
            if i < 8:
                grads.append(G)
        dev = _gains(dev, grads, W_h, mask, cc, bc, kinit)
        burst = None
        sram = DV.sram_bytes(params, args.method)
        if args.burst:
            burst = Burst(adj=adjacency(xbar_names(theta0)), gain=args.burst_gain)
            err = np.array(err)
            mu, sd = err.mean(0), err.std(0)
            ema_sd = sd * math.sqrt(burst.alpha / (2 - burst.alpha))
            thr = mu + np.maximum(4 * ema_sd, 0.1 * mu)
            dev = {**dev, "burst": {"thr": jnp.asarray(thr, jnp.float32),
                                    "ema": jnp.asarray(mu, jnp.float32)}}
            rec["burst_cfg"] = dict(dataclasses.asdict(burst), healthy_err=mu.tolist(),
                                    healthy_err_sd=sd.tolist(), thr=thr.tolist(),
                                    names=xbar_names(theta0))
            sram = {**sram, "burst_state": 2 * 4 * len(mu)}
            sram["total"] += sram["burst_state"]
            burst_on = np.zeros(len(mu))
        del grads
        nan = _tmap(lambda t: jnp.full_like(t, jnp.nan) if is_xbar(t) else t, theta0)
        params = {"theta": nan, "psi": params["psi"], "dev": dev}
        opt = optax.chain(optax.clip_by_global_norm(1.0), adam(args.lr))
        step = CT.make_train_step_b(M, c, opt, cc, mask, bc, dmg, rate, stats, burst)
        W_of = lambda p, t: DV.deployed(p["theta"], p["dev"], mask, cc, dmg, rate, t)
    else:                                               # patch
        P = init_patch(theta0, args.rank, kinit)
        params = {"theta": params["theta"], "psi": params["psi"], "P": P}
        labels = {"theta": _tmap(lambda _: "d", params["theta"]),
                  "psi": _tmap(lambda _: "d", params["psi"]),
                  "P": _tmap(lambda _: "p", P)}
        opt = optax.chain(optax.clip_by_global_norm(1.0),
                          optax.multi_transform({"d": adam(args.lr), "p": adam(args.patch_lr)},
                                                labels))
        assert dc.kind != "drift", "patch: drift not supported"
        step = make_patch_step(c, opt, cc, W_d, W_h, args.pat_sweeps)
        W_of = lambda p, t: merge_xbar(p["theta"], W_d)
        P_of = lambda p: p["P"]
        n_p = sum(int(t.size) for t in _tl.tree_leaves(P))
        sram = dict(DV.sram_bytes({"theta": theta0, "psi": params["psi"]}, "A"))
        sram = dict(patch_fp32=4 * n_p, patch_adam=8 * n_p, digital_adam=sram["digital_adam"],
                    n_devices=sram["n_devices"])
        sram["total"] = sram["patch_fp32"] + sram["patch_adam"] + sram["digital_adam"]
    rec["sram_bytes"] = sram
    rec["sigma_start"] = CT._sigmas(add_patch(W_of(params, 0), P_of(params)))
    opt_state = opt.init(params)
    aug = jax.jit(lambda k, idx: (D.augment(k, Xtr[idx]), Ytr[idx]))

    evals = sorted({max(1, round(0.01 * total))} | {spe * e for e in range(1, args.epochs + 1)})
    hist, stopped, diverged = [], None, None
    t0 = time.time()
    for ep in range(args.epochs):
        key, kp = jax.random.split(key)
        perm = jax.random.permutation(kp, Xtr.shape[0])
        for i in range(spe):
            key, ka, ks = jax.random.split(key, 3)
            x, y = aug(ka, perm[i * bs:(i + 1) * bs])
            params, opt_state, logs = step(params, opt_state, x, y, ks)
            params = proj(params)
            if args.method == "patch":
                stats.t += 1
            if burst_on is not None:
                burst_on += np.asarray(logs["burst_on"])
            s = ep * spe + i + 1
            if s not in evals:
                continue
            row = dict(step=s, budget_frac=s / total, loss=float(logs["loss"]),
                       train_sec=time.time() - t0)
            if not math.isfinite(row["loss"]):
                diverged = s
                hist.append(row)
                break
            row.update(measure(W_of(params, stats.t), P_of(params), params["psi"]))
            p = stats.totals(spe)
            row.update(pulses=p["pulses"], pulses_eff=p["pulses_eff"])
            row["rec_val"] = recovered(row["val_acc"], "val")
            if "test_acc" in row:
                row["rec_test"] = recovered(row["test_acc"], "test")
            hist.append(row)
            print(f"[heal {args.method}] {row}", flush=True)
            if dmg is not None and row["rec_val"] is not None and row["rec_val"] >= args.stop_frac:
                stopped = s
                break
        if stopped or diverged:
            break
    rec.update(hist=hist, stopped_step=stopped, diverged_step=diverged,
               train_sec=time.time() - t0)
    rec["counters"] = stats.totals(spe)
    rec["pulses"] = rec["counters"]["pulses"]
    rec["sigma_end"] = CT._sigmas(add_patch(W_of(params, stats.t), P_of(params)))
    rec["final_settle5x"] = measure(W_of(params, stats.t), P_of(params), params["psi"], T=200)
    if burst_on is not None:
        rec["burst_on_steps"] = burst_on.tolist()
    rec["wall_s"] = time.time() - t_start
    return rec


if __name__ == "__main__":
    import json
    print(json.dumps(main(), indent=1, default=str))
