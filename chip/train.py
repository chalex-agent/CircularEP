"""Train the circular vision model on the simulated analog chip of chip.sim (Mode A: a
full-precision master copy updated by Adam, spectral projection allowed).

Every phase reads the chip, never the master weights:

    free phase  the feedforward encoder and the (u, s) relaxation settle on one chip draw
    nudged      every coupled Gauss-Seidel sweep reads its own draw; the final
                reconstruction reads the draw of the last sweep
    readout     the EP weight gradient (and the variance penalty) is read off one more
                draw, as gradients with respect to the chip weights, and applied to the
                master copy as they are (straight-through, as in analog_paper.py)
    evaluation  every evaluation batch reads its own draw

One draw = one use: with dyn_noise 0 all draws are the same deployed weights. The readout
head psi is digital and trained on the free-phase cost, as in vision.train. With every
flaw off this is vision.train's step and evaluation (chip/test_chip.py checks it).

Healing runs (runbook step 4): --init_ckpt starts from a trained checkpoint (a
vision.train / chip.train *_best.pkl or *_ckpt.pkl, with a fresh optimizer and schedule,
--lr_scale scaling its peak lr), --damage applies one damage event (chip.damage) before
training, and --mode B1 / B2 trains truly on chip (chip.devices: no master copy, no
crossbar optimizer state, the local penalty instead of the spectral projection). With
--init_ckpt the test accuracy before training (acc_ep0; acc_pre_damage with a damage
event) is measured first. Every run on a chip with devices reports its pulse counts,
SRAM bytes and the deployed conv1 / conv2 spectral norms at start and end.

    python -m chip.train --dataset cifar10 [vision.train flags]
                         [--mismatch S] [--mm_dist gauss|uniform] [--branches C]
                         [--wq_bits N] [--dyn_noise S] [--chip_seed K]
                         [--init_ckpt PKL] [--lr_scale F] [--mode A|B1|B2]
                         [--damage none|stuck0|stuckmax|focal|drift] [--severity P]
                         [--focal_layer stem0..stem2|conv1|conv2] [--damage_seed K]
                         [--b_rate R] [--b_leak F] [--b_thresh H] [--b_pen P]

Importing this module sets the JAX matmul precision to "highest" (full fp32), overriding
the TF32 setting of vision.recipes.
"""
import argparse
import dataclasses
import functools
import itertools
import os
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import optax

from core import ep as E
from core import train as T
from vision import data as D
from vision import model as M
from vision import train as VT
from chip import devices as DV
from chip.damage import KINDS, DamageConfig, make_damage, drift_rate, fault_stats
from chip.devices import ModeBConfig
from chip.sim import ChipConfig, init_mask, phys_map, dyn, is_xbar

jax.config.update("jax_default_matmul_precision", "highest")

_tmap = jax.tree_util.tree_map


def nudged_phase(model, thp, cc, key, psi, x, y, hs_free, z_free, beta, T, damp=1.0,
                 stem_prec=1.0):
    """vision.train.nudged_phase(return_delta=True), with sweep i reading the chip
    draw dyn(thp, fold_in(key, i)). Returns (zv, e, dE)."""
    T = int(T)
    assert T >= 1, T
    s0 = z_free[-1]
    e0 = tuple(jnp.zeros_like(h) for h in hs_free) + tuple(jnp.zeros_like(v) for v in z_free)
    chip_at = lambda i: dyn(thp, jax.random.fold_in(key, i), cc, "nudge")

    def body(i, carry):
        s, e = carry
        s_new, e_new, _hs, _z = VT.gs_step(model, chip_at(i), psi, x, y, s, e, beta,
                                           stem_prec=stem_prec)
        if damp != 1.0:
            return _tmap(lambda o, n: (1.0 - damp) * o + damp * n, (s, e), (s_new, e_new))
        return (s_new, e_new)

    s, e_prev = jax.lax.fori_loop(0, T - 1, body, (s0, e0))
    s, e = body(T - 1, (s, e_prev))
    dE = jnp.stack([VT._fro(a - b) / (VT._fro(a) + 1e-30) for a, b in zip(e, e_prev)])
    zv = VT.reconstruct(model, chip_at(T - 1), x, s, e, stem_prec=stem_prec)
    return zv, e, dE


def chip_grads(model, cfg, cc, theta, mask, psi, x, y, key, dmg=None, rate=0.0, t=0):
    """One EP gradient on the chip: (theta gradient, psi gradient, aux). The theta
    gradient is with respect to the chip weights; aux holds the phase outputs
    (z_free, zv, e_free, dE) for the logs and tests. dmg, rate, t: the damage event
    and its drift at step t (chip.sim.phys_map)."""
    return grads_on(model, cfg, cc, phys_map(theta, mask, cc, dmg, rate, t), psi, x, y, key)


def grads_on(model, cfg, cc, thp, psi, x, y, key):
    """chip_grads on the deployed weights thp (Mode A: phys_map of the master copy;
    Mode B: chip.devices.deployed)."""
    beta = cfg["beta"]
    T_n = int(cfg["nudge"]["T"])
    damp = float(cfg["nudge"].get("damp", 1.0))
    stem_prec = float(cfg.get("stem_prec", 1.0))
    var_pen, var_target = cfg.get("var_pen", 0.0), cfg.get("var_target", 0.25)

    k_free, k_nudge, k_read = (jax.random.fold_in(key, i) for i in (1, 2, 3))

    th_f = dyn(thp, k_free, cc, "free")
    hs_free = VT.stem_forward(th_f, x)
    x_inj = hs_free[-1]
    z_free = E.free_phase(model, th_f, x_inj, cfg["free"])
    L = len(hs_free)

    sign = jnp.where(jax.random.bernoulli(key, 0.5), 1.0, -1.0)
    zv, e_n, dE = nudged_phase(model, thp, cc, k_nudge, psi, x, y, hs_free, z_free,
                               sign * beta, T_n, damp=damp, stem_prec=stem_prec)
    th_r = dyn(thp, k_read, cc, "readout")
    th_grad = VT.theta_grad(model, th_r, x, zv[:L], zv[L:], e_n, sign * beta)
    if var_pen > 0.0:
        x_fix = jax.lax.stop_gradient(x_inj)
        pen_grad = jax.grad(
            lambda th: var_pen * model.var_penalty(th, z_free, x_fix, var_target))(th_r)
        th_grad = _tmap(lambda g, pg: g + pg, th_grad, pen_grad)
    psi_grad = jax.grad(lambda ps: model.ce_loss(ps, z_free, y))(psi)
    aux = dict(z_free=z_free, zv=zv, dE=dE,
               e_free=model.energy_internal(th_f, z_free, x_inj) / x.shape[0])
    return th_grad, psi_grad, aux


def _check_cfg(cfg):
    assert cfg["mode"] == "random", cfg["mode"]
    assert cfg.get("form", "coupled") == "coupled", cfg.get("form")
    assert cfg.get("conv_tol", 0.0) == 0.0, "conv_tol gate not supported here"
    assert cfg["nudge"].get("m", 0) < 2 and not cfg["nudge"].get("block", False), cfg["nudge"]


class RunStats:
    """Host-side state of one run: the step clock t (training steps since the start of
    the run, i.e. since the damage event; drives drift) and the per-step pulse counts
    (device scalars, summed only when read)."""

    def __init__(self):
        self.t, self.pulses, self.pulses_eff, self.prev_theta = 0, [], [], None

    def totals(self, steps_per_epoch):
        p = np.asarray([float(v) for v in self.pulses], np.float64)
        e = np.asarray([float(v) for v in self.pulses_eff], np.float64)
        per_ep = [float(p[i:i + steps_per_epoch].sum()) for i in range(0, len(p), steps_per_epoch)]
        return dict(steps=self.t, pulses=float(p.sum()), pulses_eff=float(e.sum()),
                    pulses_per_epoch=per_ep)


def _has_devices(cc):
    return cc.branches >= 0 and cc.wq_bits > 0


def make_train_step(model, cfg, optimizer, cc, mask, dmg=None, rate=0.0, stats=None):
    """vision.train.make_train_step on the chip (Mode A): same signature of the returned
    step (params, opt_state, x, y, key) -> (params, opt_state, logs). With stats
    (RunStats) and devices on the chip, also counts the pulses that reprogram the chip
    between consecutive steps (chip.devices.mode_a_pulses; the last update of a run is
    not counted)."""
    _check_cfg(cfg)
    stats = stats if stats is not None else RunStats()

    @jax.jit
    def step(params, opt_state, mask, dmg, t, x, y, key):
        psi = params["psi"]
        th_grad, psi_grad, aux = chip_grads(model, cfg, cc, params["theta"], mask, psi,
                                            x, y, key, dmg, rate, t)
        updates, opt_state = optimizer.update(
            {"theta": th_grad, "psi": psi_grad}, opt_state, params)
        params = optax.apply_updates(params, updates)
        logs = {"e_free": aux["e_free"],
                "loss": model.ce_loss(psi, aux["z_free"], y),
                "acc": model.accuracy(psi, aux["z_free"], y),
                "dE": aux["dE"]}
        return params, opt_state, logs

    count = jax.jit(lambda a, b, d: DV.mode_a_pulses(a, b, cc, d)) if _has_devices(cc) else None

    def run_step(params, opt_state, x, y, key):
        if count is not None:
            if stats.prev_theta is not None:
                n = count(stats.prev_theta, params["theta"], dmg)
                stats.pulses.append(n)
                stats.pulses_eff.append(n)
            stats.prev_theta = params["theta"]
        out = step(params, opt_state, mask, dmg, stats.t, x, y, key)
        stats.t += 1
        if "loss" not in FIRST_STEP:                # GPU parity check of runbook step 2
            FIRST_STEP["loss"] = float(out[2]["loss"])
        return out

    return run_step


def make_train_step_b(model, cfg, optimizer, cc, mask, bc, dmg=None, rate=0.0, stats=None,
                      burst=None):
    """Mode B training step (chip.devices): params = {"theta", "psi", "dev"}. The
    crossbar is written only through device pulses (chip.devices.update), from the EP
    gradient read off the deployed devices; the digital tensors (biases, GroupNorm,
    readout psi) keep the Adam optimizer, clipped on their own gradient norm. theta's
    crossbar tensors are never read (chip.train.main sets them to NaN).

    burst (chip.heal.Burst): the error-triggered burst. dev["burst"] holds per crossbar
    tensor its healthy threshold "thr" and a running mean "ema" of its local error, the
    mean |EP gradient| of the tensor; a tensor whose ema exceeds thr, and its direct
    neighbours, get pulse strength x burst.gain, every other tensor x burst.lock."""
    _check_cfg(cfg)
    stats = stats if stats is not None else RunStats()
    digital = lambda tree: _tmap(lambda u: jnp.zeros_like(u) if is_xbar(u) else u, tree)

    @jax.jit
    def step(params, opt_state, mask, dmg, t, x, y, key):
        psi, dev = params["psi"], params["dev"]
        thp = DV.deployed(params["theta"], dev, mask, cc, dmg, rate, t)
        th_grad, psi_grad, aux = grads_on(model, cfg, cc, thp, psi, x, y, key)
        no_dev = _tmap(jnp.zeros_like, dev)
        updates, opt_state = optimizer.update(
            {"theta": digital(th_grad), "psi": psi_grad, "dev": no_dev}, opt_state, params)
        updates = {"theta": digital(updates["theta"]), "psi": updates["psi"], "dev": no_dev}
        params = optax.apply_updates(params, updates)
        mult, extra = None, {}
        if burst is not None:
            err = jnp.stack([jnp.mean(jnp.abs(g)) for g in jax.tree_util.tree_leaves(th_grad)
                             if is_xbar(g)])
            b = dev["burst"]
            ema = (1.0 - burst.alpha) * b["ema"] + burst.alpha * err
            spike = (ema > b["thr"]).astype(jnp.float32)
            on = jnp.minimum(spike + jnp.asarray(burst.adj, jnp.float32) @ spike, 1.0)
            mult = burst.lock + (burst.gain - burst.lock) * on
            dev = {**dev, "burst": {**b, "ema": ema}}
            extra = {"burst_on": on}
        dev, issued, changed = DV.update(dev, th_grad, thp, mask, cc, bc,
                                         jax.random.fold_in(key, 11), dmg, rate, t, mult)
        params = {**params, "dev": dev}
        logs = {"e_free": aux["e_free"],
                "loss": model.ce_loss(psi, aux["z_free"], y),
                "acc": model.accuracy(psi, aux["z_free"], y),
                "dE": aux["dE"], "pulses": issued, "pulses_eff": changed, **extra}
        return params, opt_state, logs

    def run_step(params, opt_state, x, y, key):
        out = step(params, opt_state, mask, dmg, stats.t, x, y, key)
        stats.t += 1
        stats.pulses.append(out[2]["pulses"])
        stats.pulses_eff.append(out[2]["pulses_eff"])
        if "loss" not in FIRST_STEP:
            FIRST_STEP["loss"] = float(out[2]["loss"])
        return out

    return run_step


FIRST_STEP = {}                                     # loss of the first step of main()


def deployed_of(params, cc, mask, dmg=None, rate=0.0, t=0):
    """The deployed chip weights of params, before per-use noise: Mode B when params
    has devices ("dev"), else phys_map of the master copy."""
    if "dev" in params:
        return DV.deployed(params["theta"], params["dev"], mask, cc, dmg, rate, t)
    return phys_map(params["theta"], mask, cc, dmg, rate, t)


def eval_state(model, free_cfg, cc, theta, mask, x, key, dmg=None, rate=0.0, t=0, dev=None):
    """The free-phase state an evaluation batch settles to on the chip draw of `key`
    (dev: Mode B devices, read instead of theta's crossbar tensors)."""
    params = {"theta": theta, **({"dev": dev} if dev is not None else {})}
    th = dyn(deployed_of(params, cc, mask, dmg, rate, t), key, cc, "eval")
    return E.free_phase(model, th, model.embed(th, x), free_cfg)


def make_eval_fn(model, free_cfg, cc, mask, key, dmg=None, rate=0.0, stats=None):
    """core.train.make_eval_fn on the chip: accuracy after a free phase, every call (one
    evaluation batch) reading its own chip draw dyn(.., fold_in(key, call index)), with
    the damage at the step clock of stats."""
    @jax.jit
    def ev(params, mask, dmg, t, x, y, k):
        z = eval_state(model, free_cfg, cc, params["theta"], mask, x, k, dmg, rate, t,
                       params.get("dev"))
        return model.accuracy(params["psi"], z, y)

    calls = itertools.count()
    return lambda params, x, y: ev(params, mask, dmg, stats.t if stats else 0, x, y,
                                   jax.random.fold_in(key, next(calls)))


def chip_run_fns(cc, mask, dmg=None, rate=0.0, bc=None):
    """The make_step / make_eval pair to pass to vision.train.run, and the RunStats they
    share. bc (chip.devices.ModeBConfig): Mode B, else Mode A. The two evaluators
    (Anderson and plain) get separate noise streams."""
    stats = RunStats()
    eval_keys = itertools.count()
    base = jax.random.fold_in(jax.random.PRNGKey(cc.seed), 7919)
    if bc is None:
        make_step = functools.partial(make_train_step, cc=cc, mask=mask, dmg=dmg, rate=rate,
                                      stats=stats)
    else:
        make_step = functools.partial(make_train_step_b, cc=cc, mask=mask, bc=bc, dmg=dmg,
                                      rate=rate, stats=stats)
    make_eval = lambda model, free_cfg: make_eval_fn(
        model, free_cfg, cc, mask, jax.random.fold_in(base, next(eval_keys)), dmg, rate, stats)
    return make_step, make_eval, stats


def chip_tag(cc):
    """Suffix naming the flaws that are on, e.g. _chip_mm0.3_q3_n0.01_c0."""
    parts = []
    if cc.mismatch > 0:
        parts.append(f"mm{cc.mismatch:g}" + ("u" if cc.mm_dist == "uniform" else ""))
    if cc.branches >= 0:
        parts.append(f"br{cc.branches:g}")
    if cc.wq_bits > 0:
        parts.append(f"q{cc.wq_bits}")
    if cc.dyn_noise > 0:
        parts.append(f"n{cc.dyn_noise:g}")
    return "_chip_" + ("_".join(parts) or "off") + f"_c{cc.seed}"


def run_suffix(mode, dc, init_ckpt):
    """Tag suffix of a step-4 run (empty for a plain Mode A training run)."""
    s = "" if mode == "A" else f"_{mode}"
    if dc.kind != "none":
        s += f"_{dc.kind}{dc.severity:g}" + (f"{dc.layer}" if dc.kind == "focal" else "") + f"_d{dc.seed}"
    return s + ("_heal" if init_ckpt else "")


def _sigmas(W):
    """Operator spectral norms of the deployed conv1 / conv2 (what project_spectral caps)."""
    C, Ci = W["conv1"].shape[2], W["conv1"].shape[3]
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    return [float(M._conv_sigma(W["conv1"], (8, 8, C), 1, M.PAD, k1)),
            float(M._conv_sigma(W["conv2"], (8, 8, Ci), 1, M.PAD, k2))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, choices=("cifar10", "cifar100"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--damp", type=float, default=None)
    ap.add_argument("--cT", type=int, default=None)
    ap.add_argument("--stem_prec", type=float, default=1.0)
    ap.add_argument("--beta_scale", type=float, default=None)
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt_dir", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--mismatch", type=float, default=0.0)
    ap.add_argument("--mm_dist", default="gauss", choices=("gauss", "uniform"))
    ap.add_argument("--branches", type=float, default=-1.0)
    ap.add_argument("--wq_bits", type=int, default=0)
    ap.add_argument("--dyn_noise", type=float, default=0.0)
    ap.add_argument("--chip_seed", type=int, default=0)
    ap.add_argument("--init_ckpt", default=None)
    ap.add_argument("--lr_scale", type=float, default=1.0)
    ap.add_argument("--mode", default="A", choices=DV.MODES)
    ap.add_argument("--damage", default="none", choices=KINDS)
    ap.add_argument("--severity", type=float, default=0.0)
    ap.add_argument("--focal_layer", default="conv1")
    ap.add_argument("--damage_seed", type=int, default=0)
    ap.add_argument("--b_rate", type=float, default=ModeBConfig.rate)
    ap.add_argument("--b_leak", type=float, default=ModeBConfig.leak)
    ap.add_argument("--b_thresh", type=float, default=ModeBConfig.thresh)
    ap.add_argument("--b_pen", type=float, default=ModeBConfig.pen)
    args = ap.parse_args(argv)

    cc = ChipConfig(mismatch=args.mismatch, mm_dist=args.mm_dist, branches=args.branches,
                    wq_bits=args.wq_bits, dyn_noise=args.dyn_noise, seed=args.chip_seed)
    dc = DamageConfig(kind=args.damage, severity=args.severity, layer=args.focal_layer,
                      seed=args.damage_seed)
    bc = (ModeBConfig(mode=args.mode, rate=args.b_rate, leak=args.b_leak,
                      thresh=args.b_thresh, pen=args.b_pen) if args.mode != "A" else None)
    params, cfg = VT.build_preset(args.dataset, args.seed, args.epochs, args.damp, args.cT,
                                  args.stem_prec, args.beta_scale, args.smoke)
    cfg.update(resume=args.resume, chip=dataclasses.asdict(cc),
               commit=os.environ.get("CHIP_COMMIT", "unknown"),
               matmul_precision=jax.config.jax_default_matmul_precision)
    if args.init_ckpt:
        with open(args.init_ckpt, "rb") as fh:
            params = _tmap(jnp.asarray, pickle.load(fh)["params"])
        cfg.update(init_ckpt=args.init_ckpt)
    if args.lr_scale != 1.0:
        cfg.update(lr=cfg["lr"] * args.lr_scale, lr_scale=args.lr_scale)
    if args.mode != "A" or dc.kind != "none":
        cfg.update(mode_chip=args.mode, damage=dataclasses.asdict(dc),
                   **({"mode_b": dataclasses.asdict(bc)} if bc else {}))
    tag = (VT.run_tag(args.dataset, args.seed, args.stem_prec, args.beta_scale) + chip_tag(cc)
           + run_suffix(args.mode, dc, args.init_ckpt))
    out = args.out or os.path.join("runs", "chip", args.dataset, f"s{args.seed}")
    data = (D.get_cifar100 if args.dataset == "cifar100" else D.get_cifar10)(
        args.data_dir or D.DEFAULT_ROOT)
    if args.smoke:
        data = tuple(a[:16] for a in data)
    steps_per_epoch = max(1, data[0].shape[0] // cfg["bs"])

    mask = init_mask(params["theta"], cc)
    dmg = make_damage(params["theta"], cc, dc)
    rate = drift_rate(dc, steps_per_epoch)
    healthy = phys_map(params["theta"], mask, cc)
    sram = DV.sram_bytes(params, args.mode) if _has_devices(cc) else None
    if bc is not None:                       # program the devices, drop the master copy
        dev = DV.set_refs(DV.init_dev(params["theta"], cc), healthy)
        nan = _tmap(lambda t: jnp.full_like(t, jnp.nan) if is_xbar(t) else t, params["theta"])
        params = {"theta": nan, "psi": params["psi"], "dev": dev}
        cfg.update(cap_replaced_by_local_penalty=cfg["cap"], cap=0.0)
    shown = {k: v for k, v in cfg.items() if k not in ("aug_fn", "batch_fn")}
    print(f"[{tag}] devices={jax.devices()} cfg={shown}", flush=True)

    extra = {}
    if args.init_ckpt:                       # accuracy before training, own noise stream
        Xte, Yte = data[2], data[3]
        k0 = jax.random.fold_in(jax.random.PRNGKey(cc.seed), 104729)
        if dc.kind != "none":
            ev = make_eval_fn(M, cfg["eval_free_aa"], cc, mask, k0)
            extra["acc_pre_damage"] = T.evaluate(ev, params, Xte, Yte)
        ev = make_eval_fn(M, cfg["eval_free_aa"], cc, mask, jax.random.fold_in(k0, 1), dmg, rate)
        extra["acc_ep0"] = T.evaluate(ev, params, Xte, Yte)
        print(f"[{tag}] before training: {extra}", flush=True)
    if _has_devices(cc):
        extra["sigma_start"] = _sigmas(deployed_of(params, cc, mask, dmg, rate, 0))
    extra.update(faults=fault_stats(dmg), sram_bytes=sram)

    make_step, make_eval, stats = chip_run_fns(cc, mask, dmg, rate, bc)
    FIRST_STEP.clear()
    res = VT.run(M, params, data, cfg, out, args.ckpt_dir, tag=tag,
                 make_step=make_step, make_eval=make_eval)
    if _has_devices(cc):
        extra["sigma_end"] = _sigmas(deployed_of(res["params"], cc, mask, dmg, rate, stats.t))
        extra["sigma_cap"] = cfg.get("cap_replaced_by_local_penalty", cfg["cap"])
    extra["counters"] = stats.totals(steps_per_epoch)
    print(f"[{tag}] best_acc={res['best_acc']:.4f} @ep{res['best_epoch']} "
          f"sec/ep={res['sec_per_epoch']:.1f} {extra}", flush=True)
    res["first_step_loss"] = FIRST_STEP.get("loss")
    res.update(extra)
    return res


if __name__ == "__main__":
    main()
