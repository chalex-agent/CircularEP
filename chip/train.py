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

    python -m chip.train --dataset cifar10 [vision.train flags]
                         [--mismatch S] [--mm_dist gauss|uniform] [--branches C]
                         [--wq_bits N] [--dyn_noise S] [--chip_seed K]

Importing this module sets the JAX matmul precision to "highest" (full fp32), overriding
the TF32 setting of vision.recipes.
"""
import argparse
import dataclasses
import functools
import itertools
import os

import jax
import jax.numpy as jnp
import optax

from core import ep as E
from vision import data as D
from vision import model as M
from vision import train as VT
from chip.sim import ChipConfig, init_mask, phys_map, dyn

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


def chip_grads(model, cfg, cc, theta, mask, psi, x, y, key):
    """One EP gradient on the chip: (theta gradient, psi gradient, aux). The theta
    gradient is with respect to the chip weights; aux holds the phase outputs
    (z_free, zv, e_free, dE) for the logs and tests."""
    beta = cfg["beta"]
    T_n = int(cfg["nudge"]["T"])
    damp = float(cfg["nudge"].get("damp", 1.0))
    stem_prec = float(cfg.get("stem_prec", 1.0))
    var_pen, var_target = cfg.get("var_pen", 0.0), cfg.get("var_target", 0.25)

    thp = phys_map(theta, mask, cc)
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


def make_train_step(model, cfg, optimizer, cc, mask):
    """vision.train.make_train_step on the chip: same signature of the returned step
    (params, opt_state, x, y, key) -> (params, opt_state, logs)."""
    assert cfg["mode"] == "random", cfg["mode"]
    assert cfg.get("form", "coupled") == "coupled", cfg.get("form")
    assert cfg.get("conv_tol", 0.0) == 0.0, "conv_tol gate not supported here"
    assert cfg["nudge"].get("m", 0) < 2 and not cfg["nudge"].get("block", False), cfg["nudge"]

    @jax.jit
    def step(params, opt_state, mask, x, y, key):
        psi = params["psi"]
        th_grad, psi_grad, aux = chip_grads(model, cfg, cc, params["theta"], mask, psi,
                                            x, y, key)
        updates, opt_state = optimizer.update(
            {"theta": th_grad, "psi": psi_grad}, opt_state, params)
        params = optax.apply_updates(params, updates)
        logs = {"e_free": aux["e_free"],
                "loss": model.ce_loss(psi, aux["z_free"], y),
                "acc": model.accuracy(psi, aux["z_free"], y),
                "dE": aux["dE"]}
        return params, opt_state, logs

    def run_step(params, opt_state, x, y, key):
        out = step(params, opt_state, mask, x, y, key)
        if "loss" not in FIRST_STEP:                # GPU parity check of runbook step 2
            FIRST_STEP["loss"] = float(out[2]["loss"])
        return out

    return run_step


FIRST_STEP = {}                                     # loss of the first step of main()


def eval_state(model, free_cfg, cc, theta, mask, x, key):
    """The free-phase state an evaluation batch settles to on the chip draw of `key`."""
    th = dyn(phys_map(theta, mask, cc), key, cc, "eval")
    return E.free_phase(model, th, model.embed(th, x), free_cfg)


def make_eval_fn(model, free_cfg, cc, mask, key):
    """core.train.make_eval_fn on the chip: accuracy after a free phase, every call (one
    evaluation batch) reading its own chip draw dyn(.., fold_in(key, call index))."""
    @jax.jit
    def ev(params, mask, x, y, k):
        z = eval_state(model, free_cfg, cc, params["theta"], mask, x, k)
        return model.accuracy(params["psi"], z, y)

    calls = itertools.count()
    return lambda params, x, y: ev(params, mask, x, y, jax.random.fold_in(key, next(calls)))


def chip_run_fns(cc, mask):
    """The make_step / make_eval pair to pass to vision.train.run. The two evaluators
    (Anderson and plain) get separate noise streams."""
    eval_keys = itertools.count()
    base = jax.random.fold_in(jax.random.PRNGKey(cc.seed), 7919)
    make_step = functools.partial(make_train_step, cc=cc, mask=mask)
    make_eval = lambda model, free_cfg: make_eval_fn(
        model, free_cfg, cc, mask, jax.random.fold_in(base, next(eval_keys)))
    return make_step, make_eval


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
    args = ap.parse_args(argv)

    cc = ChipConfig(mismatch=args.mismatch, mm_dist=args.mm_dist, branches=args.branches,
                    wq_bits=args.wq_bits, dyn_noise=args.dyn_noise, seed=args.chip_seed)
    params, cfg = VT.build_preset(args.dataset, args.seed, args.epochs, args.damp, args.cT,
                                  args.stem_prec, args.beta_scale, args.smoke)
    cfg.update(resume=args.resume, chip=dataclasses.asdict(cc),
               commit=os.environ.get("CHIP_COMMIT", "unknown"),
               matmul_precision=jax.config.jax_default_matmul_precision)
    tag = VT.run_tag(args.dataset, args.seed, args.stem_prec, args.beta_scale) + chip_tag(cc)
    out = args.out or os.path.join("runs", "chip", args.dataset, f"s{args.seed}")
    shown = {k: v for k, v in cfg.items() if k not in ("aug_fn", "batch_fn")}
    print(f"[{tag}] devices={jax.devices()} cfg={shown}", flush=True)
    data = (D.get_cifar100 if args.dataset == "cifar100" else D.get_cifar10)(
        args.data_dir or D.DEFAULT_ROOT)
    if args.smoke:
        data = tuple(a[:16] for a in data)
    mask = init_mask(params["theta"], cc)
    make_step, make_eval = chip_run_fns(cc, mask)
    FIRST_STEP.clear()
    res = VT.run(M, params, data, cfg, out, args.ckpt_dir, tag=tag,
                 make_step=make_step, make_eval=make_eval)
    print(f"[{tag}] best_acc={res['best_acc']:.4f} @ep{res['best_epoch']} "
          f"sec/ep={res['sec_per_epoch']:.1f}", flush=True)
    res["first_step_loss"] = FIRST_STEP.get("loss")
    return res


if __name__ == "__main__":
    main()
