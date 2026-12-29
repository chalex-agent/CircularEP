"""Time the pieces of one healing update on the GPU (compile excluded).

    python -m photonic.sudoku_profile --ckpt PKL
"""
import argparse
import functools
import time

import jax
import jax.numpy as jnp
import numpy as np

from photonic import sudoku as PS
from photonic import sudoku_heal as H
from recursive import model as M

jax.config.update("jax_default_matmul_precision", "highest")


def _t(f, n=5):
    jax.block_until_ready(f())
    t = time.time()
    for _ in range(n):
        jax.block_until_ready(f())
    return (time.time() - t) / n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", default=None)
    a = ap.parse_args(argv)
    PS.assert_precision()
    params, cfg, mode, _ = PS.load(a.ckpt)
    PS.configure(cfg)
    (PTR, STR), _, _ = PS.load_data(a.data_dir)
    th_h, psi = params["theta"], params["psi"]
    th = PS.realise(th_h, "mesh")
    faults = H.make_faults(jax.random.PRNGKey(0), th_h, "fab")
    out = {}
    out["chip_W_eager"] = _t(lambda: H.chip_W(th_h, faults))
    cw = jax.jit(H.chip_W)
    out["chip_W_jit"] = _t(lambda: cw(th_h, faults))
    W = cw(th_h, faults)
    for bs in (32, 64, 128):
        px, sx = jnp.asarray(PTR[:bs]), jnp.asarray(STR[:bs])
        y = jnp.zeros((bs, M.P, int(cfg["C"])))
        z = M.init_state(th, y)
        hw = dict(W=W, A=None, B=None, sat=None, rms=None, ppr=None)
        for tn in (250, 100):
            c = {k: cfg[k] for k in PS.EP_KEYS} | {"eval_stages": cfg["eval_stages"], "T_nudg": tn}
            ct = tuple(sorted(c.items()))
            f = functools.partial(H._stage_jit, th, psi, hw, px, sx - 1, y, z,
                                  jax.random.PRNGKey(1), ct=ct, det=(False, False))
            out[f"stage_warm_bs{bs}_Tn{tn}"] = _t(lambda: f(cold=False)[0])
        G = f(cold=False)[0]
        out[f"phase_grads_bs{bs}"] = _t(lambda: H._phase_grads(th_h, faults, G["W"]))
    pv = jnp.asarray(PTR[:1000])
    hw = dict(W=W, A=None, B=None, sat=None, rms=None, ppr=None)
    out["eval_1000"] = _t(lambda: H._chain(th, psi, hw, pv, jax.random.PRNGKey(0), stages=8,
                                            Tf=200, Tw=40, m=int(cfg["m"]), det=(False, False))[0], n=2)
    out = {k: round(v, 4) for k, v in out.items()}
    print(out, flush=True)
    return out


if __name__ == "__main__":
    main()


def settle_diag(argv=None):
    """Settling of a healthy checkpoint at 1x, 2x and 4x the free-phase iterations on the
    2000 validation boards (diagnostic, not a gate input).

        python -c "from photonic.sudoku_profile import settle_diag; settle_diag()" --ckpt PKL
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", default=None)
    a = ap.parse_args(argv)
    PS.assert_precision()
    params, cfg, mode, _ = PS.load(a.ckpt)
    PS.configure(cfg)
    _, (PVA, SVA), _ = PS.load_data(a.data_dir)
    th = PS.realise(params["theta"], mode)
    hw = dict(W={k: th[k] for k in H.MIX}, A=None, B=None, sat=None, rms=None, ppr=None)
    c = {k: cfg[k] for k in PS.EP_KEYS} | {"eval_stages": cfg["eval_stages"]}
    out = {}
    for mult in (1, 2, 4):
        ev = H.evaluate(th, params["psi"], hw, PVA, SVA, c, (False, False),
                        jax.random.PRNGKey(0), mult=mult)
        out[f"x{mult}"] = {k: ev[k] for k in ("cell", "board", "settled", "board_settled",
                                              "board_unsettled", "res_median", "trace_final",
                                              "ringing")}
        print(a.ckpt, mult, out[f"x{mult}"], flush=True)
    sv = {k: float(jnp.max(jnp.abs(params["theta"][k]["s"]))) if mode == "mesh" else None
          for k in H.MIX}
    out["max_abs_s"] = sv
    return out
