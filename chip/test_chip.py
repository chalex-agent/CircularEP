"""Checks of the chip simulator on the CIFAR-10 recipe model, on CPU:

    python -m pytest -q chip/test_chip.py

1. With every flaw off, chip.train reproduces vision.train (3 training steps and the
   evaluation free phase) to within 1e-6.
2. Poisoned chip: zeroing the chip weights of one phase changes that phase's output, so no
   phase silently reads the master weights.
3. Flaws on: the conductance grid, the straight-through estimator and per-use noise.
"""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from chip import train as CT
from chip.sim import ChipConfig, PHASES, init_mask, phys_map, dyn, quant_branch
from core import ep as E
from core import train as T
from vision import model as M
from vision import train as VT

B = 4
ON = ChipConfig(mismatch=0.3, branches=0.1, wq_bits=3, dyn_noise=0.02, seed=3)


def _maxdiff(a, b):
    return max(float(jnp.max(jnp.abs(u - v)))
               for u, v in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def _reldiff(a, b):
    num = sum(float(jnp.sum((u - v) ** 2)) for u, v in zip(jax.tree_util.tree_leaves(a),
                                                          jax.tree_util.tree_leaves(b)))
    den = sum(float(jnp.sum(v ** 2)) for v in jax.tree_util.tree_leaves(b))
    return (num / (den + 1e-30)) ** 0.5


def _spread(z):
    """Largest difference between samples of the batch, over all value nodes."""
    return max(float(jnp.max(jnp.abs(t - t[:1]))) for t in z)


@pytest.fixture(scope="module")
def setup():
    params, cfg = VT.build_preset("cifar10", 0, epochs=1)
    c = {**VT.DEFAULTS, **cfg}
    kx, ky = jax.random.split(jax.random.PRNGKey(42))
    x = jax.random.normal(kx, (B, 32, 32, 3))
    y = jax.random.randint(ky, (B,), 0, 10)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.add_decayed_weights(c["wd"]),
                      optax.adam(1e-3))
    return params, c, opt, x, y


def _grads(setup, cc, key=7):
    params, c, _, x, y = setup
    mask = init_mask(params["theta"], cc)
    f = jax.jit(lambda th, ps, m, k: CT.chip_grads(M, c, cc, th, m, ps, x, y, k))
    return f(params["theta"], params["psi"], mask, jax.random.PRNGKey(key))


def test_flaws_off_matches_unmodified(setup):
    params, c, opt, x, y = setup
    cc = ChipConfig()
    ref_step = VT.make_train_step(M, c, opt)
    chip_step = CT.make_train_step(M, c, opt, cc, init_mask(params["theta"], cc))
    p_ref, o_ref = params, opt.init(params)
    p_chip, o_chip = params, opt.init(params)
    for i in range(3):
        k = jax.random.PRNGKey(100 + i)
        p_ref, o_ref, l_ref = ref_step(p_ref, o_ref, x, y, k)
        p_chip, o_chip, l_chip = chip_step(p_chip, o_chip, x, y, k)
        assert _maxdiff(l_ref, l_chip) <= 1e-6, (i, l_ref, l_chip)
    assert _maxdiff(p_ref, params) > 1e-6                  # the steps did change the weights
    assert _maxdiff(p_ref, p_chip) <= 1e-6

    for fc in (c["eval_free"], c["eval_free_aa"]):
        th = p_ref["theta"]
        z_ref = E.free_phase(M, th, M.embed(th, x), fc)
        z_chip = CT.eval_state(M, fc, cc, th, init_mask(th, cc), x, jax.random.PRNGKey(0))
        assert _maxdiff(z_ref, z_chip) <= 1e-6
        ev = CT.make_eval_fn(M, fc, cc, init_mask(th, cc), jax.random.PRNGKey(0))
        assert float(ev(p_ref, x, y)) == float(T.make_eval_fn(M, fc)(p_ref, x, y))


@pytest.mark.parametrize("base", [ChipConfig(), ON], ids=["flaws_off", "flaws_on"])
def test_poisoned_chip_breaks_every_phase(setup, base):
    g0, _, a0 = _grads(setup, base)
    for phase in PHASES[:3]:
        g, _, a = _grads(setup, dataclasses.replace(base, poison=(phase,)))
        if phase == "free":
            assert _reldiff(a["z_free"], a0["z_free"]) > 0.1
            assert _spread(a["z_free"]) < 1e-5             # the input no longer reaches the state
        else:
            assert _maxdiff(a["z_free"], a0["z_free"]) == 0.0
        if phase == "readout":
            assert _maxdiff(a["zv"], a0["zv"]) == 0.0
        else:
            assert _reldiff(a["zv"], a0["zv"]) > 0.1
        assert _reldiff(g, g0) > 0.1, phase

    params, c, _, x, y = setup
    mask = init_mask(params["theta"], base)
    z0 = CT.eval_state(M, c["eval_free"], base, params["theta"], mask, x, jax.random.PRNGKey(0))
    zp = CT.eval_state(M, c["eval_free"], dataclasses.replace(base, poison=("eval",)),
                       params["theta"], mask, x, jax.random.PRNGKey(0))
    assert _reldiff(zp, z0) > 0.1 and _spread(zp) < 1e-5 and _spread(z0) > 0.1

    g, _, a = _grads(setup, dataclasses.replace(base, poison=PHASES))
    assert _spread(a["z_free"]) < 1e-5 and _reldiff(g, g0) > 0.1


def test_conductance_grid_and_straight_through():
    t = jax.random.normal(jax.random.PRNGKey(0), (3, 3, 8, 8))
    q = quant_branch(t, 3)
    assert len(np.unique(np.asarray(q))) <= 2 * 7 + 1
    assert float(jnp.max(jnp.abs(q - t))) <= float(jnp.max(jnp.abs(t))) / 14 + 1e-6
    assert np.allclose(jax.grad(lambda u: jnp.sum(quant_branch(u, 3) * u))(t), q + t)

    theta = {"w": t, "b": jnp.ones((8,))}
    cc = ChipConfig(branches=0.0, wq_bits=2, seed=1)
    w = phys_map(theta, init_mask(theta, cc), cc)
    assert len(np.unique(np.asarray(w["w"]))) <= 2 * (2 ** 2 - 1) + 1
    assert w["b"] is theta["b"]                            # digital tensors untouched


def test_mismatch_and_per_use_noise():
    theta = {"w": jnp.ones((3, 3, 16, 16)), "b": jnp.ones((16,))}
    cc = ChipConfig(mismatch=0.3, dyn_noise=0.05, seed=1)
    mask = init_mask(theta, cc)
    thp = phys_map(theta, mask, cc)
    assert abs(float(jnp.std(thp["w"])) - 0.3) < 0.05 and float(jnp.min(thp["w"])) >= 0.01 - 1e-7
    assert _maxdiff(phys_map(theta, init_mask(theta, cc), cc), thp) == 0.0   # fixed per chip
    d1, d2 = dyn(thp, jax.random.PRNGKey(1), cc, "nudge"), dyn(thp, jax.random.PRNGKey(2), cc, "nudge")
    assert _maxdiff(d1, d2) > 0.0 and d1["b"] is thp["b"]
    assert abs(float(jnp.std(d1["w"] / thp["w"])) - 0.05) < 0.01
