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


# ---------------------------- step 4: damage, Mode B, counters ----------------------------
from chip import devices as DV
from chip.damage import DamageConfig, make_damage, drift_rate, fault_stats, xbar_names
from chip.sim import STUCK0, STUCKMAX

DEV = ChipConfig(mismatch=0.3, branches=0.0, wq_bits=3, seed=3)


def _toy(n=4096):
    """One crossbar tensor "w" whose branches have equal scales A_p = A_n = 1, and a bias."""
    w = jax.random.uniform(jax.random.PRNGKey(5), (1, 1, 64, n // 64), minval=-1.0, maxval=1.0)
    w = w.at[0, 0, 0, 0].set(1.0).at[0, 0, 0, 1].set(-1.0)
    return {"w": w, "b": jnp.zeros((n // 64,))}


def test_damage_kinds(setup):
    theta = setup[0]["theta"]
    n_dev = 2 * sum(int(t.size) for t in jax.tree_util.tree_leaves(theta) if t.ndim == 4)
    for kind in ("stuck0", "stuckmax"):
        f = fault_stats(make_damage(theta, DEV, DamageConfig(kind, 0.13, seed=1)))
        hit = f[kind] / n_dev
        assert abs(hit - 0.13) < 0.005 and f["stuck0" if kind == "stuckmax" else "stuckmax"] == 0
    dmg = make_damage(theta, DEV, DamageConfig("focal", 0.2, layer="conv2", seed=1))
    names = xbar_names(theta)
    assert sorted(names) == ["conv1", "conv2", "stem0", "stem1", "stem2"]
    leaves = [c for c in jax.tree_util.tree_leaves(dmg["stuck"]["p"]) if c.ndim]
    assert all(int(jnp.sum(c > 0)) == 0 for nm, c in zip(names, leaves) if nm != "conv2")
    c2 = np.concatenate([np.ravel(dmg["stuck"][b]["conv2"]) for b in "pn"])
    assert abs(np.mean(c2 > 0) - 0.2) < 0.005
    assert abs(np.sum(c2 == STUCK0) / np.sum(c2 > 0) - 0.5) < 0.02
    assert make_damage(theta, DEV, DamageConfig()) is None


def test_damage_on_deployed_weights():
    theta = _toy()
    cc = ChipConfig(branches=0.0, wq_bits=3)
    mask = init_mask(theta, cc)
    clean = phys_map(theta, mask, cc)
    for kind in ("stuck0", "stuckmax"):
        dmg = make_damage(theta, cc, DamageConfig(kind, 0.3, seed=2))
        w = phys_map(theta, mask, cc, dmg)["w"]
        cp, cn = dmg["stuck"]["p"]["w"], dmg["stuck"]["n"]["w"]
        gp, gn = jax.nn.relu(clean["w"]), jax.nn.relu(-clean["w"])   # healthy branches (A = 1)
        v = 0.0 if kind == "stuck0" else 1.0
        exp = jnp.where(cp > 0, v, gp) - jnp.where(cn > 0, v, gn)
        assert _maxdiff(w, exp) <= 1e-6 and _maxdiff(w, clean["w"]) > 0.5
    # severity 0 and an explicit healthy event change nothing
    dmg0 = make_damage(theta, cc, DamageConfig("stuck0", 0.0))
    assert _maxdiff(phys_map(theta, mask, cc, dmg0), clean) == 0.0
    # drift: identity at t = 0, relative std = severity after one epoch of steps
    dd = DamageConfig("drift", 0.1, seed=4)
    dmg = make_damage(theta, cc, dd)
    rate = drift_rate(dd, 100)
    assert _maxdiff(phys_map(theta, mask, cc, dmg, rate, 0), clean) == 0.0
    w1 = phys_map(theta, mask, cc, dmg, rate, 100)["w"]
    g = clean["w"] != 0
    rel = (w1 - clean["w"])[g] / clean["w"][g]
    assert abs(float(jnp.std(rel)) - 0.1) < 0.01


@pytest.mark.parametrize("kind", ["none", "focal", "drift"])
def test_mode_b_programs_the_mode_a_chip(setup, kind):
    """A freshly programmed Mode B chip deploys exactly Mode A's weights, damaged or not,
    and gives the same EP gradients."""
    params, c, _, x, y = setup
    cc = dataclasses.replace(ON, branches=0.1)
    theta = params["theta"]
    mask = init_mask(theta, cc)
    dc = DamageConfig(kind, 0.2 if kind != "drift" else 0.5, layer="conv1", seed=1)
    dmg, rate = make_damage(theta, cc, dc), drift_rate(dc, 10)
    dev = DV.init_dev(theta, cc)
    assert _maxdiff(DV.deployed(theta, dev, mask, cc, dmg, rate, 7),
                    phys_map(theta, mask, cc, dmg, rate, 7)) == 0.0
    nan = jax.tree_util.tree_map(lambda t: jnp.full_like(t, jnp.nan) if t.ndim == 4 else t, theta)
    k = jax.random.PRNGKey(9)
    ga, _, _ = CT.chip_grads(M, c, cc, theta, mask, params["psi"], x, y, k, dmg, rate, 7)
    gb, _, _ = CT.grads_on(M, c, cc, DV.deployed(nan, dev, mask, cc, dmg, rate, 7),
                           params["psi"], x, y, k)
    assert _maxdiff(ga, gb) == 0.0


def _update(theta, cc, bc, G, steps, dmg=None):
    mask = init_mask(theta, cc)
    dev = DV.init_dev(theta, cc)
    k0 = dev["k"]
    n_fire = 0.0
    for i in range(steps):
        W = DV.deployed(theta, dev, mask, cc, dmg)
        dev, fired, _ = DV.update(dev, G, W, mask, cc, bc, jax.random.PRNGKey(i), dmg)
        n_fire += float(fired)
    return k0, dev, n_fire


def test_b1_pulse_probability_and_direction():
    theta = _toy(64 * 512)
    cc = ChipConfig(branches=0.0, wq_bits=3)
    G = {"w": jnp.full_like(theta["w"], 2.0).at[:, :, :32].set(-3.0), "b": theta["b"]}
    k0, dev, n_fire = _update(theta, cc, DV.ModeBConfig("B1", rate=0.25, pen=0.0), G, 1)
    # equal scales and |G|: the calibrated |dk| is 0.25 on every device -> 25% fire
    assert abs(n_fire / (2 * theta["w"].size) - 0.25) < 0.01
    dp = dev["k"]["p"]["w"] - k0["p"]["w"]
    dn = dev["k"]["n"]["w"] - k0["n"]["w"]
    pos = np.asarray(G["w"] > 0)
    # dL/dW > 0: g+ goes down and g- goes up (W decreases); the other way for G < 0
    assert np.all(np.asarray(dp)[pos] <= 0) and np.all(np.asarray(dn)[pos] >= 0)
    assert np.all(np.asarray(dp)[~pos] >= 0) and np.all(np.asarray(dn)[~pos] <= 0)
    lv = np.asarray(dev["k"]["p"]["w"])
    assert lv.min() >= 0 and lv.max() <= 7 and np.all(lv == np.round(lv))
    # stuck devices never move
    dmg = make_damage(theta, cc, DamageConfig("stuck0", 0.5, seed=3))
    k0, dev, _ = _update(theta, cc, DV.ModeBConfig("B1", rate=0.5, pen=0.0), G, 3, dmg)
    st = np.asarray(dmg["stuck"]["p"]["w"] > 0)
    assert np.all(np.asarray(dev["k"]["p"]["w"])[st] == np.asarray(k0["p"]["w"])[st])


def test_b2_accumulator_writes_on_crossing():
    theta = _toy()
    cc = ChipConfig(branches=0.0, wq_bits=3)
    G = {"w": jnp.full_like(theta["w"], 1.0), "b": theta["b"]}
    n = 2 * theta["w"].size
    # no leak, dk = 0.3: writes at steps 4, 7, 10 -> 3 per device in 10 steps
    _, _, n_fire = _update(theta, cc, DV.ModeBConfig("B2", rate=0.3, leak=0.0, pen=0.0), G, 10)
    assert n_fire == 3 * n
    # leak 0.5: the accumulator settles at 0.3 / 0.5 = 0.6 < 1 and never writes
    _, _, n_fire = _update(theta, cc, DV.ModeBConfig("B2", rate=0.3, leak=0.5, pen=0.0), G, 30)
    assert n_fire == 0


def test_local_penalty():
    w = jax.random.normal(jax.random.PRNGKey(1), (3, 3, 4, 6))
    n = jnp.sqrt(jnp.sum(w * w, axis=(0, 1, 2)))
    ref = n.at[:3].set(n[:3] * 0.5)                        # channels 0-2 grew past their ref
    pen = lambda u: 0.7 / 2 * jnp.sum(jax.nn.relu(jnp.sqrt(jnp.sum(u * u, axis=(0, 1, 2))) - ref) ** 2)
    g = DV.penalty_grad(w, ref, 0.7)
    assert np.allclose(g, jax.grad(pen)(w), atol=1e-6)
    assert float(jnp.max(jnp.abs(g[..., 3:]))) == 0.0 and float(jnp.min(jnp.abs(g[..., :3]).sum((0, 1, 2)))) > 0


def test_write_counters(setup):
    theta = _toy()
    cc = ChipConfig(branches=0.0, wq_bits=3)
    assert float(DV.mode_a_pulses(theta, theta, cc)) == 0.0
    w2 = theta["w"].at[0, 0, 5, 5].set(3 / 7).at[0, 0, 6, 6].set(-1 / 7)
    k0 = DV.levels(theta, cc)
    old5 = float(k0["p"]["w"][0, 0, 5, 5]) - float(k0["n"]["w"][0, 0, 5, 5])
    old6 = float(k0["p"]["w"][0, 0, 6, 6]) - float(k0["n"]["w"][0, 0, 6, 6])
    expect = abs(3 - old5) + abs(-1 - old6) if old5 * 3 >= 0 and old6 <= 0 else None
    t2 = {**theta, "w": w2}
    got = float(DV.mode_a_pulses(theta, t2, cc))
    k1 = DV.levels(t2, cc)
    direct = sum(float(jnp.sum(jnp.abs(k1[b]["w"] - k0[b]["w"]))) for b in "pn")
    assert got == direct and got > 0 and (expect is None or got == expect)
    dmg = make_damage(theta, cc, DamageConfig("stuck0", 1.0))  # every device stuck
    assert float(DV.mode_a_pulses(theta, t2, cc, dmg)) == 0.0

    params = setup[0]
    n_x = sum(int(t.size) for t in jax.tree_util.tree_leaves(params["theta"]) if t.ndim == 4)
    a, b = DV.sram_bytes(params, "A"), DV.sram_bytes(params, "B1")
    assert a["master_fp32"] == 4 * n_x and a["adam_moments"] == 8 * n_x
    assert a["digital_adam"] == b["digital_adam"] and b["total"] < 0.02 * a["total"]


@pytest.mark.parametrize("mode", ["B1", "B2"])
def test_mode_b_step(setup, mode):
    """Two Mode B steps on the CIFAR model: finite, the crossbar moves only by whole
    levels through pulses, theta's crossbar stays NaN (never read), the digital
    tensors train."""
    params, c, opt, x, y = setup
    cc = dataclasses.replace(ON, branches=0.0)
    theta = params["theta"]
    mask = init_mask(theta, cc)
    W0 = phys_map(theta, mask, cc)
    dev = DV.set_refs(DV.init_dev(theta, cc), W0)
    nan = jax.tree_util.tree_map(lambda t: jnp.full_like(t, jnp.nan) if t.ndim == 4 else t, theta)
    p = {"theta": nan, "psi": params["psi"], "dev": dev}
    stats = CT.RunStats()
    bc = DV.ModeBConfig(mode, rate=0.05 if mode == "B1" else 0.6, leak=0.0)
    step = CT.make_train_step_b(M, {**c, "cap": 0.0}, opt, cc, mask, bc, stats=stats)
    o = opt.init(p)
    for i in range(2):
        p, o, logs = step(p, o, x, y, jax.random.PRNGKey(200 + i))
        assert np.isfinite(float(logs["loss"]))
    assert stats.t == 2 and stats.totals(1)["pulses"] > 0
    assert all(bool(jnp.all(jnp.isnan(t))) for t in jax.tree_util.tree_leaves(p["theta"]) if t.ndim == 4)
    k1 = p["dev"]["k"]["p"]["conv1"]
    assert float(jnp.max(jnp.abs(k1 - jnp.round(k1)))) == 0.0
    assert _maxdiff(k1, dev["k"]["p"]["conv1"]) >= 1.0
    assert _maxdiff(p["psi"], params["psi"]) > 0
    assert float(p["dev"]["cal"]) == 1.0 and float(p["dev"]["gain"]["conv1"]) > 0
    z = CT.eval_state(M, c["eval_free"], cc, p["theta"], mask, x, jax.random.PRNGKey(0),
                      dev=p["dev"])
    assert all(bool(jnp.all(jnp.isfinite(t))) for t in z)


def test_burst_locks_calm_tensors_and_bursts_neighbours(setup):
    """Error-triggered burst (chip.heal): with every threshold out of reach no tensor
    is written; with only conv1's threshold crossed, conv1 and its neighbour conv2
    are written and the encoder stays locked."""
    from chip import heal as H
    params, c, opt, x, y = setup
    cc = dataclasses.replace(ON, branches=0.0)
    theta = params["theta"]
    names = H.xbar_names(theta)
    mask = init_mask(theta, cc)
    W0 = phys_map(theta, mask, cc)
    nan = jax.tree_util.tree_map(lambda t: jnp.full_like(t, jnp.nan) if t.ndim == 4 else t, theta)
    bc = DV.ModeBConfig("B1", rate=0.05)
    burst = H.Burst(adj=H.adjacency(names))
    assert burst.adj[names.index("conv1")] == tuple(int(n == "conv2") for n in names)
    for hot, written in (((), set()), (("conv1",), {"conv1", "conv2"})):
        dev = DV.set_refs(DV.init_dev(theta, cc), W0)
        thr = jnp.asarray([0.0 if n in hot else 1e9 for n in names])
        dev = {**dev, "burst": {"thr": thr, "ema": jnp.zeros(len(names))}}
        p = {"theta": nan, "psi": params["psi"], "dev": dev}
        step = CT.make_train_step_b(M, {**c, "cap": 0.0}, opt, cc, mask, bc, burst=burst)
        p, _, logs = step(p, opt.init(p), x, y, jax.random.PRNGKey(5))
        moved = {n for n in names if _maxdiff(p["dev"]["k"]["p"][n] if n.startswith("conv")
                                              else p["dev"]["k"]["p"]["stem"][int(n[-1])]["w"],
                                              dev["k"]["p"][n] if n.startswith("conv")
                                              else dev["k"]["p"]["stem"][int(n[-1])]["w"]) > 0}
        assert moved == written, (hot, moved)
