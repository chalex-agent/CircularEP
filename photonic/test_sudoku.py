"""CPU tests of the Track 2a harness on a tiny 4x4 configuration:
python -m pytest photonic/test_sudoku.py -q"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core import solvers as CS
from photonic import mesh as MS
from photonic import sudoku as PS
from photonic import sudoku_heal as H
from recursive import ep as EP
from recursive import model as M

jax.config.update("jax_default_matmul_precision", "highest")

TINY = dict(N=4, C=8, T_free=30, T_free_warm=10, T_nudg=20, m=4, var_pen=0.0, bs=4,
            eval_stages=2)


@pytest.fixture(scope="module")
def setup():
    cfg = PS.make_cfg(TINY)
    PS.configure(cfg)
    p = PS.init_params(jax.random.PRNGKey(0), cfg, "mesh")
    th = PS.realise(p["theta"], "mesh")
    rng = np.random.default_rng(0)
    puz = jnp.asarray(rng.integers(0, 5, (4, 16)))
    lab = jnp.asarray(rng.integers(0, 4, (4, 16)))
    y = jax.random.normal(jax.random.PRNGKey(1), (4, 16, 8)) * 0.3
    hw = dict(W={k: th[k] for k in M.MIX_MATS}, A=None, B=None, sat=None, rms=None, ppr=None)
    return cfg, p, th, puz, lab, y, hw


def test_precision_is_highest():
    PS.assert_precision()


def test_hardware_forward_matches_the_model(setup):
    cfg, p, th, puz, lab, y, hw = setup
    x_inj = M.embed(th, puz, y)
    z = tuple(jax.random.normal(jax.random.PRNGKey(i), a.shape)
              for i, a in enumerate(M.init_state(th, x_inj)))
    for a, b in zip(H.sweep(th, hw, z, x_inj, None, (False, False)), M.block_sweep(th, z, x_inj)):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(H.energy(th, hw, z, x_inj, None, (False, False)),
                               M.energy_internal(th, z, x_inj), rtol=1e-5)


def test_keyed_anderson_matches_core(setup):
    cfg, p, th, puz, lab, y, hw = setup
    x_inj = M.embed(th, puz, y)
    z0 = M.init_state(th, x_inj)
    v0, sh = CS.flatten_state(z0)
    g = lambda v: CS.flatten_state(M.block_sweep(th, CS.unflatten_state(v, sh), x_inj))[0]
    ref = CS.anderson(g, v0, m=4, max_iter=30)
    got, tr = H.anderson_k(lambda v, i: g(v), v0, 4, 30)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)
    assert tr[-1] < tr[0]


def test_stage_contrast_matches_recursive_ep(setup):
    """The healing stage's EP contrast for the dense ring matrices equals
    recursive.ep.stage_grads (noise off, no pruning, no variance penalty)."""
    cfg, p, th, puz, lab, y, hw = setup
    z0 = M.init_state(th, M.embed(th, puz, y))
    c = {k: cfg[k] for k in PS.EP_KEYS}
    ref, zf_ref, _, _ = EP.stage_grads({"theta": th, "psi": p["psi"]}, puz, lab, y, z0,
                                       jax.random.PRNGKey(2), cold=True, prune_k=0, cfg=c)
    G, zf, _, _, _ = H.stage(th, p["psi"], hw, puz, lab, y, z0, jax.random.PRNGKey(2),
                             cold=True, c=c, det=(False, False))
    for k in M.MIX_MATS:
        np.testing.assert_allclose(G["W"][k], ref["theta"][k], rtol=2e-3, atol=1e-6)


def test_phase_gradient_is_the_pulled_back_contrast(setup):
    """EP in phase space: the contrast of dE/dphase at z+ and z- equals the mesh vjp of the
    dense contrast (the mesh Jacobian is the same at both states)."""
    cfg, p, th, puz, lab, y, hw = setup
    x_inj = M.embed(th, puz, y)
    zs = [tuple(jax.random.normal(jax.random.PRNGKey(10 * j + i), a.shape)
                for i, a in enumerate(M.init_state(th, x_inj))) for j in (1, 2)]
    k = "Wc1"

    def E(q, z):
        return M.energy_internal({**th, k: MS.build(q, PS.SHAPES[k])}, z, x_inj)

    direct = jax.tree_util.tree_map(lambda a, b: a - b, jax.grad(E)(p["theta"][k], zs[0]),
                                    jax.grad(E)(p["theta"][k], zs[1]))
    gW = lambda z: jax.grad(lambda W: M.energy_internal({**th, k: W}, z, x_inj))(th[k])
    _, pull = jax.vjp(lambda q: MS.build(q, PS.SHAPES[k]), p["theta"][k])
    pulled = pull(gW(zs[0]) - gW(zs[1]))[0]
    for leaf in ("tu", "tv", "s"):
        np.testing.assert_allclose(direct[leaf], pulled[leaf], rtol=1e-3, atol=1e-5)


def test_chip_chain_matches_the_recipe_chain(setup):
    """Noise off, healthy chip: the healing evaluator's free chain gives the same
    per-stage predictions as recursive.pipeline.chain."""
    from recursive import pipeline as PL
    cfg, p, th, puz, lab, y, hw = setup
    ref = PL.chain({"theta": th, "psi": p["psi"]}, puz, 3, cfg)
    got, res, _ = H._chain(th, p["psi"], hw, puz, jax.random.PRNGKey(0), stages=3,
                           Tf=cfg["T_free"], Tw=cfg["T_free_warm"], m=cfg["m"],
                           det=(False, False))
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref["probs"]).argmax(-1))
    np.testing.assert_allclose(res, ref["res"][-1], rtol=1e-3, atol=1e-7)


def test_burst_fires_in_one_layer_and_anneals():
    err_h = np.array([1.0, 2.0, 3.0, 4.0])
    err_f = np.array([1.5, 9.0, 3.3, 4.0])          # Wt2 spikes most relative to healthy
    layer = H.burst_layer(err_f, err_h)
    assert H.MIX[layer] == "Wt2"
    n = 1000                                        # 2% of the budget = 20 updates
    for step in range(n):
        m = H.burst_multipliers(layer, step, n, 5.0)
        assert np.all(m[np.arange(4) != layer] == 1.0)   # never another layer
        if step < 20:
            assert m[layer] > 1.0
        else:
            assert m[layer] == 1.0
    assert H.burst_multipliers(layer, 0, n, 5.0)[layer] == 5.0


def test_sram_counts_every_byte(setup):
    cfg, p, th, puz, lab, y, hw = setup
    fair = H.sram("patch", th, 4, 8, 100)
    assert not any("healthy" in k or "W" in k for k in fair)       # no weight copy
    n_patch = sum(8 * (a + b) for a, b in PS.SHAPES.values())
    assert fair["patch"] == n_patch * 4 and fair["adam_m"] == fair["adam_v"] == n_patch * 4
    assert fair["total"] == sum(v for k, v in fair.items() if k != "total")
    orc = H.sram("oracle", th, 4, 8, 100)
    assert orc["chip_model_W"] == 4 * sum(a * b for a, b in PS.SHAPES.values())
    assert orc["total"] > fair["total"]
    twin = H.sram("twin", th, 4, 8, 100)
    assert twin["healthy_commands"] == 4 * sum(MS.count_params(s) for s in PS.SHAPES.values())
    assert H.sram("insitu", th, 4, 8, 100)["total"] == 0
    b2 = H.sram("b2", th, 4, 8, 100)
    assert b2["smoothing"] == twin["healthy_commands"]


def test_split_is_disjoint():
    a, b = PS.VAL_SLICE
    assert (a, b) == (178000, 180000) and PS.TEST_SLICE == (0, 2000)
