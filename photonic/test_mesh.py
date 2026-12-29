"""CPU tests of photonic.mesh: python -m pytest photonic/test_mesh.py -q"""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", False)
jax.config.update("jax_default_matmul_precision", "highest")

from photonic import mesh as MS  # noqa: E402


def _reference_U(theta, n):
    """Explicit product of n x n Givens matrices, layer 0 first."""
    _, L, mask = MS.layout(n)
    U = np.eye(n)
    for l in range(L):
        Ml = np.eye(n)
        for j in range(mask.shape[1]):
            if mask[l, j] == 0:
                continue
            a = 2 * j + (l % 2)
            b = a + 1
            c, s = math.cos(theta[l, j]), math.sin(theta[l, j])
            G = np.eye(n)
            G[a, a], G[a, b], G[b, a], G[b, b] = c, -s, s, c
            Ml = G @ Ml
        U = Ml @ U
    return U


@pytest.mark.parametrize("n", [2, 3, 4, 5, 8, 9, 81, 162])
def test_phase_count(n):
    assert int(MS.layout(n)[2].sum()) == MS.n_phases(n) == n * (n - 1) // 2


@pytest.mark.parametrize("n", [3, 4, 7, 10])
def test_orthogonal_matches_explicit_givens(n):
    _, L, mask = MS.layout(n)
    th = np.random.default_rng(n).uniform(-3, 3, mask.shape).astype(np.float32)
    U = np.asarray(MS.orthogonal(jnp.asarray(th), n))
    np.testing.assert_allclose(U, _reference_U(th, n), atol=1e-5)
    np.testing.assert_allclose(U @ U.T, np.eye(n), atol=1e-5)


def test_inactive_slots_do_not_matter():
    n = 7
    mask = MS.layout(n)[2]
    th = jax.random.uniform(jax.random.PRNGKey(0), mask.shape, minval=-3, maxval=3)
    junk = th + 5.0 * (1 - jnp.asarray(mask))
    np.testing.assert_allclose(MS.orthogonal(th, n), MS.orthogonal(junk, n), atol=1e-6)


def _fit_rotation(n, drop_layer=None):
    """Best squared error over 4 starts of Adam fitting the phases to a Haar-random
    rotation of n rails; drop_layer zeroes one layer (a control that must fail)."""
    import optax
    q, r = np.linalg.qr(np.random.default_rng(1).normal(size=(n, n)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    target = jnp.asarray(q, jnp.float32)

    def loss(th):
        if drop_layer is not None:
            th = th.at[drop_layer].set(0.0)
        return jnp.sum((MS.orthogonal(th, n) - target) ** 2)

    opt = optax.adam(0.05)

    @jax.jit
    def step(th, st):
        v, g = jax.value_and_grad(loss)(th)
        u, st = opt.update(g, st)
        return optax.apply_updates(th, u), st, v

    best = 1e9
    for seed in range(4):
        th = jax.random.uniform(jax.random.PRNGKey(seed), MS.layout(n)[2].shape,
                                minval=-3, maxval=3)
        st = opt.init(th)
        for _ in range(2000):
            th, st, v = step(th, st)
        best = min(best, float(v))
    return best


def test_mesh_reaches_a_random_rotation():
    """Universality spot check: the 6-rail mesh fits a random rotation; with its last
    layer removed it cannot (too few beam splitters)."""
    assert _fit_rotation(6) < 1e-4
    assert _fit_rotation(6, drop_layer=5) > 0.1


def _haar_so(n, B, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        q, r = np.linalg.qr(rng.normal(size=(n, n)))
        q = q * np.sign(np.diag(r))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        out.append(q)
    return np.stack(out)


@pytest.mark.parametrize("n", [2, 3, 5, 16, 32])
def test_decompose_is_exact(n):
    Q = _haar_so(n, 8, n)
    th = MS.decompose(Q)
    assert th.shape == (8,) + MS.layout(n)[2].shape
    assert np.all(th[:, MS.layout(n)[2] == 0] == 0)            # inactive slots unused
    U = np.asarray(jax.vmap(lambda t: MS.orthogonal(t, n))(jnp.asarray(th, jnp.float32)))
    np.testing.assert_allclose(U, Q, atol=2e-5)
    one = MS.decompose(Q[0])                                    # unbatched form
    np.testing.assert_allclose(one, th[0])
    with pytest.raises(ValueError):
        MS.decompose(Q[0] * np.r_[-1.0, np.ones(n - 1)][None, :])


@pytest.mark.parametrize("shape", [(81, 162), (162, 81), (6, 6)])
def test_from_dense_realises_the_matrix(shape):
    W = np.random.default_rng(3).normal(size=shape) / np.sqrt(shape[0])
    np.testing.assert_allclose(np.asarray(MS.build(MS.from_dense(W), shape)), W, atol=5e-5)


@pytest.mark.parametrize("shape", [(81, 162), (162, 81), (120, 240), (5, 5)])
def test_build_singular_values_and_shape(shape):
    p = MS.init_mesh(jax.random.PRNGKey(2), *shape, gain=0.5)
    W = MS.build(p, shape)
    assert W.shape == shape
    sv = np.sort(np.linalg.svd(np.asarray(W), compute_uv=False))
    np.testing.assert_allclose(sv, np.sort(np.abs(np.asarray(p["s"]))), rtol=1e-4, atol=1e-5)
    assert MS.count_params(shape) == (MS.n_phases(shape[0]) + MS.n_phases(shape[1])
                                      + min(shape))


def test_spectral_clip_caps_the_norm():
    p = MS.spectral_clip(MS.init_mesh(jax.random.PRNGKey(3), 30, 20, gain=3.0), 0.7)
    assert np.linalg.norm(np.asarray(MS.build(p, (30, 20))), 2) <= 0.7 + 1e-5


def test_no_fault_is_identity():
    shape = (9, 12)
    p = MS.init_mesh(jax.random.PRNGKey(4), *shape)
    e = MS.effective(p, MS.no_fault(p, shape))
    for k in p:
        np.testing.assert_array_equal(e[k], p[k])


def test_crosstalk_adds_kappa_times_neighbours():
    shape = (8, 8)
    p = MS.init_mesh(jax.random.PRNGKey(5), *shape)
    f = MS.make_fault(jax.random.PRNGKey(6), p, shape, xtalk=0.1)
    e = MS.effective(p, f)
    th = np.asarray(p["tu"])
    l, j = 2, 1                                   # an interior slot
    want = th[l, j] + 0.1 * (th[l, j - 1] + th[l, j + 1])
    assert abs(float(e["tu"][l, j]) - want) < 1e-6
    assert abs(float(e["tu"][l, 0]) - (th[l, 0] + 0.1 * th[l, 1])) < 1e-6


@pytest.mark.parametrize("frac", [0.15, 0.25])
def test_focal_dead_heaters(frac):
    n = 40
    mask = MS.layout(n)[2]
    dead = np.asarray(MS.focal_dead_mask(jax.random.PRNGKey(7), n, frac))
    n_act = int(mask.sum())
    assert int(dead.sum()) == round(frac * n_act)
    assert np.all(dead <= mask)                   # only active heaters die
    # focal: every dead slot lies within the radius of the round(frac * n_act) nearest
    # slots of a disc, so the dead region's bounding box is far smaller than the mesh
    idx = np.argwhere(dead > 0)
    span = (idx.max(0) - idx.min(0) + 1)
    assert span[0] * span[1] < 0.8 * mask.size


def test_dead_heater_ignores_command_and_gets_no_gradient():
    shape = (10, 10)
    p = MS.init_mesh(jax.random.PRNGKey(8), *shape)
    f = MS.make_fault(jax.random.PRNGKey(9), p, shape, fab=0.05, dead_frac=0.25)
    e = MS.effective(p, f)
    d = np.asarray(f["dead_u"]) > 0
    np.testing.assert_allclose(np.asarray(e["tu"])[d], np.asarray(f["fab_u"])[d], atol=1e-7)
    R = jax.random.normal(jax.random.PRNGKey(99), shape)
    g = jax.grad(lambda q: jnp.sum(MS.build_faulty(q, f, shape) * R))(p)
    assert np.all(np.asarray(g["tu"])[d] == 0.0)
    live = (~d) & (MS.layout(10)[2] > 0)
    assert np.mean(np.abs(np.asarray(g["tu"])[live]) > 1e-4) > 0.9


def test_fabrication_error_is_hidden_and_sized():
    shape = (81, 162)
    p = MS.init_mesh(jax.random.PRNGKey(10), *shape)
    f = MS.make_fault(jax.random.PRNGKey(11), p, shape, fab=0.05)
    assert abs(float(jnp.std(f["fab_v"])) - 0.05) < 0.003
    W0, W1 = MS.build(p, shape), MS.build_faulty(p, f, shape)
    rel = float(jnp.linalg.norm(W1 - W0) / jnp.linalg.norm(W0))
    assert 0.02 < rel < 1.0                       # a real but not destructive error


def test_drift_is_a_random_walk():
    shape = (20, 20)
    p = MS.init_mesh(jax.random.PRNGKey(12), *shape)
    f = MS.no_fault(p, shape)
    key = jax.random.PRNGKey(13)
    for _ in range(100):
        key, k = jax.random.split(key)
        f = MS.drift_step(k, f, 0.01)
    assert abs(float(jnp.std(f["drift_u"])) - 0.01 * 10) < 0.02


def test_detect_saturation_and_shot_noise():
    y = jnp.full((200000,), 0.5)
    sat = MS.detect(None, y, sat=1.0)
    np.testing.assert_allclose(sat, math.tanh(0.5), rtol=1e-6)
    noisy = MS.detect(jax.random.PRNGKey(14), y, photons=10.0)
    assert abs(float(jnp.mean(noisy)) - 0.5) < 0.01
    assert abs(float(jnp.var(noisy)) - 0.5 / 10.0) < 0.003
    assert MS.photons_per_sweep(0.2, 100, 8) == pytest.approx(160.0)
