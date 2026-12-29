"""CPU tests of Track 2b: the tiling, exact programming, the detector view and the burst.

    python -m pytest photonic/test_vision.py -q
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from photonic import vision_heal as H
from photonic import vision_mesh as VM
from vision.recipes import RECIPE, build_model


@pytest.fixture(scope="module")
def params():
    return build_model("cifar10", 0, RECIPE)


@pytest.mark.parametrize("N", [16, 32])
def test_program_is_exact(params, N):
    """The healthy chip realises every meshed tensor of the dense model."""
    cmd, meta = H.program(params, N)
    W = H.realise(cmd, None, meta, N)
    for n, w in VM.tensors(params).items():
        assert W[n].shape == w.shape
        assert float(jnp.max(jnp.abs(W[n] - w))) < 1e-5 * float(jnp.max(jnp.abs(w)))
        assert float(jnp.max(jnp.abs(cmd[n]["s"]))) <= 1.0 + 1e-6


def test_tiling_maps_blocks_to_channels():
    """Block [t, a, b] of a kernel maps input channels b*N.. to output channels a*N..
    of tap t."""
    w = jnp.arange(3 * 3 * 40 * 20, dtype=jnp.float32).reshape(3, 3, 40, 20)
    B = VM.to_blocks(w, 16)
    assert B.shape == (9, 2, 3, 16, 16)
    t, a, b, i, j = 4, 1, 2, 2, 5                     # tap (1, 1), out 16+2, in 32+5
    assert B[t, a, b, i, j] == w[1, 1, b * 16 + j, a * 16 + i]
    assert B[t, 1, 2, 4, 8] == 0                       # padding (out 20, in 40)
    np.testing.assert_array_equal(VM.from_blocks(B, w.shape), w)


def test_zero_fault_and_noiseless_detectors_change_nothing(params):
    cmd, meta = H.program(params, 16)
    W = H.realise(cmd, None, meta, 16)
    flt = H.make_faults(cmd, 16, "none", 0.0, "conv1", jax.random.PRNGKey(0))
    Wf = H.realise(cmd, flt, meta, 16)
    for n in W:
        np.testing.assert_allclose(Wf[n], W[n], atol=1e-6)
    x = jax.random.normal(jax.random.PRNGKey(1), (2, 32, 32, 3))
    det = {"photons": None, "sat": {n: None for n in W}}
    a = H.settle(params, W, x, 3, jax.random.PRNGKey(2), None)[1]
    b = H.settle(params, W, x, 3, jax.random.PRNGKey(2), det)[1]
    for u, v in zip(a, b):
        np.testing.assert_allclose(u, v, atol=1e-6)


def test_dead_fault_hits_one_tensor(params):
    cmd, meta = H.program(params, 16)
    flt = H.make_faults(cmd, 16, "dead", 0.25, "conv1", jax.random.PRNGKey(0))
    for n, f in flt.items():
        dead = float(f["dead_u"].sum() + f["dead_v"].sum())
        assert (dead > 0) == (n == "conv1"), n
    frac = float(flt["conv1"]["dead_u"].sum()) / (flt["conv1"]["dead_u"].shape[0] * 120)
    assert abs(frac - 0.25) < 0.01


def test_burst_fires_in_one_layer_and_anneals_by_2_percent():
    spike = {"stem0": 1.0, "stem1": 1.2, "stem2": 1.1, "conv1": 4.0, "conv2": 3.9, "V": 1.0}
    total, gain = 1000, 5.0
    m0 = H.burst_schedule(spike, 0, total, gain)
    assert m0["conv1"] == gain
    assert all(v == 1.0 for n, v in m0.items() if n != "conv1")
    assert H.burst_schedule(spike, 10, total, gain)["conv1"] == pytest.approx(3.0)
    for s in (20, 21, 500, 999):
        assert all(v == 1.0 for v in H.burst_schedule(spike, s, total, gain).values())
    fired = {n for s in range(total) for n, v in H.burst_schedule(spike, s, total, gain).items()
             if v > 1.0}
    assert fired == {"conv1"}
