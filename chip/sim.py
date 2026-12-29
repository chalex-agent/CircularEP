"""Analog chip simulator for the circular vision model, ported from proxy/analog_paper.py of
rel-int/ScalingPCtoLLMs (commit 133098c), which follows Jeong et al. 2026 (Neuromorph.
Comput. Eng. 6 044030). Saturation and error-unit offsets are not ported.

The trainer keeps a full-precision master copy theta (Mode A). The chip holds the deployed
weights phys_map(theta, mask), and every computation reads a per-use draw of them,
dyn(phys, key). Every flaw is off by default, and then phys_map and dyn return theta
unchanged.

Crossbar tensors (is_xbar): the convolution kernels, i.e. stem[i]["w"], conv1 and conv2.
Biases, GroupNorm parameters and the readout head psi stay digital, as the embedding,
positions and head do in the source.

    mismatch s      W_eff = W (1 + s xi), xi fixed per weight: N(0,1) clipped so that
                    1 + s xi >= 0.01 ("gauss"), or U(-1, 1) ("uniform")
    branches c      signed weight as two non-negative branches, each with its own
                    mismatch, plus a common-mode conductance c * mean|W| (per tensor):
                    W_eff = (W+ + cm)(1 + s xi+) - (W- + cm)(1 + s xi-); c < 0 = off
    wq_bits N       N bits per non-negative branch: signed grid k A / (2^N - 1),
                    |k| <= 2^N - 1, A = max|W| per tensor, straight-through estimator
                    (identity backward); applied per branch with branches, else after
                    mismatch
    dyn_noise s     every crossbar weight x max(1 + s zeta, 0), zeta ~ N(0,1) drawn anew
                    at every use (see chip.train for what one use is)
    poison          phases whose chip weights read as zero (test only, see
                    chip/test_chip.py): any subset of PHASES
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp

PHASES = ("free", "nudge", "readout", "eval")
HEALTHY, STUCK0, STUCKMAX = 0, 1, 2                 # device codes of chip.damage

_tl = jax.tree_util


@dataclass(frozen=True)
class ChipConfig:
    mismatch: float = 0.0
    mm_dist: str = "gauss"
    branches: float = -1.0
    wq_bits: int = 0
    dyn_noise: float = 0.0
    seed: int = 0
    poison: tuple = ()

    def __post_init__(self):
        assert self.mm_dist in ("gauss", "uniform"), self.mm_dist
        assert set(self.poison) <= set(PHASES), self.poison

    @property
    def static_off(self):
        """True when the deployed weights are the master weights."""
        return self.mismatch <= 0 and self.branches < 0 and self.wq_bits <= 0


def is_xbar(t):
    """Crossbar tensors: the convolution kernels (HWIO, ndim 4)."""
    return t.ndim == 4


def _tsplit(key, tree):
    leaves = _tl.tree_leaves(tree)
    return _tl.tree_unflatten(_tl.tree_structure(tree), list(jax.random.split(key, len(leaves))))


def init_mask(theta, cc):
    """Fixed per-chip mismatch factors {"p": m+, "n": m-} (m- only used with branches),
    drawn from PRNGKey(cc.seed); ones on digital tensors or with mismatch 0."""
    kp, kn = jax.random.split(jax.random.PRNGKey(cc.seed))

    def draw(k, t):
        if not is_xbar(t) or cc.mismatch <= 0:
            return jnp.ones_like(t)
        if cc.mm_dist == "gauss":
            return jnp.maximum(1 + cc.mismatch * jax.random.normal(k, t.shape, t.dtype), 0.01)
        return 1 + cc.mismatch * jax.random.uniform(k, t.shape, t.dtype, -1.0, 1.0)

    return {"p": _tl.tree_map(draw, _tsplit(kp, theta), theta),
            "n": _tl.tree_map(draw, _tsplit(kn, theta), theta)}


def quant_branch(t, N):
    """N bits per non-negative branch: signed grid k A/(2^N-1), |k| <= 2^N-1,
    A = max|t|; straight-through."""
    if N <= 0:
        return t
    L = 2.0 ** N - 1
    A = jnp.max(jnp.abs(t)) + 1e-30
    q = jnp.round(t / A * L) / L * A
    return t + jax.lax.stop_gradient(q - t)


def branch_scale(w):
    """A, the largest conductance of a non-negative branch tensor (quant_branch's)."""
    return jnp.max(jnp.abs(w)) + 1e-30


def device_out(g, A, code, xi, rate, t):
    """The conductance a branch tensor of devices shows: g (on the grid) with the stuck
    devices (chip.damage codes) at 0 or A, times the drift factor
    max(1 + rate xi t, 0) at training step t (xi None: no drift)."""
    g = jnp.where(code == STUCK0, 0.0, jnp.where(code == STUCKMAX, A, g))
    if xi is None or rate == 0.0:
        return g
    return g * jnp.maximum(1.0 + rate * xi * t, 0.0)


def phys_map(theta, mask, cc, dmg=None, rate=0.0, t=0):
    """Deployed weights: branches / mismatch, then the per-branch conductance grid
    (crossbar tensors only); with a damage event dmg (chip.damage.make_damage) the
    stuck devices and the drift at step t (rate: chip.damage.drift_rate) on top. Returns
    theta itself when every static flaw is off and dmg is None."""
    if cc.static_off and dmg is None:
        return theta
    drift = dmg is not None and dmg["xi"] is not None
    sp, sn = (dmg["stuck"]["p"], dmg["stuck"]["n"]) if dmg is not None else (mask["p"],) * 2
    xp, xn = (dmg["xi"]["p"], dmg["xi"]["n"]) if drift else (sp, sn)

    def one(t_, mp, mn, cp, cn, ep, en):
        if not is_xbar(t_):
            return t_
        if cc.branches >= 0:
            cm = cc.branches * jnp.mean(jnp.abs(t_))
            wp, wn = jax.nn.relu(t_) + cm, jax.nn.relu(-t_) + cm
            if cc.wq_bits > 0:
                if dmg is not None:
                    Ap, An = branch_scale(wp), branch_scale(wn)
                wp, wn = quant_branch(wp, cc.wq_bits), quant_branch(wn, cc.wq_bits)
                if dmg is not None:
                    wp = device_out(wp, Ap, cp, ep if drift else None, rate, t)
                    wn = device_out(wn, An, cn, en if drift else None, rate, t)
            return wp * mp - wn * mn
        w = t_ * mp
        return quant_branch(w, cc.wq_bits) if cc.wq_bits > 0 else w

    return _tl.tree_map(one, theta, mask["p"], mask["n"], sp, sn, xp, xn)


def dyn(theta_phys, key, cc, phase):
    """The chip weights one use in `phase` (one of PHASES) reads: per-use
    multiplicative noise on every crossbar weight (fresh draw per key). Returns
    theta_phys itself when noise is off and the phase is not poisoned."""
    assert phase in PHASES, phase
    if phase in cc.poison:
        return _tl.tree_map(lambda t: jnp.zeros_like(t) if is_xbar(t) else t, theta_phys)
    if cc.dyn_noise <= 0:
        return theta_phys
    return _tl.tree_map(
        lambda t, k: t * jnp.maximum(1 + cc.dyn_noise * jax.random.normal(k, t.shape, t.dtype), 0.0)
        if is_xbar(t) else t,
        theta_phys, _tsplit(key, theta_phys))
