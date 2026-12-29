"""Damage events on the simulated chip (runbook step 4). A damage event hits the devices:
with two branches per weight (ChipConfig.branches >= 0) every crossbar weight is two
devices, the conductances g+ and g- of W = g+ m+ - g- m-, each on the N-bit grid
k A / (2^N - 1), 0 <= k <= 2^N - 1, A the branch tensor's largest conductance.

    stuck0     a random `severity` fraction of all crossbar devices stops conducting:
               g = 0
    stuckmax   a random `severity` fraction of all crossbar devices is stuck fully on:
               g = A
    focal      a random `severity` fraction of the devices of one crossbar tensor
               (`layer`, see xbar_names), each faulty device stuck at 0 or at A with
               probability 1/2
    drift      every device's conductance drifts away from its programmed value over
               the recovery window: g x max(1 + severity xi t / steps_per_epoch, 0), xi ~
               N(0, 1) fixed per device, t the training steps since the damage event, so
               the relative drift has standard deviation `severity` after one epoch.
               Programming pulses do not reset it.

A stuck device ignores every programming pulse. Stuck codes are int8 trees (0 healthy,
1 stuck at zero, 2 stuck at max) of the shape of each crossbar tensor, one per branch
("p", "n"); digital tensors get a scalar 0. Everything is drawn from
PRNGKey(DamageConfig.seed). Kind "none" (the default) returns None, and None means an
undamaged chip everywhere.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from chip.sim import is_xbar, HEALTHY, STUCK0, STUCKMAX

KINDS = ("none", "stuck0", "stuckmax", "focal", "drift")

_tl = jax.tree_util


@dataclass(frozen=True)
class DamageConfig:
    kind: str = "none"
    severity: float = 0.0
    layer: str = "conv1"
    seed: int = 0

    def __post_init__(self):
        assert self.kind in KINDS, self.kind
        assert self.severity >= 0 and (self.kind == "drift" or self.severity <= 1), self.severity


def xbar_names(theta):
    """Names of the crossbar tensors (stem0, stem1, stem2, conv1, conv2) in leaf order."""
    names = []
    for path, t in _tl.tree_flatten_with_path(theta)[0]:
        if is_xbar(t):
            keys = [getattr(p, "key", getattr(p, "idx", None)) for p in path]
            names.append(f"stem{keys[1]}" if keys[0] == "stem" else str(keys[0]))
    return names


def make_damage(theta, cc, dc):
    """The damage event dc on the chip of theta: None for kind "none", else
    {"stuck": {"p", "n"}, "xi": {"p", "n"} or None}, trees like theta."""
    if dc.kind == "none":
        return None
    assert cc.branches >= 0 and cc.wq_bits > 0, "damage needs two branches and N-bit devices"
    names = iter(xbar_names(theta))
    assert dc.kind != "focal" or dc.layer in xbar_names(theta), (dc.layer, xbar_names(theta))
    leaves, tdef = _tl.tree_flatten(theta)
    keys = jax.random.split(jax.random.PRNGKey(dc.seed), len(leaves))
    stuck = {"p": [], "n": []}
    xi = {"p": [], "n": []}
    for t, k in zip(leaves, keys):
        if not is_xbar(t):
            for b in "pn":
                stuck[b].append(jnp.zeros((), jnp.int8))
                xi[b].append(jnp.zeros(()))
            continue
        name = next(names)
        for b, kb in zip("pn", jax.random.split(k)):
            k_hit, k_side, k_xi = jax.random.split(kb, 3)
            hit = jax.random.bernoulli(k_hit, dc.severity, t.shape)
            if dc.kind == "stuck0":
                code = jnp.where(hit, STUCK0, HEALTHY)
            elif dc.kind == "stuckmax":
                code = jnp.where(hit, STUCKMAX, HEALTHY)
            elif dc.kind == "focal":
                side = jnp.where(jax.random.bernoulli(k_side, 0.5, t.shape), STUCK0, STUCKMAX)
                code = jnp.where(hit & (name == dc.layer), side, HEALTHY)
            else:
                code = jnp.zeros(t.shape, jnp.int32)
            stuck[b].append(code.astype(jnp.int8))
            xi[b].append(jax.random.normal(k_xi, t.shape) if dc.kind == "drift"
                         else jnp.zeros(()))
    out = {"stuck": {b: _tl.tree_unflatten(tdef, stuck[b]) for b in "pn"}}
    out["xi"] = {b: _tl.tree_unflatten(tdef, xi[b]) for b in "pn"} if dc.kind == "drift" else None
    return out


def drift_rate(dc, steps_per_epoch):
    """Relative drift per training step per unit xi (0 unless kind is drift)."""
    return dc.severity / steps_per_epoch if dc.kind == "drift" else 0.0


def fault_stats(dmg):
    """Number of devices stuck at zero and at max (over both branches)."""
    if dmg is None:
        return dict(stuck0=0, stuckmax=0)
    leaves = [c for b in "pn" for c in _tl.tree_leaves(dmg["stuck"][b]) if c.ndim]
    return dict(stuck0=int(sum(int(jnp.sum(c == STUCK0)) for c in leaves)),
                stuckmax=int(sum(int(jnp.sum(c == STUCKMAX)) for c in leaves)))
