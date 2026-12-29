"""Device-level view of the chip (runbook step 4): Mode B, truly on-chip training with no
full-precision copy and no optimizer state for the crossbar, and the write and SRAM
counters of every mode.

Devices. With two branches (ChipConfig.branches >= 0) and N-bit devices (wq_bits N),
every crossbar weight is two devices b in (p, n) holding an integer level k_b in 0..L,
L = 2^N - 1, on the grid g_b = k_b A_b / L, A_b the branch tensor's largest conductance:

    W = out(g_p) m_p - out(g_n) m_n

with m the fixed mismatch (chip.sim.init_mask) and out() the stuck devices and drift of a
damage event (chip.sim.device_out). init_dev programs the levels from a master copy
exactly as chip.sim.phys_map rounds it, so a freshly programmed Mode B chip deploys the
same weights as Mode A.

Mode B update, per device, from the local EP gradient G = dL/dW at that weight (the
gradient chip.train reads off the chip) plus the local penalty below. The device's own
gradient is dL/dg_p = G m_p d_p and dL/dg_n = -G m_n d_n (d the drift factor), and its
desired level change is

    dk_b = -gain * (dL/dg_b) / (A_b / L)

with one gain per crossbar tensor, set at the first Mode B step so that the mean |dk|
over the tensor's devices is ModeBConfig.rate (a per-layer pulse strength, then fixed).

    B1  stochastic pulses: each device gets one pulse sign(dk) with probability
        min(|dk|, 1); no memory.
    B2  in-cell accumulator: a <- (1 - leak) a + dk per device (an analog element in
        the cell, e.g. a capacitor); when |a| >= thresh the device gets one pulse
        sign(a) and a -= sign(a); a is clipped to +-2 thresh.

A pulse moves the level by one, clipped to 0..L; a stuck device ignores it.

Local penalty (replaces chip.sim / vision.model.project_spectral, the global spectral
rescaling, in Mode B): on conv1 and conv2, every output channel c whose weight norm
grows past its norm at programming time, r_c, is pulled back:

    pen = pen_scale / 2 sum_c relu(||W_c|| - r_c)^2,   dpen/dW_c = pen_scale relu(||W_c|| - r_c) W_c / ||W_c||

Only the column's own norm and a per-channel reference enter (4 bytes per channel).

Counters. A pulse is one programming pulse to one device. Mode A reprograms the chip
from the master copy after every update: mode_a_pulses counts |level change| over the
non-stuck devices. Mode B counts the pulses it issues ("pulses", stuck and saturated
devices included) and the level changes they cause ("pulses_eff"). sram_bytes counts
each method's digital memory beside the chip, past what inference already needs.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from chip.damage import xbar_names
from chip.sim import is_xbar, branch_scale, device_out, HEALTHY

_tl = jax.tree_util
MODES = ("A", "B1", "B2")
PEN_LAYERS = ("conv1", "conv2")


@dataclass(frozen=True)
class ModeBConfig:
    mode: str = "B1"
    rate: float = 1e-3
    leak: float = 5e-3
    thresh: float = 1.0
    pen: float = 1.0

    def __post_init__(self):
        assert self.mode in ("B1", "B2"), self.mode
        assert self.rate > 0 and 0 <= self.leak < 1 and self.thresh > 0 and self.pen >= 0


def _check(cc):
    assert cc.branches >= 0 and cc.wq_bits > 0, "devices need two branches and N-bit levels"


def _branches(t, cc):
    cm = cc.branches * jnp.mean(jnp.abs(t))
    return jax.nn.relu(t) + cm, jax.nn.relu(-t) + cm


def levels(theta, cc):
    """{"p", "n"} trees of the integer levels chip.sim.phys_map programs from theta
    (scalar 0 on digital tensors)."""
    _check(cc)
    L = 2.0 ** cc.wq_bits - 1

    def one(t, b):
        if not is_xbar(t):
            return jnp.zeros(())
        w = _branches(t, cc)["pn".index(b)]
        return jnp.round(w / branch_scale(w) * L)

    return {b: _tl.tree_map(lambda t: one(t, b), theta) for b in "pn"}


def init_dev(theta, cc):
    """Program a Mode B chip from the master weights theta: levels k, scales A, B2
    accumulators a, per-tensor gains (uncalibrated, cal 0) and the penalty references
    (zero until set_refs)."""
    _check(cc)
    k = levels(theta, cc)
    A = {b: _tl.tree_map(lambda t: branch_scale(_branches(t, cc)["pn".index(b)])
                         if is_xbar(t) else jnp.zeros(()), theta) for b in "pn"}
    a = {b: _tl.tree_map(jnp.zeros_like, k[b]) for b in "pn"}
    zeros = _tl.tree_map(lambda t: jnp.zeros(()), theta)
    return dict(k=k, A=A, a=a, gain=zeros, ref=zeros, cal=jnp.zeros(()))


def set_refs(dev, W):
    """Penalty references r_c: per-output-channel norms of conv1 / conv2 of the deployed
    weights W (taken on the healthy chip, before any damage)."""
    ref = {**dev["ref"]}
    for name in PEN_LAYERS:
        ref[name] = _chan_norm(W[name])
    return {**dev, "ref": ref}


def _chan_norm(w):
    return jnp.sqrt(jnp.sum(w * w, axis=(0, 1, 2)))


def _drift(xi, rate, t):
    return 1.0 if xi is None or rate == 0.0 else jnp.maximum(1.0 + rate * xi * t, 0.0)


def _dmg_trees(dmg, like):
    """(stuck p, stuck n, xi p, xi n) trees; healthy / no drift when dmg is None."""
    zero = _tl.tree_map(lambda t: jnp.zeros((), jnp.int8), like)
    if dmg is None:
        return zero, zero, None, None
    xi = dmg["xi"]
    return (dmg["stuck"]["p"], dmg["stuck"]["n"],
            xi["p"] if xi is not None else None, xi["n"] if xi is not None else None)


def deployed(theta, dev, mask, cc, dmg=None, rate=0.0, t=0):
    """The deployed weights of a Mode B chip: theta's digital tensors, and on the
    crossbar out(k_p A_p / L) m_p - out(k_n A_n / L) m_n. Never reads theta's crossbar
    tensors."""
    L = 2.0 ** cc.wq_bits - 1
    sp, sn, xp, xn = _dmg_trees(dmg, theta)
    xp = xp if xp is not None else sp
    xn = xn if xn is not None else sn
    drift = dmg is not None and dmg["xi"] is not None

    def one(t_, kp, kn, Ap, An, mp, mn, cp, cn, ep, en):
        if not is_xbar(t_):
            return t_
        gp = device_out(kp / L * Ap, Ap, cp, ep if drift else None, rate, t)
        gn = device_out(kn / L * An, An, cn, en if drift else None, rate, t)
        return gp * mp - gn * mn

    return _tl.tree_map(one, theta, dev["k"]["p"], dev["k"]["n"], dev["A"]["p"],
                        dev["A"]["n"], mask["p"], mask["n"], sp, sn, xp, xn)


def penalty_grad(W, ref, scale):
    """dpen/dW of the local penalty on one output-channel-last tensor W."""
    n = _chan_norm(W)
    return scale * jax.nn.relu(n - ref) / (n + 1e-30) * W


def update(dev, G, W, mask, cc, bc, key, dmg=None, rate=0.0, t=0, mult=None):
    """One Mode B write: G the EP gradient tree (dL/dW, crossbar tensors used), W the
    deployed weights (for the penalty). mult: one pulse-strength multiplier per crossbar
    tensor, in xbar_names order (the error-triggered burst, chip.heal), applied to dk
    after the gain. Extra keys of dev pass through. Returns (dev, pulses issued, level
    changes)."""
    L = 2.0 ** cc.wq_bits - 1
    names = iter(xbar_names(G))
    leaves_G, tdef = _tl.tree_flatten(G)
    flat = lambda tree: tdef.flatten_up_to(tree)
    sp, sn, xp, xn = _dmg_trees(dmg, G)
    kp, kn, ap, an = flat(dev["k"]["p"]), flat(dev["k"]["n"]), flat(dev["a"]["p"]), flat(dev["a"]["n"])
    Ap, An, gain, ref = flat(dev["A"]["p"]), flat(dev["A"]["n"]), flat(dev["gain"]), flat(dev["ref"])
    mp, mn, Wl = flat(mask["p"]), flat(mask["n"]), flat(W)
    cp, cn = flat(sp), flat(sn)
    ep = flat(xp) if xp is not None else [None] * len(leaves_G)
    en = flat(xn) if xn is not None else [None] * len(leaves_G)
    keys = jax.random.split(key, len(leaves_G))
    out = {n: list(v) for n, v in dict(kp=kp, kn=kn, ap=ap, an=an, gain=gain).items()}
    issued = changed = jnp.zeros(())
    j = -1
    for i, g in enumerate(leaves_G):
        if not is_xbar(g):
            continue
        name = next(names)
        j += 1
        if name in PEN_LAYERS and bc.pen > 0:
            g = g + penalty_grad(Wl[i], ref[i], bc.pen)
        raw_p = -g * mp[i] * _drift(ep[i], rate, t) / (Ap[i] / L)
        raw_n = g * mn[i] * _drift(en[i], rate, t) / (An[i] / L)
        new_gain = bc.rate / (0.5 * (jnp.mean(jnp.abs(raw_p)) + jnp.mean(jnp.abs(raw_n))) + 1e-30)
        gn_ = jnp.where(dev["cal"] > 0, gain[i], new_gain)
        out["gain"][i] = gn_
        for b, raw, k, a, code, kk in (("p", raw_p, kp[i], ap[i], cp[i], keys[i]),
                                       ("n", raw_n, kn[i], an[i], cn[i], jax.random.fold_in(keys[i], 1))):
            dk = gn_ * raw if mult is None else gn_ * mult[j] * raw
            if bc.mode == "B1":
                fire = jax.random.uniform(kk, dk.shape) < jnp.minimum(jnp.abs(dk), 1.0)
                pulse = jnp.where(fire, jnp.sign(dk), 0.0)
            else:
                a = (1.0 - bc.leak) * a + dk
                fire = jnp.abs(a) >= bc.thresh
                pulse = jnp.where(fire, jnp.sign(a), 0.0)
                a = jnp.clip(a - pulse, -2 * bc.thresh, 2 * bc.thresh)
                out["a" + b][i] = a
            k_new = jnp.where(code == HEALTHY, jnp.clip(k + pulse, 0.0, L), k)
            out["k" + b][i] = k_new
            issued = issued + jnp.sum(fire)
            changed = changed + jnp.sum(k_new != k)
    un = lambda v: _tl.tree_unflatten(tdef, v)
    dev = dict(dev, k={"p": un(out["kp"]), "n": un(out["kn"])},
               a={"p": un(out["ap"]), "n": un(out["an"])}, gain=un(out["gain"]),
               cal=jnp.ones(()))
    return dev, issued, changed


def mode_a_pulses(theta_old, theta_new, cc, dmg=None):
    """Pulses to reprogram the Mode A chip from theta_old to theta_new: the summed
    |level change| over the non-stuck devices."""
    k0, k1 = levels(theta_old, cc), levels(theta_new, cc)
    sp, sn, _, _ = _dmg_trees(dmg, theta_new)
    total = jnp.zeros(())
    for b, s in (("p", sp), ("n", sn)):
        for a, c, code in zip(_tl.tree_leaves(k0[b]), _tl.tree_leaves(k1[b]), _tl.tree_leaves(s)):
            total = total + jnp.sum(jnp.where(code == HEALTHY, jnp.abs(c - a), 0.0))
    return total


def sram_bytes(params, mode):
    """Digital memory (bytes) a method needs beside the chip, past the digital
    parameters inference already holds: Mode A keeps the fp32 master copy and the two
    Adam moments of every crossbar weight; Mode B the per-tensor branch scales and pulse
    gains and the penalty references (the B2 accumulator is in the cell, not SRAM).
    Both keep the Adam moments of the digital parameters (biases, GroupNorm, readout)."""
    assert mode in MODES, mode
    theta = params["theta"]
    xb = [t for t in _tl.tree_leaves(theta) if is_xbar(t)]
    n_x = sum(int(t.size) for t in xb)
    n_d = sum(int(t.size) for t in _tl.tree_leaves(theta) if not is_xbar(t))
    n_d += sum(int(t.size) for t in _tl.tree_leaves(params["psi"]))
    if mode == "A":
        parts = dict(master_fp32=4 * n_x, adam_moments=8 * n_x)
    else:
        n_ch = sum(int(theta[n].shape[-1]) for n in PEN_LAYERS)
        parts = dict(branch_scales=8 * len(xb), pulse_gains=4 * len(xb), penalty_refs=4 * n_ch)
    parts["digital_adam"] = 8 * n_d
    return dict(total=sum(parts.values()), n_devices=2 * n_x, **parts)
