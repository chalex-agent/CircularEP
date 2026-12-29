"""
A vectorised simulator of Giovanni's chips in their electronic loop.

The mesh, its couplings and the adjoint gradient of the couplings are
Giovanni's (`onchip_ep.memory`, `onchip_ep.regression`); this module adds,
for a batch of inputs at once:

- sampled light: photon counting of LED-like light (independent photons,
  Poisson counts of the mean intensities, as `onchip_ep.memory` and
  `onchip_ep.regression` describe their light), with detector efficiency
  and dark counts; or balanced homodyne detection of a laser, with vacuum
  noise of standard deviation 1 / (2 alpha) a tick;
- `ratio` optical ticks per electronic tick, the readout their mean;
- the electronics z <- (1 - a) z + a (g m + b), with a digital patch P
  read as g P r, and the EP nudge on a linear readout v r + d;
- modulator saturation and limited extinction, from a `faults.Fault`.

`Light(q=None)` is the mean dynamics, the limit of bright light.
"""
from dataclasses import dataclass

import numpy as np

import onchip_ep.memory
import onchip_ep.regression
from onchip_ep.chips import BS, pairs, palindrome
from onchip_ep.memory import couplings as memory_couplings
from onchip_ep.memory import unitary as memory_unitary
from onchip_ep.regression import coupling_gradient, palindrome_gradient


class _Splitter:
    """optyx's `BS` as `onchip_ep.memory` and `onchip_ep.regression` use it,
    `BS.kraus.to_path().array`, evaluated once: discopy rebuilds it in 40 ms
    at every call, most of the cost of a mode matrix."""
    def __init__(self):
        self.array = np.asarray(BS.kraus.to_path().array)
        self.kraus = self

    def to_path(self):
        return self


onchip_ep.memory.BS = onchip_ep.regression.BS = _Splitter()


@dataclass
class Light:
    """The light and detectors: `q` photons a rail (counting) or a mode
    (homodyne) an optical tick at full activation, None for the mean
    dynamics; detector `efficiency`; `dark` counts a detector a tick."""
    q: float = None
    efficiency: float = 1.
    dark: float = 0.
    ratio: int = 5
    noise: float = 0.


class CountingChip:
    """Giovanni's open chip of `units` units on two rails each, read by
    photon counting: `onchip_ep.memory.unitary` with no loop modes."""
    kind = "counting"

    def __init__(self, units=16, depth=None):
        self.units, self.depth = units, depth or units
        self.size = 2 * sum(len(row) for row in pairs(units, self.depth))
        half = self.size // 2
        self.halves = [range(0, half), range(half, self.size)]

    def intensity(self, theta):
        matrix = memory_unitary(theta, self.units, 0, self.depth)
        return np.abs(matrix) ** 2

    def couplings(self, theta):
        return memory_couplings(theta, self.units, 0, depth=self.depth)[0]

    def contract(self, theta, quadratic):
        """The gradient of sum_ij Q_ij W_ij in the phases."""
        return coupling_gradient(theta, self.units, quadratic, self.depth)


class HomodyneChip:
    """A real symmetric palindrome on `units + extra` modes, a laser
    displaced by alpha r on the first `units` modes, the extra modes in the
    vacuum and discarded, read by homodyne detection: W = U[:units, :units]
    (`optyx.hopfield.Hopfield.transfer` for fields)."""
    kind = "homodyne"

    def __init__(self, units=6, extra=2, depth=None):
        self.units, self.modes = units, units + extra
        self.depth = depth or self.modes
        self.size = sum(len(row) for row in pairs(self.modes, self.depth))
        self.halves = [range(self.size)]

    def couplings(self, theta):
        return palindrome(theta, self.modes, self.depth)[:self.units,
                                                         :self.units]

    def contract(self, theta, quadratic):
        weight = np.zeros((self.modes, self.modes))
        weight[:self.units, :self.units] = quadratic
        return np.real(palindrome_gradient(theta, self.modes, self.depth,
                                           weight))


def rails(r, extinction=0.):
    """The fractions of the two rails of each unit, with limited extinction:
    the dark rail still carries `extinction` of the light."""
    out = np.empty(r.shape[:-1] + (2 * r.shape[-1],))
    out[..., 0::2] = extinction + (1 - extinction) * np.maximum(r, 0)
    out[..., 1::2] = extinction + (1 - extinction) * np.maximum(-r, 0)
    return out


class Device:
    """
    A chip with its hidden fault, its light and its electronics, at gain
    `gain` and leak `leak`. `optics(theta_cmd)` returns what one electronic
    tick needs; `settle` runs a batch.
    """
    def __init__(self, chip, light, fault, gain=1., leak=.5):
        self.chip, self.light, self.fault = chip, light, fault
        self.gain, self.leak = gain, leak

    def scale(self):
        """The factor of the mean readout: the efficiency for counts, its
        square root for homodyne."""
        eta = self.light.efficiency
        return eta if self.chip.kind == "counting" else np.sqrt(eta)

    def optics(self, theta_cmd):
        theta = self.fault.effective(theta_cmd)
        if self.chip.kind == "counting":
            # the couplings of onchip_ep.memory.couplings, from the same
            # intensities the counts are drawn from
            intensity = self.chip.intensity(theta)
            weight = (intensity[0::2] - intensity[1::2])[:, 0::2]
            return theta, self.scale() * weight, intensity
        return theta, self.scale() * self.chip.couplings(theta), None

    def readout(self, written, weight, intensity, rng, light):
        """The readout m of one electronic tick, for written activations,
        and the photons the modulators sent during it, summed."""
        if light.q is None or rng is None:
            return written @ weight.T, 0.
        k = light.ratio
        if self.chip.kind == "counting":
            sent = rails(written, self.fault.extinction)
            mean = light.q * light.efficiency * sent @ intensity.T
            counts = rng.poisson(k * (mean + light.dark))
            m = (counts[..., 0::2] - counts[..., 1::2]) / (light.q * k)
            photons = light.q * k * sent.sum()
        else:
            m = written @ weight.T + rng.normal(
                0, 1 / (2 * np.sqrt(light.q * k)), written.shape)
            photons = light.q * k * (written ** 2).sum()
        if light.noise:
            m = m + rng.normal(0, light.noise, m.shape)
        return m, float(photons)

    def settle(self, theta_cmd, drive, readout=None, y=None, beta=0.,
               patch=None, light=None, rng=None, steps=200, burn=20,
               ticks=60, optics=None):
        """
        A batch settled from rest: with the mean dynamics (`light.q` None)
        `steps` ticks and the last state; sampled, `burn` ticks then the
        mean over `ticks`. `readout` is (v, d) for the nudge
        -beta (v r + d - y) v. Returns the mean activations, the mean
        products summed over the batch, the photons sent, and the last
        change of z (the settling check of the mean dynamics).
        """
        light = self.light if light is None else light
        _, weight, intensity = optics or self.optics(theta_cmd)
        sampled = light.q is not None and rng is not None
        total = burn + ticks if sampled else steps
        z = np.zeros_like(drive)
        mean, products, photons, change = 0., 0., 0., np.inf
        for tick in range(total):
            r = np.tanh(z)
            written = self.fault.saturate(r)
            m, sent = self.readout(written, weight, intensity,
                                   rng if sampled else None, light)
            photons += sent
            force = self.gain * m + drive
            if patch is not None:
                force = force + self.gain * r @ patch.T
            if beta:
                v, d = readout
                force = force - beta * np.outer(r @ v + d - y, v)
            new = (1 - self.leak) * z + self.leak * force
            change = np.max(np.abs(new - z), axis=-1)
            z = new
            if sampled and tick >= burn:
                r = np.tanh(z)
                mean = mean + r / ticks
                products = products + r.T @ r / ticks
        if not sampled:
            mean = np.tanh(z)
            products = mean.T @ mean
        return mean, products, photons, change
