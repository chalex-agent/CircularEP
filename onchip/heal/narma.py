"""
NARMA on Giovanni's looped chip (`onchip_ep.memory`, 6 units, 3 loop modes,
the loop delayed by one input step), on a `faults.Fault` and with sampled
light: at each input step the detectors count the light of the present
activations and the light the loop stored from the past, Poisson counts of
their summed intensities (LED-like light adds in intensity).

The EP estimate holds the past light as an input, as in
`onchip_ep.memory.Task.gradient`; with the mean dynamics, no fault and
efficiency 1 it is that estimate (checked in `tests`).
"""
import numpy as np

from onchip_ep.memory import GAIN, LEAK, LOOP, couplings, narma, size, unitary
from heal.sim import rails

UNITS, LOOPS, WASHOUT, LENGTH = 6, 3, 50, 1200


class Narma:
    def __init__(self, order, light, fault, seed=0, steps=200, burn=20,
                 ticks=40):
        task_seed = 0  # Giovanni's series and projection
        self.order, self.light, self.fault = order, light, fault
        self.units, self.loops, self.output = UNITS, LOOPS, UNITS - 1
        self.size = size(UNITS, LOOPS)
        self.halves = [range(0, self.size // 2),
                       range(self.size // 2, self.size)]
        self.projection = np.random.default_rng(task_seed + 1).choice(
            [-2., 2.], UNITS)
        self.projection[self.output] = 2.
        self.series = {"train": narma(order, LENGTH, task_seed),
                       "val": narma(order, LENGTH, task_seed + 50),
                       "test": narma(order, LENGTH, task_seed + 100)}
        y = self.series["train"][1]
        self.mean, self.scale = y.mean(), 3 * y.std()
        self.steps, self.burn, self.ticks = steps, burn, ticks
        # the electronic gain makes up for the detector efficiency
        self.gain = GAIN / light.efficiency
        rng = np.random.default_rng(seed)
        self.theta = rng.uniform(.1, .4, self.size)
        self.offsets = np.zeros(UNITS)

    def copy(self):
        other = Narma.__new__(Narma)
        other.__dict__ = dict(self.__dict__)
        other.theta, other.offsets = self.theta.copy(), self.offsets.copy()
        return other

    def optics(self, theta_cmd):
        """Couplings W_k and intensities I_k of the light of k steps ago,
        efficiency included, of the effective phases."""
        theta = self.fault.effective(theta_cmd)
        weights = self.light.efficiency * couplings(theta, UNITS, LOOPS)
        rails_ = 2 * UNITS
        matrix = unitary(theta, UNITS, LOOPS)
        r, e = slice(0, rails_), slice(rails_, None)
        inner = np.sqrt(LOOP) * matrix[e, e]
        stored = np.sqrt(LOOP) * matrix[r, e]
        amplitudes, power = [matrix[r, r]], np.eye(2 * LOOPS)
        for _ in range(len(weights) - 1):
            amplitudes.append(stored @ power @ matrix[e, r])
            power = power @ inner
        intensities = np.array([np.abs(a) ** 2 for a in amplitudes])
        return weights, intensities

    def settle(self, weights, intensities, drive, past, rng, beta=0.,
               target=None, patch=None):
        """
        Settle a batch of input steps from rest with the past light held:
        `past` is its intensity at each detector (photons a unit of q),
        `drive` the projection of the input and the offsets. Returns the
        mean activations, the mean products per step, the mean written
        activations and the photons sent.
        """
        light, sampled = self.light, rng is not None and self.light.q
        held = past[..., 0::2] - past[..., 1::2]
        z = np.zeros_like(drive)
        total = self.burn + self.ticks if sampled else self.steps
        mean, products, written_mean, photons = 0., 0., 0., 0.
        for tick in range(total):
            r = np.tanh(z)
            written = self.fault.saturate(r)
            if sampled:
                k = light.ratio
                sent = rails(written, self.fault.extinction)
                counts = rng.poisson(k * (light.q * light.efficiency * (
                    sent @ intensities[0].T + past) + light.dark))
                m = (counts[..., 0::2] - counts[..., 1::2]) / (light.q * k)
                photons += light.q * k * sent.sum()
            else:
                m = written @ weights[0].T + light.efficiency * held
            force = self.gain * m + drive
            if patch is not None:
                force = force + self.gain * r @ patch.T
            if beta:
                force[:, self.output] -= beta * (r[:, self.output] - target)
            z = (1 - LEAK) * z + LEAK * force
            if sampled and tick >= self.burn:
                r = np.tanh(z)
                mean = mean + r / self.ticks
                products = products + r[:, :, None] * r[:, None, :] \
                    / self.ticks
                written_mean = written_mean + self.fault.saturate(r) \
                    / self.ticks
        if not sampled:
            mean = np.tanh(z)
            products = mean[:, :, None] * mean[:, None, :]
            written_mean = self.fault.saturate(mean)
        return mean, products, written_mean, photons

    def run(self, split="train", theta=None, start=0, length=None, rng=None,
            patch=None, optics=None):
        """The free trajectory over a stretch of a series: states, written
        states, the past intensity at each step, photons."""
        theta = self.theta if theta is None else theta
        weights, intensities = optics or self.optics(theta)
        u = self.series[split][0][start:start + (length or LENGTH)]
        states, written, pasts, photons = [], [], [], 0.
        for step, x in enumerate(4 * u - 1):
            past = sum((rails(written[step - k], self.fault.extinction)
                        @ intensities[k].T
                        for k in range(1, len(weights)) if step - k >= 0),
                       np.zeros(2 * UNITS))
            drive = self.projection * x + self.offsets
            r, _, w, n = self.settle(weights, intensities, drive[None],
                                     past[None], rng, patch=patch)
            states.append(r[0]), written.append(w[0]), pasts.append(past)
            photons += n
        return np.array(states), np.array(written), np.array(pasts), photons

    def targets(self, split, start=0, length=None):
        y = self.series[split][1][start:start + (length or LENGTH)]
        return (y - self.mean) / self.scale

    def nmse(self, split="test", rng=None, patch=None, theta=None):
        states, _, _, _ = self.run(split, theta, rng=rng, patch=patch)
        y = self.series[split][1]
        guess = states[:, self.output] * self.scale + self.mean
        w = WASHOUT
        return float(np.mean((guess[w:] - y[w:]) ** 2) / np.var(y[w:]))

    def gradient(self, beta, which=("theta",), rng=None, start=0,
                 length=None, patch=None, oracle=False):
        """
        The EP estimate on a stretch of the training series, as
        `onchip_ep.memory.Task.gradient`, its derivatives of the couplings
        those of the device in the commanded phases (dithering the heaters).
        With `oracle`, the products of the written activations, which only a
        model of the modulators knows.
        """
        theta = self.theta
        optics = self.optics(theta)
        weights, intensities = optics
        states, written, pasts, photons = self.run(
            "train", theta, start, length, rng, patch, optics)
        w = WASHOUT
        target = self.targets("train", start, length)[w:]
        drive = np.outer(4 * self.series["train"][0][start:start + len(
            states)][w:] - 1, self.projection) + self.offsets
        nudged = [self.settle(weights, intensities, drive, pasts[w:], rng,
                              s * beta, target, patch) for s in (1, -1)]
        (plus, pplus, wplus, n1), (minus, pminus, wminus, n2) = nudged
        photons += n1 + n2
        if oracle:
            pplus = wplus[:, :, None] * wplus[:, None, :]
            pminus = wminus[:, :, None] * wminus[:, None, :]
            plus, minus, past_states = wplus, wminus, written
        else:
            past_states = states
        grads = {}
        if "theta" in which:
            step = 1e-5
            derivatives = [(self.optics(theta + step * e)[0]
                            - self.optics(theta - step * e)[0]) / (2 * step)
                           for e in np.eye(len(theta))]
            out = []
            for d in derivatives:
                stored = np.zeros((len(states), UNITS))
                for k in range(1, len(d)):
                    stored[k:] += past_states[:-k] @ d[k].T
                quadratic = np.einsum("tij,ij->t", pplus - pminus, d[0])
                linear = np.einsum("ti,ti->t", plus - minus, stored[w:])
                out.append(-self.gain / (4 * beta) * quadratic.mean()
                           - self.gain / (2 * beta) * linear.mean())
            grads["theta"] = np.array(out)
        if "offsets" in which:
            grads["offsets"] = -(plus - minus).mean(0) / (2 * beta)
        if "patch" in which:
            q = (pplus - pminus).mean(0)
            grads["patch"] = -self.gain / (4 * beta) * (q + q.T) / 2
        return grads, photons
