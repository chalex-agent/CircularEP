"""
A memory task for the classical chip: NARMA, with and without a photonic
loop that stores light for one input step.

The light is LED-like, independent photons with no phase reference from one
tick to the next, in the limit of many photons. A photon keeps its own
amplitude around the loop: the light that entered at input step
:math:`t - k` leaves the chip at step :math:`t` through the amplitudes

.. math::

    A_0 = U_{rr}, \\qquad
    A_k = \\sqrt{\\gamma}\\, U_{re} (\\sqrt{\\gamma}\\, U_{ee})^{k - 1} U_{er},

from the rails :math:`r` through the loop modes :math:`e`, with a loss
:math:`\\gamma` a round trip, and light of different steps adds in intensity,
:math:`|A_k|^2`. The difference of the two rails of each unit reads
:math:`W_0 r_t + h_t`, with :math:`h_t = \\sum_{k \\ge 1} W_k r_{t - k}` the
light of the past. Each input step lasts long enough for the electronics to
settle, from rest, to the minimum of the energy

.. math::

    E_t(r) = \\sum_i \\bigl(r_i\\, \\mathrm{artanh}\\, r_i
    + \\tfrac12 \\ln(1 - r_i^2)\\bigr) - \\tfrac12 g\\, r^\\top W_0 r
    - (g\\, h_t + b_t)^\\top r,

so the loop is the only memory, and EP holds at each step with the past as an
input: it trains how the chip uses the light it stored, not what it stores.
"""
import numpy as np

from onchip_ep.chips import BS, pairs, palindrome

GAIN, LEAK, LOOP, DEPTH = 2., .5, .95, 30


def narma(order, length, seed=0):
    """The input in [0, 0.5] and the NARMA target of `order` (2 or 10)."""
    u = np.random.default_rng(seed).uniform(0, .5, length)
    y = np.zeros(length + 1)
    for t in range(length):
        past = y[max(0, t - order + 1):t + 1]
        if order == 2:
            y[t + 1] = .4 * y[t] + .4 * y[t] * y[t - 1] + .6 * u[t] ** 3 + .1
        else:
            y[t + 1] = .3 * y[t] + .05 * y[t] * past.sum() \
                + 1.5 * u[t - order + 1] * u[t] * (t >= order - 1) + .1
    return u, y[1:]


def size(units, loops, depth=3):
    """The number of phases of a chip."""
    return 2 * sum(len(row) for row in pairs(units + loops, depth))


def unitary(theta, units, loops, depth=3):
    """
    The mode matrix of a chip of `units` units and `2 loops` loop modes, as
    in :func:`onchip_ep.chips.unitary`: each unit's rails split into their
    sum and difference, a palindrome on the sums and half the loop modes,
    another on the differences and the other half, the rails recombined.
    """
    rails, modes = 2 * units, 2 * (units + loops)
    splitter = np.asarray(BS.kraus.to_path().array).T
    split = np.eye(modes, dtype=complex)
    for first in range(0, rails, 2):
        split[first:first + 2, first:first + 2] = splitter
    order = np.eye(modes)[list(range(0, rails, 2))
                          + list(range(rails, rails + loops))
                          + list(range(1, rails, 2))
                          + list(range(rails + loops, modes))]
    half = len(theta) // 2
    middle = np.zeros((modes, modes))
    middle[:units + loops, :units + loops] = palindrome(
        theta[:half], units + loops, depth)
    middle[units + loops:, units + loops:] = palindrome(
        theta[half:], units + loops, depth)
    return split @ order.T @ middle @ order @ split


def couplings(theta, units, loops, delayed=True, loop=LOOP, depth=3):
    """
    The couplings :math:`W_k` of the light of `k` steps ago, from `k = 0`
    to `DEPTH`: delayed by one input step a round trip, or within one step,
    where the loop only adds to :math:`W_0`; without loop modes, only
    :math:`W_0`.
    """
    rails = 2 * units
    matrix = unitary(theta, units, loops, depth)
    if not loops:
        amplitudes = [matrix]
    else:
        r, e = slice(0, rails), slice(rails, None)
        inner, stored = np.sqrt(loop) * matrix[e, e], np.sqrt(loop) * matrix[r, e]
        amplitudes, power = [matrix[r, r]], np.eye(2 * loops)
        for _ in range(DEPTH):
            amplitudes.append(stored @ power @ matrix[e, r])
            power = power @ inner
    weights = []
    for amplitude in amplitudes:
        intensity = np.abs(amplitude[:rails, :rails]) ** 2
        difference = intensity[0::2] - intensity[1::2]
        weights.append(difference[:, 0::2])
    weights = np.array(weights)
    if not delayed:
        weights = weights.sum(0, keepdims=True)
    return weights


def settle(weight, drive, output=None, target=None, beta=0., steps=200):
    """
    The equilibria of the electronics, for each row of `drive`
    (:math:`g h_t + b_t`), nudged by :math:`-\\beta (r_o - y)` on the
    output unit, by integrating :math:`z \\leftarrow (1 - a) z + a (g W_0
    \\tanh z + \\text{drive})` from rest.
    """
    z = np.zeros_like(drive)
    for _ in range(steps):
        r = np.tanh(z)
        force = GAIN * r @ weight.T + drive
        if beta:
            force[:, output] -= beta * (r[:, output] - target)
        z = (1 - LEAK) * z + LEAK * force
    return np.tanh(z)


class Task:
    """
    NARMA of `order` on a chip of `units` units and `2 loops` loop modes,
    with its loop delayed by one input step or within one step, or open
    (`loop=0`), and its fixed input projection, of random signs but positive
    on the output unit, as the targets grow with the input, and output scaling.
    """
    def __init__(self, order, units, loops, delayed=True, loop=LOOP,
                 length=1200, washout=50, seed=0):
        self.units, self.loops, self.delayed = units, loops, delayed
        self.loop = loop
        self.washout, self.output = washout, units - 1
        self.projection = np.random.default_rng(seed + 1).choice(
            [-2., 2.], units)
        self.projection[self.output] = 2.
        self.u, self.y = narma(order, length, seed)
        self.test_u, self.test_y = narma(order, length, seed + 100)
        self.mean, self.scale = self.y.mean(), 3 * self.y.std()

    def run(self, theta, offsets, test=False):
        """The free trajectory, step by step: states and past light."""
        u = self.test_u if test else self.u
        weights = self.couplings(theta)
        states, pasts = [], []
        for step, x in enumerate(4 * u - 1):
            past = sum((weights[k] @ states[step - k]
                        for k in range(1, len(weights)) if step - k >= 0),
                       np.zeros(self.units))
            drive = GAIN * past + self.projection * x + offsets
            states.append(settle(weights[0], drive[None])[0])
            pasts.append(past)
        return np.array(states), np.array(pasts), weights

    def couplings(self, theta):
        """The couplings of the chip at `theta`, from :func:`couplings`."""
        return couplings(theta, self.units, self.loops, self.delayed,
                         self.loop)

    def targets(self, test=False):
        return ((self.test_y if test else self.y) - self.mean) / self.scale

    def nmse(self, theta, offsets, test=True):
        """The normalised mean squared error of the output, after washout."""
        states, _, _ = self.run(theta, offsets, test)
        y = self.test_y if test else self.y
        guess = states[:, self.output] * self.scale + self.mean
        w = self.washout
        return float(np.mean((guess[w:] - y[w:]) ** 2) / np.var(y[w:]))

    def gradient(self, theta, offsets, beta=1e-3, step=1e-5):
        """
        The EP estimate of the gradient of the training cost on the phases
        and the offsets, from the two nudged equilibria of each step with its
        past light held, and the cost.
        """
        states, pasts, weights = self.run(theta, offsets)
        w, target = self.washout, self.targets()[self.washout:]
        drive = GAIN * pasts[w:] + np.outer(4 * self.u[w:] - 1,
                                            self.projection) + offsets
        plus, minus = (settle(weights[0], drive, self.output, target, s * beta)
                       for s in (1, -1))
        derivatives = [(self.couplings(theta + step * e)
                        - self.couplings(theta - step * e)) / (2 * step)
                       for e in np.eye(len(theta))]
        grads = []
        for d in derivatives:
            stored = np.zeros_like(pasts)
            for k in range(1, len(d)):
                stored[k:] += states[:-k] @ d[k].T
            quadratic = np.einsum("ti,ij,tj->t", plus, d[0], plus) \
                - np.einsum("ti,ij,tj->t", minus, d[0], minus)
            linear = np.einsum("ti,ti->t", plus - minus, stored[w:])
            grads.append(-GAIN / (4 * beta) * quadratic.mean()
                         - GAIN / (2 * beta) * linear.mean())
        cost = float(np.mean((states[w:, self.output] - target) ** 2) / 2)
        return np.r_[grads, -(plus - minus).mean(0) / (2 * beta)], cost

    def cost(self, theta, offsets):
        """The training cost, for checking the EP estimate."""
        states, _, _ = self.run(theta, offsets)
        w = self.washout
        return float(np.mean((states[w:, self.output]
                              - self.targets()[w:]) ** 2) / 2)


def train(task, steps=150, rate=.03, seed=0):
    """
    Train by EP with Adam, its rate decaying linearly to zero.
    Returns the training cost at each step and the parameters.
    """
    rng = np.random.default_rng(seed)
    theta = rng.uniform(.1, .4, size(task.units, task.loops))
    params = np.r_[theta, np.zeros(task.units)]
    first, second, history = np.zeros_like(params), np.zeros_like(params), []
    for time in range(1, steps + 1):
        theta, offsets = params[:-task.units], params[-task.units:]
        grad, cost = task.gradient(theta, offsets)
        history.append(cost)
        first = .9 * first + .1 * grad
        second = .999 * second + .001 * grad ** 2
        params = params - rate * (1 - time / (steps + 1)) * (
            first / (1 - .9 ** time)) / (
            np.sqrt(second / (1 - .999 ** time)) + 1e-8)
    theta, offsets = params[:-task.units], params[-task.units:]
    history.append(task.cost(theta, offsets))
    return history, theta, offsets


MODES = {"open": dict(loop=0.), "within a step": dict(delayed=False),
         "delayed a step": {}}
JOBS = [(order, units, loops, mode, seed)
        for order in (2, 10) for units, loops in ((3, 1), (6, 3))
        for mode in MODES for seed in (0, 1)]


def job(spec):
    """One training on NARMA, and its errors on the training and test series."""
    order, units, loops, mode, seed = spec
    task = Task(order, units, loops, **MODES[mode])
    history, theta, offsets = train(task, seed=seed)
    return dict(order=order, units=units, loops=loops, mode=mode, seed=seed,
                history=history, theta=theta.tolist(),
                offsets=offsets.tolist(),
                train=task.nmse(theta, offsets, test=False),
                test=task.nmse(theta, offsets))


def lags(x, depth=10):
    """The last `depth` inputs at each step, zero before the series starts."""
    return np.array([[x[t - k] if t >= k else 0. for k in range(depth)]
                     for t in range(len(x))])


def reservoir(units, seed, radius=.9):
    """
    The states of an echo-state network: `units` tanh units with random
    recurrent weights of spectral radius `radius`, driven like the chips.
    """
    rng = np.random.default_rng(seed)
    weights = rng.normal(0, 1, (units, units))
    weights *= radius / np.abs(np.linalg.eigvals(weights)).max()
    inputs = rng.uniform(-1, 1, units)

    def states(x):
        h, history = np.zeros(units), []
        for drive in 4 * x - 1:
            h = np.tanh(weights @ h + inputs * drive)
            history.append(h)
        return np.array(history)
    return states


def baselines(order, length=1200, washout=50, seed=0):
    """
    References for the normalised error on the test series, each fitted by
    least squares on the training series:

    - a cubic of the current input, as good as any memoryless model;
    - a linear, then a quadratic, function of the last ten inputs;
    - the linear readout of an echo-state network of 6 and of 100 units, the
      median of five networks.
    """
    (u, y), (v, z) = narma(order, length, seed), narma(order, length, seed + 100)

    def quadratic(x):
        last = lags(x)
        pairs = [last[:, i] * last[:, j] for i in range(10) for j in range(i, 10)]
        return np.c_[last, np.transpose(pairs)]

    def error(design):
        a = np.c_[np.ones(len(u)), design(u)][washout:]
        b = np.c_[np.ones(len(v)), design(v)][washout:]
        coefficients = np.linalg.lstsq(a, y[washout:], rcond=None)[0]
        return float(np.mean((b @ coefficients - z[washout:]) ** 2)
                     / np.var(z[washout:]))
    errors = {"memoryless, cubic": error(lambda x: np.c_[x, x ** 2, x ** 3]),
              "linear, ten inputs": error(lags),
              "quadratic, ten inputs": error(quadratic)}
    for units in (6, 100):
        errors[f"echo-state network, {units} units"] = float(np.median(
            [error(reservoir(units, s)) for s in range(5)]))
    return errors
