"""
The 1D regression tasks of Microsoft's digital twin, on the chip trained by
EP, for a direct comparison with the twin's own training.

The model has the twin's frame (`DEQInputOutputProjection` of
`microsoft/aoc`): an input projection :math:`b = a x + c`, an equilibrium of
the electronics around the chip, and a linear readout
:math:`\\hat y = v^\\top r + d`. The chip replaces the twin's matrix by the
couplings :math:`W` of a passive mesh lit by LED-like light, in the limit of
many photons, and EP replaces backpropagation through the equilibrium. The
energy

.. math::

    E(r) = \\sum_i \\bigl(r_i\\, \\mathrm{artanh}\\, r_i + \\tfrac12
    \\ln(1 - r_i^2)\\bigr) - \\tfrac12 g\\, r^\\top W r - b^\\top r,
    \\qquad C = \\tfrac12 (v^\\top r + d - y)^2,

gives, from the equilibria nudged by :math:`\\pm\\beta`,

.. math::

    \\partial_\\theta J \\approx -\\frac{g}{4\\beta}\\, r^\\top \\partial_\\theta W r
    \\Big|_{-\\beta}^{+\\beta}, \\quad
    \\partial_{(a, c)} J \\approx -\\frac{1}{2\\beta}\\, r\\, (x, 1)
    \\Big|_{-\\beta}^{+\\beta}, \\quad
    \\partial_{(v, d)} J = (v^\\top r + d - y)\\, (r, 1),

the last at the free equilibrium, where the readout does not act.

The gain is 1: the couplings of a passive chip have :math:`\\|W\\| \\le 1`,
so the equilibrium is unique whatever the phases. At gain 2 training drives
:math:`g \\lambda_{\\max}(W)` past 1, the electronics become multistable and
settling from rest jumps between equilibria.
"""
import numpy as np

from onchip_ep.chips import BS, pairs
from onchip_ep.memory import LEAK, couplings, size

GAIN = 1.

FUNCTIONS = {
    "sinusoidal": lambda x: x * np.cos(x) / .6,
    "polynomial": lambda x: ((x - .3) * (x + .15) * (x - .7) * (x + .5)
                             * (x + .7) - .17) / .45,
    "sinusoidal2": lambda x: np.sqrt(np.abs(x)) * np.sin(3 * np.pi * x),
    "gaussian": lambda x: 2 * (np.exp(-x ** 2 / (2 * .25 ** 2)) - .5),
}


def data(name, points=10000, seed=0):
    """The twin's data: evenly spaced points to train, random ones to test."""
    x = np.linspace(-1, 1, points)
    test = np.random.default_rng(seed).uniform(-1, 1, points)
    return (x, FUNCTIONS[name](x)), (test, FUNCTIONS[name](test))


def layers(theta, modes, depth):
    """The layers of a palindrome, as in :func:`onchip_ep.chips.palindrome`,
    with the first mode and parameter index of each beam splitter."""
    params, result = iter(range(len(theta))), []
    for row in pairs(modes, depth):
        layer, splitters = np.eye(modes), []
        for first in row:
            index = next(params)
            s, c = np.sin(np.pi * theta[index]), np.cos(np.pi * theta[index])
            layer[first:first + 2, first:first + 2] = [[s, c], [c, -s]]
            splitters.append((first, index))
        result.append((layer, splitters))
    return result + result[-2::-1]


def palindrome_gradient(theta, modes, depth, weight):
    r"""
    The gradient of :math:`\mathrm{tr}(K^\top P)` in the phases of the
    palindrome :math:`P = F_0 \cdots F_{n-1}`, by the adjoint method: each
    layer contributes :math:`\mathrm{tr}((L^\top K R^\top)^\top dF)`, with
    :math:`L` and :math:`R` the products of the layers before and after it.
    """
    factors = layers(theta, modes, depth)
    before = [np.eye(modes)]
    for layer, _ in factors[:-1]:
        before.append(before[-1] @ layer)
    after = [np.eye(modes)]
    for layer, _ in factors[:0:-1]:
        after.append(layer @ after[-1])
    after = after[::-1]
    grad = np.zeros(len(theta), dtype=complex)
    for (layer, splitters), left, right in zip(factors, before, after):
        sensitivity = left.T @ weight @ right.T
        for first, index in splitters:
            s, c = np.sin(np.pi * theta[index]), np.cos(np.pi * theta[index])
            block = sensitivity[first:first + 2, first:first + 2]
            grad[index] += np.pi * np.sum(block * np.array([[c, -s],
                                                            [-s, -c]]))
    return grad


def coupling_gradient(theta, units, quadratic, depth):
    r"""
    The gradient of :math:`\sum_{ij} Q_{ij} W_{ij}` in the phases of an
    open chip, :math:`W` the rail difference of :math:`|U|^2`.
    """
    rails = 2 * units
    splitter = np.asarray(BS.kraus.to_path().array).T
    split = np.eye(rails, dtype=complex)
    for first in range(0, rails, 2):
        split[first:first + 2, first:first + 2] = splitter
    order = np.eye(rails)[list(range(0, rails, 2)) + list(range(1, rails, 2))]
    half = len(theta) // 2
    middle = np.zeros((rails, rails))
    middle[:units, :units] = layers_product(theta[:half], units, depth)
    middle[units:, units:] = layers_product(theta[half:], units, depth)
    left, right = split @ order.T, order @ split
    matrix = left @ middle @ right
    signs = np.zeros((rails, rails))
    signs[0::2, 0::2], signs[1::2, 0::2] = quadratic, -quadratic
    weight = left.T @ (signs * matrix.conj()) @ right.T
    return 2 * np.real(np.r_[
        palindrome_gradient(theta[:half], units, depth, weight[:units, :units]),
        palindrome_gradient(theta[half:], units, depth, weight[units:, units:])])


def layers_product(theta, modes, depth):
    product = np.eye(modes)
    for layer, _ in layers(theta, modes, depth):
        product = product @ layer
    return product


class Model:
    """
    The chip of `units` units in the twin's frame, with its parameters, the
    projections initialised as PyTorch's `nn.Linear`, as in the twin.
    """
    def __init__(self, units=16, loops=0, delayed=False, seed=0):
        self.units, self.loops, self.delayed = units, loops, delayed
        self.depth = units + loops
        rng = np.random.default_rng(seed)
        self.theta = rng.uniform(.1, .4, size(units, loops, self.depth))
        bound = 1 / np.sqrt(units)
        self.a, self.c = rng.uniform(-1, 1, (2, units))
        self.v = rng.uniform(-bound, bound, units)
        self.d = rng.uniform(-bound, bound)

    def couplings(self, theta=None):
        theta = self.theta if theta is None else theta
        return couplings(theta, self.units, self.loops, self.delayed,
                         depth=self.depth)[0]

    def settle(self, x, y=None, beta=0., steps=200, weight=None):
        """The equilibria for the inputs `x`, nudged towards `y` by `beta`."""
        weight = self.couplings() if weight is None else weight
        drive = np.outer(x, self.a) + self.c
        z = np.zeros_like(drive)
        for _ in range(steps):
            r = np.tanh(z)
            force = GAIN * r @ weight.T + drive
            if beta:
                force -= beta * np.outer(r @ self.v + self.d - y, self.v)
            z = (1 - LEAK) * z + LEAK * force
        return np.tanh(z)

    def predict(self, x):
        return self.settle(x) @ self.v + self.d

    def parameters(self):
        return np.r_[self.theta, self.a, self.c, self.v, self.d]

    def assign(self, params):
        n, u = len(self.theta), self.units
        self.theta, self.a, self.c = params[:n], params[n:n + u], \
            params[n + u:n + 2 * u]
        self.v, self.d = params[n + 2 * u:n + 3 * u], params[-1]

    def gradient(self, x, y, beta=1e-3, step=1e-5):
        """The EP estimate of the gradient of the mean cost on a batch."""
        weight = self.couplings()
        free = self.settle(x, weight=weight)
        plus, minus = (self.settle(x, y, s * beta, weight=weight)
                       for s in (1, -1))
        quadratic = np.einsum("bi,bj->ij", plus, plus) \
            - np.einsum("bi,bj->ij", minus, minus)
        if self.loops:
            phases = np.array([np.sum(quadratic * (
                self.couplings(self.theta + step * e)
                - self.couplings(self.theta - step * e)) / (2 * step))
                for e in np.eye(len(self.theta))])
        else:
            phases = coupling_gradient(self.theta, self.units, quadratic,
                                       self.depth)
        phases = -GAIN / (4 * beta) * phases / len(x)
        difference = (plus - minus) / (2 * beta)
        error = free @ self.v + self.d - y
        return np.r_[phases, -(difference * x[:, None]).mean(0),
                     -difference.mean(0), (error[:, None] * free).mean(0),
                     error.mean()]


JOBS = [(name, seed) for name in FUNCTIONS for seed in (0, 1, 2)]


def job(spec):
    """One training of the 16-unit open chip, with the twin's budget."""
    name, seed = spec
    return train(name, seed=seed)


def train(name, units=16, loops=0, steps=4700, batch=64, rate=1e-3, seed=0):
    """
    Train on one of the twin's functions by EP with Adam, with a cosine
    decay of the rate as in the twin's examples: 4700 batches of 64 are the
    300,000 samples of its 30 epochs of 10,000 points.
    Returns the training curve and the test error and correlation.
    """
    (x, y), (test, target) = data(name, seed=seed)
    model, rng = Model(units, loops, seed=seed), np.random.default_rng(seed)
    params = model.parameters()
    first, second, history = np.zeros_like(params), np.zeros_like(params), []
    for time in range(1, steps + 1):
        pick = rng.integers(len(x), size=batch)
        grad = model.gradient(x[pick], y[pick])
        first = .9 * first + .1 * grad
        second = .999 * second + .001 * grad ** 2
        lr = rate * .5 * (1 + np.cos(np.pi * time / steps))
        params = params - lr * (first / (1 - .9 ** time)) / (
            np.sqrt(second / (1 - .999 ** time)) + 1e-8)
        model.assign(params)
        if time % 100 == 0:
            history.append(float(np.mean((model.predict(x[::10])
                                          - y[::10]) ** 2)))
    guess = model.predict(test)
    return dict(function=name, units=units, loops=loops, seed=seed,
                history=history,
                mse=float(np.mean((guess - target) ** 2)),
                correlation=float(np.corrcoef(guess, target)[0, 1]),
                parameters=model.parameters().tolist())
