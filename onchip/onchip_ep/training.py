"""
Training the chips by equilibrium propagation on 1D regression tasks of
increasing complexity.

The input :math:`x` drives the units through a fixed projection, the bias
:math:`b = A x + c`, and the output unit is read as :math:`\\tanh z_o`. EP trains
the phases :math:`\\theta` of the chip and the electronic offsets :math:`c`:
the energy :math:`E(r) = \\sum_i (r_i\\, \\mathrm{artanh}\\, r_i + \\tfrac12
\\ln(1 - r_i^2)) - \\tfrac12 g\\, r^\\top W r - b^\\top r` gives

.. math::

    \\partial_\\theta J \\approx -\\frac{g}{4\\beta} \\langle r^\\top
    \\partial_\\theta W r \\rangle\\Big|_{-\\beta}^{+\\beta}, \\qquad
    \\partial_c J \\approx -\\frac{1}{2\\beta} \\langle r \\rangle
    \\Big|_{-\\beta}^{+\\beta}.
"""
import numpy as np

from onchip_ep.chips import PARAMETERS, UNITS

XS = np.linspace(-1, 1, 9)
TASKS = {
    "linear": lambda x: .5 * x,
    "step": lambda x: .5 * np.tanh(6 * (x - .3)),
    "bump": lambda x: .9 * x ** 2 - .5,
    "wave": lambda x: .5 * np.sin(np.pi * x),
}
PROJECTION = np.array([2., -2., 1.])
SETTINGS = dict(gain=2., leak=.5, ratio=5, output=UNITS - 1)


def drive(chip, x, offsets, target):
    """Set the bias of `chip` for the input `x` and its target."""
    chip.bias = PROJECTION * x + offsets
    chip.target = float(target)
    return chip


def couplings(chip, theta, step=1e-5):
    """The derivatives of the couplings with respect to each phase."""
    return [(chip.transfer(theta + step * unit)
             - chip.transfer(theta - step * unit)) / (2 * step)
            for unit in np.eye(len(theta))]


def estimate(chip, theta, derivatives, beta, exact, sampling):
    """
    The EP estimate of the gradient of the cost of one input, on the phases
    and on the offsets, from the two nudged stationary states.
    """
    nudged = [chip.moments(theta, sign * beta, exact, **sampling)
              for sign in (1, -1)]
    (means, products), (means_, products_) = nudged
    phases = np.array([-chip.gain / (4 * beta) * np.sum(d * (
        products - products_)) for d in derivatives])
    return phases, -(means - means_) / (2 * beta)


def loss(chip, theta, offsets, task):
    """The cost of the mean dynamics, averaged over the inputs."""
    return float(np.mean([
        (np.tanh(drive(chip, x, offsets, y).settle(theta)[chip.output])
         - y) ** 2 / 2 for x, y in zip(XS, TASKS[task](XS))]))


def outputs(chip, theta, offsets, task, exact=True, **sampling):
    """The mean output of each input: of the mean dynamics, or sampled."""
    return [float(chip.moments(
        theta, 0., exact, **sampling)[0][chip.output])
        for chip in (drive(chip, x, offsets, y)
                     for x, y in zip(XS, TASKS[task](XS)))]


def train(chip, task, steps=60, rate=.05, beta=.05, exact=False, seed=0,
          **sampling):
    """
    Train by EP with Adam, its rate decaying linearly to zero: each step
    averages the estimate over the inputs.
    Returns the cost of the mean dynamics at each step and the parameters.
    """
    rng = np.random.default_rng(seed)
    theta = rng.uniform(.1, .4, PARAMETERS)
    offsets = np.zeros(UNITS)
    params = np.r_[theta, offsets]
    first, second, history = np.zeros_like(params), np.zeros_like(params), []
    for time in range(1, steps + 1):
        history.append(loss(chip, theta, offsets, task))
        derivatives = couplings(chip, theta)
        grads = [np.r_[estimate(drive(chip, x, offsets, y), theta,
                                derivatives, beta, exact,
                                dict(sampling, seed=int(rng.integers(2 ** 31)))
                                if not exact else {})]
                 for x, y in zip(XS, TASKS[task](XS))]
        grad = np.mean(grads, axis=0)
        first = .9 * first + .1 * grad
        second = .999 * second + .001 * grad ** 2
        params = params - rate * (1 - time / (steps + 1)) * (
            first / (1 - .9 ** time)) / (
            np.sqrt(second / (1 - .999 ** time)) + 1e-8)
        theta, offsets = params[:PARAMETERS], params[PARAMETERS:]
    history.append(loss(chip, theta, offsets, task))
    return history, theta, offsets
