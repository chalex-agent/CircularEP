"""
How well EP approximates the gradient on each chip, under one realistic kind
of noise at a time and all of them together.

The reference is the gradient of the sampled stationary cost by central
differences, with the same randomness on both sides; EP is sampled with the
same budget. Both come from several independent trajectories, whose spread
is the precision of each, and both are compared with the gradient of the
mean dynamics, which noise moves.
"""
import numpy as np

from onchip_ep.chips import LIGHTS, PARAMETERS, Chip
from onchip_ep.training import SETTINGS, drive

X, TARGET = .5, -.6
THETA = np.random.default_rng(0).uniform(.1, .4, PARAMETERS)
SAMPLING = dict(ticks=600, burn_in=50, shots=1)
NOISES = {
    "shot noise only": {},
    "fewer photons: 0.2 a rail and tick": dict(light=.2),
    "detector efficiency 0.5": dict(efficiency=.5),
    "dark counts: 0.2 a detector and tick": dict(dark=.2),
    "electronic noise: 0.2": dict(noise=.2),
    "partially distinguishable photons: p = 0.5": dict(
        indistinguishability=.5),
    "all together": dict(efficiency=.7, dark=.05, noise=.05,
                         indistinguishability=.9),
}


def chip(loop, light, noise, errors=0.):
    """
    A chip of the four with one kind of `noise`, driven by the input X
    towards TARGET, far from where it settles so that the gradient is large.
    """
    options = dict(noise)
    source = LIGHTS[light]
    if "light" in options:
        source = source.shift(np.multiply(source.means,
                                          options.pop("light") - 1))
    if light == "classical":
        options.pop("indistinguishability", None)
    return drive(Chip(loop, source, errors, **SETTINGS, **options), X, 0.,
                 TARGET)


def applies(light, noise):
    """Whether a kind of noise applies to a light."""
    return light == "quantum" or noise != \
        "partially distinguishable photons: p = 0.5"


def compare(loop, light, noise, beta=.05, step=.05, seeds=4):
    """
    The sampled gradient and its EP estimate, each from `seeds` independent
    trajectories, and the gradient of the mean dynamics, of the chip with one
    kind of noise. Each seed of the gradient uses the same randomness on
    both sides of its central differences.
    """
    device = chip(loop, light, NOISES[noise])
    gradients = [device.gradient(THETA, step=step, seed=seed, **SAMPLING)
                 for seed in range(seeds)]
    estimates = [device.propagate(THETA, beta=beta, step=1e-4, seed=seed,
                                  **SAMPLING) for seed in range(seeds)]
    exact = device.gradient(THETA, exact=True)
    return dict(gradients=[g.tolist() for g in gradients],
                estimates=[e.tolist() for e in estimates],
                exact=exact.tolist())
