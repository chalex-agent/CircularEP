"""
Training and healing, and the digital memory (SRAM) every method holds.

`fit` runs one method for a number of updates on a feedforward task or on
NARMA: EP from the device (mean dynamics or sampled light), optionally
smoothed by a leaky integrator in front of Adam (B2-photonic), or the
oracle gradient; on the phases, the electronic parameters, or a digital
patch P. The live drift moves one step at every update.

SRAM is counted in bytes of float32 (4 bytes a number) for everything a
method keeps between updates or needs to form one: parameters it adds,
optimizer moments, smoothing accumulators, the accumulated products of the
nudged runs, stored couplings, and for the oracle the Jacobian of the
couplings in the phases and the per-example adjoints backpropagation needs.
"""
import numpy as np

from heal.model import Adam, ep_gradient, oracle_gradient, predict

FLOAT = 4


def fit(task, device, model, steps, rate, beta=1e-3, which=("theta",),
        sampled=False, smooth=1., schedule="constant", batch=32, seed=0,
        patch=None, oracle=False, ticks=60, burn=20, live=False,
        frozen_patch=None, window=300):
    """
    Run `steps` updates of a method; returns the model, the patch and the
    photons sent per update. `smooth` is the leak lambda of the integrator
    a <- (1 - lambda) a + lambda g in front of Adam (1: none). `patch` is
    trained when "patch" is in `which`; `frozen_patch` is a fixed patch.
    """
    rng = np.random.default_rng(seed)
    noise_rng = np.random.default_rng(seed + 77) if sampled else None
    adam, accumulator, photons = Adam(), {}, 0.
    params = {k: getattr(model, k) for k in which if k != "patch"}
    if "patch" in which:
        patch = np.zeros((device_units(device),) * 2) if patch is None \
            else patch
        params["patch"] = patch
    for time in range(1, steps + 1):
        used = params.get("patch", frozen_patch)
        if task is None:  # NARMA: a window of the series, or all of it
            start = int(rng.integers(0, 1200 - window)) if window else 0
            grads, sent = device.gradient(
                beta, which, noise_rng, start=start, length=window,
                patch=used, oracle=oracle)
        else:
            x, y = task.batch(rng, batch)
            if oracle:
                grads, sent = oracle_gradient(device, model, x, y, which,
                                              patch=used), 0.
            else:
                grads, sent = ep_gradient(device, model, x, y, beta, which,
                                          patch=used, rng=noise_rng,
                                          ticks=ticks, burn=burn)
        photons += sent
        for k, g in grads.items():
            accumulator[k] = g if smooth == 1. or k not in accumulator \
                else (1 - smooth) * accumulator[k] + smooth * g
        lr = rate * {"cosine": .5 * (1 + np.cos(np.pi * time / steps)),
                     "linear": 1 - time / (steps + 1),
                     "constant": 1.}[schedule]
        params = adam.step(params, dict(accumulator), lr)
        for k, v in params.items():
            if k != "patch":
                setattr(model, k, v)
        if live:
            device.fault.advance(steps)
    return model, params.get("patch", frozen_patch), photons / steps


def device_units(device):
    return device.units if hasattr(device, "units") else device.chip.units


def evaluate(task, device, model, split="test", patch=None, sampled=True,
             seed=0, ticks=200):
    """The score on a split, from sampled inference (or the mean
    dynamics), and the fraction of examples that settled."""
    if task is None:
        return 100 * (1 - device.nmse(split, rng=np.random.default_rng(
            seed + 999) if sampled else None, patch=patch)), 1.
    x, _ = task.splits[split]
    guess, settled = predict(device, model, x, patch=patch,
                             rng=np.random.default_rng(seed + 999)
                             if sampled else None, ticks=ticks)
    return task.score(guess, split), float(np.mean(settled))


def sram(method, units, phases, batch=32, smoothed=False, inputs=1,
         history=0, ep_on_chip=False):
    """
    Bytes of digital memory a method holds beyond the deployed parameters,
    float32. `batch` is the examples of one update; `history` the past
    states an EP update on NARMA keeps for the light its loop stored.

    With `ep_on_chip` (the primary rule), the free and nudged settling
    state of in-situ EP and of the local-EP patch (their accumulated nudged
    products and stored past states) is held on chip and not counted; the
    twin's and the oracle's states are digital either way.
    """
    ep_state = 0 if ep_on_chip else 1
    pairs = units * (units + 1) // 2  # a symmetric matrix
    if method == "do nothing":
        n = 0
    elif method == "digital twin":
        # a model of the chip: its phases and couplings, Adam moments on the
        # phases and the electronics, and the batch of free and nudged states
        params = phases + units * (inputs + 2) + 1
        n = phases + units * units + 2 * params + 3 * batch * units
    elif method == "static patch":
        # the patch, and the healthy couplings it was computed against
        n = 2 * units * units
    elif method == "local-EP patch":
        # symmetric P, its Adam moments, the accumulated nudged products
        n = pairs * (1 + 2) + ep_state * pairs + (pairs if smoothed else 0)
    elif method == "in-situ EP":
        # Adam moments and the gradient of the phases, the accumulated
        # nudged products (the dithered readout of each phase is read
        # against them one at a time)
        n = phases * 3 + (phases if smoothed else 0) \
            + ep_state * (pairs + history)
    elif method == "oracle backprop":
        # a full model: phases, couplings and their Jacobian in the phases,
        # the per-example adjoints and states, Adam moments
        n = phases + units * units + units * units * phases \
            + 2 * batch * units + 3 * phases
    else:
        raise ValueError(method)
    return n * FLOAT
