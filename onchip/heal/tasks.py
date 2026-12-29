"""
The feedforward tasks with train / validation / test splits; NARMA is in
`heal.narma`. Every score is in points, higher is better:

- 1D functions (Giovanni's `onchip_ep.regression`, the 16-unit open chip
  read by counting): 100 (1 - MSE / Var y), on his evenly spaced training
  points, a validation set of random points drawn apart, and the first 2000
  of his random test points;
- two moons (a 6-unit coherent chip read by homodyne detection): accuracy in
  percent, train 600, validation 300, test 1000, noise 0.15.
"""
import numpy as np

from onchip_ep.regression import FUNCTIONS, data
from heal.sim import CountingChip, HomodyneChip


class Task:
    def __init__(self, name, seed=0):
        self.name = name
        if name in FUNCTIONS:
            (x, y), (test, target) = data(name, seed=seed)
            val = np.random.default_rng(seed + 1000).uniform(-1, 1, 2000)
            self.splits = {"train": (x[:, None], y),
                           "val": (val[:, None], FUNCTIONS[name](val)),
                           "test": (test[:2000, None], target[:2000])}
            self.chip, self.gain, self.inputs = CountingChip(16), 1., 1
            self.kind = "regression"
            # Giovanni's schedule: 4700 batches of 64, Adam 1e-3, cosine
            self.schedule = dict(steps=4700, batch=64, rate=1e-3)
        elif name == "moons":
            rng = np.random.default_rng(seed + 2000)
            self.splits = {k: moons(n, rng) for k, n in
                           (("train", 600), ("val", 300), ("test", 1000))}
            self.chip, self.gain, self.inputs = HomodyneChip(6, 2), .8, 2
            self.kind = "classification"
            self.schedule = dict(steps=3000, batch=32, rate=1e-2)
        else:
            raise ValueError(name)

    def batch(self, rng, size):
        x, y = self.splits["train"]
        pick = rng.integers(len(x), size=size)
        return x[pick], y[pick]

    def score(self, guess, split):
        y = self.splits[split][1]
        if self.kind == "classification":
            return float(100 * np.mean(np.sign(guess) == y))
        return float(100 * (1 - np.mean((guess - y) ** 2) / np.var(y)))


def moons(n, rng, noise=.15):
    """Two interleaved half circles, labels +-1, centred and scaled."""
    half = n // 2
    t = rng.uniform(0, np.pi, n)
    upper = np.c_[np.cos(t[:half]), np.sin(t[:half])]
    lower = np.c_[1 - np.cos(t[half:]), .5 - np.sin(t[half:])]
    x = np.r_[upper, lower] + rng.normal(0, noise, (n, 2))
    x = (x - [.5, .25]) / [1.2, .7]
    y = np.r_[np.ones(half), -np.ones(n - half)]
    return x, y
