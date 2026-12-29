"""
Faults as transforms of the commanded phases into the effective phases the
mesh is built from, hidden from every method:

    theta_eff = C theta_cmd + errors + drift(t), dead heaters at errors + drift.

- fabrication errors: normal offsets of standard deviation `errors` (0.05);
- thermal crosstalk: C = I + kappa A, A the adjacency of neighbouring heaters
  (consecutive phases of one palindrome);
- dead heaters: a fraction of heaters that stop heating after training, their
  phase back at its unheated value and no longer moved by its command;
- thermal drift: an offset accumulated before the healing window (a random
  walk and a global ramp), which keeps growing at the same rate during it,
  `advance` moving it one update;
- modulator saturation and limited extinction: the modulators write
  rho tanh(r / rho) and the dark rail keeps `extinction` of the light.

`pull` maps a gradient in the effective phases back to the commanded ones,
the response a method measures by dithering its own heaters on the device.
"""
import numpy as np


class Fault:
    def __init__(self, size, halves, errors=0., seed=0):
        rng = np.random.default_rng(seed)
        self.size, self.halves = size, halves
        self.errors = rng.normal(0, 1, size) * errors
        self.crosstalk = np.eye(size)
        self.dead = np.zeros(size, dtype=bool)
        self.drift = np.zeros(size)
        self.walk, self.ramp = 0., 0.
        self.rho, self.extinction = None, 0.
        self.rng = np.random.default_rng(seed + 10 ** 6)
        self.kind = "none"

    def copy(self):
        other = Fault.__new__(Fault)
        other.__dict__ = {k: (v.copy() if isinstance(v, np.ndarray) else v)
                          for k, v in self.__dict__.items()}
        other.rng = np.random.default_rng(self.rng.integers(2 ** 63))
        return other

    def apply(self, kind, level, seed=0):
        """Add a fault of `kind` at `level`, drawn from `seed`."""
        rng = np.random.default_rng(seed + 31)
        self.kind = f"{kind} {level}"
        if kind == "crosstalk":
            adjacency = np.zeros((self.size, self.size))
            for half in self.halves:
                for i, j in zip(list(half)[:-1], list(half)[1:]):
                    adjacency[i, j] = adjacency[j, i] = 1
            self.crosstalk = np.eye(self.size) + level * adjacency
        elif kind == "dead":
            count = int(round(level * self.size))
            self.dead[rng.choice(self.size, count, replace=False)] = True
        elif kind == "drift":
            # level: (std of the per-heater walk, global ramp), each
            # accumulated before the window and again during it
            walk, ramp = level
            self.drift = self.drift + walk * rng.normal(0, 1, self.size) + ramp
            self.walk, self.ramp = walk, ramp
        elif kind == "modulator":
            self.rho, self.extinction = level
        else:
            raise ValueError(kind)
        return self

    def advance(self, steps):
        """Move the live drift by one update of a window of `steps`."""
        if self.walk or self.ramp:
            self.drift = self.drift + self.walk / np.sqrt(steps) \
                * self.rng.normal(0, 1, self.size) + self.ramp / steps

    def effective(self, theta_cmd):
        theta = self.crosstalk @ theta_cmd
        theta = np.where(self.dead, 0., theta)
        return theta + self.errors + self.drift

    def pull(self, gradient):
        return self.crosstalk.T @ np.where(self.dead, 0., gradient)

    def saturate(self, r):
        if self.rho is None:
            return r
        return self.rho * np.tanh(r / self.rho)

    def derivative(self, r):
        """d written / d r, for the oracle."""
        if self.rho is None:
            return np.ones_like(r)
        return 1 / np.cosh(r / self.rho) ** 2
