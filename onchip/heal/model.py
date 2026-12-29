"""
The twin's frame of `onchip_ep.regression` on a `sim.Device`: an input
projection b = A x + c, the chip in its electronic loop, a linear readout
v r + d, trained on the cost (v r + d - y)^2 / 2.

- `ep_gradient`: the EP estimate from the two nudged runs of the device,
  sampled or of its mean dynamics, as `onchip_ep.regression.Model.gradient`
  does, for any subset of the parameters and for a digital patch P;
- `oracle_gradient`: the exact gradient of the mean dynamics of the true,
  faulted device by implicit differentiation at its fixed point: what
  backpropagation through the equilibrium computes with a perfect model.
"""
import numpy as np


class Model:
    """The parameters, initialised as `onchip_ep.regression.Model`."""
    def __init__(self, chip, inputs=1, seed=0):
        rng = np.random.default_rng(seed)
        units = chip.units
        self.theta = rng.uniform(.1, .4, chip.size)
        self.A = rng.uniform(-1, 1, (units, inputs))
        self.c = rng.uniform(-1, 1, units)
        bound = 1 / np.sqrt(units)
        self.v = rng.uniform(-bound, bound, units)
        self.d = float(rng.uniform(-bound, bound))

    NAMES = ("theta", "A", "c", "v", "d")

    def copy(self):
        other = Model.__new__(Model)
        other.__dict__ = {k: np.copy(v) if isinstance(v, np.ndarray) else v
                          for k, v in self.__dict__.items()}
        return other

    def drive(self, x):
        return x @ self.A.T + self.c


def ep_gradient(device, model, x, y, beta, which=Model.NAMES, patch=None,
                rng=None, light=None, burn=20, ticks=60, steps=200,
                optics=None):
    """
    The EP estimate on the batch (x, y): a dict of gradients for the names
    in `which` (and "patch" for P), and the photons the runs sent.
    """
    light = device.light if light is None else light
    optics = optics or device.optics(model.theta)
    theta_eff = optics[0]
    drive = model.drive(x)
    run = dict(patch=patch, light=light, rng=rng, burn=burn, ticks=ticks,
               steps=steps, optics=optics)
    nudged = [device.settle(model.theta, drive, (model.v, model.d), y,
                            s * beta, **run) for s in (1, -1)]
    (plus, pplus, n1, _), (minus, pminus, n2, _) = nudged
    photons, batch, g = n1 + n2, len(x), device.gain
    quadratic = (pplus - pminus) / batch
    grads = {}
    if "theta" in which:
        grads["theta"] = device.fault.pull(
            -g / (4 * beta) * device.scale()
            * device.chip.contract(theta_eff, quadratic))
    if "patch" in which:
        grads["patch"] = -g / (4 * beta) * (quadratic + quadratic.T) / 2
    difference = (plus - minus) / (2 * beta)
    if "A" in which:
        grads["A"] = -difference.T @ x / batch
    if "c" in which:
        grads["c"] = -difference.mean(0)
    if "v" in which or "d" in which:
        free, _, n0, _ = device.settle(model.theta, drive, **run)
        photons += n0
        error = free @ model.v + model.d - y
        grads["v"] = (error[:, None] * free).mean(0)
        grads["d"] = float(error.mean())
    return grads, photons


def oracle_gradient(device, model, x, y, which=("theta",), patch=None,
                    steps=200):
    """
    The exact gradient of the cost of the mean dynamics of the true device
    (its fault included) in the commanded phases, by implicit
    differentiation at the fixed point z = g W s(tanh z) + g P tanh z + b.
    """
    theta_eff, weight, _ = optics = device.optics(model.theta)
    drive = model.drive(x)
    r, _, _, _ = device.settle(model.theta, drive, patch=patch,
                               light=device.light.__class__(), steps=steps,
                               optics=optics)
    g, units = device.gain, r.shape[1]
    u = device.fault.saturate(r)
    du = device.fault.derivative(r) * (1 - r ** 2)
    error = r @ model.v + model.d - y
    dz = error[:, None] * model.v * (1 - r ** 2)
    jac = np.eye(units) - g * weight[None] * du[:, None, :]
    if patch is not None:
        jac = jac - g * patch[None] * (1 - r ** 2)[:, None, :]
    lam = np.linalg.solve(np.transpose(jac, (0, 2, 1)), dz[..., None])[..., 0]
    grads = {}
    if "theta" in which:
        quadratic = lam.T @ u / len(x)
        grads["theta"] = device.fault.pull(
            g * device.scale() * device.chip.contract(theta_eff, quadratic))
    if "patch" in which:
        full = g * lam.T @ r / len(x)
        grads["patch"] = (full + full.T) / 2  # P is kept symmetric
    if "c" in which:
        grads["c"] = lam.mean(0)
    if "A" in which:
        grads["A"] = lam.T @ x / len(x)
    return grads


def predict(device, model, x, patch=None, light=None, rng=None, burn=20,
            ticks=200, steps=200):
    """
    The predictions v r + d of the device for x, r the mean activations
    over `ticks` of sampled inference (or the fixed point of the mean
    dynamics), and whether each example settled: the mean dynamics move z
    by less than 1e-4 at their last tick.
    """
    light = device.light if light is None else light
    optics = device.optics(model.theta)
    drive = model.drive(x)
    r, _, _, _ = device.settle(model.theta, drive, patch=patch, light=light,
                               rng=rng, burn=burn, ticks=ticks, steps=steps,
                               optics=optics)
    _, _, _, change = device.settle(model.theta, drive, patch=patch,
                                    light=light.__class__(), steps=steps,
                                    optics=optics)
    return r @ model.v + model.d, change < 1e-4


class Adam:
    """Adam on a dict of arrays, Giovanni's constants."""
    def __init__(self, b1=.9, b2=.999, eps=1e-8):
        self.b1, self.b2, self.eps = b1, b2, eps
        self.m, self.s, self.t = {}, {}, 0

    def step(self, params, grads, rate):
        self.t += 1
        for k, g in grads.items():
            m = self.m.get(k, 0.) * self.b1 + (1 - self.b1) * g
            s = self.s.get(k, 0.) * self.b2 + (1 - self.b2) * np.square(g)
            self.m[k], self.s[k] = m, s
            mh = m / (1 - self.b1 ** self.t) if self.b1 else m
            params[k] = params[k] - rate * mh / (
                np.sqrt(s / (1 - self.b2 ** self.t)) + self.eps)
        return params
