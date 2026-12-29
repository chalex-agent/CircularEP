"""
Checks the healing experiments rely on (run from `onchip/`:
`python -m pytest heal`):

- on the mean dynamics, the EP estimate on the faulted device is the exact
  gradient in the commanded phases, for every heater fault;
- with no fault and efficiency 1 it is Giovanni's regression estimate;
- the NARMA frame reproduces Giovanni's published test errors.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from heal.faults import Fault
from heal.model import Model, ep_gradient, oracle_gradient
from heal.narma import Narma
from heal.sim import CountingChip, Device, HomodyneChip, Light
from onchip_ep import regression

FAULTS = [("crosstalk", .1), ("dead", .2), ("drift", (.05, .03))]


@pytest.mark.parametrize("chip", [CountingChip(16), HomodyneChip(6)],
                         ids=["counting", "homodyne"])
@pytest.mark.parametrize("kind,level", FAULTS)
def test_ep_is_the_gradient_under_faults(chip, kind, level):
    rng = np.random.default_rng(0)
    fault = Fault(chip.size, chip.halves, errors=.05, seed=1).apply(
        kind, level, seed=2)
    device = Device(chip, Light(efficiency=.6), fault, gain=1.)
    inputs = 2 if chip.kind == "homodyne" else 1
    model = Model(chip, inputs, seed=3)
    x, y = rng.uniform(-1, 1, (32, inputs)), rng.uniform(-1, 1, 32)
    estimate, _ = ep_gradient(device, model, x, y, 1e-4, ("theta", "c"))
    exact = oracle_gradient(device, model, x, y, ("theta", "c"))
    for k in ("theta", "c"):
        assert np.allclose(estimate[k], exact[k], rtol=1e-3,
                           atol=1e-4 * np.abs(exact[k]).max())
    if kind == "dead":
        assert np.all(estimate["theta"][fault.dead] == 0)


def test_matches_giovannis_regression_gradient():
    chip = CountingChip(16)
    device = Device(chip, Light(), Fault(chip.size, chip.halves), gain=1.)
    his, mine = regression.Model(16, seed=0), Model(chip, 1, seed=0)
    mine.A = his.a[:, None]
    x = np.linspace(-1, 1, 64)
    y = regression.FUNCTIONS["gaussian"](x)
    grads, _ = ep_gradient(device, mine, x[:, None], y, 1e-3)
    flat = np.r_[grads["theta"], grads["A"].ravel(), grads["c"], grads["v"],
                 grads["d"]]
    assert np.allclose(flat, his.gradient(x, y), atol=1e-12)


def test_narma_reproduces_published_errors():
    path = Path(__file__).parents[1] / "onchip_ep" / "results" / "memory.json"
    runs = json.loads(path.read_text())["runs"]
    for order in (2, 10):
        run = next(r for r in runs if (r["order"], r["units"], r["mode"],
                                       r["seed"]) == (order, 6,
                                                      "delayed a step", 0))
        task = Narma(order, Light(), Fault(24, [range(12), range(12, 24)]))
        task.theta, task.offsets = np.array(run["theta"]), np.array(
            run["offsets"])
        assert task.nmse("test") == pytest.approx(run["test"], rel=1e-9)
