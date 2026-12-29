"""
Run the benchmarks and write their summaries to `results/`:

    python -m onchip_ep.run noise
    python -m onchip_ep.run training
    python -m onchip_ep.run budget
    python -m onchip_ep.run memory
    python -m onchip_ep.run regression

Each job runs in its own process; the summaries are small JSON files, each
with a record beside it (`<benchmark>.record.json`, see `onchip_ep.records`).
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from onchip_ep import memory, records, regression
from onchip_ep.chips import CHIPS, PARAMETERS
from onchip_ep.noise import NOISES, applies, chip, compare
from onchip_ep.training import TASKS, loss, outputs, train

RESULTS = Path(__file__).parent / "results"
ERRORS = np.random.default_rng(7).normal(0, .05, PARAMETERS)
STEPS, RATE = 60, .05
DEVICE = dict(ticks=60, burn_in=20, shots=1)


def noise(job):
    loop, light, kind = job
    return dict(loop=loop, light=light, noise=kind,
                **compare(loop, light, kind))


def training(job):
    """
    One training of a chip with all the noise together: by EP on its mean
    dynamics, the limit of bright light, or sampled, with `ticks` electronic
    ticks a nudged run.
    """
    loop, light, task, ticks = job
    if light is None:
        device = chip(loop, "classical", NOISES["all together"])
        history, theta, offsets = train(device, task, STEPS, RATE, beta=1e-3,
                                        exact=True)
        sampled = None
    else:
        device = chip(loop, light, NOISES["all together"])
        history, theta, offsets = train(device, task, STEPS, RATE, beta=.05,
                                        **dict(DEVICE, ticks=ticks))
        sampled = outputs(device, theta, offsets, task, exact=False,
                          ticks=400, burn_in=50, seed=0)
    return dict(loop=loop, light=light, task=task, ticks=ticks,
                history=history,
                theta=theta.tolist(), offsets=offsets.tolist(),
                outputs=outputs(device, theta, offsets, task),
                sampled=sampled)


def mismatch(job):
    """
    A chip with hidden fabrication errors, trained on its digital twin, the
    nominal chip, then deployed; or trained in situ by EP, on its mean
    dynamics or sampled with all the noise.
    """
    loop, task, mode = job
    device = chip(loop, "classical", NOISES["all together"], errors=ERRORS)
    if mode == "twin":
        twin = chip(loop, "classical", NOISES["all together"])
        history, theta, offsets = train(twin, task, STEPS, RATE, beta=1e-3,
                                        exact=True)
    elif mode == "in situ":
        history, theta, offsets = train(device, task, STEPS, RATE, beta=1e-3,
                                        exact=True)
    else:
        history, theta, offsets = train(device, task, STEPS, RATE, beta=.05,
                                        **dict(DEVICE, ticks=10 * DEVICE["ticks"]))
    return dict(loop=loop, task=task, mode=mode, history=history,
                deployed=loss(device, theta, offsets, task),
                outputs=outputs(device, theta, offsets, task))


def main(benchmark):
    results(benchmark)
    name = "training" if benchmark == "ideal" else benchmark
    (RESULTS / f"{name}.record.json").write_text(
        json.dumps(records.record(benchmark), indent=1))


def results(benchmark):
    if benchmark == "noise":
        jobs = [(loop, light, kind) for kind in NOISES
                for loop, light in CHIPS if applies(light, kind)]
        work = noise
    elif benchmark == "training":
        jobs = [(loop, light, task, DEVICE["ticks"]) for task in TASKS
                for loop, light in [(False, None), (True, None)] + CHIPS]
        work = training
    elif benchmark == "ideal":
        jobs = [(loop, None, task, None) for task in TASKS
                for loop in (False, True)]
        work = training
    elif benchmark == "memory":
        with Pool(4) as pool:
            results = pool.map(memory.job, memory.JOBS, chunksize=1)
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "memory.json").write_text(json.dumps(dict(
            runs=results, baselines={order: memory.baselines(order)
                                     for order in (2, 10)}), indent=1))
        return
    elif benchmark == "regression":
        with Pool(4) as pool:
            results = pool.map(regression.job, regression.JOBS, chunksize=1)
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "regression.json").write_text(json.dumps(results, indent=1))
        return
    elif benchmark == "mismatch":
        jobs = [(loop, task, mode) for task in TASKS for loop in (False, True)
                for mode in ("twin", "in situ", "in situ, noisy")]
        work = mismatch
    else:
        jobs = [(loop, "classical", task, 10 * DEVICE["ticks"])
                for task in TASKS for loop in (False, True)]
        work = training
    jobs.sort(key=lambda job: str(job[1]) != "quantum")
    with Pool(3 if benchmark != "budget" else 1) as pool:
        results = pool.map(work, jobs, chunksize=1)
    RESULTS.mkdir(exist_ok=True)
    if benchmark == "ideal":
        path = RESULTS / "training.json"
        noisy = [r for r in json.loads(path.read_text()) if r["light"]]
        path.write_text(json.dumps(results + noisy, indent=1))
        return
    (RESULTS / f"{benchmark}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
