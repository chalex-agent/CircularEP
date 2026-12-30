"""
Exp 1A (shot-noise rescue) and Exp 1B (live faults) on the four tasks.

    python -m heal.exp healthy      # healthy in-situ chips and digital twins
    python -m heal.exp drop         # do nothing under every fault, validation
    python -m heal.exp tune1b       # 1B hyperparameters on validation, seed 0
    python -m heal.exp final1b      # 1B on test, 5 seeds
    python -m heal.exp tune1a / final1a

Run from `onchip/`. Every job appends a line to
`runs/photonic/ledger-track1.jsonl` at the repository root and its result to
`onchip/heal/results/<stage>.json`.
"""
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from heal.faults import Fault
from heal.methods import FLOAT, evaluate, fit, sram
from heal.model import Model
from heal.narma import Narma
from heal.sim import Device, Light
from heal.tasks import Task

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).parent / "results"
LEDGER = ROOT / "runs" / "photonic" / "ledger-track1.jsonl"
TASKS = ["gaussian", "sinusoidal2", "moons", "narma2", "narma10"]
SEEDS = range(5)
ERRORS = .05                           # fabrication errors, std of phases / pi
EFFICIENCY, DARK = .6, .05
LIGHT_1B = 10.                         # photons a rail an optical tick
FAULTS = {"drift": [(.05, .03)],       # walk std and global ramp, before and
          "crosstalk": [.05, .1, .2],  # again during the window
          "dead": [.1, .2, .3],
          "modulator": [(.6, .05)]}    # saturation rho, extinction
MAIN = {"drift": (.05, .03), "crosstalk": .1, "dead": .2,
        "modulator": (.6, .05)}
HEAL = {"ff": dict(steps=200, batch=32), "narma": dict(steps=40)}
BETA = {"ff": .2, "narma": .1}         # nudge of sampled EP
TICKS = {"ff": 60, "narma": 40}


def light(q):
    return Light(q=q, efficiency=EFFICIENCY, dark=DARK)


def build(name, seed, q=None, errors=ERRORS):
    """The task, its device (hidden fabrication errors of `seed`) and a
    fresh model; for NARMA the device is the model."""
    if name.startswith("narma"):
        fault = Fault(24, [range(12), range(12, 24)], errors, seed=seed)
        narma = Narma(int(name[5:]), light(q), fault, seed=seed, steps=60)
        return None, narma, narma
    task = Task(name)
    chip = task.chip
    fault = Fault(chip.size, chip.halves, errors, seed=seed)
    # the electronic gain makes up for the detector efficiency, so that the
    # mean dynamics are Giovanni's chip's and only the noise grows
    scale = EFFICIENCY if chip.kind == "counting" else np.sqrt(EFFICIENCY)
    device = Device(chip, light(q), fault, task.gain / scale)
    return task, device, Model(chip, task.inputs, seed=seed)


def params_of(model):
    names = ("theta", "offsets") if isinstance(model, Narma) else Model.NAMES
    return {k: np.asarray(getattr(model, k)).tolist() for k in names}


def load(model, params):
    for k, v in params.items():
        setattr(model, k, np.array(v) if isinstance(v, list) else v)
    return model


def train_healthy(job):
    """In situ on the mean dynamics of the real chip, or on the twin (the
    nominal chip, no fabrication errors), with each task's schedule."""
    name, seed, mode = job
    task, device, model = build(name, seed,
                                errors=ERRORS if mode == "healthy" else 0.)
    if task is None:  # Giovanni's NARMA schedule: 150 full-series steps
        fit(None, device, model, 150, .03, 1e-3, ("theta", "offsets"),
            schedule="linear", window=None, seed=seed)
    else:
        s = task.schedule
        fit(task, device, model, s["steps"], s["rate"], 1e-3, Model.NAMES,
            schedule="cosine", batch=s["batch"], seed=seed)
    return dict(task=name, seed=seed, mode=mode, params=params_of(model))


def cached(stage):
    path = RESULTS / f"{stage}.json"
    return json.loads(path.read_text()) if path.exists() else []


def trained(name, seed, mode):
    return next(r["params"] for r in cached("healthy")
                if (r["task"], r["seed"], r["mode"]) == (name, seed, mode))


def faulted(name, seed, kind, level, q):
    """The real chip of `seed` with the healthy parameters and the fault."""
    task, device, model = build(name, seed, q)
    load(model, trained(name, seed, "healthy"))
    if kind is not None:
        device.fault.apply(kind, tuple(level) if isinstance(level, list)
                           else level, seed=seed)
    return task, device, model


def units_phases(task, device):
    if task is None:
        return device.units, device.size
    return device.chip.units, device.chip.size


def heal(job):
    """
    One method after one fault, for the healing window; scored on `split`
    at the end of the window, with sampled inference at the 1B light.
    """
    name, seed, kind, level, method, hyper, split = job
    task, device, model = faulted(name, seed, None if method == "healthy"
                                  else kind, level, LIGHT_1B)
    family = "narma" if task is None else "ff"
    live = kind == "drift" and method != "healthy"
    units, phases = units_phases(task, device)
    window = HEAL[family]
    patch, photons, smoothed = None, 0., hyper.get("smooth", 1.) != 1.
    common = dict(steps=window["steps"], live=live, seed=seed + 500,
                  **({"batch": window["batch"]} if task else {}))
    if method == "digital twin":
        load(model, trained(name, seed, "twin"))
    elif method == "static patch":
        # calibrated once at the start of the window: the measured
        # couplings against a stored copy of the healthy ones; the
        # electronics add g P r as the chip adds g W r (for NARMA, to the
        # couplings within a step, W_0)
        healthy = faulted(name, seed, None, None, LIGHT_1B)[1]
        before, now = healthy.optics(model.theta), device.optics(model.theta)
        patch = before[1] - now[1] if task else before[0][0] - now[0][0]
    elif method in ("local-EP patch", "in-situ EP", "oracle backprop"):
        which = ("patch",) if method == "local-EP patch" else ("theta",)
        model, patch, photons = fit(
            task, device, model, rate=hyper["rate"], beta=BETA[family]
            if method != "oracle backprop" else 1e-3, which=which,
            sampled=method != "oracle backprop", smooth=hyper.get(
                "smooth", 1.), oracle=method == "oracle backprop",
            ticks=TICKS[family], **common)
    if method in ("do nothing", "digital twin", "static patch", "healthy") \
            and live:
        for _ in range(window["steps"]):
            device.fault.advance(window["steps"])
    score, settled = evaluate(task, device, model, split, patch=patch,
                              seed=seed)
    bytes_ = 0 if method == "healthy" else sram(
        method, units, phases, batch=window.get("batch", 250),
        smoothed=smoothed, inputs=task.inputs if task else 1,
        history=31 * units if task is None and method == "in-situ EP"
        else 0)
    return dict(task=name, seed=seed, fault=kind, level=level, method=method,
                hyper=hyper, split=split, score=score, settled=settled,
                photons_per_update=photons, sram_bytes=bytes_)


PHOTONS_1A = (.2, 1.)
TUNE = {"ff": dict(steps=500, batch=32), "narma": dict(steps=40)}


def rescue(job):
    """
    Exp 1A: the real chip (fabrication errors) at `q` photons a rail a tick.
    "digital twin" deploys the twin's parameters; "in-situ EP" fine-tunes
    them on the device by sampled EP (smoothed when hyper has "smooth"),
    "in-situ, bright" on its mean dynamics, the limit of many photons.
    Scored with sampled inference at `q`.
    """
    name, seed, q, method, hyper, split = job
    task, device, model = build(name, seed, q)
    family = "narma" if task is None else "ff"
    budget, photons = TUNE[family], 0.
    if hyper.get("scratch"):  # from the random initial phases, the twin's
        budget = task.schedule  # full schedule, as Giovanni's noisy runs
    else:
        load(model, trained(name, seed, "twin"))
    which = ("theta", "offsets") if task is None else Model.NAMES
    if method != "digital twin":
        sampled = method == "in-situ EP"
        if not sampled:
            device.light = light(None)
        if task is None:
            device.burn, device.ticks = 20, hyper.get("ticks", TICKS[family])
        model, _, photons = fit(
            task, device, model, budget["steps"],
            budget["rate"] if hyper.get("scratch") else hyper["rate"],
            BETA[family] if sampled else 1e-3, which, sampled=sampled,
            smooth=hyper.get("smooth", 1.), schedule="cosine",
            seed=seed + 700, ticks=hyper.get("ticks", TICKS[family]),
            **({"batch": budget["batch"]} if task else {}))
        device.light = light(q)
        if task is None:
            device.ticks = TICKS[family]
    score, settled = evaluate(task, device, model, split, seed=seed)
    units, phases = units_phases(task, device)
    bytes_ = sram("digital twin" if method == "digital twin" else
                  "in-situ EP", units, phases, smoothed="smooth" in hyper,
                  history=31 * units if task is None else 0) \
        + (0 if method == "digital twin" else 2 * FLOAT * (
            units * (task.inputs + 2) + 1 if task else units))
    return dict(task=name, seed=seed, q=q, method=method, hyper=hyper,
                split=split, score=score, settled=settled,
                photons_per_update=photons, sram_bytes=bytes_)


def _timed_rescue(job):
    return timed(rescue)(job)


def commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              cwd=ROOT, capture_output=True, text=True
                              ).stdout.strip()
    except OSError:
        return None


def timed(work):
    def run(job):
        start = time.process_time()
        out = work(job)
        out["cpu_minutes"] = (time.process_time() - start) / 60
        return out
    return run


def _timed_healthy(job):
    return timed(train_healthy)(job)


def _timed_heal(job):
    return timed(heal)(job)


def run_stage(stage, jobs, work, exp):
    """
    Run jobs in a pool, append results and ledger lines. Each finished job
    is appended to `<stage>.partial.jsonl` at once, and jobs already there
    are skipped, so a killed stage resumes where it stopped.
    """
    RESULTS.mkdir(exist_ok=True)
    partial = RESULTS / f"{stage}.partial.jsonl"
    done = {}
    if partial.exists():
        for line in partial.read_text().splitlines():
            row = json.loads(line)
            done[json.dumps(row["job"])] = row["result"]
    todo = [j for j in jobs if json.dumps(list(j)) not in done]
    with Pool(int(os.environ.get("WORKERS", 4))) as pool, \
            partial.open("a") as out:
        for job, result in zip(todo, pool.imap(work, todo, chunksize=1)):
            done[json.dumps(list(job))] = result
            out.write(json.dumps(dict(job=list(job), result=result)) + "\n")
            out.flush()
    results = [done[json.dumps(list(j))] for j in jobs]
    path = RESULTS / f"{stage}.json"
    path.write_text(json.dumps(cached(stage) + results, indent=1))
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    sha = commit()
    with LEDGER.open("a") as ledger:
        for r in results:
            config = {k: r[k] for k in ("task", "mode", "fault", "level",
                                        "method", "hyper") if k in r}
            result = {k: r[k] for k in ("score", "settled",
                                        "photons_per_update", "sram_bytes")
                      if k in r}
            ledger.write(json.dumps(dict(
                track="1", exp=exp, run_id="local", gpu="none",
                minutes=round(r["cpu_minutes"], 3), cost_usd=0,
                commit=sha, config=config, seed=r["seed"],
                split=r.get("split", "train"), result=result)) + "\n")
    return results


GRID = {"local-EP patch": [1e-3, 3e-3, 1e-2],
        "in-situ EP": [1e-3, 3e-3, 1e-2],
        "oracle backprop": [1e-3, 3e-3, 1e-2]}  # and 3e-2: stage edge1b
SMOOTH = [.3, .1, .03]
TRAINED = ("local-EP patch", "in-situ EP", "oracle backprop")
FIXED = ("healthy", "do nothing", "digital twin", "static patch")


def best(stage, name, kind, method, smooth=False, key="fault"):
    """The hyperparameters of the best validation score of seed 0, with or
    without smoothing; `key` is "fault" (1B) or "q" (1A)."""
    rows = [r for r in cached(stage) if (r["task"], r[key], r["method"])
            == (name, kind, method) and ("smooth" in r["hyper"]) == smooth
            and "ticks" not in r["hyper"]]
    return max(rows, key=lambda r: r["score"])["hyper"]


RATES_1A = [3e-4, 1e-3, 3e-3]


def main(stage):
    if stage == "healthy":
        jobs = [(t, s, m) for t in TASKS for s in SEEDS
                for m in ("healthy", "twin")]
        jobs.sort(key=lambda j: not j[0].startswith("narma"))
        run_stage(stage, jobs, _timed_healthy, "healthy")
    elif stage == "drop":
        jobs = [(t, s, k, lv, "do nothing", {}, "val") for t in TASKS
                for s in SEEDS for k, levels in FAULTS.items()
                for lv in levels]
        jobs += [(t, s, None, None, "healthy", {}, "val") for t in TASKS
                 for s in SEEDS]
        run_stage(stage, jobs, _timed_heal, "1B-drop")
    elif stage == "tune1b":
        jobs = [(t, 0, k, MAIN[k], m, {"rate": lr}, "val") for t in TASKS
                for k in MAIN for m in TRAINED for lr in GRID[m]]
        run_stage(stage, jobs, _timed_heal, "1B-tune")
    elif stage == "edge1b":  # best rates sat at the top of GRID
        jobs = [(t, 0, k, MAIN[k], m, {"rate": 3e-2}, "val") for t in TASKS
                for k in MAIN for m in TRAINED]
        run_stage("tune1b", jobs, _timed_heal, "1B-tune")
    elif stage == "smooth1b":
        jobs = [(t, 0, k, MAIN[k], "in-situ EP",
                 dict(best("tune1b", t, k, "in-situ EP"), smooth=lam), "val")
                for t in TASKS for k in MAIN for lam in SMOOTH]
        run_stage("tune1b", jobs, _timed_heal, "1B-tune")
    elif stage == "joint1b":  # smoothing needs its own, lower rate
        jobs = [(t, 0, k, MAIN[k], "in-situ EP", dict(rate=lr, smooth=lam),
                 "val") for t in TASKS for k in MAIN for lam in SMOOTH
                for lr in (3e-4, 1e-3, 3e-3)]
        run_stage("tune1b", jobs, _timed_heal, "1B-tune")
    elif stage == "final1b":
        jobs = []
        for t in TASKS:
            for k in MAIN:
                hypers = [(m, {}) for m in FIXED] + [
                    (m, best("tune1b", t, k, m)) for m in TRAINED] + [
                    ("in-situ EP", best("tune1b", t, k, "in-situ EP", True))]
                jobs += [(t, s, k, MAIN[k], m, h, "test") for s in SEEDS
                         for m, h in hypers]
        run_stage(stage, jobs, _timed_heal, "1B")
    elif stage == "tune1a":
        jobs = [(t, 0, q, m, {"rate": lr}, "val") for t in TASKS
                for q in PHOTONS_1A for m in ("in-situ EP", "in-situ, bright")
                for lr in RATES_1A]
        jobs += [(t, 0, q, "digital twin", {}, "val") for t in TASKS
                 for q in PHOTONS_1A]
        run_stage(stage, jobs, _timed_rescue, "1A-tune")
    elif stage == "smooth1a":
        # the leak and the rate together: smoothing needs its own rate
        jobs = [(t, 0, q, "in-situ EP", dict(rate=lr, smooth=lam), "val")
                for t in TASKS for q in PHOTONS_1A for lam in SMOOTH
                for lr in RATES_1A]
        run_stage("tune1a", jobs, _timed_rescue, "1A-tune")
    elif stage == "final1a":
        jobs = []
        for t in TASKS:
            for q in PHOTONS_1A:
                plain = best("tune1a", t, q, "in-situ EP", key="q")
                smooth = best("tune1a", t, q, "in-situ EP", True, key="q")
                hypers = [("digital twin", {}),
                          ("in-situ, bright", best("tune1a", t, q,
                                                   "in-situ, bright",
                                                   key="q")),
                          ("in-situ EP", plain), ("in-situ EP", smooth)]
                hypers += [("in-situ EP", dict(smooth, ticks=n))
                           for n in (20, 200)]
                if t == "moons":  # from scratch, the twin's full schedule
                    hypers += [("in-situ EP", dict(h, scratch=True))
                               for h in (plain, smooth)]
                jobs += [(t, s, q, m, h, "test") for s in SEEDS
                         for m, h in hypers]
        run_stage(stage, jobs, _timed_rescue, "1A")


if __name__ == "__main__":
    main(sys.argv[1])
