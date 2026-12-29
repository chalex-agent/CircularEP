"""
Compare a rerun of Giovanni's benchmarks with his published summaries:

    python -m onchip_ep.run <benchmark>      # in a copy of onchip_ep
    python -m heal.reproduce <rerun results dir>

For each benchmark, the numbers his page reports from it, published against
rerun, and the largest difference. With optyx at 632efad and the same seeds
the reruns are deterministic, so a match is equality up to float rounding.
"""
import json
import sys
from pathlib import Path

import numpy as np

PUBLISHED = Path(__file__).resolve().parents[1] / "onchip_ep" / "results"


def cosine(a, b):
    return float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))


def numbers(benchmark, rows):
    """The reported numbers of a benchmark, keyed by condition."""
    if benchmark == "regression":
        return {(r["function"], r["seed"]): (r["mse"], r["correlation"])
                for r in rows}
    if benchmark == "memory":
        return {(r["order"], r["units"], r["mode"], r["seed"]):
                (r["train"], r["test"]) for r in rows["runs"]}
    if benchmark == "noise":
        out = {}
        for r in rows:
            g = np.mean(r["gradients"], 0)
            e = np.mean(r["estimates"], 0)
            out[(r["loop"], r["light"], r["noise"])] = (
                cosine(g, e), float(np.linalg.norm(e) / np.linalg.norm(g)))
        return out
    if benchmark in ("training", "budget"):
        # the mean-dynamics runs ignore the ticks; `run ideal` stored None
        return {(r["loop"], r["light"], r["task"],
                 r["ticks"] if r["light"] else None):
                (r["history"][0], r["history"][-1]) for r in rows}
    if benchmark == "mismatch":
        return {(r["loop"], r["task"], r["mode"]):
                (r["history"][-1], r["deployed"]) for r in rows}
    raise ValueError(benchmark)


def compare(rerun_dir):
    report = {}
    for path in sorted(Path(rerun_dir).glob("*.json")):
        benchmark = path.stem
        if benchmark.endswith(".record") or benchmark == "twin":
            continue
        new = numbers(benchmark, json.loads(path.read_text()))
        old = numbers(benchmark, json.loads(
            (PUBLISHED / path.name).read_text()))
        missing = sorted(set(old) - set(new), key=str)
        pairs = [(a, b) for k in old if k in new
                 for a, b in zip(new[k], old[k])]
        report[benchmark] = dict(
            conditions=len(old), rerun=len(new),
            missing=[str(m) for m in missing],
            max_absolute_difference=max(abs(a - b) for a, b in pairs),
            max_relative_difference=max(abs(a - b) / max(abs(b), 1e-12)
                                        for a, b in pairs))
    return report


if __name__ == "__main__":
    print(json.dumps(compare(sys.argv[1]), indent=1))
