"""
Microsoft's own training on its 1D regression tasks, for comparison with
:mod:`onchip_ep.regression`: its example script, unchanged, run from a clone
of `microsoft/aoc` at commit 92d9014 in an environment where it is installed,
with 16 hidden variables, one of its two calibrated sizes, and 30 epochs:

    python -m onchip_ep.twin /path/to/aoc /path/to/its/python

It trains both of its cells by backpropagation through the equilibrium:
`SimpleCell`, an ideal tanh cell, and `AOCCell`, the digital twin of the
hardware with its calibrated errors. The final test errors go to
`results/twin.json`.
"""
import json
import re
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

from onchip_ep import records
from onchip_ep.regression import FUNCTIONS

RESULTS = Path(__file__).parent / "results"
SEEDS = (42, 43, 44)
AOC = "92d9014"  # the commit of microsoft/aoc whose example script ran


def run(spec):
    """One run of the twin's example; its final test error and correlation."""
    repo, python, name, cell, seed = spec
    command = [python, "examples/train_regression.py", "--dataset", name,
               "--epochs", "30", "--hidden-size", "16", "--seed", str(seed),
               "--device", "cpu"] + (["--use-aoc-cell"] if cell == "AOCCell"
                                     else [])
    output = subprocess.run(command, cwd=repo, capture_output=True, text=True,
                            check=True).stdout
    mse = float(re.search(r"Final test MSE: ([\d.e-]+)", output).group(1))
    correlation = float(re.search(r"Final Pearson correlation: ([\d.e-]+)",
                                  output).group(1))
    return dict(function=name, cell=cell, seed=seed, mse=mse,
                correlation=correlation)


def main(repo, python):
    jobs = [(repo, python, name, cell, seed) for name in FUNCTIONS
            for cell in ("SimpleCell", "AOCCell") for seed in SEEDS]
    with Pool(4) as pool:
        results = pool.map(run, jobs, chunksize=1)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "twin.json").write_text(json.dumps(results, indent=1))
    (RESULTS / "twin.record.json").write_text(
        json.dumps(records.record("twin"), indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
