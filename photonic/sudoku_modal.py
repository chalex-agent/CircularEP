"""Track 2a (Sudoku mesh) jobs on Modal L40S, detached. Each job is one call of
photonic.<module>.main(argv) that returns a dict; its record goes to the modal.Dict
"photonic-healing-results" under "sudoku/<key>", and to /vol/runs/sudoku/<key>.json on
the volume "photonic-healing" (checkpoints under /vol/runs/sudoku/<key>/).

    modal run --detach photonic/sudoku_modal.py --commit $(git rev-parse HEAD) --jobs jobs.json

jobs.json: a list of containers, each a list of [key, module, args] run in order in one
container (a retry skips keys already done). The Sudoku split files are baked into the
image. Records hold the commit, the arguments, the Modal call ID, the GPU, the matmul
precision, the wall time and the peak GPU memory. A failing job is recorded, not raised,
so a code error is never retried.
"""
import json
import os
import pathlib
import time

import modal

GPU = "L40S"
REPO = pathlib.Path(__file__).resolve().parent.parent
DATA = REPO / "data" / "sudoku"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("jax[cuda12]==0.4.38", "optax==0.2.5", "numpy>=2.3", "scipy>=1.16")
    .env({"XLA_PYTHON_CLIENT_PREALLOCATE": "false",
          "JAX_COMPILATION_CACHE_DIR": "/vol/jax-cache-sudoku",
          "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "2"})
    .add_local_file(DATA / "train.npz", "/root/repo/data/sudoku/train.npz")
    .add_local_file(DATA / "test.npz", "/root/repo/data/sudoku/test.npz")
    .add_local_dir(REPO / "core", "/root/repo/core")
    .add_local_dir(REPO / "recursive", "/root/repo/recursive")
    .add_local_dir(REPO / "sudoku", "/root/repo/sudoku")
    .add_local_dir(REPO / "photonic", "/root/repo/photonic")
)
app = modal.App("photonic-healing-sudoku", image=image)
vol = modal.Volume.from_name("photonic-healing", create_if_missing=True)
results = modal.Dict.from_name("photonic-healing-results", create_if_missing=True)
PREFIX = "sudoku/"


@app.function(gpu=GPU, timeout=5 * 3600, retries=1, volumes={"/vol": vol})
def run_jobs(jobs, commit):
    import importlib
    import sys
    import traceback
    os.chdir("/root/repo")
    sys.path.insert(0, "/root/repo")
    os.environ["PHOTONIC_COMMIT"] = commit
    os.makedirs("/vol/runs/sudoku", exist_ok=True)
    out = []
    for key, module, args in jobs:
        prev = results.get(PREFIX + key)
        if prev and prev.get("status") == "done":
            out.append(prev)
            continue
        argv = args.split() + ["--data_dir", "/root/repo/data/sudoku"]
        if module == "sudoku":
            argv += ["--out", f"/vol/runs/sudoku/{key}"]
        rec = dict(key=PREFIX + key, module=module, commit=commit, argv=argv, gpu=GPU,
                   modal_call_id=modal.current_function_call_id(), started=time.time())
        results[PREFIX + key] = {**rec, "status": "running"}
        t0 = time.time()
        try:
            import jax
            modname, _, fn = module.partition(".")
            mod = importlib.import_module(f"photonic.{modname}")
            res = getattr(mod, fn or "main")(argv)
            stats = jax.devices()[0].memory_stats() or {}
            rec.update(status="done", result=json.loads(json.dumps(res, default=str)),
                       matmul_precision=jax.config.jax_default_matmul_precision,
                       device=jax.devices()[0].device_kind,
                       peak_gpu_bytes=stats.get("peak_bytes_in_use"))
        except Exception as exc:                     # record, never retry a code error
            rec.update(status="failed", error=repr(exc), tb=traceback.format_exc()[-3000:])
        rec["wall_s"] = time.time() - t0
        with open(f"/vol/runs/sudoku/{key}.json", "w") as fh:
            json.dump(rec, fh, indent=1, default=str)
        vol.commit()
        results[PREFIX + key] = rec
        out.append(rec)
    return out


@app.local_entrypoint()
def main(commit: str, jobs: str):
    with open(jobs) as fh:
        containers = json.load(fh)
    for js in containers:
        call = run_jobs.spawn(js, commit)
        print(f"spawned keys={[k for k, _, _ in js]} call_id={call.object_id}")
