"""Track 2b (CIFAR-10 mesh) jobs on Modal L40S, detached. Each job is one call of
photonic.<module>.main(argv); its record goes to the modal.Dict "photonic-healing-results"
under "cifar/<key>" and /vol/runs/cifar/<key>.json on the volume "photonic-healing".

    modal run --detach photonic/vision_modal.py --commit $(git rev-parse HEAD) \
        --jobs jobs.json

jobs.json: a list of containers, each a list of [key, module, args] run in order in one
container (a retry skips the keys already done). The CIFAR-10 download is cached on the
volume at data/cifar. Every record holds the commit, the arguments, the Modal call ID,
the GPU, the matmul precision, the wall time and the peak GPU memory.
"""
import json
import os
import pathlib
import time

import modal

GPU = "L40S"
REPO = pathlib.Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("jax[cuda12]==0.4.38", "optax==0.2.5", "numpy>=2.3", "scipy>=1.16",
                 "pyarrow>=24.0", "pillow>=11.3")
    .pip_install("torch", "torchvision", index_url="https://download.pytorch.org/whl/cpu")
    .env({"XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
    .add_local_dir(REPO / "core", "/root/repo/core")
    .add_local_dir(REPO / "vision", "/root/repo/vision")
    .add_local_dir(REPO / "chip", "/root/repo/chip")
    .add_local_dir(REPO / "photonic", "/root/repo/photonic")
)
app = modal.App("photonic-healing-cifar", image=image)
vol = modal.Volume.from_name("photonic-healing", create_if_missing=True)
results = modal.Dict.from_name("photonic-healing-results", create_if_missing=True)
PREFIX = "cifar/"


@app.function(gpu=GPU, timeout=4 * 3600, retries=1, volumes={"/vol": vol})
def run_jobs(jobs, commit):
    import importlib
    import sys
    import traceback
    os.chdir("/root/repo")
    sys.path.insert(0, "/root/repo")
    os.environ["PHOTONIC_COMMIT"] = commit
    os.makedirs("/vol/runs/cifar", exist_ok=True)
    out = []
    for key, module, args in jobs:
        prev = results.get(PREFIX + key)
        if prev and prev.get("status") == "done":
            out.append(prev)
            continue
        argv = args.split() + ["--data_dir", "/vol/data/cifar"]
        rec_first = not out
        if module == "vision_train":
            argv += ["--out", f"/vol/runs/cifar/{key}", "--resume"]
        rec = dict(key=PREFIX + key, module=module, commit=commit, argv=argv, gpu=GPU,
                   first_in_container=rec_first,
                   modal_call_id=modal.current_function_call_id(), started=time.time())
        results[PREFIX + key] = {**rec, "status": "running"}
        t0 = time.time()
        try:
            import jax
            jax.config.update("jax_compilation_cache_dir", "/vol/jax_cache_cifar")
            jax.config.update("jax_persistent_cache_min_compile_time_secs", 5.0)
            mod = importlib.import_module(f"photonic.{module}")
            res = mod.main(argv)
            res.pop("params", None)
            res.pop("last_logs", None)
            stats = jax.devices()[0].memory_stats() or {}
            rec.update(status="done", device=jax.devices()[0].device_kind,
                       matmul_precision=jax.config.jax_default_matmul_precision,
                       peak_gpu_bytes=stats.get("peak_bytes_in_use"),
                       **json.loads(json.dumps(res, default=str)))
        except Exception as exc:
            rec.update(status="failed", error=repr(exc), tb=traceback.format_exc()[-3000:])
        rec["wall_s"] = time.time() - t0
        with open(f"/vol/runs/cifar/{key}.json", "w") as fh:
            json.dump(rec, fh, indent=1, default=str)
        vol.commit()
        results[PREFIX + key] = rec
        out.append(rec)
    return out


@app.local_entrypoint()
def main(jobs: str, commit: str):
    with open(jobs) as fh:
        containers = json.load(fh)
    for js in containers:
        call = run_jobs.spawn(js, commit)
        print(f"spawned keys={[k for k, _, _ in js]} call_id={call.object_id}")
