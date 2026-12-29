"""Run chip.train on a Modal GPU, detached; the run record goes to the modal.Dict
"chip-healing-results" under --key, the run directory to the volume "chip-healing" at
runs/<key>.

    modal run --detach chip/modal_app.py --key step1-smoke \
        --args "--dataset cifar10 --epochs 5 --mismatch 0.3 --branches 0 --wq_bits 3 --dyn_noise 0.01" \
        --commit $(git rev-parse HEAD)

The CIFAR-10 download is cached on the volume at data/cifar. The record holds the commit,
the arguments and full config, the seed, the Modal call ID, the GPU, the wall time, the
peak GPU memory and the history.
"""
import json
import os
import pathlib
import time

import modal

GPU = os.environ.get("CHIP_GPU", "L4")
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
)
app = modal.App("chip-healing", image=image)
vol = modal.Volume.from_name("chip-healing", create_if_missing=True)
results = modal.Dict.from_name("chip-healing-results", create_if_missing=True)


@app.function(gpu=GPU, timeout=4500, retries=0, volumes={"/vol": vol})
def train(argv, key, commit):
    import sys
    os.chdir("/root/repo")
    sys.path.insert(0, "/root/repo")
    os.environ["CHIP_COMMIT"] = commit
    rec = dict(key=key, commit=commit, argv=argv, gpu=GPU,
               modal_call_id=modal.current_function_call_id(), started=time.time())
    results[key] = {**rec, "status": "running"}
    t0 = time.time()
    try:
        import jax
        from chip import train as CT
        res = CT.main(argv + ["--data_dir", "/vol/data/cifar", "--out", f"/vol/runs/{key}"])
        stats = jax.devices()[0].memory_stats() or {}
        cfg = json.loads(json.dumps(res["cfg"], default=str))
        rec.update(status="done", best_acc=res["best_acc"], best_epoch=res["best_epoch"],
                   diverged_ep=res["diverged_ep"], sec_per_epoch=res["sec_per_epoch"],
                   hist=res["hist"], cfg=cfg, seed=cfg["seed"], device=str(jax.devices()[0]),
                   peak_gpu_bytes=stats.get("peak_bytes_in_use"))
    except Exception as exc:                       # record the failure, do not retry
        rec.update(status="failed", error=repr(exc))
    rec["wall_s"] = time.time() - t0
    vol.commit()
    results[key] = rec
    return rec


def _phase(key, commit, gpu, argv, out):
    """One chip.train.main call; returns its run record (also written to results[key])."""
    import jax
    from chip import train as CT
    rec = dict(key=key, commit=commit, argv=argv, gpu=gpu,
               modal_call_id=modal.current_function_call_id(), started=time.time())
    results[key] = {**rec, "status": "running"}
    t0 = time.time()
    try:
        res = CT.main(argv + ["--data_dir", "/vol/data/cifar", "--out", out])
        stats = jax.devices()[0].memory_stats() or {}
        cfg = json.loads(json.dumps(res["cfg"], default=str))
        rec.update(status="done", first_step_loss=res["first_step_loss"],
                   best_acc=res["best_acc"], diverged_ep=res["diverged_ep"],
                   hist=res["hist"], cfg=cfg, seed=cfg["seed"],
                   device=jax.devices()[0].device_kind,
                   peak_gpu_bytes=stats.get("peak_bytes_in_use"))
    except Exception as exc:
        rec.update(status="failed", error=repr(exc))
    rec["wall_s"] = time.time() - t0
    vol.commit()
    results[key] = rec
    return rec


@app.function(gpu="L4", timeout=3600, retries=0, volumes={"/vol": vol})
def step2(gpu, args, prefix, commit):
    """Runbook step 2 on one GPU type: 1 training epoch, then a 2-epoch recovery run
    that resumes from the epoch-1 checkpoint (epochs 2-3). Records go to
    results[<prefix>-train] and results[<prefix>-recover]; the peak memory of the
    recovery record is the peak over the whole container."""
    import shutil
    import sys
    os.chdir("/root/repo")
    sys.path.insert(0, "/root/repo")
    os.environ["CHIP_COMMIT"] = commit
    argv = args.split()
    tr_out, rc_out = f"/vol/runs/{prefix}-train", f"/vol/runs/{prefix}-recover"
    tr = _phase(f"{prefix}-train", commit, gpu, argv + ["--epochs", "1"], tr_out)
    if tr["status"] != "done":
        return tr
    os.makedirs(rc_out, exist_ok=True)
    for f in os.listdir(tr_out):
        if f.endswith("_ckpt.pkl"):
            shutil.copy(os.path.join(tr_out, f), rc_out)
    return _phase(f"{prefix}-recover", commit, gpu,
                  argv + ["--epochs", "3", "--resume"], rc_out)


@app.local_entrypoint()
def main(key: str = "", args: str = "", commit: str = "", step2_gpus: str = ""):
    """--key/--args/--commit: one chip.train run. --step2_gpus L4,L40S: runbook step 2
    on each GPU type (key prefix step2-<gpu>-<commit[:7]>)."""
    if step2_gpus:
        for g in step2_gpus.split(","):
            prefix = f"step2-{g}-{commit[:7]}"
            call = step2.with_options(gpu=g).spawn(g, args, prefix, commit)
            print(f"spawned step2 gpu={g} prefix={prefix} call_id={call.object_id}")
        return
    call = train.spawn(args.split(), key, commit)
    print(f"spawned key={key} call_id={call.object_id}")
