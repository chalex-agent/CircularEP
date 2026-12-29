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

GPU = os.environ.get("CHIP_GPU", "L40S")          # chosen in runbook step 2
REPO = pathlib.Path(__file__).resolve().parent.parent

base = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("jax[cuda12]==0.4.38", "optax==0.2.5", "numpy>=2.3", "scipy>=1.16",
                 "pyarrow>=24.0", "pillow>=11.3")
    .pip_install("torch", "torchvision", index_url="https://download.pytorch.org/whl/cpu")
    .env({"XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
)
image = (
    base.add_local_dir(REPO / "core", "/root/repo/core")
    .add_local_dir(REPO / "vision", "/root/repo/vision")
    .add_local_dir(REPO / "chip", "/root/repo/chip")
)
# Unmodified CircularEP (origin/main) for the step 3 anchor, pinned by commit.
ORIG_COMMIT = "86625abd2c823328005c6eec6dc229264a1226e4"
orig_image = (
    base.apt_install("git")
    .run_commands("git clone https://github.com/rel-int/CircularEP /root/orig",
                  f"cd /root/orig && git checkout {ORIG_COMMIT}")
)
app = modal.App("chip-healing", image=image)
vol = modal.Volume.from_name("chip-healing", create_if_missing=True)
results = modal.Dict.from_name("chip-healing-results", create_if_missing=True)


# 60 epochs at 65 s on an L40S plus evaluations is about 75 min: 4 h covers it. A retry
# resumes from the last epoch checkpoint when argv has --resume.
@app.function(gpu=GPU, timeout=14400, retries=1, volumes={"/vol": vol})
def train(argv, key, commit, converge=False):
    """One chip.train run; converge: then measure the free-phase convergence of the final
    weights on the same chip (results[<key>-converge])."""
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
                   peak_gpu_bytes=stats.get("peak_bytes_in_use"),
                   **{k: res[k] for k in ("acc_ep0", "acc_pre_damage", "counters",
                                          "sram_bytes", "faults", "sigma_start",
                                          "sigma_end", "sigma_cap") if k in res})
    except Exception as exc:                       # record the failure, do not retry
        rec.update(status="failed", error=repr(exc))
    rec["wall_s"] = time.time() - t0
    vol.commit()
    results[key] = rec
    if converge and rec["status"] == "done":
        _converge(res["params"], rec["cfg"]["chip"], f"{key}-converge", commit,
                  f"/vol/runs/{key}")
    return rec


def _converge(params, chip, key, commit, out):
    """chip.converge.measure of params on the test set; record to results[key] and
    <out>/converge.json."""
    from chip import converge as CV
    from chip.sim import ChipConfig
    from vision import data as D
    rec = dict(key=key, commit=commit, chip=chip, gpu=GPU,
               modal_call_id=modal.current_function_call_id(), started=time.time())
    t0 = time.time()
    try:
        cc = ChipConfig(**{k: (tuple(v) if k == "poison" else v) for k, v in chip.items()})
        _, _, Xte, Yte = D.get_cifar10("/vol/data/cifar")
        rec.update(status="done", stats=CV.measure(params, cc, Xte, Yte))
    except Exception as exc:
        rec.update(status="failed", error=repr(exc))
    rec["wall_s"] = time.time() - t0
    with open(f"{out}/converge.json", "w") as fh:
        json.dump(rec, fh, indent=2, default=str)
    vol.commit()
    results[key] = rec
    return rec


@app.function(image=orig_image, gpu=GPU, timeout=14400, retries=1, volumes={"/vol": vol})
def train_orig(argv, key, commit):
    """Unmodified `python -m vision.train` at ORIG_COMMIT, with only the matmul precision
    raised from the TF32 that vision.recipes sets on import to "highest" (set after the
    import, before anything is traced); the training code is untouched."""
    import sys
    os.chdir("/root/orig")
    sys.path.insert(0, "/root/orig")
    rec = dict(key=key, commit=commit, orig_commit=ORIG_COMMIT, argv=argv, gpu=GPU,
               modal_call_id=modal.current_function_call_id(), started=time.time())
    results[key] = {**rec, "status": "running"}
    t0 = time.time()
    out = f"/vol/runs/{key}"
    try:
        import jax
        from vision import train as VT
        rec["precision_after_import"] = jax.config.jax_default_matmul_precision
        jax.config.update("jax_default_matmul_precision", "highest")
        sys.argv = ["vision.train"] + argv + ["--data_dir", "/vol/data/cifar", "--out", out]
        VT.main()
        with open(f"{out}/{VT.run_tag('cifar10', 0)}.json") as fh:
            res = json.load(fh)
        stats = jax.devices()[0].memory_stats() or {}
        rec.update(status="done", best_acc=res["best_acc"], best_epoch=res["best_epoch"],
                   diverged_ep=res["diverged_ep"], sec_per_epoch=res["sec_per_epoch"],
                   hist=res["hist"], cfg=res["cfg"], seed=res["cfg"]["seed"],
                   matmul_precision=jax.config.jax_default_matmul_precision,
                   device=str(jax.devices()[0]), peak_gpu_bytes=stats.get("peak_bytes_in_use"))
    except Exception as exc:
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


@app.function(gpu=GPU, timeout=5400, retries=1, volumes={"/vol": vol})
def heal(jobs, commit):
    """Runbook step 5: chip.heal.main for each [key, argv] of jobs, in order, in one
    container. Each record goes to results[key] and /vol/runs/step5/<key>.json; a
    retry skips the keys already done."""
    import sys
    import traceback
    os.chdir("/root/repo")
    sys.path.insert(0, "/root/repo")
    os.environ["CHIP_COMMIT"] = commit
    os.makedirs("/vol/runs/step5", exist_ok=True)
    out = []
    for key, argv in jobs:
        prev = results.get(key)
        if prev and prev.get("status") == "done":
            out.append(prev)
            continue
        rec = dict(key=key, commit=commit, argv=argv, gpu=GPU,
                   modal_call_id=modal.current_function_call_id(), started=time.time())
        results[key] = {**rec, "status": "running"}
        t0 = time.time()
        try:
            import jax
            from chip import heal as H
            res = H.main(argv + ["--data_dir", "/vol/data/cifar"])
            res["commit"] = commit
            rec.update(status="done", device=jax.devices()[0].device_kind,
                       **json.loads(json.dumps(res, default=str)))
        except Exception as exc:
            rec.update(status="failed", error=repr(exc), tb=traceback.format_exc()[-3000:])
        rec["wall_s"] = time.time() - t0
        with open(f"/vol/runs/step5/{key}.json", "w") as fh:
            json.dump(rec, fh, indent=1, default=str)
        vol.commit()
        results[key] = rec
        out.append(rec)
    return out


@app.local_entrypoint()
def main(key: str = "", args: str = "", commit: str = "", step2_gpus: str = "",
         step3: bool = False, smoke: bool = False, jobs: str = ""):
    """--key/--args/--commit: one chip.train run. --step2_gpus L4,L40S: runbook step 2
    on each GPU type (key prefix step2-<gpu>-<commit[:7]>). --step3 --commit C: the
    three 60-epoch runs of runbook step 3, in parallel; with --smoke, 1 epoch on 16
    images instead (keys step3smoke-*). --jobs FILE --commit C: runbook step 5, one
    `heal` container per entry of the JSON list FILE, each a list of [key, args]."""
    if jobs:
        with open(jobs) as fh:
            containers = json.load(fh)
        for js in containers:
            call = heal.spawn([[k, a.split()] for k, a in js], commit)
            print(f"spawned heal keys={[k for k, _ in js]} call_id={call.object_id}")
        return
    if step3:
        base = ["--dataset", "cifar10", "--seed", "0", "--resume"]
        base += ["--smoke"] if smoke else ["--epochs", "60"]
        c7 = commit[:7] + ("-smoke" if smoke else "")
        flaws = ["--mismatch", "0.3", "--branches", "0", "--wq_bits", "3",
                 "--dyn_noise", "0.01", "--chip_seed", "0"]
        calls = {f"step3-anchor-orig-{c7}": train_orig.spawn(base, f"step3-anchor-orig-{c7}", commit),
                 f"step3-anchor-chipoff-{c7}": train.spawn(base, f"step3-anchor-chipoff-{c7}",
                                                           commit, True),
                 f"step3-flawed-{c7}": train.spawn(base + flaws, f"step3-flawed-{c7}",
                                                   commit, True)}
        for k, c in calls.items():
            print(f"spawned key={k} call_id={c.object_id}")
        return
    if step2_gpus:
        for g in step2_gpus.split(","):
            prefix = f"step2-{g}-{commit[:7]}"
            call = step2.with_options(gpu=g).spawn(g, args, prefix, commit)
            print(f"spawned step2 gpu={g} prefix={prefix} call_id={call.object_id}")
        return
    call = train.spawn(args.split(), key, commit)
    print(f"spawned key={key} call_id={call.object_id}")
