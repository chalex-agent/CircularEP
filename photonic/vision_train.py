"""Dense CIFAR-10 baseline of Track 2b on the clean split: the vision.train cifar10 preset
(60 epochs by default), trained on 45,000 training images and selected on the other
5,000, at full fp32 matmul precision. The test set is not read here.

Split (SPLIT): the first VAL = 5,000 of the 50,000 CIFAR-10 training images are the
validation set, never trained on; the last 45,000 train. vision.train.run holds out the
first round(val_split * N) images, so val_split = VAL / N gives exactly this split, the
same as chip.heal's --val 5000 and photonic.vision_heal's.

Precision: vision.recipes sets TF32 when imported; this module sets "highest" after all
imports and every run asserts it (check_precision).

    python -m photonic.vision_train [--seed S] [--epochs N] [--out DIR] [--data_dir DIR]
                                    [--resume] [--smoke]

Outputs <out>/cifar10_s<S>.json and <out>/cifar10_s<S>_best.pkl (best on validation).
"""
import argparse
import os

import jax

from vision import data as D
from vision import model as M
from vision import train as VT

jax.config.update("jax_default_matmul_precision", "highest")

VAL = 5000
SPLIT = "cifar10 train[:5000]=val, train[5000:]=train (45k), test untouched"


def check_precision():
    """Every run starts here: the matmul precision must be full fp32."""
    p = jax.config.jax_default_matmul_precision
    assert p == "highest", f"matmul precision is {p!r}, not 'highest'"
    return p


def split(data, val=VAL):
    """(Xtr, Ytr, Xte, Yte) -> (Xtr[val:], Ytr[val:], Xval, Yval, Xte, Yte)."""
    Xtr, Ytr, Xte, Yte = data
    return Xtr[val:], Ytr[val:], Xtr[:val], Ytr[:val], Xte, Yte


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--report_every", type=int, default=5)
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--out", default="runs/photonic/cifar_dense")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="1 epoch, batch 8, 64 train + 64 validation images")
    args = ap.parse_args(argv)
    prec = check_precision()

    params, cfg = VT.build_preset("cifar10", args.seed, args.epochs, smoke=args.smoke)
    data = D.get_cifar10(args.data_dir or D.DEFAULT_ROOT)
    val = VAL
    if args.smoke:
        val = 64
        data = (data[0][:2 * val], data[1][:2 * val], data[2][:16], data[3][:16])
    n = data[0].shape[0]
    cfg.update(val_split=val / n, report_every=args.report_every, resume=args.resume,
               matmul_precision=prec, split=SPLIT)
    assert int(round(cfg["val_split"] * n)) == val
    tag = VT.run_tag("cifar10", args.seed)
    res = VT.run(M, params, data, cfg, args.out, tag=tag)
    check_precision()
    res["ckpt"] = os.path.join(args.out, f"{tag}_best.pkl")
    return res


if __name__ == "__main__":
    main()
