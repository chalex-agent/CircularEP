"""Track 2b fault matrix: recovery and the runbook verdicts from the run records in the
modal.Dict "photonic-healing-results" (keys cifar/mp-<fault>-<method>-s<seed>).

Per fault and method, over seeds: test accuracy at the end of the recovery window,
recovery = (healed - faulted) / (healthy - faulted) on test, the share of settled test
samples, SRAM bytes, photons (rail uses x photons per rail per tick) and chip / digital
updates. "faulted" is the do-nothing accuracy of the same seed at the end of the window
(for drift, after the drift; otherwise at the fault). settle2x is read from the
do-nothing run; static_t0 is the static patch right after its calibration, static the
same patch after the window's ongoing drift (1e-3 rad/step).

Verdicts (runbook, fixed before results):
    drop     do nothing lowers validation accuracy by >= 3 points, else the fault is
             too weak and leaves the method comparison
    heals    mean recovery >= 50% and mean accuracy - do nothing's > 2 x seed sd
             (the larger of the two methods' sd)
    wins     insitu heals and is within 1.0 point of the best fair method (oracle
             excluded) with less SRAM than it
    b2_helps b2 - insitu > 2 x sd (same steps, so the same photon budget)
    burst_helps  burst > b2 (same steps, so the same updates) and its log fired one layer
    flag     any evaluation with > 10% of samples not settled

    python -m photonic.vision_report [--out runs/photonic/cifar-results.json]
"""
import argparse
import json
from collections import defaultdict

import numpy as np

FAIR = ("settle2x", "twin", "static", "fairpatch", "insitu", "b2", "burst")
INSITU = ("insitu", "b2", "burst")          # the in-situ family; "wins" compares against the rest
REFERENCE = ("static_t0",)                  # reported, never a competitor (before the drift)


def load(prefixes=("cifar/mp-", "cifar/mpc-")):
    """Done records; a key under a later prefix (a rerun) replaces the same run under an
    earlier one."""
    import modal
    d = dict(modal.Dict.from_name("photonic-healing-results").items())
    out = {}
    for p in prefixes:
        for k, v in d.items():
            if k.startswith(p) and v.get("status") == "done":
                out["cifar/mp-" + k[len(p):]] = v
    return out


def _sd(a):
    return float(np.std(a, ddof=1)) if len(a) > 1 else 0.0


def rows(recs):
    """(fault, method, seed) -> dict of the numbers the verdicts read."""
    out = {}
    for k, r in recs.items():
        _, fault, method, seed = k.rsplit("/", 1)[1].split("-")
        fin = r["final"]
        base = dict(healthy=r["healthy"]["test"]["acc"], healthy_val=r["healthy"]["val"]["acc"],
                    sram=r["sram"]["total"] + r.get("accumulator_bytes_if_digital", 0),
                    photons=r.get("photons"),
                    chip_updates=r.get("chip_updates", 0),
                    digital_updates=r.get("digital_updates", 0),
                    rec=r)
        out[(fault, method, seed)] = dict(base, test=fin["test"]["acc"], val=fin["val"]["acc"],
                                          settled=fin["test"]["settled"],
                                          settled_val=fin["val"]["settled"])
        if method == "static":
            t0 = r["t0"]
            out[(fault, "static_t0", seed)] = dict(base, test=t0["test"]["acc"], val=t0["val"]["acc"],
                                                   settled=t0["test"]["settled"],
                                                   settled_val=t0["val"]["settled"])
        if method == "none":
            s2 = r.get("settle2x_final") or r["settle2x_t0"]
            out[(fault, "settle2x", seed)] = dict(base, test=s2["test"]["acc"],
                                                  val=s2["val"]["acc"],
                                                  settled=s2["test"]["settled"],
                                                  settled_val=s2["val"]["settled"])
    return out


def summarise(R):
    faults = sorted({f for f, _, _ in R})
    table, verdicts = {}, {}
    for f in faults:
        seeds = sorted({s for g, m, s in R if g == f and m == "none"})
        none = {s: R[(f, "none", s)] for s in seeds}
        T = {}
        for m in sorted({m for g, m, _ in R if g == f}):
            accs, recs, vals, sett, ok = [], [], [], [], []
            for s in seeds:
                r = R.get((f, m, s))
                if r is None:
                    continue
                h, d = r["healthy"], none[s]["test"]
                accs.append(r["test"])
                vals.append(r["val"])
                recs.append((r["test"] - d) / (h - d) if h - d > 1e-9 else float("nan"))
                sett.append(r["settled"])
                ok.append(r)
            if not ok:
                continue
            T[m] = dict(n=len(accs), test=float(np.mean(accs)), test_sd=_sd(accs),
                        val=float(np.mean(vals)), recovery=float(np.mean(recs)),
                        recovery_sd=_sd(recs), settled=float(np.mean(sett)),
                        flag=bool(min(sett) < 0.9),
                        sram=int(np.mean([r["sram"] for r in ok])),
                        photons=(float(np.mean([r["photons"] for r in ok]))
                                 if ok[0]["photons"] is not None else None),
                        chip_updates=float(np.mean([r["chip_updates"] for r in ok])),
                        digital_updates=float(np.mean([r["digital_updates"] for r in ok])))
            if m == "burst":
                burst_ok = ok
                T[m]["fired"] = [r["rec"]["burst"]["fired"] for r in ok]
        hv = np.mean([none[s]["healthy_val"] for s in seeds])
        drop = float(hv - T["none"]["val"])
        v = dict(drop_val_points=100 * drop, strong=drop >= 0.03)
        heals = {}
        for m, t in T.items():
            if m == "none" or m in REFERENCE:
                continue
            sd = max(t["test_sd"], T["none"]["test_sd"])
            heals[m] = bool(t["recovery"] >= 0.5 and t["test"] - T["none"]["test"] > 2 * sd)
        v["heals"] = heals
        fair = {m: t for m, t in T.items() if m in FAIR and m not in INSITU}
        if "insitu" in T and fair:
            best = max(fair, key=lambda m: fair[m]["test"])
            v["best_fair_other"] = best
            v["insitu_wins"] = bool(heals.get("insitu") and
                                    T["insitu"]["test"] >= fair[best]["test"] - 0.01 and
                                    T["insitu"]["sram"] < fair[best]["sram"])
        if "b2" in T and "insitu" in T:
            sd = max(T["b2"]["test_sd"], T["insitu"]["test_sd"])
            v["b2_helps"] = bool(T["b2"]["test"] - T["insitu"]["test"] > 2 * sd)
            v["b2_margin_points"] = 100 * (T["b2"]["test"] - T["insitu"]["test"])
        if "burst" in T and "b2" in T:
            one_layer = all(len({n for _, m in r["rec"]["burst_log"] for n, x in m.items()
                                 if x > 1.0}) == 1 for r in burst_ok)
            v["burst_one_layer"] = one_layer
            v["burst_helps"] = bool(T["burst"]["test"] > T["b2"]["test"] and one_layer)
            v["burst_margin_points"] = 100 * (T["burst"]["test"] - T["b2"]["test"])
            v["burst_sd_points"] = 100 * max(T["burst"]["test_sd"], T["b2"]["test_sd"])
        table[f], verdicts[f] = T, v
    return table, verdicts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/photonic/cifar-results.json")
    args = ap.parse_args(argv)
    table, verdicts = summarise(rows(load()))
    with open(args.out, "w") as fh:
        json.dump(dict(table=table, verdicts=verdicts), fh, indent=1)
    for f in table:
        print(f"== {f}: {verdicts[f]}")
        for m, t in table[f].items():
            print(f"  {m:9s} test {100 * t['test']:.2f}+-{100 * t['test_sd']:.2f} "
                  f"rec {100 * t['recovery']:.0f}% settled {t['settled']:.3f} "
                  f"sram {t['sram'] / 1e6:.2f}MB upd {t['chip_updates']:.3g}/{t['digital_updates']:.3g}")


if __name__ == "__main__":
    main()
