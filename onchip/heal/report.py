"""
The verdicts of the runbook's rules from `heal/results/*.json`, as Markdown:

    python -m heal.report

- drop check: do nothing must lower the validation score by >= 3 points;
- recovery = (healed - faulted) / (healthy - faulted), per seed, on test;
- a method heals if its mean recovery is >= 50% and it beats do nothing by
  more than twice the seed standard deviation of the paired difference;
- in-situ EP wins if it heals, is within 1 point of the best fair method
  (oracle excluded) and uses less SRAM than it;
- smoothing helps if smoothed in-situ EP beats plain by more than twice the
  seed standard deviation of the paired difference, at the same photons;
- Exp 1A: smoothed in-situ EP beats the twin if its mean exceeds the twin's
  by more than the combined standard error, at the same light;
- runs with more than 10% of examples not settled are flagged.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).parent / "results"


def load(stage):
    path = RESULTS / f"{stage}.json"
    return json.loads(path.read_text()) if path.exists() else []


def label(r):
    if r["method"] == "in-situ EP":
        if "smooth" in r["hyper"]:
            name = f"in-situ EP, smoothed λ={r['hyper']['smooth']}"
        else:
            name = "in-situ EP, plain"
        if "ticks" in r["hyper"]:
            name += f", {r['hyper']['ticks']} ticks"
        if r["hyper"].get("scratch"):
            name += ", from scratch"
        return name
    return r["method"]


EP_HOLDERS = ("in-situ EP", "local-EP patch")


def sram_rules(r):
    """
    (primary, footnote) SRAM bytes of a result. The stored figure counts
    EP's free and nudged settling state as digital memory (footnote rule);
    the primary rule holds it on chip, so it drops the accumulated nudged
    products (a symmetric units x units matrix) and, for in-situ EP on
    NARMA, the 31 stored past states, from in-situ EP and the local-EP
    patch.
    """
    digital = r["sram_bytes"]
    if r["method"] not in EP_HOLDERS:
        return digital, digital
    units = 16 if r["task"] in ("gaussian", "sinusoidal2") else 6
    state = units * (units + 1) // 2
    if r["task"].startswith("narma") and r["method"] == "in-situ EP":
        state += 31 * units
    return digital - 4 * state, digital


def by_seed(rows):
    return {r["seed"]: r["score"] for r in rows}


def paired(a, b):
    seeds = sorted(set(a) & set(b))
    return np.array([a[s] - b[s] for s in seeds])


def drop_table():
    rows = load("drop")
    out = ["| task | fault | healthy (val) | do nothing (val) | drop | verdict |",
           "|---|---|---|---|---|---|"]
    verdict = {}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["task"], r["fault"], json.dumps(r["level"]))].append(r)
    for (task, fault, level), rs in sorted(groups.items(), key=str):
        if fault is None:
            continue
        healthy = np.mean([r["score"] for r in groups[(task, None, "null")]])
        faulted = np.mean([r["score"] for r in rs])
        drop = healthy - faulted
        verdict[(task, fault, level)] = drop >= 3
        out.append(f"| {task} | {fault} {json.loads(level)} | {healthy:.1f} "
                   f"| {faulted:.1f} | {drop:.1f} | "
                   f"{'kept' if drop >= 3 else 'too weak'} |")
    return "\n".join(out), verdict


def table_1b():
    rows = load("final1b")
    _, kept = drop_table()
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r["task"], r["fault"], json.dumps(r["level"]))][
            label(r)].append(r)
    out, verdicts = [], []
    for (task, fault, level), methods in sorted(groups.items(), key=str):
        healthy, nothing = by_seed(methods["healthy"]), by_seed(
            methods["do nothing"])
        out.append(f"\n**{task}, {fault} {json.loads(level)}** "
                   f"({'kept' if kept.get((task, fault, level)) else 'too weak: dropped from the comparison'})\n")
        out.append("| method | test score | recovery | vs do nothing | SRAM bytes, EP on chip (primary) | SRAM bytes, EP digital (footnote) | photons / update | heals |")
        out.append("|---|---|---|---|---|---|---|---|")
        fair_best, stats = None, {}
        for name, rs in methods.items():
            s = by_seed(rs)
            scores = np.array(list(s.values()))
            rec = np.array([(s[k] - nothing[k]) / (healthy[k] - nothing[k])
                            for k in s if k in nothing and abs(
                                healthy[k] - nothing[k]) > 1e-9])
            diff = paired(s, nothing)
            heals = name not in ("healthy", "do nothing") and len(rec) \
                and rec.mean() >= .5 and diff.mean() > 2 * diff.std(ddof=1)
            flag = any(r["settled"] < .9 for r in rs)
            primary, footnote = sram_rules(rs[0])
            stats[name] = dict(mean=scores.mean(), heals=bool(heals),
                               sram=primary, sram_digital=footnote, s=s)
            out.append(
                f"| {name} | {scores.mean():.1f} ± {scores.std(ddof=1):.1f} "
                f"| {100 * rec.mean():.0f}% | {diff.mean():+.1f} ± "
                f"{diff.std(ddof=1):.1f} | {primary} | {footnote} | "
                f"{np.mean([r['photons_per_update'] for r in rs]):.3g} | "
                f"{'yes' if heals else 'no'}{' (unsettled >10%)' if flag else ''} |"
                if name not in ("healthy",) else
                f"| healthy | {scores.mean():.1f} ± {scores.std(ddof=1):.1f} "
                f"| | | | | | |")
        fair = {k: v for k, v in stats.items() if k not in (
            "healthy", "do nothing", "oracle backprop")}
        best = max(fair, key=lambda k: fair[k]["mean"])
        for name in ("in-situ EP, plain",) + tuple(
                k for k in stats if k.startswith("in-situ EP, smoothed")):
            if name not in stats:
                continue
            st = stats[name]
            close = st["heals"] and fair[best]["mean"] - st["mean"] <= 1.
            wins = [close and (best == name or st[k] < fair[best][k])
                    for k in ("sram", "sram_digital")]
            verdicts.append(
                f"- {task}, {fault}: {name} "
                f"{'wins' if wins[0] else 'does not win'} (primary, EP on "
                f"chip); {'wins' if wins[1] else 'does not win'} (footnote, "
                f"EP digital); best fair method: {best}, "
                f"{fair[best]['mean']:.1f}")
        plain = stats.get("in-situ EP, plain")
        for name in stats:
            if name.startswith("in-situ EP, smoothed") and plain:
                d = paired(stats[name]["s"], plain["s"])
                verdicts.append(
                    f"- {task}, {fault}: smoothing "
                    f"{'helps' if d.mean() > 2 * d.std(ddof=1) else 'does not help'}"
                    f" ({d.mean():+.1f} ± {d.std(ddof=1):.1f})")
    return "\n".join(out), "\n".join(verdicts)


def table_1a():
    rows = load("final1a")
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r["task"], r["q"])][label(r)].append(r)
    out = ["| task | photons / rail / tick | method | test score | photons / update | SRAM bytes, EP on chip (primary) | SRAM bytes, EP digital (footnote) |",
           "|---|---|---|---|---|---|---|"]
    verdicts = []
    for (task, q), methods in sorted(groups.items(), key=str):
        twin = np.array([r["score"] for r in methods["digital twin"]])
        for name, rs in methods.items():
            s = np.array([r["score"] for r in rs])
            flag = any(r["settled"] < .9 for r in rs)
            out.append(f"| {task} | {q} | {name} | {s.mean():.1f} ± "
                       f"{s.std(ddof=1):.1f}{' (unsettled >10%)' if flag else ''} | "
                       f"{np.mean([r['photons_per_update'] for r in rs]):.3g} | "
                       f"{' | '.join(map(str, sram_rules(rs[0])))} |")
            if name.startswith("in-situ EP, smoothed") or \
                    name == "in-situ EP, plain":
                se = np.sqrt(s.var(ddof=1) / len(s)
                             + twin.var(ddof=1) / len(twin))
                beats = s.mean() - twin.mean() > se
                verdicts.append(
                    f"- {task}, {q} photons: {name} "
                    f"{'beats' if beats else 'does not beat'} the twin "
                    f"({s.mean() - twin.mean():+.1f}, combined SE {se:.1f})")
    return "\n".join(out), "\n".join(verdicts)


if __name__ == "__main__":
    drop, _ = drop_table()
    print("## Drop check\n\n" + drop)
    one_b, v = table_1b()
    print("\n## Exp 1B\n" + one_b + "\n\n" + v)
    one_a, v = table_1a()
    print("\n## Exp 1A\n\n" + one_a + "\n\n" + v)
