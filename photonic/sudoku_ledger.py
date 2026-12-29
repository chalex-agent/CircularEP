"""Append ledger lines (runs/photonic/ledger-sudoku.jsonl) for finished Track 2a Modal
jobs, read from the modal.Dict "photonic-healing-results" (keys "sudoku/<key>").

    python -m photonic.sudoku_ledger KEY [KEY ...] [--exp NAME]

Cost = (wall + 30 s container start) x $2.09 / h, the measured L40S rate of the
runbook. Keys already in the ledger are skipped; `--total` prints the spend.
"""
import argparse
import json
import os

RATE = 2.09 / 3600
PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "runs", "photonic", "ledger-sudoku.jsonl")


def _lines():
    if not os.path.exists(PATH):
        return []
    with open(PATH) as f:
        return [json.loads(l) for l in f if l.strip()]


def _summary(rec):
    r = rec.get("result") or {}
    if "hist" in r:
        h = r["hist"][-1] if r["hist"] else {}
        return dict(best_val_cell=r.get("best_val_cell"), last=h, n_params=r.get("n_params"),
                    s_train_per_epoch=r.get("s_train_per_epoch"))
    if "healed" in r or "runs" in r:
        return r.get("summary", {k: r.get(k) for k in ("fault", "method", "recovery_val",
                                                      "recovery_test")})
    return {"error": rec.get("error")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--exp", default="")
    ap.add_argument("--total", action="store_true")
    a = ap.parse_args()
    have = {l["run_id"] for l in _lines()}
    if a.keys:
        import modal
        d = modal.Dict.from_name("photonic-healing-results")
        with open(PATH, "a") as f:
            for k in a.keys:
                rec = d.get("sudoku/" + k)
                if rec is None or rec.get("status") == "running":
                    print(f"{k}: not finished")
                    continue
                rid = f"{rec['modal_call_id']}:{k}"
                if rid in have:
                    continue
                wall = float(rec.get("wall_s") or 0.0)
                argv = rec.get("argv", [])
                seed = argv[argv.index("--seed") + 1] if "--seed" in argv else None
                line = dict(track="2a", exp=a.exp or k, run_id=rid, gpu=rec.get("gpu"),
                            minutes=round((wall + 30) / 60, 2),
                            cost_usd=round((wall + 30) * RATE, 4), commit=rec.get("commit"),
                            config=" ".join(argv) + f"; matmul {rec.get('matmul_precision')}",
                            seed=seed, split="val 178000:180000 of train, test 0:2000",
                            result=dict(status=rec.get("status"), **_summary(rec)))
                f.write(json.dumps(line, default=str) + "\n")
                print(f"{k}: ${line['cost_usd']}")
    tot = sum(l.get("cost_usd") or 0 for l in _lines())
    print(f"total ${tot:.3f}")


if __name__ == "__main__":
    main()
