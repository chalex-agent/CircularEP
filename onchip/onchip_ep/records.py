"""
The run record written beside every result summary in `results/`: the hash
of the source that produced it, the hash of its configuration, its seeds and
where it ran (the Modal run ID when it ran on Modal).

The source hash is the SHA-256 of the sorted `(path, SHA-256 of contents)`
pairs of the Python files of this package; the configuration hash is the
SHA-256 of the configuration as canonical JSON.
"""
import hashlib
import importlib
import inspect
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

PACKAGE = Path(__file__).parent
OPTYX = "632efad51325eb117cd12055e23bddf621808fbd"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_hash(files=None) -> str:
    """The hash of the package's Python sources, or of `files`, a mapping
    from path to contents."""
    if files is None:
        files = {path.name: path.read_bytes()
                 for path in sorted(PACKAGE.glob("*.py"))}
    pairs = sorted((name, digest(data)) for name, data in files.items())
    return digest(json.dumps(pairs).encode())


def config_hash(config) -> str:
    return digest(json.dumps(config, sort_keys=True, default=str).encode())


def canonical(value):
    """A value as deterministic JSON: functions by their source text,
    arrays as lists."""
    if callable(value) and not isinstance(value, type):
        return inspect.getsource(value).strip()
    if isinstance(value, dict):
        return {str(k): canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return repr(value)


def constants(package="onchip_ep"):
    """The configuration of the package: every module-level constant
    (upper-case name) of its modules, keyed by module and name."""
    out = {}
    for path in sorted(Path(sys.modules[package].__path__[0]).glob("*.py")):
        if path.stem in ("__init__", "records"):
            continue
        module = importlib.import_module(f"{package}.{path.stem}")
        out[path.stem] = {name: canonical(value)
                          for name, value in vars(module).items()
                          if name.isupper() and not name.startswith("_")
                          and getattr(value, "__module__", module.__name__)
                          in (module.__name__, None, "builtins", "numpy")}
    return out


SEEDS = {
    "noise": "THETA from default_rng(0); four trajectories per estimate, seeds 0-3",
    "training": "initial phases from default_rng(seed=0); sampling seeds drawn from it",
    "budget": "initial phases from default_rng(seed=0); sampling seeds drawn from it",
    "mismatch": "ERRORS from default_rng(7); training as in training",
    "memory": "seeds in JOBS (0, 1); series seeds 0 and 100; projection seed 1",
    "regression": "seeds in JOBS (0, 1, 2), for the initialisation, the batches "
                  "and the test points",
    "twin": "SEEDS (42, 43, 44), passed to the twin's --seed",
}


def record(benchmark, run_id=None):
    """The record of a run of `benchmark` from the current source."""
    config = dict(benchmark=benchmark, constants=constants())
    return dict(benchmark=benchmark,
                source_sha256=source_hash(),
                config_sha256=config_hash(config),
                config=config, seeds=SEEDS.get(benchmark),
                optyx=OPTYX,
                modal_run_id=run_id or os.environ.get("MODAL_TASK_ID"),
                executed_on=("modal" if os.environ.get("MODAL_TASK_ID")
                             else f"local {platform.platform()}"),
                finished=datetime.now(timezone.utc).isoformat())
