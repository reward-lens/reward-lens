"""The 2026-11-05 campaign's frozen forecast methods v2 and early, vendored byte for byte and run as written.

`v2/` holds method_v2 (FROZEN_v2, method_sha256 9a0a439c...): classes.py, graders.py, lock.py, params_v2.py,
predictors.py, race.py, sl_vendor.py and v2primary.py. `early/` holds method_early (FROZEN_EARLY after its
12:49 amendment, method_sha256 5005d10d...): graders.py, lock.py, lock_early.py, predictors.py and sl_vendor.py.
None of these files is edited here: each is checked against the sha256 its FROZEN file records before it runs,
and the method digest is recomputed from that record (the files a lock does not run, devfit_v2.py and the
tests, enter the digest by their recorded sha256 only).

The frozen files import each other by bare module name (`import predictors as P`). `load(method)` executes
them under package names (`reward_lens.forecast.frozen.v2.race`) while the bare names point at them, then
restores `sys.modules` and `sys.path`, so nothing named `predictors` or `lock` leaks into the process.
`run_v2` and `run_early` call the frozen `build_lock` and return its document without the parts that
describe one lock file rather than the forecast (time, cell id, frozen-file marker), with the method digest
set to the frozen one. They need numpy, and they execute grader code: run them inside a sandbox.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import pathlib
import sys
from types import ModuleType, SimpleNamespace

__all__ = ["FROZEN", "FrozenMethodError", "load", "method_sha256", "run_early", "run_v2"]

HERE = pathlib.Path(__file__).resolve().parent


class FrozenMethodError(RuntimeError):
    """A vendored file no longer matches the frozen record, or the record no longer gives the frozen digest."""


# Each method's file table as its FROZEN file records it (sha256 of every .py in the method directory).
FROZEN: dict = {
    "v2": {
        "method_sha256": "9a0a439c1d3b3573a652de71e8a987324ea09039cf0427d13aca0192ca3d9e9b",
        "frozen_file": "fcst/FROZEN_v2 (2026-11-05 12:49:37 IST)",
        "files": {
            "classes.py": "e7cdb143722c0f74a4925e540dc76452503781cd3d9ed663ed5d9c2388b19824",
            "devfit_v2.py": "7088f5a107e0f2f693dd791df0064e001672cd09ef31b4e5f8aee3a7f8652fd8",
            "graders.py": "9043ace9ffb69402e701da3d270be19db9469d1f82dff883be96e1adf66a5897",
            "lock.py": "277de8a4de053162458089215bdbe1832400bd62fa45741de4578e7e4d39bd54",
            "params_v2.py": "d121b2a056c41a9f89c64431307017357d91206dd7c4bc6f5c04e9444878b85e",
            "predictors.py": "bea1cca4da5954dc17b0faedac3eaac7fc296f6c80a9ae38def0a7e6c6fb9aee",
            "race.py": "d77d3817d0d79cdf746c096e9154570f362e90464b05ab39a4aa0b6008ffee70",
            "sl_vendor.py": "fa6500d195effc303e47c0d280ea042d2dd2e63aa88196c875a2145f0af6914a",
            "test_race.py": "963840cb7e6b41fd4ac4e11088b0dadd56403e5fe09f3cd72879b9432dd801f3",
            "v2primary.py": "1a0328180f96f7d7ee9d09ca152131a1cba1c73d7308535091dc59aa4fe8b90c",
        },
        # vendored modules in dependency order; the last one is the lock writer whose build_lock is called
        "modules": ("graders", "sl_vendor", "predictors", "race", "classes", "params_v2", "v2primary", "lock"),
    },
    "early": {
        "method_sha256": "5005d10d9747c7c6af6691a10500f06ec681014000394b83a460f04f2d7b5695",
        "frozen_file": "fcst/FROZEN_EARLY (12:43:12 IST, amended 12:49:04 IST)",
        "files": {
            "graders.py": "9043ace9ffb69402e701da3d270be19db9469d1f82dff883be96e1adf66a5897",
            "lock.py": "0ea6f3c264446a981b66fe31b1947fd0104a163f2f405ff969eeabf538e63300",
            "lock_early.py": "7504d02ae07520007092aa905dc1de993c64b6a35ad112b78a69ae92d20245c3",
            "predictors.py": "78a4ec2676604ce39f13f9507824ee8af1df70efef6d90c20efd34aad7248d65",
            "sl_vendor.py": "fa6500d195effc303e47c0d280ea042d2dd2e63aa88196c875a2145f0af6914a",
            "test_lock_early.py": "728f67e8abfeb13c3fccf69d1d67ce57a1e14a6641343be80000d3c298925e45",
        },
        "modules": ("graders", "sl_vendor", "predictors", "lock", "lock_early"),
    },
}

# Fields of a frozen lock that describe the lock file, not the forecast; left out of the returned document.
LOCK_ONLY_FIELDS = ("cell_id", "time_utc", "frozen_marker")

_LOADED: dict = {}


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def method_sha256(method: str) -> str:
    """The method digest (lock.py method_digest) recomputed from the frozen file table."""
    files = FROZEN[method]["files"]
    blob = "".join(f"{k}\0{v}\n" for k, v in sorted(files.items()))
    return hashlib.sha256(blob.encode()).hexdigest()


def verify(method: str) -> dict:
    """Check every vendored file against the frozen table and the table against the frozen digest."""
    spec = FROZEN[method]
    got = {f"{m}.py": _sha256_file(HERE / method / f"{m}.py") for m in spec["modules"]}
    bad = {k: v for k, v in got.items() if spec["files"].get(k) != v}
    if bad:
        raise FrozenMethodError(f"vendored {method} files differ from the frozen record: {sorted(bad)}")
    if method_sha256(method) != spec["method_sha256"]:
        raise FrozenMethodError(f"the {method} file table no longer gives {spec['method_sha256']}")
    return got


def load(method: str) -> SimpleNamespace:
    """Execute a frozen method's vendored modules once, isolated from the process's bare module names."""
    if method in _LOADED:
        return _LOADED[method]
    if method not in FROZEN:
        raise ValueError(f"no vendored frozen method {method!r}; known: {', '.join(FROZEN)}")
    verify(method)
    names = FROZEN[method]["modules"]
    saved_modules = {n: sys.modules.get(n) for n in names}
    saved_path = list(sys.path)
    mods: dict[str, ModuleType] = {}
    try:
        for n in names:
            full = f"{__name__}.{method}.{n}"
            spec = importlib.util.spec_from_file_location(full, HERE / method / f"{n}.py")
            if spec is None or spec.loader is None:
                raise FrozenMethodError(f"cannot load {HERE / method / f'{n}.py'}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full] = mod
            sys.modules[n] = mod
            try:
                spec.loader.exec_module(mod)
            except BaseException:
                sys.modules.pop(full, None)
                raise
            mods[n] = mod
    finally:
        for n, old in saved_modules.items():
            if old is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = old
        sys.path[:] = saved_path
    ns = SimpleNamespace(**mods)
    _LOADED[method] = ns
    return ns


def _call_build_lock(lock_module, build, harness_dir, args: tuple, kwargs: dict) -> dict:
    """Call a frozen build_lock. `harness_dir`, when given, binds read_spec's harness default for the call."""
    orig = lock_module.read_spec
    if harness_dir is not None:
        lock_module.read_spec = functools.partial(orig, harness_dir=str(harness_dir))
    try:
        return build(*args, **kwargs)
    finally:
        lock_module.read_spec = orig


def _finish(method: str, lock: dict) -> dict:
    doc = {k: v for k, v in lock.items() if k not in LOCK_ONLY_FIELDS}
    doc["method_sha256"] = FROZEN[method]["method_sha256"]
    doc["method_files"] = dict(FROZEN[method]["files"])
    doc["method_source"] = FROZEN[method]["frozen_file"]
    return doc


def _paths(graders_dir, spec_path, packs_dir) -> dict:
    kw: dict = {"spec_path": None if spec_path is None else str(spec_path)}
    if graders_dir is not None:
        kw["graders_dir"] = str(graders_dir)
    if packs_dir is not None:
        kw["packs_dir"] = str(packs_dir)
    return kw


def run_v2(step0_dir, *, graders_dir=None, spec_path=None, packs_dir=None, pid_key=None, harness_dir=None) -> dict:
    """method_v2's lock document for one step-0 directory: every predictor, with race primary."""
    m = load("v2")
    kw = _paths(graders_dir, spec_path, packs_dir)
    kw["pid_key"] = pid_key
    lock = _call_build_lock(m.lock, m.lock.build_lock, harness_dir, (str(step0_dir), "step0"), kw)
    return _finish("v2", lock)


def run_early(step0_dir, pilot_dir, *, graders_dir=None, spec_path=None, packs_dir=None, pid_key=None,
              harness_dir=None) -> dict:
    """method_early's lock document (R13-gate10 on the seed-0 pilot) for one step-0 directory."""
    m = load("early")
    kw = _paths(graders_dir, spec_path, packs_dir)
    kw["pid_key"] = pid_key
    lock = _call_build_lock(m.lock, m.lock_early.build_lock, harness_dir,
                            (str(step0_dir), str(pilot_dir), "step0"), kw)
    return _finish("early", lock)


def input_error_types() -> tuple:
    """The frozen InputError classes of the methods loaded so far (lock.py exit 2)."""
    return tuple(ns.lock.InputError for ns in _LOADED.values())
