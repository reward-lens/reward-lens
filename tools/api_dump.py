"""Dump reward_lens's public Python surface from a source tree as JSON.

Usage: python tools/api_dump.py <tree>/src <out.json>

Public means: a module path with no component starting with "_", and in it the names in __all__,
or, without __all__, the names defined there that do not start with "_". Classes add their public
methods and properties, inherited ones included. A module that fails to import is recorded with
its exception, so run the dump in the environment whose surface you want: an optional dependency
that is missing makes the modules that need it unreadable, and a different version of a base
class's library changes the inherited members.

Compare two dumps with tools/api_diff.py. To dump an older release, check its tag out into a
separate worktree and pass that worktree's src; set PYTHONDONTWRITEBYTECODE=1 to leave it clean.
"""

from __future__ import annotations

import importlib
import inspect
import json
import pkgutil
import sys
import warnings
from pathlib import Path


def _sig(obj):
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return None


def _params(obj):
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    out = []
    for p in sig.parameters.values():
        has = p.default is not inspect.Parameter.empty
        out.append([p.name, p.kind.name, has, repr(p.default)[:80] if has else None])
    return out


def _describe(obj):
    if inspect.isclass(obj):
        members = {}
        merged = {}
        for klass in reversed(obj.__mro__):
            if klass is object or klass.__module__ == "builtins":
                continue
            merged.update(vars(klass))
        for name, member in merged.items():
            if name.startswith("_") and name != "__init__":
                continue
            target = member.__func__ if isinstance(member, (classmethod, staticmethod)) else member
            if isinstance(member, property):
                members[name] = {"kind": "property"}
            elif callable(target):
                members[name] = {"kind": "method", "sig": _sig(target), "params": _params(target)}
            else:
                members[name] = {"kind": "attribute"}
        bases = [b.__name__ for b in obj.__mro__[1:] if b is not object]
        return {
            "kind": "class",
            "sig": _sig(obj),
            "params": _params(obj),
            "bases": bases,
            "members": members,
        }
    if inspect.isfunction(obj) or inspect.isbuiltin(obj):
        return {"kind": "function", "sig": _sig(obj), "params": _params(obj)}
    if inspect.ismodule(obj):
        return {"kind": "module"}
    return {"kind": "value", "type": type(obj).__name__}


def main(src: str, out: str) -> None:
    sys.path.insert(0, src)
    warnings.simplefilter("ignore")
    root = importlib.import_module("reward_lens")
    expected = Path(src).resolve() / "reward_lens"
    if Path(root.__file__).resolve().parent != expected:
        raise SystemExit(f"reward_lens resolved to {root.__file__}, not to {expected}")
    surface: dict = {"version": getattr(root, "__version__", None), "modules": {}}
    names = ["reward_lens"] + [
        m.name
        for m in pkgutil.walk_packages(root.__path__, "reward_lens.")
        if not any(part.startswith("_") for part in m.name.split("."))
    ]
    for modname in sorted(set(names)):
        try:
            mod = importlib.import_module(modname)
        except BaseException as exc:  # noqa: BLE001 - record and continue
            surface["modules"][modname] = {"import_error": f"{type(exc).__name__}: {exc}"[:300]}
            continue
        public = getattr(mod, "__all__", None)
        if public is None:
            public = [
                n
                for n, o in vars(mod).items()
                if not n.startswith("_") and getattr(o, "__module__", None) == modname
            ]
        entry = {}
        for name in public:
            try:
                obj = getattr(mod, name)
            except AttributeError:
                entry[name] = {"kind": "missing_from_module"}
                continue
            except BaseException as exc:  # noqa: BLE001 - record and continue
                entry[name] = {
                    "kind": "access_error",
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                }
                continue
            entry[name] = _describe(obj)
        surface["modules"][modname] = {"has_all": hasattr(mod, "__all__"), "names": entry}
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(surface, fh, indent=1, sort_keys=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
