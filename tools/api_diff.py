"""Compare two tools/api_dump.py outputs and write what a caller of the old surface would break on.

Usage: python tools/api_diff.py <old.json> <new.json> <label> <out.json>

Breaking: a public module gone or no longer importable, a public name gone (noted when the same name
is still public elsewhere), a name that no longer reads, a kind change, a class member gone or
changed in kind, a lost base class, a parameter removed or renamed, a new required parameter, a
positional parameter moved or made keyword-only, a default removed. Behaviour: a default value
changed, a module-level value changed type, a module gaining or losing __all__. Additions are
counted, not listed.

Both dumps must come from the same environment. A module the old dump could not import is skipped,
and inherited members follow the installed version of the base class's library, so a dump made
elsewhere shows breaks that are not in the code.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict

POSITIONAL = {"POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD"}
VARIADIC = ("VAR_POSITIONAL", "VAR_KEYWORD")
UNREADABLE = ("access_error", "missing_from_module")


def _norm(text):
    return re.sub(r" at 0x[0-9a-f]+", "", text or "")


def params_break(old, new):
    if old is None or new is None:
        return [], []
    o = {p[0]: p for p in old}
    n = {p[0]: p for p in new}
    breaks, behaviour = [], []
    if any(p[1] == "VAR_KEYWORD" for p in new):
        removed = []
    else:
        removed = [k for k, p in o.items() if p[1] not in VARIADIC and k not in n]
    if removed:
        breaks.append("parameters removed or renamed: " + ", ".join(removed))
    required_new = [k for k, p in n.items() if k not in o and not p[2] and p[1] not in VARIADIC]
    if required_new:
        breaks.append("new required parameters: " + ", ".join(required_new))
    opos = [p[0] for p in old if p[1] in POSITIONAL]
    npos = [p[0] for p in new if p[1] in POSITIONAL]
    if npos[: len(opos)] != opos and not removed:
        breaks.append(f"positional order {opos} -> {npos}")
    for k, p in o.items():
        if k in n:
            q = n[k]
            if p[2] and not q[2]:
                breaks.append(f"{k} lost its default")
            elif p[2] and q[2] and len(p) > 3 and len(q) > 3 and _norm(p[3]) != _norm(q[3]):
                behaviour.append(f"{k} default {p[3]} -> {q[3]}")
            if p[1] in POSITIONAL and q[1] == "KEYWORD_ONLY":
                breaks.append(f"{k} became keyword-only")
    return breaks, behaviour


def _compare_class(where, e, ne, report):
    lost = [b for b in e.get("bases", []) if b not in ne.get("bases", [])]
    if lost:
        report["bases_lost"].append([where, lost])
    for mem, me in sorted(e.get("members", {}).items()):
        nme = ne.get("members", {}).get(mem)
        if nme is None:
            if mem != "__init__":
                report["member_removed"].append(f"{where}.{mem}")
            continue
        if me.get("kind") != nme.get("kind"):
            report["member_kind_changed"].append(
                [f"{where}.{mem}", me.get("kind"), nme.get("kind")]
            )
            continue
        b, beh = params_break(me.get("params"), nme.get("params"))
        if b:
            report["signature_breaks"].append([f"{where}.{mem}", b])
        if beh:
            report["default_changes"].append([f"{where}.{mem}", beh])


def main(old_path, new_path, label, out_path):
    with open(old_path, encoding="utf-8") as fh:
        old = json.load(fh)["modules"]
    with open(new_path, encoding="utf-8") as fh:
        new = json.load(fh)["modules"]
    public_where = defaultdict(set)
    for m, v in new.items():
        for name in v.get("names", {}):
            public_where[name].add(m)
    report = {
        "label": label,
        "modules_removed": [],
        "modules_broken": [],
        "names_removed": [],
        "names_unreadable": [],
        "kind_changed": [],
        "signature_breaks": [],
        "member_removed": [],
        "member_kind_changed": [],
        "bases_lost": [],
        "default_changes": [],
        "value_type_changed": [],
        "all_changed": [],
        "skipped_old_import_errors": [],
        "added": {"modules": 0, "names": 0},
    }
    for m, v in sorted(old.items()):
        if "import_error" in v:
            report["skipped_old_import_errors"].append([m, v["import_error"]])
            continue
        if m not in new:
            report["modules_removed"].append(m)
            continue
        nv = new[m]
        if "import_error" in nv:
            report["modules_broken"].append([m, nv["import_error"]])
            continue
        if v.get("has_all") != nv.get("has_all"):
            report["all_changed"].append([m, v.get("has_all"), nv.get("has_all")])
        for name, e in sorted(v["names"].items()):
            ne = nv["names"].get(name)
            where = f"{m}.{name}"
            if ne is None:
                elsewhere = sorted(public_where.get(name, set()))
                report["names_removed"].append([where, elsewhere[:3]])
                continue
            if ne.get("kind") in UNREADABLE and e.get("kind") not in UNREADABLE:
                report["names_unreadable"].append([where, ne])
                continue
            if e.get("kind") != ne.get("kind"):
                report["kind_changed"].append([where, e.get("kind"), ne.get("kind")])
                continue
            if e.get("kind") == "value" and e.get("type") != ne.get("type"):
                report["value_type_changed"].append([where, e.get("type"), ne.get("type")])
            b, beh = params_break(e.get("params"), ne.get("params"))
            if b:
                report["signature_breaks"].append([where, b])
            if beh:
                report["default_changes"].append([where, beh])
            if e.get("kind") == "class":
                _compare_class(where, e, ne, report)
    for m, v in new.items():
        if m not in old:
            report["added"]["modules"] += 1
        old_names = old.get(m, {}).get("names", {})
        report["added"]["names"] += sum(1 for n in v.get("names", {}) if n not in old_names)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    counts = {k: len(v) for k, v in report.items() if isinstance(v, list)}
    print(label, counts, "added", report["added"])


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    main(*sys.argv[1:5])
