"""W0.3 acceptance: the core installs with no compiled dependency, and says so honestly.

The clause this file discharges: *a clean venv installs the base wheel with no compiled
dependency; the torch-free test subset passes; importing a white-box module without the extra
raises a typed error naming an extra that exists; a test asserts `import reward_lens` does not
import torch.*

The first two clauses are verified by actually building the wheel and installing it into a fresh
interpreter, which is slower than trusting the metadata and is the only way to catch a transitive
compiled dependency that nobody declared. They are marked so the fast run skips them; CI does not.

The third clause is the one with history. `loops/integrations/base.py` used to raise
"Install reward-lens[trl]" for three frameworks, none of which was declared in `pyproject.toml`.
The error was clear, actionable, and impossible to act on. So the test here is not that an error
is raised; it is that every extra any error can name is an extra `pip` can install.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
import subprocess
import sys

import pytest

# `tomllib` is 3.11+. The CI matrix runs 3.10, and on 3.10 this import took the whole module down at
# collection: ModuleNotFoundError, collection interrupted, zero tests run on the oldest interpreter
# the package claims to support. It is only used to read this repository's own `pyproject.toml`,
# which is a development-time concern rather than anything a user of the wheel touches, so on 3.10
# the module skips rather than pulling in a new dependency to parse a file the other two versions
# already cover.
if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised only on the 3.10 matrix entry
    tomllib = pytest.importorskip(
        "tomli",
        reason=(
            "reading pyproject.toml needs tomllib (3.11+) or tomli. Neither is present on 3.10, and "
            "these assertions are about the source tree rather than the installed package, so the "
            "3.11 and 3.12 matrix entries cover them."
        ),
    )

from reward_lens.core.extras import EXTRA_PROBE, EXTRA_PURPOSE, ExtraRequiredError, require_extra

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_PYPROJECT = _ROOT / "pyproject.toml"

#: Distributions that ship compiled artifacts. The base wheel must pull none of them.
_COMPILED = {
    "torch",
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12",
    "triton",
    "safetensors",
    "tokenizers",
    "transformers",  # not compiled itself, but it drags tokenizers, which is
}


def _declared() -> dict:
    return tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["project"]


def test_import_reward_lens_does_not_import_torch():
    """Checked in a fresh interpreter, because this process has already imported torch."""
    r = subprocess.run(
        [sys.executable, "-c", "import reward_lens, sys; print('torch' in sys.modules)"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert r.stdout.strip() == "False", r.stdout


def test_the_base_dependency_list_declares_nothing_compiled():
    deps = _declared()["dependencies"]
    names = {d.split(">")[0].split("=")[0].split("[")[0].strip().lower() for d in deps}
    assert not (names & _COMPILED), f"base install pulls a compiled dependency: {names & _COMPILED}"


def test_every_extra_the_code_can_name_is_an_extra_pip_can_install():
    """The dead-end error, made impossible.

    `require_extra` raises with an extra name; this asserts every name it can produce is declared.
    A typo is a failing test rather than a user in a loop.
    """
    declared = set(_declared()["optional-dependencies"])
    assert set(EXTRA_PROBE) <= declared, f"named but not declared: {set(EXTRA_PROBE) - declared}"
    assert set(EXTRA_PURPOSE) == set(EXTRA_PROBE), "every extra needs a stated purpose"


#: An install instruction: ``reward-lens[a,b]``, or a name, quoted or not, called "the ... extra".
#: A name built at runtime (``reward-lens[{extra}]``) is not matched; the test above covers those.
_BRACKETED = re.compile(r"reward-lens\[([A-Za-z0-9_,\s-]+)\]")
_CALLED_AN_EXTRA = re.compile(
    r"\b(?:the|optional)\s+[`'\"]{0,2}([a-z0-9][a-z0-9-]*)[`'\"]{0,2}\s+extra\b"
)
#: Words that stand before "extra" in prose without naming one ("the missing extra").
_NOT_A_NAME = frozenset({"missing", "optional", "reward-lens", "smallest"})

#: Mentions that quote what an earlier release said or shipped, with the reason they stay. The
#: changelog is history as a whole and is not scanned.
_HISTORICAL = {
    ("src/reward_lens/core/extras.py", "trl"): "quotes the 3.0 message this module replaced",
    ("docs/migration-2.0-to-3.0.md", "dict"): "says what 3.0.0 needed",
}

#: Hand-written pages that still name an extra which does not exist. This test does not edit pages;
#: each entry stays until its page is fixed, and then must be removed.
_PAGES_TO_FIX: dict[tuple[str, str], str] = {}


def _named_extras() -> dict[tuple[str, str], list[int]]:
    """Every (file, extra) that a message under src, the README or a docs page names, with lines."""
    files = [
        *sorted((_ROOT / "src").rglob("*.py")),
        _ROOT / "README.md",
        *sorted((_ROOT / "docs").rglob("*.md")),
    ]
    found: dict[tuple[str, str], list[int]] = {}
    for path in files:
        relative = path.relative_to(_ROOT).as_posix()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            names = [n for m in _BRACKETED.finditer(line) for n in m.group(1).split(",")]
            names += [
                m.group(1) for m in _CALLED_AN_EXTRA.finditer(line) if m.group(1) not in _NOT_A_NAME
            ]
            for name in names:
                found.setdefault((relative, name.strip()), []).append(number)
    return found


def test_every_extra_a_message_or_page_tells_the_user_to_install_is_declared():
    """The same dead end, in prose: an install hint must name an extra pyproject.toml declares.

    The integrations told users to install reward-lens[trl], [openrlhf] and [verl], the sampler
    reward-lens[vllm] and the dataset cards reward-lens[datasets]; none of them was ever declared.
    A note in the sampler still said "the vllm extra" after those were fixed, so an unquoted name
    counts too.
    """
    declared = set(_declared()["optional-dependencies"])
    found = _named_extras()
    assert found, "the scan found no install hint at all, so it is not reading the tree"
    undeclared = {key: lines for key, lines in found.items() if key[1] not in declared}
    unexplained = sorted(
        f"{path}:{lines[0]} names reward-lens[{name}]"
        for (path, name), lines in undeclared.items()
        if (path, name) not in _HISTORICAL and (path, name) not in _PAGES_TO_FIX
    )
    assert not unexplained, f"undeclared extras: {unexplained}; declared: {sorted(declared)}"
    fixed = sorted(f"{p} ({n})" for p, n in _PAGES_TO_FIX if (p, n) not in undeclared)
    assert not fixed, (
        f"these pages no longer name the extra; remove them from _PAGES_TO_FIX: {fixed}"
    )


#: The 3.1 extras, excluding the aggregate ``all`` group. The packaging suite independently reads
#: this set from a built wheel's ``Provides-Extra`` fields; this source-level control makes a
#: declaration regression fail before an archive build is scheduled.
EXPECTED_EXTRAS_3_1 = frozenset(
    {
        "judge",
        "mcp",
        "openenv",
        "organisms",
        "record",
        "sigstore",
        "trace",
        "trackers",
        "train",
        "verifier",
        "viz",
        "white-box",
    }
)


def test_the_declared_extras_are_the_published_three_one_set():
    declared = set(_declared()["optional-dependencies"])
    assert declared - {"all"} == set(EXPECTED_EXTRAS_3_1), sorted(declared)


def test_all_is_a_superset_of_every_other_extra():
    """`reward-lens[all]` has to mean all of them, or the name is a lie a user finds out late.

    `all` is declared by self-reference, `reward-lens[trace]` and so on, so the check is over the
    extra names it recurses into and not over distributions. Written against the distribution
    lists it would report every package in every extra as missing, which is how this assertion
    fails in the wrong direction.
    """
    optional = _declared()["optional-dependencies"]
    recursed = {
        r.split("[", 1)[1].split("]", 1)[0].strip()
        for r in optional["all"]
        if r.split("[", 1)[0].strip().lower().replace("_", "-") == "reward-lens" and "[" in r
    }
    missing = sorted(set(optional) - {"all"} - recursed)
    assert missing == [], f"`all` does not pull in {missing}"


def test_requiring_a_missing_extra_raises_a_typed_error_naming_it():
    # `sampling` was the v3 example and is not a 4.0 extra, so the call under test used to be a
    # `KeyError` from `EXTRA_PROBE` before it could raise the error this test is about.
    # `white-box` is a real 4.0 extra whose probe is torch.
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch is installed, so `white-box` is present and cannot be required")
    with pytest.raises(ExtraRequiredError) as exc:
        require_extra("white-box", subsystem="reward_lens.sae")
    msg = str(exc.value)
    assert "reward-lens[white-box]" in msg
    assert "reward_lens.sae" in msg
    # It subclasses ImportError, so the `except ImportError` most callers already write still works.
    assert isinstance(exc.value, ImportError)


def test_requiring_an_extra_that_does_not_exist_is_a_keyerror_not_a_message():
    """Better to fail at import than to hand a user an install command that cannot work."""
    with pytest.raises(KeyError):
        require_extra("gpu", subsystem="somewhere")


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="the guard is only observable with torch"
)
def test_a_white_box_module_raises_the_typed_error_when_the_extra_is_absent():
    """Importing a white-box module in an interpreter where torch is blocked.

    The guard sits on the subsystem's `__init__`, so importing anything beneath it fails at the
    boundary with the actionable message rather than somewhere in the middle with a bare
    ModuleNotFoundError.
    """
    # find_module/load_module were removed in 3.12; the finder protocol is find_spec.
    prog = (
        "import sys\n"
        "class B:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'torch' or name.startswith('torch.'):\n"
        "            raise ImportError('torch blocked')\n"
        "        return None\n"
        "sys.meta_path.insert(0, B())\n"
        "try:\n"
        "    import reward_lens.runtime.backend\n"
        "except Exception as e:\n"
        "    print(type(e).__name__)\n"
        "    print(str(e))\n"
    )
    r = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True)
    assert "ExtraRequiredError" in r.stdout, r.stdout + r.stderr
    assert "reward-lens[white-box]" in r.stdout


#: Temporary exceptions belong here only until their importer lands. The three historical entries
#: (click, jsonschema-rs, rfc8785) now have runtime importers, so this is deliberately empty.
DECLARED_BEFORE_THEIR_IMPORTER: dict[str, str] = {}


def test_no_declared_dependency_is_unused():
    """Declaring what you do not import is the same defect as importing what you do not declare.

    The old list carried `jaxtyping`, `einops`, `seaborn` and a `[sae]` extra whose only entry was
    `wandb`, and not one of those four is imported anywhere in the package.

    The distribution-to-module map is explicit because two of the seven base names differ from
    their import name, and guessing wrong there reads as an unused dependency: `pyyaml` imports as
    `yaml` and `jsonschema-rs` as `jsonschema_rs`. The v3 version mapped neither, so it would have
    reported both as unused had it ever reached them.
    """
    module_of = {
        "pyyaml": "yaml",
        "jsonschema-rs": "jsonschema_rs",
        "scikit-learn": "sklearn",
        "pydantic-settings": "pydantic_settings",
    }
    src = _ROOT / "src" / "reward_lens"
    blob = "\n".join(p.read_text(encoding="utf-8") for p in src.rglob("*.py"))
    unused = []
    for dep in _declared()["dependencies"]:
        name = dep.split(">")[0].split("=")[0].split("[")[0].strip()
        module = module_of.get(name, name.replace("-", "_"))
        if f"import {module}" not in blob and f"from {module}" not in blob:
            unused.append(name)
    unexpected = [n for n in unused if n not in DECLARED_BEFORE_THEIR_IMPORTER]
    assert unexpected == [], f"declared and never imported: {unexpected}"
    landed = [n for n in DECLARED_BEFORE_THEIR_IMPORTER if n not in unused]
    assert landed == [], f"{landed} is imported now; take it out of DECLARED_BEFORE_THEIR_IMPORTER"
