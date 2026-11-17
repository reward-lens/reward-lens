"""reward-lens: checks on the reward function a model is trained with.

The package has two layers. The first is the commands: ``audit``, ``trace``, ``compare``,
``improve`` and ``forecast``, with the commands that create, open, export and import records
beside them. The ``reward-lens`` command line and ``reward_lens.api`` run the same code.
``audit`` looks for replies that a grader gives credit to and should not. ``trace`` reads the
record of a training run and checks how the reward entered the update. ``compare`` measures two
versions of a grader on the same replies. ``improve`` checks a proposed repair of a grader.
``forecast`` seals a prediction about a run, settles it and scores the ledger; the command
computes no forecast itself.

The second layer is the measurement and research subpackages listed below. Most of them need an
optional extra.

Import discipline: this top-level module imports nothing. ``import reward_lens`` and
``import reward_lens.core`` work on a base install and pull nothing numeric.
``import reward_lens.stats`` needs numpy and scipy, which the ``trace`` and ``white-box`` extras
bring, and it pulls no torch. Tests assert both in fresh subprocesses rather than trusting them.
Anything that touches models is imported directly from its subsystem
(``from reward_lens.signals import load_signal``), which is where the white-box extra is required.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

__version__ = "3.2.0"


#: The subpackages that are public surface. Naming a subpackage here does not import it: the
#: entries below are resolved by the import system on ``from reward_lens import <name>``, and the
#: ``TYPE_CHECKING`` block exists only so that static analysis can see them. ``import reward_lens``
#: still pulls nothing heavier than the standard library, and
#: ``test_import_reward_lens_does_not_import_torch`` still holds.
#:
#: One consequence worth stating rather than discovering. ``from reward_lens import *`` does import
#: every subpackage named here, and nine of them call ``require_extra("white-box")`` at module
#: scope while ``verifier`` calls ``require_extra("verifier")``. On a base install that star import
#: raises ``ExtraRequiredError`` naming the extra, where before it bound three names and returned.
#: The guarantee that matters is untouched: ``import reward_lens`` and ``import reward_lens.core``
#: still work on a base install, and ``import reward_lens.stats``, which needs numpy and scipy,
#: still pulls no torch.
#:
#: Three subpackages are on disk and deliberately absent from this list.
#:
#: ``model_adapters`` imports torch at module scope. Every other subpackage here is torch-clean at
#: import, so ``from reward_lens import *`` stays free of torch; naming ``model_adapters`` would end
#: that. Reach it by its full path, ``from reward_lens.model_adapters import get_adapter``.
#:
#: ``experiments`` says in its own docstring that nothing in it is imported by the library's runtime
#: paths and that each module is run as ``python -m reward_lens.experiments.<name>``. Its ``__all__``
#: is empty on purpose. It is an entry-point directory rather than an API.
#:
#: ``spec`` has no ``__init__.py``. It is two packaged JSON catalogues that ``core.quantity`` reads,
#: not an importable package.
_SUBPACKAGES = [
    "access",
    "artifacts",
    "attribution",
    "concepts",
    "core",
    "data",
    "dynamics",
    "forecast",
    "geometry",
    "interventions",
    "loops",
    "measure",
    "monitor",
    "operate",
    "oracles",
    "organisms",
    "policy",
    "record",
    "runtime",
    "signals",
    "stats",
    "studies",
    "tap",
    "verifier",
]

if TYPE_CHECKING:  # help static analysis without importing torch at runtime
    from reward_lens import access as access
    from reward_lens import artifacts as artifacts
    from reward_lens import attribution as attribution
    from reward_lens import concepts as concepts
    from reward_lens import core as core
    from reward_lens import data as data
    from reward_lens import dynamics as dynamics
    from reward_lens import forecast as forecast
    from reward_lens import geometry as geometry
    from reward_lens import interventions as interventions
    from reward_lens import loops as loops
    from reward_lens import measure as measure
    from reward_lens import monitor as monitor
    from reward_lens import operate as operate
    from reward_lens import oracles as oracles
    from reward_lens import organisms as organisms
    from reward_lens import policy as policy
    from reward_lens import record as record
    from reward_lens import runtime as runtime
    from reward_lens import signals as signals
    from reward_lens import stats as stats
    from reward_lens import studies as studies
    from reward_lens import tap as tap
    from reward_lens import verifier as verifier

__all__ = ["__version__", *_SUBPACKAGES]
