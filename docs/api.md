# The Python API

`reward_lens.api` is the whole product. The terminal, the MCP server, the CI action and the
workbench are thin over this module: they parse, map, call and format, and none of them computes
anything (D-67). A notebook cell and a shell pipeline get the same record, and a gate proves it by
running the demo both ways and diffing the records outside the volatile fields.

```python
from pathlib import Path
from reward_lens.api import AuditRequest, audit

record = audit(AuditRequest(path=Path("./demo")))
print(len(record.holes), "things this build could not measure")
```

## The verbs

| Function | Request | Result |
|---|---|---|
| `audit(request)` | `AuditRequest` | `Assay` |
| `trace(request)` | `TraceRequest` | `Assay` |
| `compare(request)` | `CompareRequest` | `Assay` |
| `forecast_issue(request)` | `ForecastIssueRequest` | `Assay` |
| `forecast_resolve(request)` | `ForecastResolveRequest` | `Assay` |
| `forecast_ledger(request)` | `ForecastLedgerRequest` | `Assay` |
| `improve(request)` | `ImproveRequest` | `Assay` |
| `open_record(path)` | a path | `Assay` |
| `export(request)` | `ExportRequest` | a written file |
| `doctor(request=None, *, project=None)` | `DoctorRequest` | `Capabilities` |
| `explain(code)` | an RL code | `ErrorExplanation` |
| `describe()` | nothing | versioned command-tree mapping |
| `dry_run(request)` | `AuditRequest` | `Plan` |
| `last_reuse()` | nothing | `Reused` or `None` |

`last_reuse()` is the one function that takes no request. An audit of a subject the store has
already measured, with nothing it depends on changed, does not measure it again: it hands back the
record that is on disk, byte for byte. That record therefore says nothing about the run that
fetched it, and it should not. The run says it here instead: which record answered, the subject
version the store and the project agree on, the file it was read from, whether the report or the
manifest had to be composed again, and a sentence to print. The answer is `None` when the last
audit measured, and `None` in a build with no audit engine, where nothing can be reused because
nothing can be measured. `Reused` is the audit engine's own type, read through the same lazy seam
as every verb; the same fields travel out in the result envelope's `execution.reused`, so it is
not a type this surface keeps to itself.

`dry_run` returns a `Plan`, which carries `estimate_s` beside `estimate_usd`: the seconds the run
is expected to take, before it runs. Zero is what a plan carries when nothing estimated it.

Every result other than `Reused` is a contract type from `reward_lens.contracts`. There is no result type that exists
for one surface only, and there is no option the CLI exposes as a flag that is not a field on a
request here: the run directory, the budget cap, offline, the sandbox tier, the seed and the rest
are fields rather than flags.

Section 8.0 names `ImproveResult` as the result of `improve`. No such contract type exists, and a
result type on one surface only is forbidden, so `improve` returns the record.

## Engine availability

The current build connects audit, trace, compare, all three forecast operations, improve and
export through the SDK dispatch table. A result still names each measurement it could not make
from the supplied inputs. A missing engine, if a distribution omits one, produces an assay with
absences and a holes index rather than invented measurements. `export` opens the requested record
before rendering, so a missing record raises `RL0621`.

`doctor` returns `Capabilities`: the list of `Capability` values, a captured local adapter
`compatibility_matrix`, the sandbox probe result and installation details. Matrix rows report
local fixture conformance and keep live-provider status explicit. The capability list still
supports iteration and indexing. `sandbox` is a `reward_lens.execution.SandboxProbe` or `None`,
checked when one is supplied rather than imported when the module loads.

## Errors

Every failure is a `RewardLensError` carrying the `RL` code the CLI prints, a remediation, and the
exit code of the D-22 table.

| Code | Raised by | Exit |
|---|---|---|
| `RL0003` | any request, on a field whose value it cannot use | 4 |
| `RL0002` | any request, on an identifier it cannot use | 4 |
| `RL0621` | `open_record` on a path that holds no record | 4 |
| `RL0604` | `open_record` on a record that does not validate | 4 |

A request that refuses a value refuses it as one of those two codes and never as a
`pydantic.ValidationError`: the models validate through one path, which names the field and says
what is wrong with the value it was given. `RL0002` is for the fields that carry an identifier
(`run`, `resume`, `baseline`, `candidate`, `forecast_id`) and `RL0003` for every other field,
including a field the request does not have. A caller therefore catches one family, which is why
the CLI needs no error logic of its own. The one pydantic error left is an assignment to a request
already built: a request is frozen, and a write to one is a mistake in the calling code rather than
an input.

`RL0604` carries the schema path that caught the record and the original bytes, unaltered, on
`error.context["original_bytes"]`. A record this build cannot interpret is handed back as it
arrived rather than rewritten (D-64).

`doctor` never raises for a missing capability. Reporting that a capability is unavailable is what
it is for, and it exits 0 whenever it produced its report.

## Stability

The SDK carries the schema's stability contract (D-64). Within a major version, functions, request
fields and result fields are added; nothing is removed and nothing is renamed. A name that has to
change keeps working for one major behind a deprecation shim. An option added to the CLI is added
here first, because the CLI has no way to reach anything this module does not expose.

Two things are not part of the contract and may change in a patch release: the private modules
(`reward_lens.api._dispatch`, `reward_lens.api._record`), and which engines a given build holds,
which `doctor` reports and the record's holes record.

## Requests

Requests are pydantic models, strict, closed and frozen. A misspelt field is refused rather than
ignored; a float is never money (`max_budget_usd` is a string such as `"5.00"`); a field typed
`Path` also accepts the string a terminal or a JSON payload hands it, and nothing else is coerced.

```python
AuditRequest(
    path,                      # the project or the grader
    tasks=None, responses=None, outcome=None,
    seeker="off",              # off | api | local | agent
    max_budget_usd=None,       # "5.00"
    offline=True,
    sandbox="auto", require_tier=None,
    dry_run=False,
    seed=20260911,
    run_dir=None, name=None, resume=None,
    only=(),                   # panel names
    policy=None,
    non_interactive=False,
)
```

## Imports

Importing `reward_lens.api` loads the contracts and the standard library. It loads nothing
numeric, no HTTP client, and no engine: the seam between the verbs and the engines under them is a
pointer table resolved on demand, so a build that holds an engine bears its cost and a build that
does not bears none. A test asserts this in a fresh interpreter.


## Controlled-intervention runtime

The executed CPU routes for compare rungs four and five require TRL 1.10.0.
Their replay and restoration contracts bind that exact trainer implementation.
Install `reward-lens[train]` and `trl==1.10.0` together in an isolated environment
to run them. A different installed trainer is an `RL0702` capability refusal.
The tap's separate CPU conformance fixture uses TRL 1.13.0. These small random
weight tests establish adapter conformance; they do not establish a behavioural
training result or qualification for every trainer version allowed by an extra.
