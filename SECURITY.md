# Security

## Reporting a vulnerability

Report it privately through GitHub: open the repository's Security tab and choose "Report a vulnerability". Please do not open a public issue for it.

reward-lens has one maintainer. Reports are read as they arrive, and you will get a reply as soon as one can be given.

A report is easiest to act on with the output of `reward-lens --version`, your OS and Python version, the tiers `reward-lens doctor` prints, and the smallest grader or command that shows the problem.

## What counts

reward-lens runs grader code it did not write, so containment is the part most worth attacking:

- grader code that reaches the network, or escapes its sandbox, at a tier documented to deny that (L2 and L3 on Linux, M1 on macOS);
- a record or bundle that still verifies after its contents were changed;
- a way to make the local workbench or the agent server act for someone other than the person who started it.

Documented limits are not vulnerabilities, though corrections to them are welcome. The tiers that do not deny the network are refused for grader code by design. `reward-lens init --detect` imports your reward file outside the sandbox. Records and bundles can hold absolute paths of the machine that made them. No tier contains a grader on Windows, where reward-lens refuses to run one. The [known-limits page](https://github.com/reward-lens/reward-lens/blob/main/docs/content/caveats.md) lists the rest.

## Supported versions

Fixes go into the newest 3.2.x release.
