"""`python -m reward_lens`: the same command line as the `reward-lens` script, with its exit code."""

from reward_lens.cli.main import main

# The guard matters: the audit's worker processes start by spawn, which imports this module again
# under another name, and they must not run the command a second time.
if __name__ == "__main__":
    raise SystemExit(main())
