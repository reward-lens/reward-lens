# Artifacts and operate

**Can a report say more than the evidence store can back?** No, and that is the whole point of `reward_lens.artifacts`: cards, atlases, and safety cases are views over the store, not fresh computations, so a claim on a card exists only if a piece of evidence in the store supports it. `reward_lens.operate` is the command-line surface that drives them; the supported MCP surface lives in `reward_lens.integrations.mcp`.

## Cards and the atlas

`build_card` assembles a single model's card by reading the store, never by recomputing a number. `Atlas` is the population-scale view: a standard summary, a leaderboard, and a sweep that plans on CPU and gates its own execution behind hardware.

::: reward_lens.artifacts.card.build_card
    options:
      heading_level: 3

::: reward_lens.artifacts.atlas.Atlas
    options:
      heading_level: 3

## The claims checker

`check_text` and `check_files` scan a manuscript for claim tags of the form `[[claim value=… ev=… field=… tol=…]]` and verify each one against the store, failing when the evidence is absent, the field is missing, or the stored value is further from the claimed one than the tolerance allows. On the command line this is what makes `reward-lens-commons claims` exit 1 on an unbacked number. See [cards and claims](../how-to/cards-and-claims.md).

::: reward_lens.artifacts.claims.check_text
    options:
      heading_level: 3

::: reward_lens.artifacts.claims.check_files
    options:
      heading_level: 3

## The safety case

`assemble_safety_case` is the strictest artifact: it refuses to assemble unless every component it rests on is both calibrated and registered, raising `SafetyCaseRefusal` rather than producing a case the [trust ladder](../discipline/trust-ladder.md) cannot support.

::: reward_lens.artifacts.safety_case.assemble_safety_case
    options:
      heading_level: 3

## The command line and MCP

The claims checker runs from the command line as `reward-lens-commons claims`, a maintainer command
kept apart from the user command line. Cards, the atlas and the safety case are Python only. The
former in-process MCP API was removed with the 3.1 migration: run `reward-lens mcp` for the
supported isolated MCP 2 server, or use `reward_lens.integrations.mcp` from Python. Every
`reward-lens` command and option is listed on [the command line](../cli.md) page.
