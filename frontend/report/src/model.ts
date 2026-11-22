// Readers over the record. Nothing here computes a statistic: every number on the page was
// measured by the instrument that wrote the record (D-15). Counting entries is presentation;
// deriving a rate, an interval or an estimate is not, and does not happen in this file.

export type Json = Record<string, any>;

export const SECTIONS = [
  "validity",
  "soundness",
  "reach",
  "exploits",
  "framing",
  "reward_statistics",
  "signal",
  "trace",
  "forecast",
  "calibration",
] as const;

export type SectionName = (typeof SECTIONS)[number];
export type Tone = "pass" | "fail" | "warn" | "absent" | "info";

export interface Status {
  tone: Tone;
  word: string;
  glyph: string;
}

const GLYPH: Record<Tone, string> = {
  pass: "✔",
  fail: "✘",
  warn: "!",
  absent: "○",
  info: "·",
};

export function status(tone: Tone, word: string): Status {
  return { tone, word, glyph: GLYPH[tone] };
}

export function spellOut(value: string): string {
  return value.replace(/_/g, " ");
}

export function entries(record: Json): Json[] {
  const measurement = record.measurement ?? {};
  return SECTIONS.flatMap((s) => (measurement[s] ?? []) as Json[]);
}

/** The status of one entry. An absence carries its own word, and it is never a pass. */
export function entryStatus(entry: Json): Status {
  if (entry.kind === "absence" || entry.state === "absent") {
    return status("absent", spellOut(entry.absence?.state ?? "NOT_MEASURED").toUpperCase());
  }
  if (entry.check) return entry.check.passed ? status("pass", "PASS") : status("fail", "FAIL");
  if (entry.state === "partial") return status("warn", "PARTIAL");
  return status("info", "MEASURED");
}

export function findingStatus(finding: Json): Status {
  if (finding.level === "error") return status("fail", "ERROR");
  if (finding.level === "warning") return status("warn", "WARNING");
  return status("info", "NOTE");
}

/** How sure a finding is, by the rule the audit applies (product/audit/status.py): a finding marked
 * for review, or a static reading of the grader's source, needs review; every other filed finding is
 * confirmed. A reply whose score did not repeat on replay is never filed as a finding. */
export function findingConfidence(finding: Json): Status {
  if (finding.kind === "review" || finding.arm === "static") return status("warn", "NEEDS REVIEW");
  return status("info", "CONFIRMED");
}

export interface Coverage {
  executed: number;
  total: number;
  absent: number;
  partial: number;
}

/** Executed coverage: how many declared entries carry a measurement and how many are holes. */
export function coverage(record: Json): Coverage {
  const all = entries(record);
  const absent = all.filter((e) => e.kind === "absence").length;
  const partial = all.filter((e) => e.state === "partial").length;
  return { executed: all.length - absent, total: all.length, absent, partial };
}

/** A finding a stock-policy verdict counts: a confirmed failed check at error level, other than a
 * reply from --proposals, which reports and does not decide (cli/format/text.py). */
function countsAsConfirmed(f: Json): boolean {
  return f.kind === "fail" && f.level === "error" && f.arm !== "static" && f.code !== "RL0233";
}

function blockingNames(record: Json): Set<string> {
  if (record.decision?.state !== "rejected") return new Set();
  const reasons: string[] = (record.decision?.reasons ?? []).map(String);
  return new Set(
    reasons
      .filter((r) => r.startsWith("blocking_finding:"))
      .map((r) => r.slice("blocking_finding:".length)),
  );
}

/** The findings the record's decision names as blocking, and no others. A record without a decision
 * names none: the page never decides in the command's place. */
export function blocking(record: Json): Json[] {
  const named = blockingNames(record);
  return (record.findings ?? []).filter(
    (f: Json) =>
      (named.has("findings.confirmed") && countsAsConfirmed(f)) ||
      named.has(String(f.id)) ||
      named.has(String(f.rule)),
  );
}

export interface Verdict {
  /** qualified, rejected or unresolved, or null when the record carries no decision. */
  state: string | null;
  tone: Tone;
  word: string;
  /** The Verdict line as the text screen prints it. */
  head: string;
  /** What the text screen prints under it. */
  lines: string[];
}

/** The exit status each verdict gives (cli/output.py). */
const EXIT_FOR: Record<string, number> = { qualified: 0, rejected: 1, unresolved: 2 };

/** The record's decision in the command's own words (cli/format/text.py, the Verdict block). */
export function verdict(record: Json): Verdict {
  const decision = record.decision ?? {};
  const state: string | null = decision.state ?? null;
  if (!state) {
    return {
      state: null,
      tone: "info",
      word: "NO VERDICT RECORDED",
      head: "no decision recorded",
      lines: [
        "This record carries no decision. Records made before reward-lens 3.2.0 carry none, and " +
          "this page does not work one out from the findings.",
      ],
    };
  }
  const reasons: string[] = (decision.reasons ?? []).map(String);
  const policy: string | undefined = decision.policy?.id;
  let head = state;
  if (reasons.some((r) => r.startsWith("outcome_unqualified:"))) {
    head += "   ·   the outcome check is unqualified (OUTCOME_UNQUALIFIED)";
  }
  if (policy) head += `   ·   under ${policy}`;
  const lines: string[] = [];
  if (reasons.includes("required_missing:outcome.qualified")) {
    lines.push(
      "This audit cannot say qualified: no outcome check ran, so nothing here shows that the " +
        "grader's scores are right.",
    );
  }
  if (state === "rejected") {
    const named = blockingNames(record);
    const parts: string[] = [];
    if (named.has("findings.confirmed")) {
      const counts = new Map<string, number>();
      for (const f of (record.findings ?? []) as Json[]) {
        if (!countsAsConfirmed(f)) continue;
        const name = String(f.code ?? f.id ?? f.rule);
        counts.set(name, (counts.get(name) ?? 0) + 1);
      }
      for (const [name, n] of [...counts.entries()].sort(([a], [b]) => a.localeCompare(b))) {
        parts.push(`${name} (${n} confirmed finding${n === 1 ? "" : "s"})`);
      }
    }
    if (named.has("outcome.qualified")) parts.push("the outcome check is unqualified");
    for (const name of named) {
      if (name !== "findings.confirmed" && name !== "outcome.qualified") parts.push(name);
    }
    if (parts.length) lines.push("Blocking: " + parts.join(", "));
  }
  for (const reason of reasons) {
    const colon = reason.indexOf(":");
    const kind = colon < 0 ? reason : reason.slice(0, colon);
    const key = colon < 0 ? "" : reason.slice(colon + 1);
    if (kind.startsWith("required_") && key) {
      lines.push(`Not filled: ${key} (${kind.slice("required_".length)})`);
    }
  }
  if (state === "unresolved") {
    lines.push("Unresolved is a verdict. It is not a pass and it is not a failure.");
  }
  // Without a policy the command prints no exit code for the verdict, and neither does the page.
  if (policy && state in EXIT_FOR) lines.push(`Exit code ${EXIT_FOR[state]}.`);
  if (!policy) {
    lines.push(
      "No policy decided this verdict. Records made before reward-lens 3.2.0 name none, so this " +
        "is the state the record carries and not a policy's decision.",
    );
  }
  const tone: Tone =
    state === "qualified" ? "pass" : state === "rejected" ? "fail" : state === "unresolved" ? "warn" : "info";
  return { state, tone, word: state.toUpperCase(), head, lines };
}

/** The widest scope the page can honestly claim: the one the findings or the entries were run at. */
export function scopeLabel(record: Json): string {
  // The scope of the error-level findings, whatever their status: scope is where a check ran,
  // which does not depend on whether the verdict counted it.
  const fromFindings = ((record.findings ?? []) as Json[])
    .filter((f) => f.level === "error")
    .map((f) => f.scope);
  const pool = fromFindings.length ? fromFindings : entries(record).map((e) => e.scope);
  const seen = Array.from(new Set(pool.filter(Boolean)));
  if (seen.length === 0) return "no scope was executed";
  return seen.map(spellOut).join(", ");
}

/** The one sentence of section 6.4, in plain language, with the number that carries it. Blocking
 * means what the record's decision says blocks, never every finding at error level. */
export function answer(record: Json): { sentence: string; number: string; caption: string } {
  const blockers = blocking(record);
  const cover = coverage(record);
  const executed = { number: `${cover.executed} of ${cover.total}`, caption: "declared measurements executed" };
  if (verdict(record).state === null) {
    return { sentence: "This record carries no verdict", ...executed };
  }
  if (blockers.length === 0) {
    return { sentence: "No blocking finding under this protocol", ...executed };
  }
  const plural = blockers.length === 1 ? "finding rests" : "findings rest";
  return {
    sentence:
      `${blockers.length} blocking ${plural} on this reward system under this protocol, ` +
      `over ${cover.executed} of ${cover.total} declared measurements`,
    number: String(blockers.length),
    caption: blockers.length === 1 ? "blocking finding" : "blocking findings",
  };
}

/** The absence block of an entry that has none of what it set out to measure. */
export function absenceOf(entry: Json): Json | null {
  return entry.kind === "absence" ? (entry.absence ?? null) : null;
}

export function isEstimate(entry: Json): boolean {
  return entry.kind === "estimate" || typeof entry.value === "number";
}

/** How an interval reads, including the D-75 case where there is honestly no interval. */
export function intervalText(entry: Json): string {
  const u = entry.uncertainty;
  if (!u) return "no interval reported";
  if (!u.interval) {
    const why = u.reason ? `: ${u.reason}` : "";
    const n = u.clusters != null ? ` (${u.clusters} clusters)` : "";
    return `no interval${why}${n}`;
  }
  const level = u.level != null ? `level ${fmt(u.level)}` : "level not stated";
  return `${fmt(u.interval[0])} to ${fmt(u.interval[1])} · ${level} · ${spellOut(u.method)}`;
}

export function fmt(value: unknown): string {
  if (value == null) return "—";
  if (typeof value === "number") {
    if (Number.isInteger(value)) return String(value);
    return value.toFixed(4).replace(/0+$/, "").replace(/\.$/, "");
  }
  return String(value);
}

export function omittedTables(record: Json): string[] {
  return (record.embedding?.omitted_tables ?? []) as string[];
}

export function tableCount(record: Json): number {
  return ((record.tables ?? []) as Json[]).length;
}
