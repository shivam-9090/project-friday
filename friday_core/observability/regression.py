"""Regression detection — which commit broke it.

P0.6.2 of plan.exucation.md, implementing `friday-black-boc.md` §8.

Turns "something broke recently" into "commit D introduced it, and of the
files it touched, this one is on the failing path". Every span already carries
`git_commit`, so grouping turns by commit gives a success rate per build, and
the boundary between the last good rate and the first bad one is the suspect.

**The honest caveat, stated up front.** This needs enough turns per commit for
the rate to mean anything. On a solo project with a handful of turns per build
the signal is thin, so everything here reports its own sample size and refuses
to name a culprit below a threshold. `friday-black-boc.md` presents this as
automatic bisection over production traffic; at this project's volume it is
closer to "compare before and after a change", which is still useful and much
less magical. Saying "not enough data" is a supported answer, not a failure —
a confident verdict from four turns would be exactly the kind of plausible
wrongness this whole phase exists to prevent.

**Correlation is a hint, not a verdict.** Files changed in the suspect commit
are ranked by whether they appear on the failing path — the module and
component recorded on the failing spans. A file that matches is worth reading
first. It is not proof, and the report says so.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from friday_core.observability.analyzer import analyze
from friday_core.observability.errors import FridayError
from friday_core.observability.spans import Span

# Below this many turns, a per-commit success rate is noise. Chosen to be
# honest rather than encouraging: it is better to report "not enough data"
# than to name an innocent commit.
MIN_TURNS_PER_COMMIT = 5

# A drop of at least this much counts as a regression rather than variance.
MIN_RATE_DROP = 0.25


@dataclass
class CommitStats:
    commit: str
    total: int = 0
    failed: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0
    failures: dict[str, int] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        return 1.0 if self.total == 0 else (self.total - self.failed) / self.total

    @property
    def enough_data(self) -> bool:
        return self.total >= MIN_TURNS_PER_COMMIT

    @property
    def top_failure(self) -> str | None:
        if not self.failures:
            return None
        return max(self.failures.items(), key=lambda kv: kv[1])[0]


@dataclass
class RegressionReport:
    detected: bool
    reason: str = ""
    last_good: CommitStats | None = None
    first_bad: CommitStats | None = None
    changed_files: list[str] = field(default_factory=list)
    correlated_files: list[str] = field(default_factory=list)
    failure_code: str | None = None

    def summary(self) -> str:
        if not self.detected:
            return f"No regression detected — {self.reason}"
        good, bad = self.last_good, self.first_bad
        lines = [
            f"Regression began between {good.commit[:8]} and {bad.commit[:8]}.",
            f"  success rate  {good.success_rate:.0%} ({good.total} turns)"
            f"  ->  {bad.success_rate:.0%} ({bad.total} turns)",
        ]
        if self.failure_code:
            lines.append(f"  dominant failure  {self.failure_code}")
        if self.correlated_files:
            lines.append("  changed files on the failing path:")
            lines.extend(f"    {f}" for f in self.correlated_files)
            others = [f for f in self.changed_files if f not in self.correlated_files]
            if others:
                lines.append("  also changed:")
                lines.extend(f"    {f}" for f in others[:8])
        elif self.changed_files:
            lines.append("  changed files (none obviously on the failing path):")
            lines.extend(f"    {f}" for f in self.changed_files[:8])
        return "\n".join(lines)


def commit_stats(spans: list[Span]) -> dict[str, CommitStats]:
    """Success rate per commit, from recorded turns.

    A turn belongs to the commit its `voice.turn` span was produced by; the
    stage spans inherit it, so counting them would multiply every turn by its
    number of stages.
    """
    by_trace: dict[str, list[Span]] = {}
    for span in spans:
        by_trace.setdefault(span.trace_id, []).append(span)

    stats: dict[str, CommitStats] = {}
    for trace_id, trace_spans in by_trace.items():
        turn = next((s for s in trace_spans if s.name == "voice.turn"), None)
        if turn is None:
            continue
        commit = str(turn.to_dict().get("git_commit") or "unknown")
        entry = stats.setdefault(commit, CommitStats(commit=commit))
        entry.total += 1
        entry.first_seen = (min(entry.first_seen, turn.ended_at)
                            if entry.first_seen else turn.ended_at)
        entry.last_seen = max(entry.last_seen, turn.ended_at)

        diagnosis = analyze(trace_id, spans=trace_spans, incidents=[])
        # A turn the user never addressed is not a failure of the build.
        outcome = str(turn.attributes.get("outcome", ""))
        if outcome in ("ignored", "no_audio", "dropped_no_wake_word"):
            continue
        if diagnosis.failed and diagnosis.primary_failure is not None:
            entry.failed += 1
            code = diagnosis.primary_failure.code
            entry.failures[code] = entry.failures.get(code, 0) + 1
    return stats


def _git(args: list[str], repo: Path | None = None) -> str:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=10,
            cwd=str(repo) if repo else None,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def changed_files(good_commit: str, bad_commit: str,
                  repo: Path | None = None) -> list[str]:
    """Files touched between two commits, tests excluded.

    Tests are dropped because they are changed constantly and are almost never
    the thing that broke production behaviour — leaving them in buries the one
    file worth reading under noise.
    """
    out = _git(["diff", "--name-only", f"{good_commit}", f"{bad_commit}"], repo)
    files = [line.strip() for line in out.splitlines() if line.strip()]
    return [f for f in files if not f.startswith("tests/")]


def correlate(files: list[str], failing_spans: list[Span]) -> list[str]:
    """Rank changed files by whether they sit on the failing path.

    A hint, deliberately: it matches the module and component recorded on the
    failing spans against the changed paths. It says "read this one first",
    not "this is the bug".
    """
    if not files or not failing_spans:
        return []

    tokens: set[str] = set()
    for span in failing_spans:
        payload = span.to_dict()
        for value in (payload.get("module"), payload.get("component"),
                      span.error.component if span.error else ""):
            for part in str(value or "").replace("/", ".").split("."):
                part = part.strip().lower()
                if part and part not in ("py", "friday", "backend", "friday_core"):
                    tokens.add(part)

    hits = []
    for path in files:
        stem = Path(path).stem.lower()
        parts = {p.lower() for p in Path(path).parts}
        if stem in tokens or tokens & parts:
            hits.append(path)
    return hits


def detect(spans: list[Span], repo: Path | None = None,
           order: list[str] | None = None) -> RegressionReport:
    """Find the commit where the success rate fell.

    `order` lets a caller supply commit ordering explicitly (oldest first);
    otherwise commits are ordered by when their turns were first seen, which
    is what recorded traces actually tell us.
    """
    stats = commit_stats(spans)
    usable = {c: s for c, s in stats.items() if s.enough_data}

    if len(usable) < 2:
        have = ", ".join(f"{c[:8]}={s.total}" for c, s in sorted(stats.items()))
        return RegressionReport(
            detected=False,
            reason=(f"need {MIN_TURNS_PER_COMMIT}+ turns on at least two commits "
                    f"to compare (have: {have or 'no turns'})"))

    if order:
        sequence = [c for c in order if c in usable]
    else:
        sequence = sorted(usable, key=lambda c: usable[c].first_seen)

    for previous, current in zip(sequence, sequence[1:]):
        good, bad = usable[previous], usable[current]
        if good.success_rate - bad.success_rate < MIN_RATE_DROP:
            continue

        failing = [s for s in spans
                   if s.to_dict().get("git_commit") == bad.commit
                   and s.error is not None]
        files = changed_files(good.commit, bad.commit, repo)
        return RegressionReport(
            detected=True,
            last_good=good,
            first_bad=bad,
            changed_files=files,
            correlated_files=correlate(files, failing),
            failure_code=bad.top_failure,
        )

    best = max(usable.values(), key=lambda s: s.total)
    return RegressionReport(
        detected=False,
        reason=(f"no drop of {MIN_RATE_DROP:.0%} or more between commits "
                f"(lowest rate {min(s.success_rate for s in usable.values()):.0%}, "
                f"most sampled {best.commit[:8]} with {best.total} turns)"))
