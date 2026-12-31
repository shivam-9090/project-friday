"""Self-explanation — "Friday, why didn't that work?"

P0.5.2 of plan.exucation.md, implementing `friday-black-boc.md` §6, and the
place where Law L2 is actually enforced rather than merely stated:

    trace -> Causal Analyzer -> deterministic evidence -> root cause candidates
                                                            |
                                              GPT-OSS only phrases them

The model is optional and always subordinate. It receives the structured
diagnosis and nothing else, and its output is CHECKED before being used: if it
names a component, an error code or a pipeline stage that does not appear in
the evidence, its answer is discarded and the deterministic sentence is used
instead.

That check is the whole point. An explanation that sounds fluent and blames
the wrong component is worse than a blunt one that is right — a wrong-but-
confident diagnosis is exactly what cost hours on 2026-08-09, when reading an
incomplete log produced "no tool was called" stated with certainty about a
tool that had in fact been called.

So: FRIDAY may summarise evidence. She may not manufacture it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from friday_core.observability.analyzer import (
    Diagnosis, analyze, analyze_last_failure)
from friday_core.observability.errors import FridayError

_PROMPT = """You are FRIDAY explaining, to your owner, why one of your own \
turns did not work.

You are given the RESULT OF A DETERMINISTIC ANALYSIS. It is already correct.
Your only job is to say it in one or two natural spoken sentences.

Rules, absolutely:
- Do NOT propose any cause that is not in the analysis.
- Do NOT name any component, file or system that is not in the evidence.
- Do NOT speculate about what "might" have happened.
- If the analysis is uncertain, say so plainly.
- Speak in first person. Be brief and direct. No apologising at length.

ANALYSIS
what the user experienced: {user_impact}
what failed: {description} ({code})
where: {component}
supporting evidence: {evidence}
confidence: {confidence:.0%}{uncertainty}

Now say it in one or two sentences."""


@dataclass
class Explanation:
    """A diagnosis, phrased. `verified` is False when the model's wording was
    rejected and the deterministic sentence was used instead."""

    text: str
    diagnosis: Diagnosis
    phrased_by_model: bool = False
    verified: bool = True
    rejection_reason: str = ""


def deterministic_text(diagnosis: Diagnosis) -> str:
    """The explanation FRIDAY gives with no model involved.

    Always available, always correct, occasionally stiff. Everything else in
    this module is an attempt to make it sound better without making it less
    true.
    """
    if not diagnosis.failed:
        return "That one went through normally — nothing failed."

    failure = diagnosis.primary_failure
    # Only the first character — str.capitalize() lowercases everything else,
    # which turned "before I said anything" into "before i said anything".
    impact = diagnosis.user_impact
    parts = [f"{impact[:1].upper()}{impact[1:]}."]
    parts.append(f"The failure was {failure.description.lower()} ({failure.code}),")
    parts.append(f"in {diagnosis.responsible_component}.")
    if diagnosis.ambiguous:
        parts.append("I'm not certain that's the whole story — more than one "
                     "thing failed at the same point.")
    elif len(diagnosis.cascade) > 1:
        downstream = ", ".join(e.code for e in diagnosis.cascade[1:])
        parts.append(f"Everything after that ({downstream}) followed from it.")
    return " ".join(parts)


def _allowed_vocabulary(diagnosis: Diagnosis) -> set[str]:
    """Every token the model is permitted to use as a cause.

    Exactly what it was GIVEN — the codes, the descriptions, the component,
    the detail, the user impact and the evidence. Nothing more and nothing
    less. Scanning a narrower set than the prompt supplies would reject honest
    phrasing (the OUT-003 description literally contains "Bluetooth", so a
    faithful sentence mentioning Bluetooth was being thrown away); scanning a
    wider one would let genuine fabrication through.
    """
    allowed: set[str] = set()
    chunks: list[str] = [
        diagnosis.responsible_component,
        diagnosis.detail,
        diagnosis.user_impact,
        *diagnosis.evidence,
    ]
    if diagnosis.primary_failure:
        allowed.add(diagnosis.primary_failure.code.lower())
        chunks.append(diagnosis.primary_failure.description)
        chunks.append(diagnosis.primary_failure.component)
    for error in diagnosis.cascade:
        allowed.add(error.code.lower())
        chunks.append(error.description)
    for chunk in chunks:
        for token in re.split(r"[^a-zA-Z0-9_./-]+", str(chunk).lower()):
            if token:
                allowed.add(token)
    return allowed


# Component-ish words the model might invent. Each is a real subsystem, so a
# mention is a claim about causality — exactly what must not be fabricated.
_COMPONENT_WORDS = (
    "bluetooth", "microphone", "mic", "speaker", "kokoro", "whisper", "ollama",
    "redis", "postgres", "docker", "livekit", "network", "gpu", "vram", "cpu",
    "wifi", "internet", "browser", "android", "phone", "earbuds",
)


def verify(text: str, diagnosis: Diagnosis) -> tuple[bool, str]:
    """Does this wording stay inside the evidence?

    Returns (ok, reason). Checks two things:

      * an error code that is not in the diagnosis — inventing a failure
      * a named subsystem absent from the evidence — inventing a culprit

    Deliberately conservative in one direction only: it can reject an
    acceptable phrasing, which costs nothing but a stiffer sentence. Letting a
    fabricated cause through costs a wrong debugging session.
    """
    lowered = text.lower()
    allowed = _allowed_vocabulary(diagnosis)

    for code in re.findall(r"\b[a-z]{3,4}-\d{3}\b", lowered):
        if code not in allowed:
            return False, f"cited an error code not in the analysis: {code.upper()}"

    for word in _COMPONENT_WORDS:
        if re.search(rf"\b{re.escape(word)}\b", lowered) and word not in allowed:
            return False, f"named a component not in the evidence: {word}"

    return True, ""


def explain(diagnosis: Diagnosis,
            phrase: Callable[[str], str] | None = None) -> Explanation:
    """Turn a diagnosis into something FRIDAY can say.

    `phrase` is injected rather than imported so this module never depends on
    the model — which keeps the deterministic path testable, and makes it
    impossible for a model failure to prevent an explanation.
    """
    fallback = deterministic_text(diagnosis)
    if phrase is None or not diagnosis.failed:
        return Explanation(text=fallback, diagnosis=diagnosis)

    failure = diagnosis.primary_failure
    prompt = _PROMPT.format(
        user_impact=diagnosis.user_impact,
        description=failure.description,
        code=failure.code,
        component=diagnosis.responsible_component,
        evidence="; ".join(diagnosis.evidence[:10]),
        confidence=diagnosis.confidence,
        uncertainty=(
            "\nnote: this is uncertain — several things failed at once"
            if diagnosis.ambiguous else ""),
    )

    try:
        candidate = (phrase(prompt) or "").strip()
    except Exception as exc:  # noqa: BLE001 — an explanation must always exist
        return Explanation(text=fallback, diagnosis=diagnosis, verified=True,
                           rejection_reason=f"model unavailable: {exc}")

    if not candidate:
        return Explanation(text=fallback, diagnosis=diagnosis,
                           rejection_reason="model returned nothing")

    ok, reason = verify(candidate, diagnosis)
    if not ok:
        return Explanation(text=fallback, diagnosis=diagnosis, verified=False,
                           rejection_reason=reason)

    return Explanation(text=candidate, diagnosis=diagnosis, phrased_by_model=True)


# ── the capabilities `friday-black-boc.md` §6 asks for ──────────────────────

def explain_turn(trace_id: str,
                 phrase: Callable[[str], str] | None = None) -> Explanation:
    return explain(analyze(trace_id), phrase=phrase)


def explain_last_failure(phrase: Callable[[str], str] | None = None) -> Explanation | None:
    """"Friday, why didn't you answer me?" — resolves to the most recent turn.

    Returns None only when there is no turn at all to talk about.
    """
    diagnosis = analyze_last_failure()
    if diagnosis is None:
        return None
    return explain(diagnosis, phrase=phrase)
