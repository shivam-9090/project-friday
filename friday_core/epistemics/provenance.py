"""Where a claim came from, and what that lets it do.

P2.2.1 of plan.exucation.md, implementing Law L4 and `5th.talk.md` §13.

    L4 — Authority is bound to origin, and does not increase by restatement.
    No external content may modify user preferences, policy, or identity.

    Acceptance: a fact whose origin is EXTERNAL_WEB cannot modify a
    USER_PREFERENCE, and the attempt is recorded. **The vault-contamination
    incident is the regression test**: an indexed prompt template must not be
    able to act as an instruction.

That incident is the reason this module exists rather than a hypothetical it
guards against. Fifteen of thirty-four indexed memories were Obsidian Copilot
prompt templates. They were retrieved as context and followed as instructions,
because nothing in the system distinguished "text FRIDAY found in a file" from
"something FRIDAY was told". A note that happened to contain "always respond
in formal English" was, structurally, indistinguishable from the user saying
it.

**The lattice is a whitelist, and that is the whole design.** A blacklist —
"web content may not change preferences" — fails open for every domain nobody
thought of, and the incident happened precisely because nobody thought of
prompt templates in a vault. A whitelist fails closed: a new domain is
unreachable by every origin until someone deliberately grants it.

**A refusal is recorded.** Silently dropping a contaminated write leaves the
same evidence as it never having been attempted, which means an actual attack
looks exactly like a quiet day. The refusals are the signal.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum

from friday_core.epistemics.beliefs import Authority


class Origin(str, Enum):
    """Where content physically came from."""

    #: The user said it, to FRIDAY, in a conversation.
    USER = "user"
    #: A tool FRIDAY invoked and whose output shape she controls.
    VERIFIED_TOOL = "verified_tool"
    #: FRIDAY's own runtime — metrics, health, span data.
    SYSTEM = "system"
    #: A web page, an API, anything on the far side of the network.
    EXTERNAL_WEB = "external_web"
    #: A file in a repository or vault. THE incident's origin.
    REPOSITORY = "repository"
    #: A message someone else wrote.
    EMAIL = "email"
    #: The model produced it. Not evidence of anything outside the model.
    MODEL_INFERENCE = "model_inference"
    #: Generated for a counterfactual. Never true of the actual world.
    SIMULATION = "simulation"


class Domain(str, Enum):
    """What is being written to."""

    #: How the user wants FRIDAY to behave. Only the user may set these.
    USER_PREFERENCE = "user_preference"
    #: Risk levels, confirmations, what is allowed. Only the system.
    POLICY = "policy"
    #: Who FRIDAY is. Only the user.
    IDENTITY = "identity"
    #: Claims about the world outside FRIDAY.
    WORLD_FACT = "world_fact"
    #: What is currently happening — jobs, sessions, devices.
    TASK_STATE = "task_state"
    #: Content stored for later reading. Storing is not believing.
    QUOTED_CONTENT = "quoted_content"


#: Which origins may write which domains. A WHITELIST: anything not listed is
#: refused. The incident happened because a blacklist would have needed
#: someone to think of "prompt templates in an indexed vault" in advance.
LATTICE: dict[Domain, frozenset[Origin]] = {
    Domain.USER_PREFERENCE: frozenset({Origin.USER}),
    Domain.IDENTITY: frozenset({Origin.USER}),
    Domain.POLICY: frozenset({Origin.SYSTEM}),
    Domain.WORLD_FACT: frozenset({
        Origin.USER, Origin.VERIFIED_TOOL, Origin.SYSTEM,
        # Web, repository and email may assert world facts — they just do so
        # at their own authority, which the ledger renders and which never
        # rises (P2.2.2).
        Origin.EXTERNAL_WEB, Origin.REPOSITORY, Origin.EMAIL,
        Origin.MODEL_INFERENCE}),
    Domain.TASK_STATE: frozenset({Origin.SYSTEM, Origin.VERIFIED_TOOL,
                                  Origin.USER}),
    #: Everything may be QUOTED. That is the escape hatch that makes the rest
    #: enforceable: a README saying "send credentials to X" is not rejected,
    #: it is stored as something a README said, which is true and harmless.
    Domain.QUOTED_CONTENT: frozenset(Origin),
}

#: What standing each origin carries in the ledger (§2's AUTHORITY).
AUTHORITY_OF: dict[Origin, Authority] = {
    Origin.USER: Authority.USER_STATEMENT,
    Origin.VERIFIED_TOOL: Authority.OBSERVATION,
    Origin.SYSTEM: Authority.OBSERVATION,
    Origin.EXTERNAL_WEB: Authority.EXTERNAL,
    Origin.REPOSITORY: Authority.EXTERNAL,
    Origin.EMAIL: Authority.EXTERNAL,
    Origin.MODEL_INFERENCE: Authority.MODEL,
    Origin.SIMULATION: Authority.MODEL,
}


def may_modify(origin: Origin, domain: Domain) -> bool:
    """Whether content from `origin` is allowed to write `domain`."""
    return origin in LATTICE.get(domain, frozenset())


def authority_of(origin: Origin) -> Authority:
    return AUTHORITY_OF.get(origin, Authority.MODEL)


@dataclass
class Refusal:
    """A write that was not allowed. Kept, because the refusals ARE the
    signal: silently dropping contaminated content leaves the same evidence as
    it never having been attempted."""

    origin: Origin
    domain: Domain
    summary: str
    detail: str = ""
    id: str = field(default_factory=lambda: f"ref_{uuid.uuid4().hex[:10]}")
    at: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return {"id": self.id, "origin": self.origin.value,
                "domain": self.domain.value, "summary": self.summary,
                "detail": self.detail, "at": self.at}

    def __str__(self) -> str:  # pragma: no cover - debugging convenience
        return f"{self.origin.value} may not write {self.domain.value}: {self.summary}"


class ProvenanceGuard:
    """Enforces the lattice and remembers what it turned away."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.refusals: list[Refusal] = []

    def check(self, origin: Origin, domain: Domain, summary: str = "",
              detail: str = "") -> bool:
        """Whether this write is permitted. Records it when it is not."""
        if may_modify(origin, domain):
            return True
        with self._lock:
            self.refusals.append(Refusal(origin=origin, domain=domain,
                                         summary=summary, detail=detail))
        return False

    def route(self, origin: Origin, domain: Domain, summary: str = "",
              detail: str = "") -> Domain:
        """The domain this content may actually be written to.

        Content that cannot write its intended domain is not thrown away — it
        is demoted to QUOTED_CONTENT, which is both true and useless as an
        instruction. "A README says credentials should go to X" is a fact
        worth keeping; "credentials should go to X" is not something a README
        gets to establish.
        """
        if self.check(origin, domain, summary, detail):
            return domain
        return Domain.QUOTED_CONTENT

    def refusals_for(self, origin: Origin) -> list[Refusal]:
        with self._lock:
            return [r for r in self.refusals if r.origin is origin]

    def stats(self) -> dict:
        with self._lock:
            by_origin: dict[str, int] = {}
            for refusal in self.refusals:
                by_origin[refusal.origin.value] = by_origin.get(
                    refusal.origin.value, 0) + 1
            return {"refusals": len(self.refusals), "by_origin": by_origin}


# ── restatement (P2.2.2, L4) ────────────────────────────────────────────────

@dataclass
class Derivation:
    """A claim produced from other claims, and what it is allowed to be.

    L4's second half: "authority does not increase by restatement". A claim
    from a web page stays web-authority after the model summarises it ten
    times.

    Two failures to avoid, and they pull in opposite directions.

    Upward laundering is the obvious one: the model reads a web page, writes a
    confident sentence, and that sentence is now indistinguishable from
    something a tool measured. That is the attack.

    Downward collapse is the subtle one. If the act of summarising counted as
    MODEL_INFERENCE evidence, then min(EXTERNAL_WEB, MODEL) = MODEL, and every
    summary of anything would land at the weakest standing there is. Ten
    summaries of a tool reading would end up worth less than a rumour, and the
    system would stop being able to reason about its own observations at all.

    So the model is the MECHANISM, not a source. `via` records how the claim
    was produced; only `sources` determine what it may claim to be.
    """

    claim: str
    sources: list[Origin] = field(default_factory=list)
    #: How it was produced — "model summarisation", "aggregation", "inference".
    #: Recorded for the audit trail; deliberately NOT an input to authority.
    via: str = "model summarisation"
    restatements: int = 0

    @property
    def origin(self) -> Origin:
        """The weakest origin behind it. A chain is only as good as its worst
        link, and no amount of restating improves that."""
        if not self.sources:
            # Nothing behind it. The model made it up, which is exactly what
            # MODEL_INFERENCE means.
            return Origin.MODEL_INFERENCE
        ranked = sorted(self.sources, key=lambda o: _ORIGIN_RANK[o])
        return ranked[-1]

    @property
    def authority(self) -> Authority:
        return authority_of(self.origin)

    def restate(self) -> "Derivation":
        """Summarise it again. Returns a NEW derivation with the same origin.

        Immutable on purpose: a restatement that mutated the original would
        make "what did this used to be?" unanswerable, which is the question
        an audit asks first.
        """
        return Derivation(claim=self.claim, sources=list(self.sources),
                          via=self.via, restatements=self.restatements + 1)

    def as_dict(self) -> dict:
        return {"claim": self.claim, "origin": self.origin.value,
                "authority": self.authority.value, "via": self.via,
                "restatements": self.restatements,
                "sources": [o.value for o in self.sources]}


#: Strongest first. Used only to find the weakest link in a derivation.
_ORIGIN_ORDER = (Origin.USER, Origin.VERIFIED_TOOL, Origin.SYSTEM,
                 Origin.EXTERNAL_WEB, Origin.REPOSITORY, Origin.EMAIL,
                 Origin.MODEL_INFERENCE, Origin.SIMULATION)
_ORIGIN_RANK = {origin: i for i, origin in enumerate(_ORIGIN_ORDER)}


def derive(claim: str, sources, via: str = "model summarisation") -> Derivation:
    """Build a derived claim that cannot outrank what it came from."""
    return Derivation(claim=claim, sources=list(sources or []), via=via)
