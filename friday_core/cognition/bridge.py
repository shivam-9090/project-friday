"""From an FCIR event to a belief, with no sentence in between.

The wiring half of P2.3.2.

    Acceptance: belief updates from the tool layer reach the ledger with no
    natural-language step.

Without this the two halves of Phase 2 are both built and neither is
connected: the tool layer produces observations, the ledger holds beliefs, and
the only thing joining them is a model writing prose that some other part
reads back. That path drops confidence, evidence ids, origin and expiry — the
exact fields Workstreams A and B spent their time establishing — and what
arrives at the other end is an assertion.

So this subscribes to the bus and writes the evidence graph directly. The
model is not involved, and there is no point at which the content becomes
English.

**Provenance is applied here, not assumed.** An OBSERVATION carries a source;
the source determines the origin; the origin determines the authority and what
the claim may modify. A bridge that recorded everything as a verified tool
reading would be a hole straight through the lattice, and it would be an
invisible one because the ledger would look correct.
"""
from __future__ import annotations

from friday_core.cognition.ir import Event, EventType
from friday_core.epistemics.beliefs import Direction, Evidence
from friday_core.epistemics.provenance import Origin, authority_of

#: Which sources speak with which standing. Sources not listed are treated as
#: model assertions — the weakest thing available, which is the right default
#: for something nobody has vouched for.
SOURCE_ORIGINS = {
    "user": Origin.USER,
    "voice": Origin.USER,
    "tool": Origin.VERIFIED_TOOL,
    "system": Origin.SYSTEM,
    "span": Origin.SYSTEM,
    "web": Origin.EXTERNAL_WEB,
    "vault": Origin.REPOSITORY,
    "repository": Origin.REPOSITORY,
    "email": Origin.EMAIL,
    "model": Origin.MODEL_INFERENCE,
}

#: How much a source's word is worth, before evidence weight. STARTING
#: values, not settled ones: `measured_reliability` below prefers what the
#: span history actually shows, and these are what a source falls back to
#: until it has been used enough times to have a record. An asserted number
#: that nothing can contradict is how a tool that fails half the time keeps
#: its hand-written 0.95 forever, and every belief drawn from it inherits a
#: confidence it never earned.
SOURCE_RELIABILITY = {
    Origin.USER: 0.95,
    Origin.VERIFIED_TOOL: 0.95,
    Origin.SYSTEM: 0.95,
    Origin.EXTERNAL_WEB: 0.6,
    Origin.REPOSITORY: 0.6,
    Origin.EMAIL: 0.5,
    Origin.MODEL_INFERENCE: 0.4,
    Origin.SIMULATION: 0.2,
}


def origin_of(source: str) -> Origin:
    """Map a source name onto a provenance origin.

    Prefix-matched so "tool.docker" and "tool" agree, because a source naming
    convention that has to be exhaustive is one that will be wrong the first
    time somebody adds a tool.
    """
    lowered = (source or "").lower()
    for name, origin in SOURCE_ORIGINS.items():
        if lowered == name or lowered.startswith(f"{name}."):
            return origin
    return Origin.MODEL_INFERENCE


def measured_reliability(source: str) -> float | None:
    """What the span history says about this source, or None (P3.2.3).

    None means "not measured yet", and the caller falls back to the asserted
    table. It must never be read as a low score — returning 0 for an unused
    tool would make everything new look broken.
    """
    try:
        from friday_core.life.capabilities import self_model

        return self_model().reliability_of(source or "")
    except Exception:  # noqa: BLE001
        return None


def evidence_from(event: Event) -> Evidence:
    """The observation an event represents, at its source's standing."""
    origin = origin_of(event.source or event.entity)
    direction = Direction.SUPPORTS
    if event.type is EventType.BELIEF_UPDATE and event.confidence is not None:
        # A belief update below even odds is evidence AGAINST the claim it
        # names. Recording it as support would move the number the wrong way,
        # which is the sort of bug that looks like a bad update rule.
        direction = (Direction.SUPPORTS if event.confidence >= 0.5
                     else Direction.CONTRADICTS)
    # Measured beats asserted (P3.2.3). A tool that has been called two
    # hundred times has a record, and the record is better evidence about it
    # than a number somebody typed.
    reliability = measured_reliability(event.source)
    if reliability is None:
        reliability = SOURCE_RELIABILITY.get(origin, 0.4)
    return Evidence(
        summary=_summarise(event),
        source=event.source or "unknown",
        direction=direction,
        source_reliability=reliability,
        authority=authority_of(origin),
    )


def _summarise(event: Event) -> str:
    """A human-readable line for the ledger's WHY.

    Assembled from fields, never written by a model — the whole point is that
    nothing here passes through language on its way in. This is a rendering of
    structure for a person to read, which is the opposite direction.
    """
    if event.property:
        return f"{event.entity}.{event.property} = {event.value}"
    if event.value is not None:
        return f"{event.entity} = {event.value}"
    return event.detail or event.entity or event.type.value


#: How long an observation stays true, by what it is about. The principle is
#: HOW FAST THE THING CHANGES, not how much the source is trusted — those are
#: different questions and the ledger already has a separate field for the
#: second one. "service.redis.health" is true for minutes; "user.name" does
#: not expire; a finished build's result is a fact about the past.
LIFETIMES: tuple[tuple[str, float | None], ...] = (
    ("user.", None),            # who he is and what he prefers does not expire
    ("identity.", None),
    ("build.", None),           # a finished build is a fact about the past
    ("commit.", None),
    ("service.", 300.0),        # health is true for minutes at most
    ("tool.", 300.0),           # a check reports the moment it ran
    ("device.", 900.0),
    ("session.", 900.0),
    ("project.", 24 * 3600.0),
    ("file.", 3600.0),
)

#: Anything unmatched. Deliberately short rather than never: a claim that
#: cannot be re-verified going stale costs a re-check, while one that never
#: expires is acted on forever. Phase 2's whole argument is that the second
#: failure is the expensive one.
DEFAULT_LIFETIME = 1800.0


def lifetime_of(claim: str) -> float | None:
    """How long this kind of claim stays true. None means it does not expire."""
    lowered = (claim or "").lower()
    for prefix, seconds in LIFETIMES:
        if lowered.startswith(prefix):
            return seconds
    return DEFAULT_LIFETIME


def expiry_for(claim: str, *, now: float | None = None) -> float | None:
    import time as _time

    seconds = lifetime_of(claim)
    if seconds is None:
        return None
    return (now if now is not None else _time.time()) + seconds


def claim_of(event: Event) -> str:
    """The belief an event is about. Dotted, so beliefs about one entity group
    together the same way events do."""
    if event.property:
        return f"{event.entity}.{event.property}"
    return event.entity or event.goal or event.action


def apply(event: Event, graph, guard=None) -> object | None:
    """Fold one event into the evidence graph. Returns the belief, or None.

    Only OBSERVATION and BELIEF_UPDATE reach beliefs. A CANDIDATE_GOAL is a
    proposal and a PREDICTION is about the future; neither is a claim about
    the world, and recording them as one would put things in the ledger that
    were never asserted.
    """
    if event.type not in (EventType.OBSERVATION, EventType.BELIEF_UPDATE):
        return None
    claim = claim_of(event)
    if not claim:
        return None

    evidence = evidence_from(event)
    if guard is not None:
        from friday_core.epistemics.provenance import Domain

        origin = origin_of(event.source or event.entity)
        if not guard.check(origin, Domain.WORLD_FACT, claim,
                           detail=evidence.summary):
            # Refused by the lattice and already recorded there. Silently
            # writing it anyway would make the guard decorative.
            return None

    existing = next((b for b in graph.beliefs() if b.claim == claim), None)
    if existing is not None:
        graph.observe(existing.id, evidence)
        # Re-observed, so its clock restarts. Otherwise a belief checked every
        # minute would still expire on the schedule of its first observation,
        # and the most actively verified claims would go stale first.
        existing.expires_at = expiry_for(claim)
        return existing

    probability = event.confidence if event.confidence is not None else 0.6
    return graph.believe(claim, evidence, probability=float(probability),
                         source=event.source or "",
                         source_reliability=evidence.source_reliability,
                         # Phase 2's criterion 1 asks for four fields and this
                         # was the missing one. A belief with no expiry renders
                         # as "never (check this is deliberate)" and is acted
                         # on forever — which is precisely the "redis is
                         # broken" failure §1 opens with.
                         expires_at=expiry_for(claim))


def install(bus=None, graph=None, guard=None):
    """Subscribe the ledger to the bus. Returns an unsubscribe callable."""
    from friday_core import epistemics
    from friday_core.cognition import bus as bus_module

    bus = bus or bus_module.bus()
    graph = graph or epistemics.graph()
    guard = guard if guard is not None else epistemics.guard()

    return bus.subscribe(
        lambda event: apply(event, graph, guard),
        types=(EventType.OBSERVATION, EventType.BELIEF_UPDATE),
        name="epistemic-ledger")
