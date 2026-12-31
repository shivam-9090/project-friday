"""What FRIDAY believes, why, and how sure she is.

Phase 2 of plan.exucation.md. `beliefs.py` has the core idea; `graph.py` holds
the evidence under each claim; `contradictions.py` records disagreements
without settling them; `ledger.py` is the view `5th.talk.md` §2 asks for.

The process-wide instance lives here because the belief store is the same kind
of thing as the conversation runtime and the capture device: one per process,
or subsystems end up reasoning from different pictures of the world.
"""
from __future__ import annotations

import threading

from friday_core.epistemics.beliefs import (Alternative, Authority, Belief,
                                            Direction, Evidence)
from friday_core.epistemics.contradictions import ContradictionManager
from friday_core.epistemics.episodes import (Derived, Episode, EpisodeStore,
                                             ImmutableEpisode)
from friday_core.epistemics.graph import EvidenceGraph, MissingEvidence
from friday_core.epistemics.ledger import EpistemicLedger
from friday_core.epistemics.provenance import (Derivation, Domain, Origin,
                                               ProvenanceGuard, derive,
                                               may_modify)

_GRAPH: EvidenceGraph | None = None
_CONTRADICTIONS: ContradictionManager | None = None
_GUARD: ProvenanceGuard | None = None
_EPISODES: EpisodeStore | None = None
_LOCK = threading.Lock()


def graph() -> EvidenceGraph:
    global _GRAPH
    with _LOCK:
        if _GRAPH is None:
            _GRAPH = EvidenceGraph()
        return _GRAPH


def contradictions() -> ContradictionManager:
    global _CONTRADICTIONS
    with _LOCK:
        if _CONTRADICTIONS is None:
            _CONTRADICTIONS = ContradictionManager()
        return _CONTRADICTIONS


def guard() -> ProvenanceGuard:
    """The process's provenance guard (L4). One, so refusals are countable in
    one place — a second guard would mean an attack that shows up in neither
    total."""
    global _GUARD
    with _LOCK:
        if _GUARD is None:
            _GUARD = ProvenanceGuard()
        return _GUARD


def episodes() -> EpisodeStore:
    """The process's raw episodes (L5). One store, because a second one is a
    second answer to "what actually happened"."""
    global _EPISODES
    with _LOCK:
        if _EPISODES is None:
            _EPISODES = EpisodeStore()
        return _EPISODES


def ledger() -> EpistemicLedger:
    """The §2 view over the process's beliefs."""
    return EpistemicLedger(graph(), contradictions())


def scan() -> list:
    """Look for new disagreements across everything believed."""
    return contradictions().scan(graph().beliefs())


def reset() -> None:
    """Drop everything. Tests, and a deliberate wipe."""
    global _GRAPH, _CONTRADICTIONS, _GUARD, _EPISODES
    with _LOCK:
        _GRAPH = None
        _CONTRADICTIONS = None
        _GUARD = None
        _EPISODES = None


__all__ = ["Alternative", "Authority", "Belief", "ContradictionManager",
           "Derivation", "Derived", "Direction", "Domain", "EpistemicLedger",
           "Episode", "EpisodeStore", "Evidence", "EvidenceGraph",
           "ImmutableEpisode", "MissingEvidence", "Origin", "ProvenanceGuard",
           "contradictions", "derive", "episodes", "graph", "guard", "ledger",
           "may_modify", "reset", "scan"]
