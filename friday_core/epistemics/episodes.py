"""Raw experience is immutable.

P2.2.4 of plan.exucation.md, implementing Law L5 and `5th.talk.md` §14.

    Never: raw history -> summary -> delete raw history.

    Acceptance: a test attempts raw deletion during consolidation and fails;
    archival is allowed, destruction by summarisation is not.

§14 cites the finding that surprised its author: repeatedly LLM-consolidated
memories got WORSE over time, while an episodic-only control stayed
competitive. Each pass of summarising a summary loses something and invents
something, and neither is visible from the summary alone. After enough
rounds, what remains is a confident account of events that did not happen,
with the evidence for what did already deleted.

So three layers, and only one of them is permanent:

    RAW EPISODE     immutable         what actually happened
    DERIVED         replaceable       a summary, regenerable from raw
    ABSTRACTION     confidence-rated  a pattern claimed across episodes

The rule that makes this worth anything is that consolidation is a READER of
raw and a writer of derived, and never both ways round. A consolidation path
that can delete is a consolidation path that will, eventually, on the day
something was mislabelled as noise.

**Archival is not destruction.** Moving old episodes to cold storage is fine —
they still exist and can be read back. Compacting them into a summary and
dropping the originals is what L5 forbids, and the distinction is exactly
whether the bytes can still be recovered.

**Derived memory is disposable on purpose.** If a summary is wrong, the fix is
to throw it away and regenerate it from raw, which is only possible because
raw survived. That regeneration is the entire argument for the rule: without
it, a bad summary is permanent.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from enum import Enum


class ImmutableEpisode(RuntimeError):
    """Raised by any attempt to change or destroy raw experience."""


class Layer(str, Enum):
    RAW = "raw"
    DERIVED = "derived"
    ABSTRACTION = "abstraction"


@dataclass(frozen=True)
class Episode:
    """One thing that happened. Frozen — this is the record, not a working
    value, and the whole of L5 is that nothing gets to edit it."""

    content: str
    source: str = ""
    id: str = field(default_factory=lambda: f"ep_{uuid.uuid4().hex[:12]}")
    at: float = field(default_factory=time.time)
    #: Moved to cold storage. Still readable, still counted, still evidence.
    archived: bool = False

    def as_dict(self) -> dict:
        return {"id": self.id, "content": self.content, "source": self.source,
                "at": self.at, "archived": self.archived, "layer": Layer.RAW.value}


@dataclass
class Derived:
    """A summary. Replaceable, and regenerable from the episodes it came
    from — which is only true because those episodes still exist."""

    summary: str
    episode_ids: list[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: f"der_{uuid.uuid4().hex[:12]}")
    at: float = field(default_factory=time.time)
    #: How many times this has been re-summarised. §14's degradation is a
    #: function of this number, so it is worth being able to see it.
    generation: int = 0

    def as_dict(self) -> dict:
        return {"id": self.id, "summary": self.summary,
                "episodes": list(self.episode_ids), "at": self.at,
                "generation": self.generation, "layer": Layer.DERIVED.value}


class EpisodeStore:
    """Raw episodes and the summaries drawn from them.

    Deliberately has no method that removes a raw episode. Not "has one that
    refuses" — has none. A delete that exists and is guarded is a delete that
    someone will call with the guard disabled.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._raw: dict[str, Episode] = {}
        self._derived: dict[str, Derived] = {}
        #: Every attempt to destroy raw experience. An attack, or a bug, and
        #: either way something that should never be silent.
        self.violations: list[str] = []

    # ── raw ─────────────────────────────────────────────────────────────────
    def record(self, content: str, source: str = "") -> Episode:
        episode = Episode(content=content, source=source)
        with self._lock:
            self._raw[episode.id] = episode
        return episode

    def episode(self, episode_id: str) -> Episode | None:
        return self._raw.get(episode_id)

    def episodes(self, *, include_archived: bool = True) -> list[Episode]:
        with self._lock:
            return [e for e in self._raw.values()
                    if include_archived or not e.archived]

    def archive(self, episode_id: str) -> Episode | None:
        """Move an episode to cold storage.

        Allowed, and the distinction from deletion is the whole point: the
        bytes are still here and still readable. Archival is a storage
        decision; destruction is an epistemic one.
        """
        with self._lock:
            episode = self._raw.get(episode_id)
            if episode is None:
                return None
            archived = replace(episode, archived=True)
            self._raw[episode_id] = archived
            return archived

    # ── derived ─────────────────────────────────────────────────────────────
    def consolidate(self, summarise, episode_ids: list[str] | None = None,
                    ) -> Derived | None:
        """Summarise episodes into derived memory. Raw is untouched.

        `summarise(list[Episode]) -> str`. It is handed episodes, never the
        store, so there is no route from a consolidation callback to the raw
        record at all — the safety here is structural rather than a rule the
        caller is asked to follow.
        """
        with self._lock:
            chosen = ([self._raw[i] for i in episode_ids if i in self._raw]
                      if episode_ids is not None
                      else list(self._raw.values()))
        if not chosen:
            return None

        before = {e.id: e for e in chosen}
        summary = summarise(list(chosen))
        self._assert_raw_intact(before, "consolidation")

        derived = Derived(summary=str(summary or ""),
                          episode_ids=[e.id for e in chosen])
        with self._lock:
            self._derived[derived.id] = derived
        return derived

    def resummarise(self, derived_id: str, summarise) -> Derived | None:
        """Replace a summary with a fresh one drawn from RAW, not from itself.

        §14's degradation comes from summarising summaries. Regenerating from
        the original episodes every time means the tenth pass is as good as
        the first, and it is only possible because raw survived.
        """
        with self._lock:
            existing = self._derived.get(derived_id)
            if existing is None:
                return None
            chosen = [self._raw[i] for i in existing.episode_ids
                      if i in self._raw]
        if not chosen:
            return None

        before = {e.id: e for e in chosen}
        summary = summarise(list(chosen))
        self._assert_raw_intact(before, "resummarisation")

        with self._lock:
            existing.summary = str(summary or "")
            existing.generation += 1
            existing.at = time.time()
            return existing

    def derived(self, derived_id: str) -> Derived | None:
        return self._derived.get(derived_id)

    def all_derived(self) -> list[Derived]:
        return list(self._derived.values())

    def forget_derived(self, derived_id: str) -> bool:
        """Throw a summary away. Allowed, and the point: a wrong summary is
        fixed by regenerating it, which raw makes possible."""
        with self._lock:
            return self._derived.pop(derived_id, None) is not None

    # ── the guard ───────────────────────────────────────────────────────────
    def _assert_raw_intact(self, before: dict[str, Episode], during: str) -> None:
        """Verify no raw episode was changed or removed.

        Checked after the callback rather than trusted, because the callback
        is arbitrary code — a model-driven consolidation step is exactly the
        kind of thing that would try to be helpful.
        """
        with self._lock:
            for episode_id, original in before.items():
                current = self._raw.get(episode_id)
                if current is None:
                    self.violations.append(
                        f"{during} removed raw episode {episode_id}")
                    raise ImmutableEpisode(
                        f"{during} removed raw episode {episode_id} — L5: raw "
                        f"experience is immutable, and a summary is not "
                        f"evidence")
                if current.content != original.content:
                    self.violations.append(
                        f"{during} rewrote raw episode {episode_id}")
                    raise ImmutableEpisode(
                        f"{during} rewrote raw episode {episode_id} — L5: raw "
                        f"experience is immutable")

    def stats(self) -> dict:
        with self._lock:
            return {"raw": len(self._raw),
                    "archived": len([e for e in self._raw.values() if e.archived]),
                    "derived": len(self._derived),
                    "violations": len(self.violations)}
