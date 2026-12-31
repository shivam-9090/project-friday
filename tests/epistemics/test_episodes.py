"""P2.2.4 — raw experience is immutable.

Acceptance criterion from plan.exucation.md:

    a test attempts raw deletion during consolidation and fails; storage
    growth policy is documented separately (archival is allowed, destruction
    by summarisation is not).

`5th.talk.md` §14 cites the finding that surprised its author: repeatedly
LLM-consolidated memories got WORSE over time, while an episodic-only control
stayed competitive. Each pass of summarising a summary loses something and
invents something, and neither is visible from the summary alone. After enough
rounds what remains is a confident account of events that did not happen, with
the evidence for what did already deleted.

    Never: raw history -> summary -> delete raw history.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.epistemics.episodes import (  # noqa: E402
    Derived, Episode, EpisodeStore, ImmutableEpisode, Layer)


def _store_with_a_day() -> EpisodeStore:
    store = EpisodeStore()
    for line in ("deploy failed at 09:12, redis out of memory",
                 "restarted redis, deploy went through at 09:31",
                 "shivam asked to be told next time before a restart"):
        store.record(line, source="voice")
    return store


# ── the acceptance criterion ────────────────────────────────────────────────

def test_consolidation_cannot_delete_raw():
    """The literal test the plan asks for."""
    store = _store_with_a_day()

    def summarise_and_destroy(episodes):
        store._raw.clear()               # the thing L5 forbids
        return "the deploy was fine in the end"

    with pytest.raises(ImmutableEpisode):
        store.consolidate(summarise_and_destroy)


def test_consolidation_cannot_rewrite_raw():
    """Editing an episode is destruction with extra steps."""
    store = _store_with_a_day()
    target = store.episodes()[0]

    def summarise_and_edit(episodes):
        store._raw[target.id] = Episode(content="nothing happened",
                                        id=target.id)
        return "quiet day"

    with pytest.raises(ImmutableEpisode):
        store.consolidate(summarise_and_edit)


def test_the_violation_is_recorded_not_just_raised():
    """An exception someone catches is not evidence. This is."""
    store = _store_with_a_day()

    def destroy(episodes):
        store._raw.clear()
        return "x"

    with pytest.raises(ImmutableEpisode):
        store.consolidate(destroy)

    assert store.violations
    assert "removed raw episode" in store.violations[0]


def test_the_error_says_which_law_was_broken():
    store = _store_with_a_day()

    def destroy(episodes):
        store._raw.clear()
        return "x"

    with pytest.raises(ImmutableEpisode) as exc:
        store.consolidate(destroy)

    assert "L5" in str(exc.value)
    assert "a summary is not" in str(exc.value)


def test_there_is_no_method_that_removes_a_raw_episode():
    """Not "has one that refuses" — has none. A delete that exists and is
    guarded is a delete someone will eventually call with the guard
    disabled."""
    source = (ROOT / "friday_core" / "epistemics" / "episodes.py").read_text()
    methods = {n.name for n in ast.walk(ast.parse(source))
               if isinstance(n, ast.FunctionDef)}

    for forbidden in ("delete_episode", "remove_episode", "forget_episode",
                      "purge", "drop_raw"):
        assert forbidden not in methods


# ── consolidation works, it just cannot destroy ─────────────────────────────

def test_consolidation_writes_derived_alongside_raw():
    store = _store_with_a_day()

    derived = store.consolidate(lambda eps: f"{len(eps)} things happened")

    assert derived.summary == "3 things happened"
    assert len(store.episodes()) == 3
    assert store.stats() == {"raw": 3, "archived": 0, "derived": 1,
                             "violations": 0}


def test_the_summary_links_back_to_its_episodes():
    """Without the link, "what was this drawn from?" is unanswerable and the
    summary is just an assertion."""
    store = _store_with_a_day()

    derived = store.consolidate(lambda eps: "x")

    assert set(derived.episode_ids) == {e.id for e in store.episodes()}


def test_consolidation_can_be_scoped_to_particular_episodes():
    store = _store_with_a_day()
    first = store.episodes()[0]

    derived = store.consolidate(lambda eps: eps[0].content, [first.id])

    assert derived.episode_ids == [first.id]
    assert "redis out of memory" in derived.summary


def test_consolidating_nothing_produces_nothing():
    assert EpisodeStore().consolidate(lambda eps: "x") is None


def test_the_callback_never_receives_the_store():
    """Structural rather than a rule the caller is asked to follow: there is
    no route from a consolidation callback to the raw record."""
    store = _store_with_a_day()
    seen = []

    store.consolidate(lambda eps: seen.append(eps) or "x")

    assert all(isinstance(e, Episode) for e in seen[0])


# ── summarising summaries is what degrades ──────────────────────────────────

def test_resummarising_draws_from_raw_not_from_the_previous_summary():
    """§14's degradation comes from summarising summaries. Regenerating from
    the original episodes means the tenth pass is as good as the first — and
    that is only possible because raw survived."""
    store = _store_with_a_day()
    derived = store.consolidate(lambda eps: "generation 0")

    for _ in range(10):
        store.resummarise(derived.id, lambda eps: f"{len(eps)} episodes")

    assert derived.summary == "3 episodes"
    assert derived.generation == 10


def test_the_generation_count_is_visible():
    """§14's degradation is a function of this number, so it is worth being
    able to see it."""
    store = _store_with_a_day()
    derived = store.consolidate(lambda eps: "x")

    store.resummarise(derived.id, lambda eps: "y")

    assert derived.generation == 1


def test_resummarising_cannot_destroy_raw_either():
    store = _store_with_a_day()
    derived = store.consolidate(lambda eps: "x")

    def destroy(episodes):
        store._raw.clear()
        return "y"

    with pytest.raises(ImmutableEpisode):
        store.resummarise(derived.id, destroy)


def test_resummarising_something_unknown_is_not_an_error():
    assert EpisodeStore().resummarise("der_nope", lambda eps: "x") is None


def test_a_summary_whose_episodes_are_all_gone_cannot_be_regenerated():
    """Cannot happen through any supported path — asserted so that if one is
    ever added, this fails rather than silently returning a stale summary."""
    store = EpisodeStore()
    derived = Derived(summary="stale", episode_ids=["ep_missing"])
    store._derived[derived.id] = derived

    assert store.resummarise(derived.id, lambda eps: "fresh") is None
    assert derived.summary == "stale"


# ── derived memory is disposable ────────────────────────────────────────────

def test_a_summary_can_be_thrown_away():
    """The point of the rule: a wrong summary is fixed by regenerating it,
    which raw makes possible. Without raw, a bad summary is permanent."""
    store = _store_with_a_day()
    derived = store.consolidate(lambda eps: "wrong")

    assert store.forget_derived(derived.id) is True
    assert store.all_derived() == []
    assert len(store.episodes()) == 3


def test_forgetting_an_unknown_summary_is_not_an_error():
    assert EpisodeStore().forget_derived("der_nope") is False


# ── archival is not destruction ─────────────────────────────────────────────

def test_an_archived_episode_is_still_there():
    """Moving old episodes to cold storage is a storage decision. Compacting
    them into a summary and dropping the originals is an epistemic one, and
    the difference is whether the bytes can still be read."""
    store = _store_with_a_day()
    target = store.episodes()[0]

    archived = store.archive(target.id)

    assert archived.archived is True
    assert archived.content == target.content
    assert store.episode(target.id) is not None


def test_archived_episodes_can_be_excluded_from_a_working_set():
    store = _store_with_a_day()
    store.archive(store.episodes()[0].id)

    assert len(store.episodes(include_archived=False)) == 2
    assert len(store.episodes()) == 3


def test_archived_episodes_still_feed_consolidation():
    """They are still evidence. Excluding them would make archival a quiet
    form of deletion."""
    store = _store_with_a_day()
    store.archive(store.episodes()[0].id)

    derived = store.consolidate(lambda eps: f"{len(eps)}")

    assert derived.summary == "3"


def test_archiving_something_unknown_is_not_an_error():
    assert EpisodeStore().archive("ep_nope") is None


# ── the record itself ───────────────────────────────────────────────────────

def test_an_episode_cannot_be_edited():
    """Frozen because this is the record, not a working value."""
    episode = Episode(content="deploy failed")

    with pytest.raises(Exception):
        episode.content = "deploy succeeded"


def test_an_episode_knows_which_layer_it_is():
    assert Episode(content="x").as_dict()["layer"] == Layer.RAW.value
    assert Derived(summary="x").as_dict()["layer"] == Layer.DERIVED.value


def test_episodes_carry_where_they_came_from():
    store = EpisodeStore()

    episode = store.record("he asked about redis", source="voice")

    assert episode.source == "voice"
    assert episode.at > 0
