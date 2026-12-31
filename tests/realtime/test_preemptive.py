"""P1.3.2 — starting to think before the sentence ends.

Acceptance criterion from plan.exucation.md:

    measured reduction in time-to-first-token >=200ms on average; discarded
    generations are counted and bounded (no runaway GPU use).

The second clause is the one with teeth. The saving is easy; not paying for it
twice over in wasted GPU is the hard part, on a machine where the model
already competes for VRAM and where a background job has previously starved it
into 50-second turns.

Three things must hold or this feature is worse than not having it:

    speculative output is never spoken     — answering a sentence you had not
                                             finished is worse than being slow
    speculation is side-effect free        — a speculative `run_shell` is a
                                             real action on words never said
    the budget can switch it off           — L7; a feature that cannot turn
                                             itself off has to be turned off
                                             by a person at 2am
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from friday_core.realtime.preemptive import (  # noqa: E402
    PreemptiveGenerator, Speculation, SpeculationBudget, SpeculationState,
    from_config, readiness)


class FakeGeneration:
    """A generation in flight, with a cancel that can be observed."""

    def __init__(self, text, first_token_after=0.0, cancellable=True):
        self.text = text
        self.cancelled = False
        self.cancellable = cancellable
        self.first_token_at = (time.time() + first_token_after
                               if first_token_after is not None else None)

    def cancel(self):
        if not self.cancellable:
            raise RuntimeError("this runner cannot be cancelled")
        self.cancelled = True


def _gen(**budget_kw):
    started: list[FakeGeneration] = []

    def runner(text):
        handle = FakeGeneration(text, first_token_after=-0.3)
        started.append(handle)
        return handle

    g = PreemptiveGenerator(runner=runner, budget=SpeculationBudget(**budget_kw))
    g.started = started            # type: ignore[attr-defined]
    return g


# ── when to guess ───────────────────────────────────────────────────────────

def test_a_stable_complete_transcript_is_worth_guessing_on():
    ready, _ = readiness("what is the weather today", 0.3, SpeculationBudget())

    assert ready is True


def test_a_dangling_sentence_is_never_speculated_on():
    """"...we should change the" is the canonical incomplete case, and
    guessing on it is guaranteed waste."""
    ready, why = readiness("i think we should change the", 0.5,
                           SpeculationBudget())

    assert ready is False
    assert "cannot end a sentence" in why


def test_a_hesitation_is_never_speculated_on():
    ready, why = readiness("okay so um", 0.5, SpeculationBudget())

    assert ready is False
    assert "hesitation" in why


def test_text_still_being_revised_is_not_guessed_on():
    ready, why = readiness("check the docker containers", 0.01,
                           SpeculationBudget(stable_seconds=0.15))

    assert ready is False
    assert "still being revised" in why


def test_a_single_word_is_not_worth_a_generation():
    ready, why = readiness("spotify", 1.0, SpeculationBudget())

    assert ready is False
    assert "too few words" in why


def test_the_readiness_rule_reuses_the_turn_detector_signal():
    """A second copy of "does this look finished" would drift from the one the
    turn detector actually uses, and speculation would then be guessing about
    a different question than the one being decided."""
    source = (ROOT / "friday_core" / "realtime" / "preemptive.py").read_text()

    assert "from friday_core.realtime.turn_detector import linguistic_completeness" in source


# ── the saving ──────────────────────────────────────────────────────────────

def test_a_confirmed_guess_is_reusable():
    g = _gen()
    spec = g.maybe_start("what is the weather today", stable_for=0.3)

    confirmed = g.confirm("what is the weather today")

    assert confirmed is spec
    assert confirmed.state is SpeculationState.CONFIRMED
    assert g.stats.hits == 1


def test_punctuation_and_case_do_not_break_a_match():
    g = _gen()
    g.maybe_start("check the docker containers", stable_for=0.3)

    assert g.confirm("Check the docker containers.") is not None


def test_the_head_start_is_measured_not_assumed():
    g = _gen()
    g.maybe_start("check the docker containers", stable_for=0.3)

    g.confirm("check the docker containers")

    # the fake produced its first token 300ms before the commit
    assert g.stats.total_saved_ms >= 250


def test_a_guess_whose_first_token_never_arrived_saved_nothing():
    """Starting earlier is not the same as being ready earlier."""
    def runner(text):
        return FakeGeneration(text, first_token_after=None)

    g = PreemptiveGenerator(runner=runner, budget=SpeculationBudget())
    g.maybe_start("check the docker containers", stable_for=0.3)

    g.confirm("check the docker containers")

    assert g.stats.total_saved_ms == 0.0


def test_the_average_saving_counts_the_misses_too():
    """Averaging over hits alone reports a saving that ignores every
    generation thrown away to achieve it — which is how a feature that costs
    more than it saves looks excellent in its own telemetry."""
    g = _gen(warmup=100)
    for _ in range(3):
        g.maybe_start("check the docker containers", stable_for=0.3)
        g.abandon()
    g.maybe_start("check the docker containers", stable_for=0.3)
    g.confirm("check the docker containers")

    assert g.stats.attempts == 4
    assert g.stats.mean_saved_ms < g.stats.total_saved_ms


# ── never answer a sentence that was not said ───────────────────────────────

def test_a_guess_on_different_words_is_discarded():
    """Reusing a generation produced from different words would answer a
    question that was not asked."""
    g = _gen()
    spec = g.maybe_start("check the docker containers", stable_for=0.3)

    assert g.confirm("check the redis containers") is None
    assert spec.state is SpeculationState.DISCARDED
    assert spec.handle.cancelled is True


def test_a_near_miss_is_still_a_miss():
    g = _gen()
    g.maybe_start("restart the backend", stable_for=0.3)

    assert g.confirm("restart the backend and redis") is None


def test_carrying_on_talking_throws_the_guess_away():
    g = _gen()
    spec = g.maybe_start("i want you to check", stable_for=0.3)

    g.abandon("the user carried on")

    assert spec.state is SpeculationState.DISCARDED
    assert spec.handle.cancelled is True
    assert g.stats.misses == 1


def test_a_moving_transcript_replaces_the_guess_rather_than_stacking():
    g = _gen()
    first = g.maybe_start("check the docker containers", stable_for=0.3)

    second = g.maybe_start("check the docker containers now please", stable_for=0.3)

    assert first.handle.cancelled is True
    assert second is not first
    assert g.current is second


def test_guessing_the_same_words_twice_does_not_start_a_second_generation():
    g = _gen()
    first = g.maybe_start("check the docker containers", stable_for=0.3)

    second = g.maybe_start("check the docker containers", stable_for=0.4)

    assert second is first
    assert len(g.started) == 1


def test_confirming_with_nothing_in_flight_is_not_an_error():
    assert PreemptiveGenerator().confirm("anything") is None


def test_a_confirmed_guess_is_not_returned_twice():
    g = _gen()
    g.maybe_start("check the docker containers", stable_for=0.3)
    g.confirm("check the docker containers")

    assert g.confirm("check the docker containers") is None


# ── cancellation must actually free the GPU ─────────────────────────────────

def test_cancelling_stops_the_generation():
    g = _gen()
    spec = g.maybe_start("check the docker containers", stable_for=0.3)

    g.abandon()

    assert spec.handle.cancelled is True


def test_a_runner_that_cannot_be_cancelled_does_not_take_the_voice_loop_down():
    """It is a GPU leak, but raising here would turn a leak into an outage."""
    def runner(text):
        return FakeGeneration(text, cancellable=False)

    g = PreemptiveGenerator(runner=runner)
    spec = g.maybe_start("check the docker containers", stable_for=0.3)

    g.abandon()                     # must not raise

    assert spec.state is SpeculationState.DISCARDED


def test_cancelling_twice_is_harmless():
    spec = Speculation(text="hello", handle=FakeGeneration("hello"))
    spec.cancel("first")

    spec.cancel("second")

    assert spec.reason == "first"


# ── the budget (L7) ─────────────────────────────────────────────────────────

def test_only_one_generation_runs_at_a_time():
    """More than one in flight is more than one copy of the model's working
    set, on a GPU that is already contended."""
    g = _gen()
    g.maybe_start("check the docker containers", stable_for=0.3)

    assert g.current is not None
    assert len([h for h in g.started if not h.cancelled]) == 1


def test_a_stuttering_transcript_cannot_start_a_generation_every_frame():
    g = _gen(max_per_minute=3, warmup=100)
    for i in range(10):
        g.maybe_start(f"check the docker containers number {i}", stable_for=0.3)

    assert len(g.started) == 3
    assert g.stats.refused >= 1


def test_persistent_wrong_guesses_switch_speculation_off():
    """L7. Every miss is wasted GPU; a feature that keeps missing must stop on
    its own rather than wait for someone to notice at 2am."""
    g = _gen(warmup=5, min_hit_rate=0.5)
    for i in range(6):
        g.maybe_start("check the docker containers", stable_for=0.3)
        g.abandon()

    assert g.enabled is False
    assert "hit rate" in g.stats.disabled_reason


def test_a_good_hit_rate_keeps_it_on():
    g = _gen(warmup=3, min_hit_rate=0.5)
    for _ in range(5):
        g.maybe_start("check the docker containers", stable_for=0.3)
        g.confirm("check the docker containers")

    assert g.enabled is True


def test_it_is_not_judged_before_it_has_had_a_fair_run():
    """Judging a feature on its first three tries is how good features get
    switched off."""
    g = _gen(warmup=10, min_hit_rate=0.9)
    for _ in range(3):
        g.maybe_start("check the docker containers", stable_for=0.3)
        g.abandon()

    assert g.enabled is True


def test_a_disabled_generator_spends_no_gpu():
    g = _gen()
    g.disable("testing")

    assert g.maybe_start("check the docker containers", stable_for=0.3) is None
    assert g.started == []
    assert g.stats.refused == 1


def test_disabling_cancels_whatever_was_in_flight():
    g = _gen()
    spec = g.maybe_start("check the docker containers", stable_for=0.3)

    g.disable("vram pressure")

    assert spec.handle.cancelled is True


def test_it_tries_again_after_the_cooldown():
    """Conditions change — a quieter room, a different speaker, a freed GPU."""
    g = _gen(cooldown_seconds=0.01)
    g.disable("hit rate")
    time.sleep(0.02)

    assert g.enabled is True
    assert g.maybe_start("check the docker containers", stable_for=0.3) is not None


def test_the_cooldown_resets_the_verdict_rather_than_re_disabling_instantly():
    """Carrying the old counts forward would re-disable on the first miss,
    forever."""
    g = _gen(warmup=2, min_hit_rate=0.9, cooldown_seconds=0.01)
    for _ in range(3):
        g.maybe_start("check the docker containers", stable_for=0.3)
        g.abandon()
    assert g.enabled is False

    time.sleep(0.02)

    assert g.enabled is True
    assert g.stats.attempts == 0


def test_a_runner_that_throws_disables_speculation():
    """A generation path that errors on every call would otherwise be retried
    on every utterance forever."""
    def runner(text):
        raise RuntimeError("ollama refused the request")

    g = PreemptiveGenerator(runner=runner)

    assert g.maybe_start("check the docker containers", stable_for=0.3) is None
    assert g.enabled is False
    assert "runner failed" in g.stats.disabled_reason


def test_no_runner_means_no_speculation_and_no_crash():
    g = PreemptiveGenerator()

    assert g.maybe_start("check the docker containers", stable_for=0.3) is None


# ── telemetry ───────────────────────────────────────────────────────────────

def test_discarded_generations_are_counted():
    """The criterion says discarded generations are counted and bounded."""
    g = _gen(warmup=100)
    g.maybe_start("check the docker containers", stable_for=0.3)
    g.abandon()

    payload = g.stats.as_dict()

    assert payload["misses"] == 1
    assert payload["attempts"] == 1
    assert payload["hit_rate"] == 0.0


def test_the_stats_say_whether_it_is_still_on():
    g = _gen()
    g.disable("vram pressure")

    payload = g.stats.as_dict()

    assert payload["enabled"] is False
    assert payload["disabled_reason"] == "vram pressure"


# ── config ──────────────────────────────────────────────────────────────────

def test_config_drives_the_budget():
    from unittest.mock import MagicMock

    cfg = MagicMock()
    cfg.audio.preemptive.enabled = True
    cfg.audio.preemptive.max_per_minute = 5
    cfg.audio.preemptive.min_hit_rate = 0.6
    cfg.audio.preemptive.stable_seconds = 0.2

    g = from_config(cfg)

    assert g.budget.max_per_minute == 5
    assert g.budget.min_hit_rate == 0.6


def test_config_can_turn_it_off_for_good():
    """A config-disabled generator must stay off, not come back after the
    cooldown like a rate-limited one."""
    from unittest.mock import MagicMock

    cfg = MagicMock()
    cfg.audio.preemptive.enabled = False
    cfg.audio.preemptive.cooldown_seconds = 0.01

    g = from_config(cfg)
    time.sleep(0.02)

    assert g.enabled is False


def test_a_bad_config_value_falls_back():
    from unittest.mock import MagicMock

    cfg = MagicMock()
    cfg.audio.preemptive.enabled = True
    cfg.audio.preemptive.min_hit_rate = "nonsense"

    assert from_config(cfg).budget.min_hit_rate == 0.35


def test_the_shipped_config_bounds_the_spend():
    from friday import config

    cfg = config.load(str(ROOT / "backend" / "config.yaml"))
    g = from_config(cfg)

    assert g.budget.max_concurrent == 1
    assert g.budget.max_per_minute > 0
    assert 0 < g.budget.min_hit_rate < 1
