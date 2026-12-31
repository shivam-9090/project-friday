"""P1.3.3 — the first phrase is not like the others.

Acceptance criterion from plan.exucation.md:

    the worked example in §8 segments into the three expected phrases; first
    phrase is emitted before generation completes.

`first.talk.md` §8, in full:

    "The backend is healthy, but Redis restarted about two minutes ago.
     I'm checking why."

    1: "The backend is healthy..."
    2: "but Redis restarted about two minutes ago."
    3: "I'm checking why."

    First phrase can start playing while GPT is still producing phrase three.
    This gives FRIDAY the impression of forming the answer while speaking,
    rather than reading an essay afterward.

Why the split is where it is: nothing can be heard until a phrase has been
both generated AND synthesized, so breaking at the first comma buys roughly
half a second of silence back. Breaking at the SECOND comma buys nothing — she
is already talking by then, and every extra fragment is another synthesis
call, which is what made her voice choppy and gappy to begin with.

So eagerness is spent where it is worth something and nowhere else. The two
guards are that a short reply is never chopped up ("Hi, sure." has nothing to
overlap with) and that the eager pass can never LOSE a boundary the strict
rules would have found.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from friday.delivery import DeliveryPlanner  # noqa: E402

WORKED_EXAMPLE = ("The backend is healthy, but Redis restarted about two "
                  "minutes ago. I'm checking why.")


def _texts(plan):
    return [p.text for p in plan.phrases]


# ── the worked example ──────────────────────────────────────────────────────

def test_the_section_eight_example_segments_into_three_phrases():
    plan = DeliveryPlanner().plan(WORKED_EXAMPLE)

    assert _texts(plan) == [
        "The backend is healthy,",
        "but Redis restarted about two minutes ago.",
        "I'm checking why.",
    ]


def test_the_first_phrase_is_short_because_that_is_the_point():
    """It is the only phrase whose length costs the user anything."""
    plan = DeliveryPlanner().plan(WORKED_EXAMPLE)

    assert len(plan.phrases[0].text) < len(plan.phrases[1].text)


def test_nothing_is_lost_or_duplicated_by_the_split():
    plan = DeliveryPlanner().plan(WORKED_EXAMPLE)

    joined = " ".join(_texts(plan))

    assert joined.replace(" ", "") == WORKED_EXAMPLE.replace(" ", "").replace("\n", "")


# ── the first phrase arrives before generation finishes ─────────────────────

def test_the_first_phrase_is_emitted_before_the_reply_is_complete():
    """The other half of the acceptance criterion. If the first phrase only
    appears at close(), she is still reading an essay afterward."""
    stream = DeliveryPlanner().stream()
    emitted = []

    for fragment in ("The backend is healthy, ", "but Redis restarted ",
                     "about two minutes ago. ", "I'm checking why."):
        emitted.extend(stream.feed(fragment))
        if emitted:
            break

    assert emitted, "nothing was speakable until generation finished"
    assert emitted[0].text == "The backend is healthy,"


def test_the_first_phrase_is_ready_from_the_first_fragment():
    """Not "eventually during streaming" — on the fragment that completes it."""
    stream = DeliveryPlanner().stream()

    first = stream.feed("The backend is healthy, but Redis restarted about ")

    assert [p.text for p in first] == ["The backend is healthy,"]


def test_streaming_and_whole_text_segment_identically():
    """A reply that arrived in one piece and the same reply arriving in
    fragments must be spoken the same way, or the voice changes character
    depending on how fast the model happened to be."""
    planner = DeliveryPlanner()
    whole = _texts(planner.plan(WORKED_EXAMPLE))

    stream = planner.stream()
    streamed = []
    # Word-aligned, which is the documented contract: the repair that restores
    # a missing space between chunks would turn "health" + "y," into
    # "health y," and send two words to TTS.
    for word in WORKED_EXAMPLE.split(" "):
        streamed.extend(stream.feed(word))
    streamed.extend(stream.close())

    assert [p.text for p in streamed] == whole


# ── eagerness is spent once ─────────────────────────────────────────────────

def test_later_phrases_are_not_chopped_at_every_comma():
    """After the first phrase she is already talking; an extra fragment is
    another synthesis call and buys nothing."""
    text = ("Right, the deploy finished, the tests are green, and the "
            "container came back up cleanly, so we are done here.")
    plan = DeliveryPlanner().plan(text)

    assert len(plan.phrases) <= 3, _texts(plan)


def test_a_short_reply_is_never_split():
    """"Hi, sure." has nothing to overlap with."""
    for text in ("Hi, sure.", "yeah, ok.", "Done.", "yes, boss."):
        assert len(DeliveryPlanner().plan(text).phrases) == 1, text


def test_a_reply_with_a_long_tail_is_split_early():
    text = ("Okay, I will restart the backend container and then check "
            "whether redis came back up cleanly.")
    plan = DeliveryPlanner().plan(text)

    assert _texts(plan)[0] == "Okay, I will restart the backend container"


def test_a_boundary_with_too_little_after_it_is_left_alone():
    """22 characters of tail is not worth a second synthesis call."""
    text = "Okay, I will restart the backend container and then check redis."

    assert len(DeliveryPlanner().plan(text).phrases) == 1


def test_sub_word_fragments_are_not_a_supported_input():
    """Documenting the sharp edge rather than pretending it is not there: the
    missing-space repair that makes boundary-aligned chunks work would corrupt
    a raw token feed."""
    stream = DeliveryPlanner().stream()
    stream.feed("health")
    phrases = stream.feed("y, and the rest of this sentence continues on.")

    assert "health y," in " ".join(p.text for p in phrases)


# ── the eager pass must not lose a boundary ─────────────────────────────────

def test_a_short_second_sentence_does_not_suppress_the_first_boundary():
    """The regression this rule caused when it was written as an early break:
    the tail guard rejected the eager split AND abandoned the strict boundary
    with it, so a perfectly good sentence break was lost."""
    plan = DeliveryPlanner().plan("Would you like me to continue? I am ready.")

    assert _texts(plan) == ["Would you like me to continue?", "I am ready."]


def test_an_abbreviation_still_does_not_end_a_phrase():
    plan = DeliveryPlanner().plan("The U.S. release is ready now. Everything is stable.")

    assert _texts(plan) == ["The U.S. release is ready now.", "Everything is stable."]


def test_dotted_initials_still_do_not_end_a_phrase():
    plan = DeliveryPlanner().plan("Ask e.g. the backend team about it later today.")

    assert len(plan.phrases) == 1


def test_a_decimal_point_does_not_end_a_phrase():
    plan = DeliveryPlanner().plan("The build took 3.5 minutes which is slower than usual.")

    assert len(plan.phrases) == 1


def test_the_hard_phrase_bound_still_applies():
    """Eagerness relaxes minimums, never the maximum."""
    planner = DeliveryPlanner(max_phrase_chars=60)
    text = "word " * 60

    for phrase in planner.plan(text).phrases:
        assert len(phrase.text) <= 60


# ── configuration ───────────────────────────────────────────────────────────

def test_eagerness_can_be_turned_off_by_configuration():
    """Setting the first-phrase floor to the normal minimum restores the old
    behaviour exactly, which is what makes this an addition rather than a
    change of policy."""
    planner = DeliveryPlanner(first_phrase_min_chars=30)

    plan = planner.plan(WORKED_EXAMPLE)

    assert _texts(plan) == [
        "The backend is healthy, but Redis restarted about two minutes ago.",
        "I'm checking why.",
    ]


def test_the_tail_guard_can_be_tightened():
    planner = DeliveryPlanner(min_tail_chars=200)

    assert len(planner.plan(WORKED_EXAMPLE).phrases) == 2


def test_config_supplies_both_new_values():
    from types import SimpleNamespace

    planner = DeliveryPlanner.from_config(
        SimpleNamespace(first_phrase_min_chars=9, min_tail_chars=40))

    assert planner.first_phrase_min_chars == 9
    assert planner.min_tail_chars == 40


def test_a_bad_config_value_falls_back():
    from types import SimpleNamespace

    planner = DeliveryPlanner.from_config(
        SimpleNamespace(first_phrase_min_chars=object()))

    assert planner.first_phrase_min_chars == 12


def test_the_shipped_config_enables_the_early_first_phrase():
    import yaml

    tts = yaml.safe_load((ROOT / "backend" / "config.yaml").read_text())["tts"]

    assert tts["first_phrase_min_chars"] < tts["min_clause_chars"]
    assert tts["min_tail_chars"] > 0


# ── pause intent is unchanged ───────────────────────────────────────────────

def test_the_early_boundary_carries_a_clause_pause_not_a_sentence_pause():
    """It is a breath, not a full stop. Giving it a sentence-length pause
    would put a hole where the overlap was supposed to be."""
    plan = DeliveryPlanner().plan(WORKED_EXAMPLE)

    assert plan.phrases[0].boundary == "clause"
    assert plan.phrases[0].pause_after_ms < plan.phrases[1].pause_after_ms


def test_a_question_still_gets_its_longer_pause():
    plan = DeliveryPlanner().plan("Would you like me to continue? I am ready.")

    assert plan.phrases[0].pause_after_ms == 220
