from __future__ import annotations

import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))

from friday.delivery import DeliveryPlanner


def test_plan_uses_sentence_clause_and_final_boundaries():
    planner = DeliveryPlanner()
    plan = planner.plan(
        "The first complete thought is ready. We have finalized the deployment, "
        "and all tests are green"
    )

    assert [phrase.boundary for phrase in plan.phrases] == [
        "sentence", "clause", "final"
    ]
    assert plan.phrases[0].pause_after_ms == 170
    assert plan.synthesis_text.endswith("all tests are green")


def test_stream_holds_tiny_fragments_until_semantic_boundary():
    stream = DeliveryPlanner().stream()

    assert stream.feed("This is") == []
    assert stream.feed("a complete response.")[0].text == "This is a complete response."
    assert stream.feed("Small tail") == []
    assert [phrase.text for phrase in stream.close()] == ["Small tail"]


def test_abbreviation_does_not_create_a_tiny_phrase():
    plan = DeliveryPlanner().plan("Dr. Banner finished the analysis. Everything is stable.")

    assert plan.phrases[0].text == "Dr. Banner finished the analysis."
    assert len(plan.phrases) == 2


def test_dotted_initials_do_not_create_a_false_boundary():
    plan = DeliveryPlanner().plan("The U.S. release is ready now. Everything is stable.")

    assert plan.phrases[0].text == "The U.S. release is ready now."


def test_long_unpunctuated_text_is_bounded_and_softened():
    text = " ".join(["word"] * 90)
    planner = DeliveryPlanner(max_phrase_chars=80)
    plan = planner.plan(text)

    assert len(plan.phrases) > 1
    assert all(len(phrase.text) <= 80 for phrase in plan.phrases)
    assert plan.phrases[0].boundary == "forced"
    assert plan.phrases[0].tts_text.endswith(",")


def test_question_gets_a_longer_pause_intent():
    plan = DeliveryPlanner().plan("Would you like me to continue? I am ready.")

    assert plan.phrases[0].pause_after_ms == 220
