"""FCIR — FRIDAY's Cognitive Intermediate Representation.

Phase 2 Workstream C of plan.exucation.md, implementing `5th.talk.md` §4.
Subsystems publish typed events instead of describing structured facts to each
other in English. `ir.py` is the vocabulary, `bus.py` the fan-out, `bridge.py`
the path from an event to a belief, and `boundary.py` the rule for what still
needs a model.
"""
from friday_core.cognition.boundary import (BoundaryStats, Question, Route,
                                            route)
# NOT re-exporting `bus()` from here: the package already has a SUBMODULE
# called `bus`, and importing a function of the same name into __init__
# overwrites the module attribute — `from friday_core.cognition import bus`
# then yields the function, and `bus.reset()` fails with "'function' object
# has no attribute 'reset'". Use `from friday_core.cognition.bus import bus`.
from friday_core.cognition.bus import CognitiveBus, publish, subscribe
from friday_core.cognition.ir import (Event, EventType, InvalidEvent,
                                      RiskLevel, belief_update, candidate_goal,
                                      decode, encode, observation, prediction,
                                      validate)

__all__ = ["BoundaryStats", "CognitiveBus", "Event", "EventType",
           "InvalidEvent", "Question", "RiskLevel", "Route", "belief_update",
           "candidate_goal", "decode", "encode", "observation", "prediction",
           "publish", "route", "subscribe", "validate"]
