"""FRIDAY's internal state — who she is, what she can feel about herself, what
she maintains without being told to, and what she is measurably good at.

Phase 3 of plan.exucation.md. `identity.py` is the durable self state,
`interoception.py` perception, `drives.py` homeostasis over it, and
`capabilities.py` the measured self model.
"""
# NOT re-exporting `body()` or `identity()` from here: this package has
# SUBMODULES with those names, and importing a function of the same name into
# __init__ overwrites the module attribute — `from friday_core.life import
# body` then yields the function and `body.reset()` fails with "'function'
# object has no attribute 'reset'". The cognition package hit exactly this
# with `bus`; a name that is both a module and an accessor is a trap, and the
# fix is to make callers say which one they mean.
from friday_core.life.body import (BodyState, Faculty, Health, Organ,
                                   Reconfiguration)
from friday_core.life.capabilities import (CapabilityProfile, SelfModel,
                                           self_model)
from friday_core.life.capability_graph import (Capability, CapabilityGraph,
                                              Plan)
from friday_core.life.budget import (InitiativeBudget, Limit, Refusal,
                                     Resource)
from friday_core.life.clock import Baseline, Clock, Duration, Unusual
from friday_core.life.entities import Entity, EntityGraph, Kind, Status
from friday_core.life.selfcare import Attempt, SelfCare
from friday_core.life.trust import (Authorisation, Context, Ruling,
                                    TrustMatrix, detect_context)
from friday_core.life.drives import (Deviation, Drive, Homeostasis, Severity,
                                     evaluate)
from friday_core.life.identity import (Commitment, Identity, OpenLoop,
                                       SelfState)
from friday_core.life.interoception import (InternalSense, Reading, State,
                                            sense)

__all__ = ["Authorisation", "Baseline", "BodyState", "Capability",
           "CapabilityGraph", "CapabilityProfile", "Clock", "Context",
           "Duration", "Entity", "EntityGraph", "InitiativeBudget", "Kind",
           "Attempt", "Limit", "Refusal", "Resource", "Ruling", "SelfCare",
           "Status", "TrustMatrix", "detect_context",
           "Unusual",
           "Commitment", "Deviation", "Drive", "Faculty", "Health",
           "Homeostasis", "Identity", "InternalSense", "OpenLoop", "Organ",
           "Plan", "Reading", "Reconfiguration", "SelfModel", "SelfState",
           "Severity", "State", "evaluate", "self_model", "sense"]
