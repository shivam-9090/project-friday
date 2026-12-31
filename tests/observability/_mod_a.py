"""Entry module for the cross-module trace test."""
from friday_core.observability import current
from observability import _mod_b


def read_trace_id() -> list[str]:
    return [current().trace_id, *_mod_b.read()]
