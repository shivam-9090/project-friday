"""Deepest module in the cross-module trace test."""
from friday_core.observability import current


def read() -> str:
    return current().trace_id
