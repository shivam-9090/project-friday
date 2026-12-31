"""Middle module — calls _mod_c without knowing anything about tracing."""
from friday_core.observability import current
from observability import _mod_c


def read() -> list[str]:
    return [current().trace_id, *(_mod_c.read(),)]
