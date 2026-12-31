"""Nothing in __init__ may read an attribute it has not set yet.

This exists because of a bug that 1695 passing tests could not see and that
booting the process found in one second:

    self._missions = getattr(getattr(self.orchestrator, "tools", None), ...)
    AttributeError: 'Baymax' object has no attribute 'orchestrator'

`self.orchestrator` is assigned forty lines further down. Every unit test
missed it because every harness builds the assistant with `object.__new__` and
then assigns exactly the attributes it needs, in whatever order it likes — so
the real constructor's ordering is the one thing the suite never exercises.
Constructing it for real is not an option here either: it loads whisper,
kokoro, chroma and a vision model, and takes seven seconds.

So this reads the constructor instead. It walks `__init__` in order, tracks
which `self.X` have been assigned, and flags any `self.X` read before its
first assignment. Static, instant, and catches the whole class rather than the
one instance.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

#: (module path, class name) for the constructors worth guarding — the ones
#: that wire many subsystems together and are built for real exactly once, at
#: boot, where a mistake is a crash rather than a test failure.
GUARDED = [
    ("backend/friday/assistant.py", "Baymax"),
    ("backend/friday/brain.py", "Brain"),
    ("backend/friday/audio.py", "Microphone"),
    ("friday_core/orchestrator.py", "ConversationOrchestrator"),
    ("backend/friday/tools.py", "ToolRegistry"),
]


def _class_of(path: Path, class_name: str) -> ast.ClassDef | None:
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return node
    return None


def _init_of(path: Path, class_name: str) -> ast.FunctionDef | None:
    cls = _class_of(path, class_name)
    if cls is None:
        return None
    for item in cls.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and item.name == "__init__":
            return item
    return None


def _class_level_names(cls: ast.ClassDef) -> set[str]:
    """Methods and class attributes. These exist before __init__ runs, so
    reading them is never an ordering bug — `self._register_defaults()` on the
    first line of a constructor is ordinary and correct."""
    names = set()
    for item in cls.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(item.name)
        elif isinstance(item, ast.Assign):
            names.update(t.id for t in item.targets if isinstance(t, ast.Name))
        elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            names.add(item.target.id)
    return names


def _assigned_names(target: ast.AST) -> set[str]:
    """Attribute names bound by an assignment target."""
    names = set()
    for node in ast.walk(target):
        if (isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name) and node.value.id == "self"):
            names.add(node.attr)
    return names


def _read_before_assigned(init: ast.FunctionDef) -> list[tuple[int, str]]:
    """(line, attribute) for every self.X read before its first assignment."""
    assigned: set[str] = set()
    problems: list[tuple[int, str]] = []

    def reads(node: ast.AST) -> list[tuple[int, str]]:
        found = []
        for sub in ast.walk(node):
            if (isinstance(sub, ast.Attribute)
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id == "self"
                    and isinstance(sub.ctx, ast.Load)):
                found.append((sub.lineno, sub.attr))
        return found

    for stmt in ast.walk(init):
        if not isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign,
                                 ast.Expr, ast.If, ast.Try, ast.With,
                                 ast.For, ast.While, ast.Return, ast.Raise)):
            continue

    # Walking in source order matters, so iterate the body rather than ast.walk.
    def visit(body: list[ast.stmt]) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                value = getattr(stmt, "value", None)
                if value is not None:
                    for line, attr in reads(value):
                        if attr not in assigned:
                            problems.append((line, attr))
                targets = (stmt.targets if isinstance(stmt, ast.Assign)
                           else [stmt.target])
                for target in targets:
                    assigned.update(_assigned_names(target))
            elif isinstance(stmt, (ast.If, ast.Try, ast.With, ast.For,
                                   ast.While)):
                for line, attr in reads(_condition_of(stmt)):
                    if attr not in assigned:
                        problems.append((line, attr))
                for block in _blocks_of(stmt):
                    visit(block)
            else:
                for line, attr in reads(stmt):
                    if attr not in assigned:
                        problems.append((line, attr))

    visit(init.body)
    return problems


def _condition_of(stmt: ast.stmt) -> ast.AST:
    """The part of a compound statement evaluated before its body."""
    for field in ("test", "iter", "items"):
        value = getattr(stmt, field, None)
        if value is not None:
            return ast.Module(body=[], type_ignores=[]) if isinstance(value, list) \
                and not value else (value if not isinstance(value, list)
                                    else ast.Module(body=[ast.Expr(v) for v in value],
                                                    type_ignores=[]))
    return ast.Module(body=[], type_ignores=[])


def _blocks_of(stmt: ast.stmt) -> list[list[ast.stmt]]:
    blocks = [getattr(stmt, "body", [])]
    blocks.append(getattr(stmt, "orelse", []))
    blocks.append(getattr(stmt, "finalbody", []))
    for handler in getattr(stmt, "handlers", []):
        blocks.append(handler.body)
    return [b for b in blocks if b]


#: Attributes assigned by something other than a plain statement in __init__ —
#: a helper it calls, or a class-level default. Each one is a deliberate
#: exception, not a blanket allowance.
KNOWN_ELSEWHERE = {
    "Baymax": {
        "cfg",            # set by _load_config early in the constructor
        "tts", "stt", "mic",
        "_HALLUCINATIONS", "_VOICE_BREVITY", "_EMOTION_TAG",
    },
    "Brain": {"messages", "tools", "model", "host", "num_ctx", "temperature",
              "keep_alive", "delivery_planner"},
    "Microphone": set(),
    "ConversationOrchestrator": set(),
    "ToolRegistry": set(),
}


@pytest.mark.parametrize("path,class_name", GUARDED,
                         ids=[c for _p, c in GUARDED])
def test_no_attribute_is_read_before_it_is_assigned(path, class_name):
    init = _init_of(ROOT / path, class_name)
    assert init is not None, f"{class_name}.__init__ not found in {path}"

    class_level = _class_level_names(_class_of(ROOT / path, class_name))
    exempt = class_level | KNOWN_ELSEWHERE.get(class_name, set())
    problems = [(line, attr) for line, attr in _read_before_assigned(init)
                if attr not in exempt and not attr.startswith("__")]

    assert problems == [], (
        f"{class_name}.__init__ reads attributes before setting them:\n" +
        "\n".join(f"  {path}:{line}  self.{attr}" for line, attr in problems))


def test_the_check_actually_catches_the_bug_it_was_written_for():
    """The real one, reduced: reading self.orchestrator forty lines before it
    is assigned. A guard that cannot fail is not a guard."""
    source = '''
class Thing:
    def __init__(self):
        self.a = 1
        self.missions = getattr(self.orchestrator, "tools", None)
        self.orchestrator = object()
'''
    init = None
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name == "__init__":
            init = node

    problems = _read_before_assigned(init)

    assert ("orchestrator" in [attr for _line, attr in problems])


def test_the_check_does_not_flag_correct_ordering():
    source = '''
class Thing:
    def __init__(self):
        self.orchestrator = object()
        self.missions = getattr(self.orchestrator, "tools", None)
'''
    init = None
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name == "__init__":
            init = node

    assert _read_before_assigned(init) == []
