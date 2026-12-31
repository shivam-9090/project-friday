"""tests/kernel/fvpu/test_opcodes.py

Unit tests for FVPU opcodes and instruction serialization.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

import pytest
from friday_core.kernel.fvpu.opcodes import Opcode, FBCInstruction


def test_opcode_enum():
    assert Opcode.LOAD == "LOAD"
    assert Opcode.CALL == "CALL"
    assert Opcode.CANCEL == "CANCEL"
    
    with pytest.raises(ValueError):
        FBCInstruction(op="INVALID_OPCODE")


def test_instruction_properties():
    instr_call = FBCInstruction(op=Opcode.CALL, args=["open_app"], kwargs={"name": "vscode"})
    assert instr_call.is_side_effect()
    assert not instr_call.is_control_flow()
    assert not instr_call.is_safe()

    instr_load = FBCInstruction(op=Opcode.LOAD, args=["a", 1])
    assert not instr_load.is_side_effect()
    assert not instr_load.is_control_flow()
    assert instr_load.is_safe()

    instr_if = FBCInstruction(op=Opcode.IF, kwargs={"goto": "end"})
    assert not instr_if.is_side_effect()
    assert instr_if.is_control_flow()
    assert not instr_if.is_safe()


def test_serialization():
    instr = FBCInstruction(
        op=Opcode.CALL,
        args=["run_shell"],
        kwargs={"command": "ls"},
        label="test_lbl",
        step_id="123",
        timeout=60,
        risk="R3",
    )
    serialized = instr.to_dict()
    assert serialized["op"] == "CALL"
    assert serialized["args"] == ["run_shell"]
    assert serialized["label"] == "test_lbl"
    assert serialized["step_id"] == "123"
    assert serialized["timeout"] == 60
    assert serialized["risk"] == "R3"

    deserialized = FBCInstruction.from_dict(serialized)
    assert deserialized.op == Opcode.CALL
    assert deserialized.args == ["run_shell"]
    assert deserialized.label == "test_lbl"
    assert deserialized.step_id == "123"
    assert deserialized.timeout == 60
    assert deserialized.risk == "R3"
