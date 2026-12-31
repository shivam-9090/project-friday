"""friday_core/kernel/fvpu/__init__.py

Friday Virtual Processing Unit (FVPU) package.

The FVPU is a lightweight software processor that executes compiled Friday
bytecode (.fbc files). It sits below the Cognitive Kernel:

    LLM reasoning
        ↓
    Intent Compiler  (compiler.py — validated ExecutionPlan)
        ↓
    Friday Kernel    (policy, scheduling, resources)
        ↓
    FVPU             ← this package
        ↓
    Tool Adapters    (legacy, MCP, background)

The FVPU never bypasses kernel security — it only executes already-approved
bytecode programs.
"""
from friday_core.kernel.fvpu.opcodes import Opcode, FBCInstruction
from friday_core.kernel.fvpu.program import FBCProgram
from friday_core.kernel.fvpu.context import FVPUContext
from friday_core.kernel.fvpu.interpreter import FVPUInterpreter, FVPUError

__all__ = [
    "Opcode",
    "FBCInstruction",
    "FBCProgram",
    "FVPUContext",
    "FVPUInterpreter",
    "FVPUError",
]
