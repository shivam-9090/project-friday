from __future__ import annotations

import sys
import os
import time
import uuid
import datetime
import subprocess
import numpy as np
from pathlib import Path
from types import SimpleNamespace

# Add backend and root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

# Import config and database helpers
from friday import config
from friday_core.database import run_db_sync, async_session_maker, init_db, NightSession
from friday_core.security import NightOpsPolicy
from friday.runners import GitWorktreeManager, DevServiceHealthGuardian


def execute_shell(cmd: str, cwd: Path = ROOT_DIR) -> tuple[str, float, int]:
    start = time.perf_counter()
    try:
        # Use miniconda env python directly
        py_bin = f"{sys.executable}"
        full_cmd = cmd.replace("python", py_bin)
        res = subprocess.run(full_cmd, shell=True, capture_output=True, text=True, cwd=str(cwd), timeout=60)
        output = res.stdout + "\n" + res.stderr
        code = res.returncode
    except subprocess.TimeoutExpired as e:
        output = f"Timeout expired: {e.stdout}\n{e.stderr}"
        code = 124
    except Exception as e:
        output = f"Error: {e}"
        code = 1
    duration = time.perf_counter() - start
    return output.strip(), duration, code


def main():
    print("==================================================")
    print("   STARTING FRIDAY DIAGNOSTIC & BENCHMARK SUITE   ")
    print("==================================================")

    cfg = config.load()
    results = {
        "RED": [],
        "YELLOW": [],
        "GREEN": []
    }

    # 1. DATABASE LATENCY BENCHMARK
    print("\n[1/7] Benchmarking Database Latency...")
    db_ok = False
    db_duration = 0.0
    try:
        async def check_db():
            async with async_session_maker() as session:
                from sqlalchemy import text
                start = time.perf_counter()
                await session.execute(text("SELECT 1"))
                return time.perf_counter() - start
        db_duration = run_db_sync(check_db())
        db_ok = True
    except Exception as e:
        db_error = str(e)

    if not db_ok:
        results["RED"].append({
            "name": "Database Connection",
            "latency": f"N/A (Error)",
            "details": f"Failed to query database: {db_error}"
        })
    elif db_duration > 0.2:
        results["YELLOW"].append({
            "name": "Database Connection",
            "latency": f"{db_duration:.3f}s",
            "details": "Slow connection latency (limit: <0.05s)"
        })
    else:
        results["GREEN"].append({
            "name": "Database Connection",
            "latency": f"{db_duration:.3f}s",
            "details": "Fast connection and response latency"
        })

    # 2. OLLAMA LLM LATENCY & INTELLIGENCE BENCHMARK
    print("[2/7] Benchmarking Ollama LLM (gpt-oss:20b)...")
    llm_ok = False
    llm_duration = 0.0
    llm_reply = ""
    try:
        from friday.brain import Brain
        from friday.tools import ToolRegistry
        start = time.perf_counter()
        brain = Brain(cfg, ToolRegistry(cfg))
        llm_reply = brain.respond("hello")
        llm_duration = time.perf_counter() - start
        llm_ok = True
    except Exception as e:
        llm_error = str(e)

    if not llm_ok:
        results["RED"].append({
            "name": "Ollama LLM (gpt-oss:20b)",
            "latency": "N/A (Error)",
            "details": f"Failed to communicate with local Ollama: {llm_error}"
        })
    elif llm_duration > 15.0:
        results["RED"].append({
            "name": "Ollama LLM (gpt-oss:20b)",
            "latency": f"{llm_duration:.3f}s",
            "details": f"Response took too long (limit: <15s). Reply: '{llm_reply}'"
        })
    elif llm_duration > 6.0:
        results["YELLOW"].append({
            "name": "Ollama LLM (gpt-oss:20b)",
            "latency": f"{llm_duration:.3f}s",
            "details": f"Passed but high latency. Reply: '{llm_reply}'"
        })
    else:
        results["GREEN"].append({
            "name": "Ollama LLM (gpt-oss:20b)",
            "latency": f"{llm_duration:.3f}s",
            "details": f"Highly responsive generation. Reply: '{llm_reply}'"
        })

    # 3. TTS (Kokoro) LATENCY BENCHMARK
    print("[3/7] Benchmarking Kokoro TTS...")
    tts_ok = False
    tts_duration = 0.0
    tts_details = ""
    try:
        from friday.tts import build_tts

        start = time.perf_counter()
        tts = build_tts(cfg)
        provider = getattr(tts, "primary", tts)
        if not hasattr(provider, "_synth_one"):
            raise RuntimeError("selected TTS provider has no synthesis diagnostic hook")
        synthesized = provider._synth_one(
            "system diagnostics check.", provider.speed
        )
        if synthesized is None:
            raise RuntimeError("provider returned no audio")
        samples, sample_rate = synthesized
        samples = np.asarray(samples, dtype=np.float32)
        if samples.size < 32 or not np.isfinite(samples).all():
            raise RuntimeError("provider returned invalid audio samples")
        rms = float(np.sqrt(np.mean(np.square(samples))))
        peak = float(np.max(np.abs(samples)))
        if rms <= 1e-5 or peak <= 1e-4:
            raise RuntimeError(f"provider returned effectively silent audio (rms={rms:.6f})")
        tts_duration = time.perf_counter() - start
        tts_details = (
            f"Generated {len(samples) / sample_rate:.2f}s valid audio "
            f"at {sample_rate}Hz (rms={rms:.4f}, peak={peak:.4f}). "
            "This proves synthesis only; speaker delivery is a separate live check."
        )
        tts_ok = True
    except Exception as e:
        tts_error = str(e)

    if not tts_ok:
        results["RED"].append({
            "name": "Kokoro TTS",
            "latency": "N/A (Error)",
            "details": f"Failed to synthesize audio: {tts_error}"
        })
    elif tts_duration > 4.0:
        results["RED"].append({
            "name": "Kokoro TTS",
            "latency": f"{tts_duration:.3f}s",
            "details": f"{tts_details} Synthesis exceeded the 4.0s limit."
        })
    elif tts_duration > 1.5:
        results["YELLOW"].append({
            "name": "Kokoro TTS",
            "latency": f"{tts_duration:.3f}s",
            "details": f"{tts_details} Synthesis is slightly slow."
        })
    else:
        results["GREEN"].append({
            "name": "Kokoro TTS",
            "latency": f"{tts_duration:.3f}s",
            "details": tts_details
        })

    # 4. STT (Parakeet) LATENCY BENCHMARK
    print("[4/7] Benchmarking Parakeet STT...")
    stt_ok = False
    stt_duration = 0.0
    try:
        from friday.stt import build_stt
        stt = build_stt(cfg)
        dummy_audio = np.zeros(16000, dtype=np.float32)
        start = time.perf_counter()
        stt.transcribe(dummy_audio)
        stt_duration = time.perf_counter() - start
        stt_ok = True
    except Exception as e:
        stt_error = str(e)

    if not stt_ok:
        results["RED"].append({
            "name": "Parakeet STT",
            "latency": "N/A (Error)",
            "details": f"Failed to transcribe audio: {stt_error}"
        })
    elif stt_duration > 4.0:
        results["RED"].append({
            "name": "Parakeet STT",
            "latency": f"{stt_duration:.3f}s",
            "details": "Audio transcription took too long (limit: <4s)"
        })
    elif stt_duration > 1.5:
        results["YELLOW"].append({
            "name": "Parakeet STT",
            "latency": f"{stt_duration:.3f}s",
            "details": "Audio transcription completed but slow"
        })
    else:
        results["GREEN"].append({
            "name": "Parakeet STT",
            "latency": f"{stt_duration:.3f}s",
            "details": "Fast and responsive audio transcription"
        })

    # 5. TOOL CALLING LATENCY BENCHMARK
    print("[5/7] Benchmarking Tool Execution...")
    tool_ok = False
    tool_duration = 0.0
    try:
        from friday.tools import ToolRegistry
        registry = ToolRegistry(cfg)
        # Mock file write
        test_path = ROOT_DIR / "sandbox" / "perf_test.txt"
        test_path.parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        registry.call("save_document", {
            "title": "perf_test",
            "content": "performance testing files",
            "kind": "note"
        })
        tool_duration = time.perf_counter() - start
        # Clean up
        if test_path.exists():
            os.remove(test_path)
        tool_ok = True
    except Exception as e:
        tool_error = str(e)

    if not tool_ok:
        results["RED"].append({
            "name": "Tool Execution",
            "latency": "N/A (Error)",
            "details": f"Failed to call registry tool: {tool_error}"
        })
    elif tool_duration > 1.0:
        results["YELLOW"].append({
            "name": "Tool Execution",
            "latency": f"{tool_duration:.3f}s",
            "details": "Slow tool callback execution (limit: <0.2s)"
        })
    else:
        results["GREEN"].append({
            "name": "Tool Execution",
            "latency": f"{tool_duration:.3f}s",
            "details": "Extremely fast tool callback execution"
        })

    # 6. NIGHTOPS COORDINATOR LATENCY
    print("[6/7] Benchmarking NightOps Coordinator...")
    night_ok = False
    night_duration = 0.0
    try:
        from friday_core.kernel.nightops import NightOpsCoordinator
        coord = NightOpsCoordinator(process_id="perf-worker")
        async def lease_check():
            async with async_session_maker() as session:
                start = time.perf_counter()
                await coord.acquire_mission_lease(session)
                return time.perf_counter() - start
        night_duration = run_db_sync(lease_check())
        night_ok = True
    except Exception as e:
        night_error = str(e)

    if not night_ok:
        results["RED"].append({
            "name": "NightOps Coordinator Lock/Lease",
            "latency": "N/A (Error)",
            "details": f"Failed to lease coordinator: {night_error}"
        })
    elif night_duration > 1.0:
        results["YELLOW"].append({
            "name": "NightOps Coordinator Lock/Lease",
            "latency": f"{night_duration:.3f}s",
            "details": "Slow coordinate lease querying"
        })
    else:
        results["GREEN"].append({
            "name": "NightOps Coordinator Lock/Lease",
            "latency": f"{night_duration:.3f}s",
            "details": "Atomic transaction lease locks acquired instantly"
        })

    # 7. UNIT TESTS HARNESS
    print("[7/7] Running Unit Test Suite One by One...")
    test_files = [
        "tests/test_nightops_schemas.py",
        "tests/test_nightops_policy.py",
        "tests/kernel/test_nightops_coordinator.py",
        "tests/test_night_agent.py",
        "tests/test_nightops_runners.py",
        "tests/test_nightops_tools.py",
        "tests/test_nightops_api.py",
        "tests/test_tts_optimization.py",
        "tests/test_delivery_plan.py",
        "tests/test_tts_delivery.py",
        "tests/test_livekit_tts_adapter.py",
        "tests/test_streaming_stt.py",
        "tests/test_sandboxed_tools.py",
        "tests/test_security.py",
        "tests/test_websocket_security.py",
        "tests/kernel/test_turn_flow.py",
        "tests/kernel/test_compiler.py",
        "tests/kernel/test_executor.py",
        "tests/kernel/test_software_fabric_planner.py",
        "tests/kernel/test_software_fabric_ffmpeg.py",
        "tests/kernel/test_software_fabric_comfyui.py",
        "tests/test_turn_output.py",
        "tests/test_tool_confirmations.py",
        "tests/test_persona_learning.py",
        "tests/test_habits_feedback.py",
        "tests/test_memory_fabric.py",
        "tests/test_memory_controls.py",
        "tests/test_worker_autoresume.py",
        "tests/test_offline_notifications.py",
        "tests/test_backup_restore.py",
        "tests/test_durable_autonomy.py",
    ]

    for test in test_files:
        print(f"  - Running: {test}...")
        output, duration, code = execute_shell(f"python -m pytest {test}")
        test_name = test.split("/")[-1]
        if code == 0:
            if duration > 10.0:
                results["YELLOW"].append({
                    "name": f"Test: {test_name}",
                    "latency": f"{duration:.2f}s",
                    "details": "Test passed but execution is slow"
                })
            else:
                results["GREEN"].append({
                    "name": f"Test: {test_name}",
                    "latency": f"{duration:.2f}s",
                    "details": "Test passed quickly"
                })
        else:
            results["RED"].append({
                "name": f"Test: {test_name}",
                "latency": f"{duration:.2f}s",
                "details": f"Test failed with exit code {code}.\nOutput snippet: {output[:300]}"
            })

    # WRITE issue.md REPORT
    issue_md_path = ROOT_DIR / "issue.md"
    with open(issue_md_path, "w", encoding="utf-8") as f:
        f.write("# Friday Subsystem Diagnostic & Benchmark Report (issue.md)\n\n")
        f.write(f"Generated on: {datetime.datetime.now().isoformat()}\n\n")

        f.write("This report presents the diagnostic check status of every single core component (LLM, TTS, STT, Database, Coordinator, and pytest suites) categorized into **RED** (Failed/Critical), **YELLOW** (Passed but slow), and **GREEN** (Optimal Performance).\n\n")

        f.write("## 🔴 RED (Critical / Failed / Slow)\n")
        if not results["RED"]:
            f.write("*None! All systems functioning correct.*\n\n")
        else:
            for item in results["RED"]:
                f.write(f"### ❌ {item['name']}\n")
                f.write(f"- **Latency/Duration**: {item['latency']}\n")
                f.write(f"- **Details**: {item['details']}\n\n")

        f.write("## 🟡 YELLOW (Passed but Slow / Sub-optimal)\n")
        if not results["YELLOW"]:
            f.write("*None! All components operating at target speed.*\n\n")
        else:
            for item in results["YELLOW"]:
                f.write(f"### ⚠️ {item['name']}\n")
                f.write(f"- **Latency/Duration**: {item['latency']}\n")
                f.write(f"- **Details**: {item['details']}\n\n")

        f.write("## 🟢 GREEN (Optimal / Fast / Passing)\n")
        if not results["GREEN"]:
            f.write("*None!*\n\n")
        else:
            for item in results["GREEN"]:
                f.write(f"### ✓ {item['name']}\n")
                f.write(f"- **Latency/Duration**: {item['latency']}\n")
                f.write(f"- **Details**: {item['details']}\n\n")

    print("\n==================================================")
    print("   DIAGNOSTIC SUITE FINISHED. Report: issue.md    ")
    print("==================================================")


if __name__ == "__main__":
    main()
