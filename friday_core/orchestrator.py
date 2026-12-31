"""Canonical Conversation Orchestrator.

Acts as the single coordinator for the LLM brain, tools registry, long-term
memory (RAG), persona (heartbeats/self-updating notes), skills, and habits.
Every client (desktop assistant, API WebSocket, LiveKit agent, arq background
worker) calls this class to process conversation turns.
"""
from __future__ import annotations

import logging
import json
import sys
from pathlib import Path

# Add backend directory to sys.path so we can import submodules correctly
BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from friday import config
from friday.brain import Brain
from friday.tools import ToolRegistry
from friday.memory import Memory
from friday.persona import Persona
from friday.chief import Chief
from friday.skills import Skills
from friday.habits import Habits
from friday.coder import Coder
from friday.learner import Learner
from friday_core.turn import ToolEvent, TurnOutput

logger = logging.getLogger("friday.orchestrator")


def _turn_output_from_runtime(data: dict) -> TurnOutput:
    tool_events = [
        ToolEvent(
            name=event["name"],
            args=event["args"],
            result=event["result"],
            risk_level=event["risk_level"],
        )
        for event in data.get("tool_events", [])
    ]
    return TurnOutput(
        display_text=data.get("display_text", ""),
        speech_text=data.get("speech_text", ""),
        tool_events=tool_events,
        generation_id=data.get("generation_id", ""),
        thinking=data.get("thinking", ""),
        raw_content=data.get("display_text", ""),
    )


class ConversationOrchestrator:
    """Manages the conversation pipeline, memory, tools, and LLM state."""

    def __init__(self, cfg=None, cfg_path: str | None = None, mcp=None, vision=None, phone=None):
        if cfg is not None:
            self.cfg = cfg
        else:
            self.cfg = config.load(cfg_path)

        # 1. Initialize Memory (Obsidian / pgvector RAG)
        self.memory = None
        if getattr(self.cfg, "memory", None) and self.cfg.memory.enabled:
            self.memory = Memory(self.cfg)
            if getattr(self.cfg.memory, "index_on_start", False):
                import threading
                threading.Thread(target=self.memory.index_vault, name="vault-indexer", daemon=True).start()

        # 2. Initialize Persona (soul.md, profile.md)
        self.persona = None
        if getattr(self.cfg, "persona", None) and self.cfg.persona.enabled:
            self.persona = Persona(self.cfg)

        # 3. Initialize Chief of Staff (goals, routines)
        self.chief = None
        if getattr(self.cfg, "chief", None) and self.cfg.chief.enabled:
            self.chief = Chief(self.cfg)

        # 4. Initialize Skills, Habits, Coder, and Learner
        self.skills = Skills(self.cfg)
        self.habits = Habits(self.cfg)
        self.coder = Coder(self.cfg)
        self.learner = Learner(self.cfg, memory=self.memory)

        # 5. Initialize Tool Registry
        self.tools = ToolRegistry(
            self.cfg, memory=self.memory, mcp=mcp, persona=self.persona,
            vision=vision, chief=self.chief, phone=phone, skills=self.skills,
            coder=self.coder, reflect_fn=self._reflect, learner=self.learner,
            habits=self.habits
        )

        # 6. Initialize Cognitive Runtime Kernel (shadow mode by default)
        # The kernel wraps the ToolRegistry and intercepts every tool call from Brain.
        # Set FRIDAY_KERNEL_MODE=enforce to enable full kernel execution.
        self.kernel = None
        try:
            from friday_core.kernel.runtime import ExecutionKernel
            self.kernel = ExecutionKernel(tools=self.tools, cfg=self.cfg)
            logger.info(f"[orchestrator] Cognitive kernel active (mode: {self.kernel.mode})")
        except Exception as _ke:
            logger.warning(f"[orchestrator] Kernel unavailable, falling back to legacy execution: {_ke}")

        # 7. Initialize LLM Brain — passes kernel for tool-call interception
        self.brain = Brain(
            self.cfg, self.tools, memory=self.memory, persona=self.persona,
            skills=self.skills, habits=self.habits, kernel=self.kernel
        )
        # The registry needs the brain for recall_conversation, and the brain
        # needs the registry to be built first — so the link is closed here,
        # after both exist, rather than passed into either constructor.
        self.tools.brain = self.brain

    async def aclose(self) -> None:
        """Release asynchronous Runtime resources owned by this orchestrator."""
        if self.kernel is not None:
            await self.kernel.aclose()

    def _reflect(self, user_text: str, trace: list[dict], reply: str):
        """Standard self-correction callback for the habits system."""
        if self.habits is not None:
            try:
                self.habits.observe(user_text, trace, reply)
            except Exception:
                pass
        if self.persona is None or not self.persona.enabled or not self.persona.auto_learn:
            return
        try:
            self.persona.learn(user_text, reply, self.brain.simple_chat)
            if self.persona.heartbeat_every and self.brain._turns % self.persona.heartbeat_every == 0:
                summary = self.brain.simple_chat(
                    "in one short lowercase sentence, summarize what the user asked "
                    f"and what was done.\nuser: {user_text}\nfriday: {reply}"
                )
                if summary:
                    self.persona.append_heartbeat(summary)
        except Exception:
            pass

    def process_turn(self, text: str, source: str = "pc",
                     on_sentence=None, speak: bool = True,
                     extra_system: str | None = None,
                     num_predict: int | None = None,
                     conversation_id=None) -> TurnOutput:
        """Single entry point for processing a user utterance/command.

        EVERY client goes through here — desktop voice loop, GUI text box, phone
        chat, LiveKit agent and the REST control plane. Routing a turn any other
        way (e.g. calling Brain.respond directly) skips the kernel TurnContext
        and the FastPath interceptor, so don't.

        Args:
            text: Raw input string from the user.
            source: 'pc' | 'phone' | 'phone_voice' | 'livekit'.
            on_sentence: Optional callback to stream spoken sentences to. When
                supplied, the turn runs in streaming mode.
            speak: Whether the response is meant to be spoken out loud.
            extra_system: Caller-supplied one-turn system note. Overrides the
                default device note (the desktop assistant builds a richer one
                that also carries boss's mood).
            num_predict: Caller-supplied token cap. Overrides the voice default.
            conversation_id: Optional conversation UUID for kernel run records.

        Returns:
            A TurnOutput dataclass object.
        """
        import os
        if os.getenv("FRIDAY_RUNTIME_CLIENT", "false").lower() == "true":
            # Delegate to central API server
            try:
                import requests
                api_url = os.getenv("FRIDAY_RUNTIME_URL", "http://localhost:8000")
                logger.info(f"[orchestrator] Delegating turn to central runtime at: {api_url}")
                payload = {
                    "text": text,
                    "source": source,
                    "speak": speak,
                    "extra_system": extra_system,
                    "num_predict": num_predict,
                    "conversation_id": str(conversation_id) if conversation_id else None,
                }
                request_options = {"json": payload, "timeout": 120}
                service_token = os.getenv("FRIDAY_RUNTIME_SERVICE_TOKEN", "").strip()
                if service_token:
                    request_options["headers"] = {"Authorization": f"Bearer {service_token}"}
                if on_sentence is None:
                    response = requests.post(
                        f"{api_url}/api/v1/process_turn",
                        **request_options,
                    )
                    response.raise_for_status()
                    return _turn_output_from_runtime(response.json())

                final_payload = None
                with requests.post(
                    f"{api_url}/api/v1/process_turn/stream",
                    stream=True,
                    **request_options,
                ) as response:
                    response.raise_for_status()
                    for raw_line in response.iter_lines(decode_unicode=True):
                        if not raw_line:
                            continue
                        event = json.loads(raw_line)
                        if event.get("type") == "sentence":
                            sentence = str(event.get("text", "")).strip()
                            if sentence:
                                on_sentence(sentence)
                        elif event.get("type") == "final":
                            final_payload = event.get("turn")
                        elif event.get("type") == "error":
                            raise RuntimeError(str(event.get("reason", "central Runtime failed")))
                if not isinstance(final_payload, dict):
                    raise RuntimeError("central Runtime stream ended without a final turn")
                return _turn_output_from_runtime(final_payload)
            except Exception as e:
                logger.error(f"[orchestrator] Failed to connect to central runtime: {e}")
                if os.getenv("FRIDAY_RUNTIME_STRICT", "false").lower() == "true":
                    raise RuntimeError("authoritative Runtime is unavailable") from e
                # Desktop development clients may explicitly retain local
                # fallback; media agents set FRIDAY_RUNTIME_STRICT=true.

        # Deterministic wake-word handling. Read from config rather than
        # hardcoded — this used to say "friday" while the desktop loop checked
        # "ak", so which bare name woke her depended on the code path.
        clean_text = (text or "").strip().lower().strip(".!?,… ")
        wake = str(getattr(self.cfg, "wake_word", "") or "").strip().lower()
        if wake and clean_text == wake:
            from friday_core.turn import TurnOutput
            return TurnOutput(display_text="yes?", speech_text="yes?", tool_events=[])

        # Determine voice brevity caps. Streaming needs both a sentence sink from
        # the caller and the llm.stream_speech config switch — the switch stays a
        # global kill-switch so batch-first synthesis can be enforced centrally.
        is_voice = source == "phone_voice"
        is_streaming = speak and on_sentence is not None and bool(
            getattr(self.cfg.llm, "stream_speech", True))

        # ── Kernel turn context ─────────────────────────────────────────────
        # Set unconditionally. Brain._exec_tool passes this straight to
        # kernel.execute_tool_sync, and the policy engine reads user_text off it
        # to recognise a verbal "yes" for R2 tools. Leaving it None means every
        # R2 tool is unapprovable by voice.
        from friday_core.kernel.models import TurnContext
        self.brain._kernel_context = TurnContext(
            source=source if source in ("pc", "phone", "phone_voice", "livekit") else "pc",
            user_text=text,
            conversation_id=conversation_id,
            response_mode="voice" if speak else "text",
        )

        # ── FastPath Interceptor (Phase 4) ──────────────────────────────────
        if self.kernel is not None:
            # Match query and execute via FVM directly
            fastpath_output = self.kernel.execute_fastpath_sync(text, source)
            if fastpath_output is not None:
                logger.info(f"[orchestrator] Bypassed LLM via FastPath for query: {text}")
                return fastpath_output
        # ───────────────────────────────────────────────────────────────────

        # Prepare context hints — a caller-supplied note wins, since clients
        # like the desktop assistant build a richer one (device + mood + brevity).
        if extra_system is not None:
            note = extra_system
        else:
            note_segments = []
            if source == "phone":
                note_segments.append("(boss is on their phone companion app, away from desktop)")
            elif source == "phone_voice":
                note_segments.append("(boss is on their phone companion app via voice, keep it extremely brief)")
                note_segments.append("speak in short natural conversational segments (1 sentence max).")
            note = "\n".join(note_segments) if note_segments else None

        if num_predict is not None:
            cap = int(num_predict)
        else:
            cap = int(getattr(self.cfg.llm, "voice_max_tokens", 110)) if is_voice else None

        # Execute turn
        if is_streaming:
            reply = self.brain.respond_streaming(text, on_sentence, extra_system=note, num_predict=cap)
        else:
            reply = self.brain.respond(text, extra_system=note, num_predict=cap)

        self.brain.trim()
        return reply
