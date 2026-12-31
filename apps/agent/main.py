"""FRIDAY Realtime Voice Agent.

Connects to self-hosted LiveKit rooms, processes participant microphone streams
via local STT (Whisper), queries local LLM (Ollama/gpt-oss), and plays response
streams back via local TTS (Kokoro).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("baymax-agent")

# Add the backend and workspace root to path to import config and apps
root_dir = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(root_dir / "backend"))
sys.path.append(str(root_dir))
from friday import config

from livekit.agents import JobContext, WorkerOptions, cli
from livekit.plugins import silero
from livekit.agents import voice

from apps.agent.stt_adapter import LocalWhisperSTT
from apps.agent.tts_adapter import LocalKokoroTTS


from livekit.agents import llm
from livekit.agents.utils.aio import ChanClosed
from friday_core.orchestrator import ConversationOrchestrator
import uuid


class BaymaxVoiceLLM(llm.LLM):
    def __init__(
        self,
        orchestrator: ConversationOrchestrator,
        *,
        device_id: uuid.UUID | None = None,
        conversation_id: uuid.UUID | None = None,
    ):
        super().__init__()
        self._orchestrator = orchestrator
        self._device_id = device_id
        self._conversation_id = conversation_id

    def set_mobile_context(
        self,
        *,
        device_id: uuid.UUID | None,
        conversation_id: uuid.UUID | None,
    ) -> None:
        self._device_id = device_id
        self._conversation_id = conversation_id

    @property
    def model(self) -> str:
        return "baymax-orchestrator"

    @property
    def provider(self) -> str:
        return "baymax"

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options = None,
        parallel_tool_calls = None,
        tool_choice = None,
        extra_kwargs = None,
    ) -> llm.LLMStream:
        return BaymaxLLMStream(
            self,
            self._orchestrator,
            chat_ctx,
            device_id=self._device_id,
            conversation_id=self._conversation_id,
        )


class BaymaxLLMStream(llm.LLMStream):
    def __init__(
        self,
        llm_inst: BaymaxVoiceLLM,
        orchestrator: ConversationOrchestrator,
        chat_ctx: llm.ChatContext,
        *,
        device_id: uuid.UUID | None = None,
        conversation_id: uuid.UUID | None = None,
    ):
        from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS
        super().__init__(llm_inst, chat_ctx=chat_ctx, tools=[], conn_options=DEFAULT_API_CONNECT_OPTIONS)
        self._orchestrator = orchestrator
        self._device_id = device_id
        self._conversation_id = conversation_id

    async def _run(self) -> None:
        user_msg = ""
        # Get last user content
        for m in reversed(self._chat_ctx.messages):
            if m.role == "user" and m.content:
                if isinstance(m.content, list):
                    # extract text from content blocks if list
                    user_msg = " ".join([block.text for block in m.content if hasattr(block, "text")])
                else:
                    user_msg = str(m.content)
                break

        if not user_msg:
            return

        from friday_core.event_bus import event_bus
        from friday_core.database import async_session_maker

        # 1. Publish user turn committed event
        try:
            async with async_session_maker() as db:
                await event_bus.publish(
                    event_type="user_turn_committed",
                    payload={"text": user_msg},
                    db=db,
                    device_id=self._device_id,
                    conversation_id=self._conversation_id,
                )
                await db.commit()
        except Exception as e:
            logger.error(f"Failed to publish user_turn_committed event: {e}")

        loop = asyncio.get_running_loop()
        request_id = "lk_" + uuid.uuid4().hex[:12]

        sentences_sent = 0
        def send_chunk(chunk):
            try:
                self._event_ch.send_nowait(chunk)
            except ChanClosed:
                logger.debug("LiveKit output channel closed before final chunk delivery")

        def on_sentence(sent: str):
            nonlocal sentences_sent
            sentences_sent += 1
            chunk = llm.ChatChunk(
                id=request_id,
                delta=llm.ChoiceDelta(role="assistant", content=sent + " ")
            )
            loop.call_soon_threadsafe(send_chunk, chunk)

        # process turn in executor to prevent blocking
        turn_output = await loop.run_in_executor(
            None,
            lambda: self._orchestrator.process_turn(
                user_msg,
                source="phone_voice",
                on_sentence=on_sentence,
                speak=True,
                conversation_id=self._conversation_id,
            )
        )

        if sentences_sent == 0 and turn_output and turn_output.speech_text:
            chunk = llm.ChatChunk(
                id=request_id,
                delta=llm.ChoiceDelta(role="assistant", content=turn_output.speech_text + " ")
            )
            send_chunk(chunk)

        # 2. Publish agent final reply event
        try:
            async with async_session_maker() as db:
                await event_bus.publish(
                    event_type="agent_final",
                    payload={
                        "display_text": turn_output.display_text,
                        "speech_text": turn_output.speech_text,
                        "generation_id": turn_output.generation_id,
                        "thinking": turn_output.thinking
                    },
                    db=db,
                    device_id=self._device_id,
                    conversation_id=self._conversation_id,
                )
                await db.commit()
        except Exception as e:
            logger.error(f"Failed to publish agent_final event: {e}")


# Back-compat aliases.
FridayVoiceLLM = BaymaxVoiceLLM
FridayLLMStream = BaymaxLLMStream
AKVoiceLLM = BaymaxVoiceLLM
AKLLMStream = BaymaxLLMStream


async def _load_room_encryption(room_name: str):
    """Fetch the E2EE shared key `/voice/token` minted for this room, if
    any, and build the `rtc.E2EEOptions` to pass to `ctx.connect()`. Returns
    None (unencrypted) if no key is on file — see the call site for why
    that's a deliberate fail-open, not a bug."""
    import base64

    from livekit import rtc

    from friday_core.database import LiveKitRoomKey, async_session_maker
    from sqlalchemy import select

    try:
        async with async_session_maker() as db:
            result = await db.execute(
                select(LiveKitRoomKey).where(LiveKitRoomKey.room_name == room_name)
            )
            row = result.scalar_one_or_none()
    except Exception:
        logger.exception("Failed to look up the E2EE room key; joining unencrypted")
        return None

    if row is None:
        logger.warning(f"No E2EE key on file for room {room_name}; joining unencrypted")
        return None

    key_bytes = base64.b64decode(row.key_b64)
    key_provider_options = rtc.KeyProviderOptions(shared_key=key_bytes)
    return rtc.E2EEOptions(key_provider_options=key_provider_options)


async def entrypoint(ctx: JobContext):
    logger.info(f"Starting Voice Agent Job (ID: {ctx.job.id}, Room: {ctx.job.room.name})")

    # Load local configuration settings
    cfg_path = Path(__file__).resolve().parent.parent.parent / "backend" / "config.yaml"
    cfg = config.load(str(cfg_path))
    # The media worker owns STT/TTS only. Reasoning, memory and Kernel execution
    # must go through the one API Runtime, including streaming voice turns.
    os.environ.setdefault("FRIDAY_RUNTIME_CLIENT", "true")
    os.environ.setdefault("FRIDAY_RUNTIME_STRICT", "true")

    # 1. Initialize local Voice Activity Detector (Silero VAD)
    logger.info("Loading Silero VAD...")
    vad = silero.VAD.load()

    # 2. Initialize local Speech-to-Text (Whisper STT)
    logger.info("Loading Local Whisper STT...")
    stt_model = LocalWhisperSTT(cfg)

    # 3. Attach to the AUTHORITATIVE runtime (P1.1.3 / DECISION-4).
    #
    # This used to build its own ConversationOrchestrator, which meant a
    # second memory, a second persona, a second set of tool state and a
    # second conversation history. first.talk.md §15 names the result:
    # "Desktop Friday / Phone Friday / LiveKit Friday quietly become three
    # slightly different people."
    #
    # This process is a MEDIA ADAPTER. It carries audio in and renders speech
    # out; it does not own what FRIDAY thinks. If a runtime is already
    # installed in this process it is reused; otherwise one is installed
    # around the orchestrator built here, so whoever comes next shares it
    # rather than making a third.
    from friday_core.realtime.runtime import install as install_runtime, runtime

    conversation_runtime = runtime()
    if conversation_runtime is None:
        logger.info("Installing the authoritative Conversation Runtime...")
        conversation_runtime = install_runtime(ConversationOrchestrator(cfg=cfg))
    else:
        logger.info("Attaching to the existing Conversation Runtime.")
    orchestrator = conversation_runtime
    llm_model = BaymaxVoiceLLM(orchestrator)

    # 4. Initialize local Text-to-Speech (Kokoro ONNX TTS)
    logger.info("Loading Local Kokoro TTS...")
    tts_model = LocalKokoroTTS(cfg)

    # 5. Extract persona description
    instructions = "You are FRIDAY, a helpful AI assistant."
    if orchestrator.persona:
        instructions = orchestrator.persona.system_context(instructions)
        logger.info("Loaded system instructions dynamically from Persona files (soul, profile, growth).")
    else:
        persona_path = Path(__file__).resolve().parent.parent.parent / "persona" / "baymax.txt"
        if persona_path.exists():
            instructions = persona_path.read_text(encoding="utf-8")
            logger.info(f"Loaded instructions from {persona_path}")
        else:
            logger.info("Using fallback instructions.")

    # 6. Instantiate Voice Agent
    agent = voice.Agent(
        stt=stt_model,
        vad=vad,
        llm=llm_model,
        tts=tts_model,
        instructions=instructions,
    )

    # 7. Join LiveKit room, encrypted if the mobile client's /voice/token
    # call minted a shared key for this room (MOBILE-APP-ISSUE.MD P0 #10,
    # "Add E2EE to LiveKit media"). The worker and the mobile client are the
    # only two parties who ever see this key — the LiveKit SFU relays only
    # encrypted frames. If no key is on file (older client, or this worker
    # won the race before the row committed), connect unencrypted rather
    # than block the session — E2EE here is defense-in-depth against a
    # curious/compromised SFU operator, not the device's own auth boundary.
    logger.info("Connecting to LiveKit SFU Room...")
    encryption_options = await _load_room_encryption(ctx.job.room.name)
    await ctx.connect(encryption=encryption_options)

    # The server minted this metadata into the device's short-lived token.
    # It is authoritative only after LiveKit has authenticated the participant.
    device_id = None
    conversation_id = None
    # A job can begin before the participant has appeared in the room map.
    # Wait for LiveKit's authenticated participant instead of racing the map.
    participant = await ctx.wait_for_participant()
    if participant is not None and participant.metadata:
        try:
            metadata = json.loads(participant.metadata)
            device_id = uuid.UUID(metadata["device_id"])
            conversation_id = uuid.UUID(metadata["conversation_id"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            logger.warning("Ignoring invalid mobile participant metadata")
    if (
        participant is None
        or device_id is None
        or conversation_id is None
        or participant.identity != str(device_id)
    ):
        await orchestrator.aclose()
        raise RuntimeError("Refusing voice session without authenticated mobile context")
    llm_model.set_mobile_context(
        device_id=device_id,
        conversation_id=conversation_id,
    )

    # 8. Start AgentSession
    logger.info("Starting Agent Voice Session...")
    session = voice.AgentSession()
    
    # We pass the agent and bind it to the room
    await session.start(agent, room=ctx.room)

    # Keep task alive until LiveKit requests shutdown
    shutdown_event = asyncio.Event()
    ctx.add_shutdown_callback(lambda: shutdown_event.set())
    try:
        await shutdown_event.wait()
    finally:
        await orchestrator.aclose()
        logger.info("Voice Agent session shutdown completed.")


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
