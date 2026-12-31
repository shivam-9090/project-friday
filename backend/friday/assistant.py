"""The main loop. Wires mic -> stt -> wake word -> brain (+memory) -> tts.

Emits events through an optional callback so a GUI can subscribe:

    def on_event(kind, data): ...
    Baymax(on_event=on_event)

  kind      data
  ──────    ─────────────────────────────────────────────
  state     one of: loading|listening|awake|thinking|speaking
  heard     the user's transcribed utterance (str)
  reply     FRIDAY's spoken reply (str)
  info      a status/log line (str)

State machine:
  ASLEEP  : transcribe everything, only react if the wake word is heard.
  AWAKE   : treat each utterance as a command for `conversation_window` secs.
"""
from __future__ import annotations

import re
import threading
import time

from . import config
from . import logbook
from .audio import Microphone
from .brain import Brain
from .delivery import DeliveryPlanner
from friday_core.turn import TurnOutput
from friday_core.observability import (
    adopt, current, install as install_invariants, start_trace)
from friday_core.observability.errors import FridayError
from friday_core.observability.spans import current_span, fail, span
from friday_core.realtime.capture import capture_stream as _capture_stream
from friday_core.voice_contract import VOICE_SYSTEM_PROMPT
from friday_core.orchestrator import ConversationOrchestrator
from .stt import build_stt
from .tools import ToolRegistry
from .tts import TTSDelivery, TTSDeliveryError, build_tts


_EMPTY_SPEECH_FALLBACK = "I finished that, but the details are only available on screen."


class Baymax:
    def __init__(self, cfg_path: str | None = None, on_event=None):
        self.cfg = config.load(cfg_path)
        # logs/ lives next to backend/ (PROJECT-FRIDAY/logs) — track everything
        try:
            self.log = logbook.setup(self.cfg._root.parent)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            self.log = logbook.setup()
        self.wake = self.cfg.wake_word.lower()
        # STT reliably produces near-homophones of the wake word ("friday" ->
        # "freddy" was heard live, and she then introduced HERSELF as freddy).
        # A mis-transcribed wake word is worse than a missed word: the whole
        # utterance is silently dropped and she appears to be ignoring boss.
        # So accept the configured near-homophones as wake words too.
        self.wake_aliases = [
            str(a).lower() for a in (getattr(self.cfg, "wake_aliases", None) or [])
            if str(a).strip()
        ]
        # Word-boundary, not substring: a short wake word ("hey", a previous
        # default) is a literal substring of "they", "obey", "whey", "grey"...
        # A plain `self.wake in text` (the old check here) or
        # `text.find(self.wake)` (the old _strip_wake) would false-trigger a
        # wake on any sentence containing one of those words. Case-insensitive
        # too — Whisper's casing isn't guaranteed to match the lowercased form.
        # Longest-first so "fry day" wins over a bare "day"-style alias and the
        # full matched phrase is what _strip_wake removes.
        variants = sorted({self.wake, *self.wake_aliases}, key=len, reverse=True)
        self._wake_re = re.compile(
            r"\b(?:" + "|".join(re.escape(v) for v in variants) + r")\b", re.IGNORECASE)
        self.window = float(self.cfg.conversation_window)
        # whisper's initial_prompt (stt.prompt — names/jargon so it transcribes them
        # right) can get ECHOED BACK verbatim out of near-silence right after she
        # stops speaking (a known whisper behavior). track its vocabulary so
        # _should_ignore can recognize "shivam, boss." etc as a hallucination of
        # OUR OWN bias prompt, not a real utterance.
        stt_prompt = str(getattr(getattr(self.cfg, "stt", None), "prompt", "") or "")
        self._stt_bias_words = set(re.findall(r"[a-z0-9']+", stt_prompt.lower()))
        self._on_event = on_event or (lambda kind, data: None)
        self._running = False
        self._awake_until = 0.0
        self._speak_lock = threading.Lock()
        self._ambient_on = False
        self._last_reply = ""   # what FRIDAY last said (to detect mic echo)
        self._spoke_at = 0.0
        self._pending_utterance = None  # barge-in speech captured mid-reply -> next command
        # Whether _pending_utterance came from a PROVEN barge-in (BargeMonitor:
        # volume-threshold detection of boss's voice OVER her own) vs. the
        # passive think-listener hot mic (just "whatever the mic picked up
        # while she was thinking/speaking" — could easily be her own reply
        # bleeding back through the speakers, or ambient audio). Only the
        # former should skip _should_ignore()'s echo-filtering.
        self._pending_from_proven_barge = False
        self._think_cap = None          # hot-mic listener that runs while she thinks
        self._last_getknow_at = 0.0     # last time she asked a get-to-know-boss question
        # notification intelligence: per-sender cooldown + dedup state
        self._notif_seen = {}        # src -> (last_announce_at, suppressed_count)
        self._last_notif_at = 0.0
        self._notif_last_sig = ""
        self._notif_last_sig_at = 0.0
        self._brain_lock = threading.Lock()   # serialize brain turns (voice + gui + phone chat)
        self._pending_learned: list = []       # things she explored, to mention when idle
        self.perception_state = ""             # latest live understanding of the screen
        self.mood = ""                         # boss's last-read mood (affective awareness)
        self._mood_at = 0.0
        # voice replies: short + length-capped so they're FAST and gapless (one
        # continuous synth, not choppy multi-sentence network calls)
        self._voice_cap = int(getattr(self.cfg.llm, "voice_max_tokens", 110))
        # Playback-aware source gating (P1.2.4). The text-overlap check in
        # _should_ignore is the LAST line of defence; this is the first, and
        # it knows the one thing text comparison cannot: whether she was
        # actually speaking when the audio arrived.
        try:
            from friday_core.realtime.source_gate import from_config as _gate_cfg
            self._source_gate = _gate_cfg(self.cfg)
        except Exception:  # noqa: BLE001 — never block startup
            self._source_gate = None

        # False-interruption recovery (P1.4.3). The barge monitor fires on
        # ENERGY and has no idea what was said, so "mhm" and "no, stop" look
        # identical to it. This decides which one it was, from the words.
        try:
            from friday_core.realtime.backchannel import from_config as _bc_cfg
            self._interruptions = _bc_cfg(self.cfg)
        except Exception:  # noqa: BLE001
            self._interruptions = None

        # Her OWN listening noises (P1.4.4). Off unless deliberately enabled
        # — DECISION-7, and §11's warning about "the annoying kind" of human.
        try:
            from friday_core.realtime.backchannel_manager import (
                from_config as _bcm_cfg)
            self._backchannels = _bcm_cfg(self.cfg)
        except Exception:  # noqa: BLE001
            self._backchannels = None

        # Pre-rendered conversational openers that cover the cascade's dead air.
        try:
            from .openers import from_config as _openers_from_config
            self._openers = _openers_from_config(self.cfg, self.tts)
        except Exception:  # noqa: BLE001 — never let a nicety break startup
            self._openers = None

        self._emit("state", "loading")
        self._emit("info", "loading components...")

        # Build MCP
        self.mcp = None
        if getattr(self.cfg, "mcp", None) and self.cfg.mcp.enabled:
            self.mcp = self._build_mcp()

        # Build Vision
        self.vision = None
        if getattr(self.cfg, "vision", None) and self.cfg.vision.enabled:
            from .vision import Vision
            self.vision = Vision(self.cfg)

        # Build Phone Hub
        self.phone = None
        if getattr(self.cfg, "phone", None) and self.cfg.phone.enabled:
            from .phone import PhoneHub
            self.phone = PhoneHub(self.cfg, on_event=self._emit, chief=None,
                                  on_notification=self._announce_notification)
            self.phone.on_chat = self._phone_chat
            self.phone.start()

        # Initialize the AUTHORITATIVE runtime (P1.1.3 / DECISION-4).
        # The desktop loop is the richest entry point — it owns the mic, the
        # camera and the phone hub — so it installs the runtime the rest of
        # this process shares. Anything else that needs a brain attaches to
        # this one rather than building a second.
        from friday_core.realtime.runtime import (
            install as install_runtime, runtime as shared_runtime)

        _existing = shared_runtime()
        if _existing is None:
            _existing = install_runtime(ConversationOrchestrator(
                cfg=self.cfg,
                mcp=self.mcp,
                vision=self.vision,
                phone=self.phone,
            ))
        self.orchestrator = _existing

        # This process is a DEVICE holding a conversation, not a conversation
        # in itself (P1.5.1, `first.talk.md` §16). Attaching here is what makes
        # the desktop's turns part of something a phone can pick up: without
        # it the handoff carries a conversation id and an empty transcript,
        # which answers "continue" with "continue what?".
        # Long tools run detached and report back (P1.4.5). The runner is the
        # tool registry's — every tool call already goes through it, and a
        # second runner here would sit reporting the results of missions
        # nobody started. Set HERE, after the orchestrator exists: reading it
        # earlier is an AttributeError at boot that no unit test sees, because
        # every harness builds this object with object.__new__ and assigns the
        # attributes it needs in whatever order it likes.
        self._missions = getattr(getattr(self.orchestrator, "tools", None),
                                 "missions", None)

        # Fold observations into the ledger (Phase 2 Workstream C). Measured
        # live and found missing: tool calls published to the bus and NOTHING
        # subscribed, so every belief the epistemic layer was built to hold
        # was never written. Built, tested, and reached by nothing — for the
        # fifth time in this project, and the reason the audit now checks for
        # it rather than trusting it.
        try:
            from friday_core.cognition.bridge import install as install_bridge

            install_bridge()
        except Exception:  # noqa: BLE001
            pass

        # Tell the body schema what she currently has (P3.1.2). Without this
        # the body is empty, every faculty reads as impaired, and the context
        # detector has nothing to work from.
        try:
            from friday_core.life.body import Faculty, body as _body

            _device = str(getattr(self.cfg, "device_id", "office-pc"))
            _body().attach(Faculty.HANDS, _device)
            _body().attach(Faculty.HEARING, _device)
            _body().attach(Faculty.SPEECH, _device)
        except Exception:  # noqa: BLE001
            pass

        # Locate her once at startup, not only on the first voice tick. The
        # text path never ticks, so without this the context stayed UNKNOWN
        # for typed and phone turns — and UNKNOWN is deliberately the
        # strictest column.
        self._update_context()

        self.session = None
        try:
            self.session, _handoff = self.orchestrator.attach(
                device_id=str(getattr(self.cfg, "device_id", "desktop")))
        except Exception:  # noqa: BLE001 — never block startup
            self.session = None
        
        # Wire back-references for backwards compatibility
        self.memory = self.orchestrator.memory
        self.persona = self.orchestrator.persona
        self.chief = self.orchestrator.chief
        self.skills = self.orchestrator.skills
        self.habits = self.orchestrator.habits
        self.coder = self.orchestrator.coder
        self.learner = self.orchestrator.learner
        self.tools = self.orchestrator.tools
        self.brain = self.orchestrator.brain

        if self.phone is not None:
            self.phone.chief = self.chief

        self.mic = Microphone(self.cfg)
        # Preemptive generation (P1.3.2). The microphone ticks; this decides
        # whether a stable transcript is worth spending GPU on, and the budget
        # decides when to stop deciding (L7).
        try:
            from friday_core.realtime.preemptive import from_config as _preemptive_cfg
            self._preemptive = _preemptive_cfg(self.cfg, runner=self._speculate)
            self.mic.on_draft_stable = self._maybe_speculate
        except Exception:  # noqa: BLE001 — never block startup
            self._preemptive = None
        self.stt = build_stt(self.cfg)
        self.tts = build_tts(self.cfg)
        self.delivery_planner = DeliveryPlanner.from_config(self.cfg.tts)
        if self.chief is not None:
            self._start_scheduler()
        if (getattr(getattr(self.cfg, "exploration", None), "enabled", False)
                and getattr(getattr(self.cfg, "web", None), "enabled", True)):
            self._start_explore()
        if getattr(getattr(self.cfg, "perception", None), "enabled", False) and self.vision is not None:
            self._start_perception()
        # proactive companion mode: THIS is what lets her talk first — offer
        # suggestions, share what she's learned, ask about you. previously this
        # only ever turned on via a GUI toggle nobody was flipping, so headless/
        # voice-only runs never got a word out of her unless spoken to first.
        pc = getattr(self.cfg, "proactive", None)
        if getattr(pc, "enabled", True):
            self.start_ambient(float(getattr(pc, "interval", 90)))
        # warm the brain into VRAM now so the FIRST command is fast (not a ~9s reload),
        # and pre-connect the NDI camera so the first "see me" works first try.
        threading.Thread(target=self._warmup, daemon=True).start()
        self._emit("info", "ready.")

    # ── autonomous exploration: friday learns on her OWN when idle ──────────
    def _start_explore(self):
        self._explore_on = True
        threading.Thread(target=self._explore_loop, daemon=True).start()
        self.log.info("[explore] self-learning loop on")

    def _pick_topic(self) -> str:
        """Choose what to learn next: drain the curiosity queue first, else ask
        herself what's worth learning for boss right now (self-directed)."""
        t = self.learner.next_topic()
        if t:
            return t
        ctx = ""
        if self.persona is not None:
            from .persona import _read
            ctx = (_read(self.persona.growth_path) + "\n" + _read(self.persona.profile_path))[:1500]
        try:
            out = (self.brain.simple_chat(
                "based on what you know about boss below, name ONE specific concept, skill or topic "
                "worth learning right now to help him or grow your own knowledge (a maths/physics "
                "idea, a library, a technique, etc). reply with JUST the topic. if nothing comes to "
                "mind, reply exactly NONE.\n\n" + ctx) or "").strip()
        except Exception:  # noqa: BLE001
            return ""
        if not out or out.upper().startswith("NONE") or len(out) > 80:
            return ""
        return out.strip().strip(".")

    def _explore_loop(self):
        ec = getattr(self.cfg, "exploration", None)
        interval = float(getattr(ec, "interval", 1800))
        max_per_day = int(getattr(ec, "max_per_day", 6))
        day, count = "", 0
        while getattr(self, "_explore_on", False):
            time.sleep(interval)
            if not getattr(self, "_explore_on", False) or self._is_awake():
                continue  # don't explore mid-conversation
            today = time.strftime("%Y-%m-%d")
            if today != day:
                day, count = today, 0
            if count >= max_per_day:
                continue
            topic = self._pick_topic()
            if not topic:
                continue
            count += 1
            try:
                # no _brain_lock: learner uses its own LLM client and doesn't touch
                # the conversation history — holding it would block boss's voice turns
                # for the whole ~30s web+LLM exploration.
                msg = self.learner.learn(topic, log=logbook.event)
                if self.chief is not None:
                    self.chief.log("learned", topic)
                self.log.info(f"[explore] {msg}")
                self._pending_learned.append(msg)   # offer it to boss when he's idle
                self._pending_learned = self._pending_learned[-5:]
            except Exception as e:  # noqa: BLE001
                self.log.info(f"[explore] failed: {e}")

    # ── real-time perception: watch the screen live, react to events ─────────
    def _start_perception(self):
        self._perceive_on = True
        threading.Thread(target=self._perception_loop, daemon=True).start()
        self.log.info("[perception] live screen perception on")

    def _perception_loop(self):
        pc = getattr(self.cfg, "perception", None)
        poll = float(getattr(pc, "poll", 3))
        thr = float(getattr(pc, "change_threshold", 0.06))
        ucd = float(getattr(pc, "understand_cooldown", 18))
        acd = float(getattr(pc, "alert_cooldown", 45))
        last_sig = None
        last_understand = last_alert = 0.0
        last_alert_txt = ""
        prompt = (
            "you are FRIDAY watching boss's screen live. in ONE short line, say what's on screen "
            "now. if something JUST happened that he'd want to know immediately — an error or "
            "exception, a build/test finishing (say pass or fail), a crash, a long task completing, "
            "a warning or popup — start the line with 'ALERT: '. otherwise just describe it plainly.")
        while getattr(self, "_perceive_on", False):
            time.sleep(poll)
            if not getattr(self, "_perceive_on", False):
                continue
            try:
                frame = self.vision._grab_screen(1)
            except Exception:  # noqa: BLE001
                frame = None
            if frame is None:
                continue
            sig = self.vision._sig(frame)
            changed = self.vision._diff(last_sig, sig)
            last_sig = sig
            now = time.time()
            # cheap gate: only "look closely" when something actually changed + not too often
            if changed < thr or (now - last_understand) < ucd or self._is_awake():
                continue
            last_understand = now
            try:
                state = (self.vision._describe([frame], prompt) or "").strip()
            except Exception:  # noqa: BLE001
                continue
            if not state:
                continue
            self.perception_state = state
            self.log.info(f"[perceive] {state[:140]}")
            if state.upper().startswith("ALERT"):
                txt = state.split(":", 1)[1].strip() if ":" in state else state
                if (now - last_alert) >= acd and txt[:40].lower() != last_alert_txt[:40].lower():
                    last_alert, last_alert_txt = now, txt
                    self._speak("[serious] boss, " + txt)

    def _warmup(self):
        # Invariant checking is on from the first turn: an assertion that only
        # runs in tests cannot catch a regression that ships (L1).
        install_invariants()
        # Publish this process's spans to the shared store. The voice loop runs
        # in server.py while the trace viewer lives in the uvicorn process, so
        # without this every voice turn is recorded somewhere the viewer cannot
        # read — a black box only one process can open is not a black box.
        try:
            from friday_core.observability.sink import install as install_sink
            if install_sink():
                self.log.info("[observability] traces shared with the dashboard")
            else:
                self.log.info("[observability] shared trace store unavailable; "
                              "traces stay local to this process")
        except Exception as exc:  # noqa: BLE001 — never block startup
            self.log.info(f"[observability] shared trace store off: {exc}")
        self.log.info("[warmup] preloading brain + camera…")
        try:
            if getattr(self, "_openers", None) is not None:
                self._openers.warm()      # background; a few hundred ms per phrase
            self.brain.preload()
            # Don't claim residency without checking it. If the GPU is already
            # full, ollama silently runs the overflow layers on the CPU and
            # every reply becomes several times slower with no error anywhere —
            # measured here at 58% VRAM / 42% CPU, turns going ~9s -> 50s+.
            # Saying so is the difference between "the GPU is busy" and the
            # user concluding the assistant is broken.
            res = self.brain.vram_residency()
            if res is None:
                self.log.info("[warmup] brain preloaded (vram residency unknown)")
            else:
                vram, total = res
                pct = round(100 * vram / total)
                if pct >= 99:
                    self.log.info("[warmup] brain resident in vram")
                else:
                    msg = (f"[warmup] SLOW: only {pct}% of the brain fits in VRAM "
                           f"({vram / 1e9:.1f}/{total / 1e9:.1f} GB) — the rest runs on CPU, "
                           f"so replies will be several times slower. Free GPU memory "
                           f"(another job may be holding it) and restart.")
                    self.log.warning(msg)
                    self._emit("info", f"gpu busy — brain only {pct}% in vram, replies will be slow")
        except Exception as e:  # noqa: BLE001
            self.log.info(f"[warmup] brain preload failed: {e}")
        if self.vision is not None:
            try:
                self.vision.warmup()
            except Exception:  # noqa: BLE001
                pass

    # ── chief routines scheduler ──────────────────────────────────────────
    def _start_scheduler(self):
        self._sched_on = True
        threading.Thread(target=self._scheduler_loop, daemon=True).start()

    def _scheduler_loop(self):
        c = self.cfg.chief
        fired: set = set()
        # None -> runs once shortly after startup, then every interval. NOTE:
        # time.monotonic()'s zero point is NOT process/boot start on every
        # platform, so a 0.0 sentinel compared against it can silently fail
        # to ever fire on a freshly-booted machine (monotonic() can already
        # exceed 0.0 by more than the interval) — None avoids that entirely.
        last_reconcile: float | None = None
        reconcile_every_s = float(getattr(self.cfg.memory, "reconcile_interval_hours", 6)) * 3600
        while getattr(self, "_sched_on", False):
            # Memory dual-write drift reconciliation — deliberately BEFORE the
            # worker_active check below. That check exists so only one of
            # {this loop, the background worker's cron} fires reminders and
            # routines (firing both would double-send them). Reconciliation
            # has no such conflict — it's idempotent and safe to run from
            # either or both processes — so it must not be skipped just
            # because a worker happens to be handling reminders right now.
            if (self.memory is not None and reconcile_every_s > 0
                    and (last_reconcile is None
                         or (time.monotonic() - last_reconcile) >= reconcile_every_s)):
                last_reconcile = time.monotonic()
                try:
                    report = self.memory.reconcile_drift()
                    if report["drifted"] or report["orphaned"]:
                        logbook.event("memory-reconcile",
                                      f"reindexed={report['reindexed']} "
                                      f"orphans_cleared={report['orphans_cleared']}")
                except Exception as e:  # noqa: BLE001
                    logbook.event("memory-reconcile-failed", str(e))

            # Check if background worker is active via Redis
            worker_active = False
            try:
                import redis
                r_client = redis.Redis(host=self.cfg.redis.host, port=self.cfg.redis.port, decode_responses=True)
                if r_client.get("friday:worker_heartbeat") == "active":
                    worker_active = True
            except Exception:
                pass

            if worker_active:
                time.sleep(10)
                continue

            now = time.localtime()
            day = time.strftime("%Y-%m-%d", now)
            hm = time.strftime("%H:%M", now)
            dow_hm = time.strftime("%a %H:%M", now).lower()
            plan = [("morning", getattr(c, "morning_brief_at", "")),
                    ("night", getattr(c, "night_report_at", ""))]
            for name, at in plan:
                if at and hm == at and (day, name) not in fired:
                    fired.add((day, name))
                    self._run_routine(name)
            wk = getattr(c, "weekly_review_at", "")
            if wk and dow_hm == wk.lower() and (day, "weekly") not in fired:
                fired.add((day, "weekly"))
                self._run_routine("weekly")
            # user reminders / cron jobs
            try:
                for r in self.chief.due_reminders():
                    self._speak("[neutral] boss, reminder: " + r["text"])
            except Exception:  # noqa: BLE001
                pass
            # pomodoro / focus timer elapsed
            try:
                done = self.chief.focus_elapsed()
                if done:
                    t = f" on {done['task']}" if done.get("task") else ""
                    self._speak(f"[happy] time, boss — that's {done['minutes']} minutes{t} done. "
                                "take a 5-minute break?")
            except Exception:  # noqa: BLE001
                pass
            time.sleep(15)

    def _today_observations(self) -> str:
        """Everything FRIDAY noticed/did today (journal) — material for reflection."""
        parts: list[str] = []
        if self.chief is not None:
            try:
                import datetime as _d
                since = _d.datetime.combine(_d.date.today(), _d.time.min)
                for e in self.chief._events_since(since)[-80:]:
                    parts.append(f"- {e.get('kind', '')}: {e.get('text', '')}")
            except Exception:  # noqa: BLE001
                pass
        return "\n".join(parts)[:2200]

    def _recent_style_samples(self, n: int = 15) -> str:
        """Raw things boss actually said recently — for LANGUAGE STYLE learning
        (not content). Pulled straight from live conversation history, not stored
        anywhere extra: how he phrases things drifts, so only the recent window
        matters."""
        try:
            texts = [m["content"] for m in self.brain.messages
                    if m.get("role") == "user" and m.get("content")]
        except Exception:  # noqa: BLE001
            return ""
        return "\n".join(f"- {t[:160]}" for t in texts[-n:])

    def _maybe_get_to_know(self) -> str:
        """A get-to-know-boss question — curiosity about HIM, distinct from
        learner.py's topic curiosity (which researches THINGS). This is what
        makes the proactive loop feel like a relationship growing, not just an
        assistant that occasionally pipes up with news. Returns '' if there's
        nothing worth asking right now (she already knows him well enough, or
        it's not a natural moment)."""
        if self.persona is None:
            return ""
        from .persona import _read
        profile = _read(self.persona.profile_path)
        growth = _read(self.persona.growth_path)
        prompt = (
            "you are FRIDAY, boss's personal assistant — genuinely curious about him as a "
            "person, not just his tasks. below is everything you currently know about him.\n\n"
            f"profile:\n{profile}\n\ngrowth notes:\n{growth}\n\n"
            "if there's a natural, light, non-intrusive question you could ask him RIGHT NOW to "
            "get to know him better — something you genuinely don't know yet, and this is a "
            "reasonable idle moment (not mid-task) — ask ONE short casual question, starting "
            "with 'boss,'. don't ask something you already have an answer for above. if nothing "
            "comes to mind or you already know him well on this front, reply EXACTLY: NOTHING."
        )
        try:
            out = (self.brain.simple_chat(prompt) or "").strip()
        except Exception:  # noqa: BLE001
            return ""
        if not out or out.upper().strip(". ") == "NOTHING" or len(out) > 220:
            return ""
        return out

    def _reflect(self) -> str:
        """Grow: distill today into FRIDAY's evolving understanding of boss —
        both what she knows about him AND how he actually talks.
        NOTE: must NOT take _brain_lock — the `reflect_now` tool calls this from
        INSIDE a brain turn (which already holds the lock), and threading.Lock is
        not reentrant → it would deadlock. simple_chat is stateless, so it's safe
        to run without the lock."""
        if self.persona is None:
            return "reflection isn't available."
        msg = self.persona.reflect(self.brain.simple_chat, self._today_observations(),
                                   style_samples=self._recent_style_samples())
        self.log.info(f"[growth] {msg}")
        return msg

    # ── affective awareness: read boss's mood, adapt her tone ───────────────
    def _update_mood(self):
        if self.vision is None:
            return
        try:
            m = self.vision.read_mood()
            if m and m != "unknown":
                self.mood, self._mood_at = m, time.time()
                self.log.info(f"[mood] {m}")
        except Exception:  # noqa: BLE001
            pass

    def _mood_note(self) -> str | None:
        if not self.mood or (time.time() - self._mood_at) > 900:  # stale after 15 min
            return None
        return (f"(boss currently looks {self.mood}. adapt to it: if he seems tired, stressed, sad "
                f"or frustrated be gentle, warm and brief; if focused, keep it minimal and don't "
                f"chatter; if upbeat, match his energy.)")

    def _turn_note(self, source: str) -> str | None:
        """Per-turn system context: which device + boss's current mood. Mood comes
        from the PC camera, so only attach it for PC turns — if he's on the phone he
        isn't in front of that camera, and a stale read would mislead her."""
        notes = [self._DEVICE_NOTE.get(source)]
        if source == "pc":
            notes.append(self._mood_note())
        parts = [n for n in notes if n]
        return "\n".join(parts) or None

    # ── self-improvement: turn her own successful procedures into skills ─────
    def _spawn_skill_learn(self, user_text: str):
        """After a turn, if it was a real multi-step procedure, learn it as a skill
        in the BACKGROUND (no latency hit) so she's faster/surer next time."""
        if self.skills is None:
            return
        if not getattr(getattr(self.cfg, "self_improve", None), "enabled", True):
            return
        trace = list(getattr(self.brain, "last_trace", []))
        if len(trace) < 2 or not any(t.get("name") == "run_shell" for t in trace):
            return  # only genuine multi-step shell procedures are worth a skill
        threading.Thread(target=self._maybe_learn_skill, args=(user_text, trace), daemon=True).start()

    def _maybe_learn_skill(self, user_text: str, trace: list):
        try:
            tr = "\n".join(
                f"- {t['name']}({str(t['args'])[:160]}) -> {str(t['result'])[:160]}" for t in trace)
            prompt = (
                "you are FRIDAY. you just finished a task for boss and want to LEARN from it so you're "
                "faster and more reliable next time.\n\n"
                f"he asked: {user_text}\n\nwhat you actually did (tool calls in order):\n{tr}\n\n"
                f"skills you ALREADY have:\n{self.skills.list_text()}\n\n"
                "if this was a REUSABLE procedure worth saving as a NEW skill (a setup/build/config/"
                "deploy you'd plausibly do again) AND you don't already have it, output STRICT JSON: "
                "{\"name\": short-kebab-name, \"description\": one line when to use it, \"steps\": the "
                "concrete steps WITH the exact commands that worked}. otherwise output exactly NONE.")
            out = (self.brain.simple_chat(prompt) or "").strip()
            if out.upper().startswith("NONE"):
                return
            from .coder import _extract_json
            spec = _extract_json(out)
            if not spec or not spec.get("name") or not spec.get("steps"):
                return
            steps = spec["steps"]
            if isinstance(steps, list):
                steps = "\n".join(str(s) for s in steps)
            self.skills.add(spec["name"], steps, spec.get("description", ""))
            self.log.info(f"[self-improve] learned skill from doing: {spec['name']}")
        except Exception as e:  # noqa: BLE001
            self.log.info(f"[self-improve] skill distill skipped: {e}")

    def _run_routine(self, name: str):
        try:
            if name == "morning":
                self._speak("[calm] " + self.chief.daily_brief())
            elif name == "night":
                self._speak("[calm] " + self.chief.night_report())
                if self.habits is not None:
                    try:
                        self.chief.log("patterns", self.habits.digest())
                    except Exception:  # noqa: BLE001
                        pass
                self._reflect()   # grow from the day before sleeping
            elif name == "weekly":
                text = self.chief.weekly_review()
                self.tools.call("save_document", {"title": "weekly review", "content": text, "kind": "review"})
                self._speak("[calm] boss, your weekly review is ready and saved in friday-notes.")
        except Exception:  # noqa: BLE001
            pass

    def _build_mcp(self):
        """Start the configured add-on (MCP) servers and wait for them."""
        from .mcp_client import build_manager

        mgr = build_manager(self.cfg)
        self._emit("info", f"starting mcp servers: {list(mgr.servers_cfg)}")
        mgr.start()
        return mgr

    # ── events ────────────────────────────────────────────────────────────
    # Local event kind -> event-bus event type. The API /ws handler already
    # translates these back into the HUD's legacy message shapes, so publishing
    # here is what makes the desktop HUD (which now connects to the API on :8000)
    # see the voice loop's activity.
    _BUS_EVENT_TYPES = {
        "heard": "user_turn_committed",
        "reply": "agent_final",
        "state": "listening",
    }

    def _emit(self, kind: str, data):
        try:
            self._on_event(kind, data)
        except Exception:  # noqa: BLE001 — never let a UI bug kill the loop
            pass
        # mirror the live conversation to the phone app so its chat screen follows
        # along with voice turns too (heard / reply / state)
        ph = getattr(self, "phone", None)
        if ph is not None and kind in ("heard", "reply", "state"):
            try:
                ph.push_event(kind, data)
            except Exception:  # noqa: BLE001
                pass
        self._publish_to_bus(kind, data)

    def _publish_to_bus(self, kind: str, data) -> None:
        """Mirror a UI event onto the durable event bus (best-effort).

        Every client that isn't in this process — the QML HUD, a second phone,
        the dashboard — reads from the bus, not from GuiHub. Failures here are
        swallowed: a Redis outage must never stop the voice loop.
        """
        event_type = self._BUS_EVENT_TYPES.get(kind)
        if event_type is None:
            return

        text = str(data)
        if kind == "heard":
            payload = {"text": text}
        elif kind == "reply":
            payload = {"display_text": text, "speech_text": text}
        else:
            payload = {"state": text}

        def work():
            try:
                from friday_core.database import run_db_sync, async_session_maker
                from friday_core.event_bus import event_bus

                async def _pub():
                    async with async_session_maker() as db:
                        await event_bus.publish(event_type=event_type, payload=payload, db=db)
                        await db.commit()

                run_db_sync(_pub())
            except Exception:  # noqa: BLE001 — bus is best-effort
                pass

        threading.Thread(target=work, daemon=True).start()

    # ── helpers ───────────────────────────────────────────────────────────
    def _strip_wake(self, text: str) -> str:
        match = self._wake_re.search(text)
        after = text[match.end():] if match else text
        return re.sub(r"^[\s,.:!?-]+", "", after).strip()

    def _normalize_wake(self, text: str) -> str:
        """Rewrite near-homophones of the wake word back to the wake word.

        Applied to the transcript before anything else sees it. Waking on an
        alias is not enough on its own: the mis-transcribed name still travels
        into the conversation the model reads, and it will happily adopt it —
        live, "friday" was heard as "freddy" and she then answered "what's
        your name?" with "my name is freddy". Normalizing here means the wrong
        name never enters her context or the logs in the first place.
        """
        if not text or not self.wake_aliases:
            return text
        alts = "|".join(re.escape(a) for a in sorted(self.wake_aliases, key=len, reverse=True))
        return re.sub(rf"\b(?:{alts})\b", self.wake, text, flags=re.IGNORECASE)

    def _is_awake(self) -> bool:
        return time.time() < self._awake_until

    # common whisper hallucinations on near-silence / noise
    _HALLUCINATIONS = {
        "you", "thank you", "thanks", "thanks for watching", "thank you for watching",
        "bye", "bye bye", "see you", "see you next time", "please subscribe", "okay",
        "ok", "yeah", "hmm", "uh", "um", "so", ".", "the", "i", "...",
    }

    def _should_ignore(self, text: str, from_barge: bool = False) -> str | None:
        """Drop whisper hallucinations and echoes of FRIDAY's own voice. Returns a
        short REASON when ignoring (logged), or None to let the command through.

        Important: this used to be too aggressive (45% word overlap within 12s),
        which silently ate REAL commands that happened to reuse her words. Now it
        only filters SHORT clips right after she spoke — a genuine, longer command
        always gets through."""
        t = text.strip().lower().strip(".!?,… ")
        if not t:
            return "empty"
        if t in self._HALLUCINATIONS:
            return "whisper hallucination"
        # a captured barge-in already PROVED it's his voice over her echo — the
        # cooldown/echo heuristics below would wrongly eat it (it was recorded
        # while/just after she spoke by design). only the checks above apply.
        if from_barge:
            return None

        # Playback-aware source gating (P1.2.4), consulted BEFORE the text
        # heuristics below. It knows the one thing text comparison cannot:
        # whether she was actually speaking when this audio arrived. Leading
        # with text overlap is why the old filter needed a 5-second window and
        # still let echoes through — by then you have already transcribed your
        # own voice and are guessing.
        gate = getattr(self, "_source_gate", None)
        if gate is not None:
            # Judged against the moment the audio ENDED. Live, "you're
            # shivam, boss." came back as "you're shivin" and was accepted as
            # a user turn, because by the time _should_ignore ran the echo
            # tail had elapsed. She then answered her own reply.
            verdict = gate.classify(
                transcript=t,
                captured_at=getattr(self, "_captured_at", None))
            if not verdict.accept:
                return f"source gate: {verdict.reason}"
        # deaf window right after she speaks -> almost certainly the echo tail
        if time.time() - self._spoke_at < float(getattr(self.cfg.audio, "speech_cooldown", 0.7)):
            return "post-speech cooldown"
        # STT bias-prompt echo: whisper hallucinating fragments of OUR OWN
        # stt.prompt bias text (e.g. "shivam, boss." from "...shivam, boss...")
        # out of near-silence. only guard the vulnerable window right after she
        # talks — a genuine LATER command that happens to reuse these words
        # (someone's actual name, "github", "python"...) always gets through.
        if self._stt_bias_words and (time.time() - self._spoke_at) < 4.0:
            bwords = set(re.findall(r"[a-z0-9']+", t))
            if len(bwords) >= 2 and bwords.issubset(self._stt_bias_words):
                return "stt bias-prompt echo"
        # her own voice echoing back is only plausible soon after she spoke.
        # we filter short clips with moderate overlap, or longer clips with high overlap.
        if self._last_reply and (time.time() - self._spoke_at) < 5:
            words = set(re.findall(r"[a-z']+", t))
            rwords = set(re.findall(r"[a-z']+", self._last_reply))
            if words:
                ov = len(words & rwords) / len(words)
                nwords = len(t.split())
                is_echo = (ov >= 0.65) if nwords <= 6 else (ov >= 0.8)
                if is_echo:
                    return f"echo {(time.time() - self._spoke_at):.1f}s ago, {int(ov * 100)}% overlap"
            if len(t) >= 10 and t in self._last_reply:
                return "echo (fragment of her reply)"
        return None

    _EMOTION_TAG = re.compile(
        r"^\s*[\[(]\s*(happy|excited|calm|serious|sad|curious|neutral|thinking)\s*[\])]\s*",
        re.IGNORECASE,
    )

    def _parse_emotion(self, text: str):
        """Pull an optional leading [emotion] tag the model may add to colour TTS."""
        m = self._EMOTION_TAG.match(text)
        if m:
            return m.group(1).lower(), text[m.end():].strip()
        return None, text

    def _stream_ok(self) -> bool:
        # Streams the spoken reply sentence-by-sentence as the LLM generates it
        # (Brain.respond_streaming -> _stream_speak), so FRIDAY starts talking
        # within ~1s of the model producing its first sentence instead of
        # waiting for the ENTIRE reply to finish generating AND the entire
        # reply to finish synthesizing before any audio plays. This used to be
        # hardcoded off ("batch-first") regardless of config — the config
        # option's own comment already documented streaming as the fast path
        # ("feels instant... set false for the old behaviour"), so honor it.
        configured = bool(getattr(self.cfg.llm, "stream_speech", True))
        supported = bool(getattr(getattr(self, "tts", None), "supports_streaming", True))
        return configured and supported

    def _make_monitor(self):
        """A barge-in monitor (or None if disabled) — lets boss cut her off. With
        barge_capture on it also RECORDS what he said over her, so the interruption
        itself becomes the next command (no repeating yourself)."""
        if not getattr(self.cfg.audio, "barge_in", False):
            return None
        from .audio import BargeMonitor
        return BargeMonitor(
            int(self.cfg.audio.sample_rate),
            factor=float(getattr(self.cfg.audio, "barge_factor", 2.3)),
            min_speech=float(getattr(self.cfg.audio, "barge_min_speech", 0.28)),
            capture=bool(getattr(self.cfg.audio, "barge_capture", True)),
            silence_seconds=float(getattr(self.cfg.audio, "silence_seconds", 1.0)),
            max_capture=float(getattr(self.cfg.audio, "barge_capture_max", 12)),
        )

    def _start_think_listener(self):
        """Keep the mic hot while she thinks — she used to be DEAF between hearing
        you and speaking, so '...and also check the logs' fell into dead air."""
        if not bool(getattr(self.cfg.audio, "listen_while_thinking", True)):
            return
        from .audio import ThinkListener
        self._think_cap = ThinkListener(
            int(self.cfg.audio.sample_rate),
            silence_rms=float(getattr(self.cfg.audio, "silence_rms", 0.010)),
            silence_seconds=float(self.cfg.audio.silence_seconds),
            max_seconds=10.0,
            min_seconds=float(self.cfg.audio.min_seconds),
        )
        self._think_cap.start()

    def _harvest_think(self):
        """She's about to speak (or the turn ended) — stop the think-window
        listener and queue anything boss said meanwhile as the next command."""
        cap, self._think_cap = getattr(self, "_think_cap", None), None
        if cap is None:
            return
        try:
            audio = cap.stop_and_get()
        except Exception:  # noqa: BLE001
            audio = None
        sr = float(self.cfg.audio.sample_rate)
        if audio is not None and len(audio) / sr >= float(self.cfg.audio.min_seconds):
            self._pending_utterance = audio
            # NOT a proven barge-in — this is passive hot-mic capture that ran
            # through her own speech too. Must still go through echo-filtering.
            self._pending_from_proven_barge = False

    def _grab_interruption(self, monitor):
        """After a barge-in, hand the captured interruption to the next tick() so
        it runs as the next command — the conversation flows through the cut-off."""
        try:
            cap = monitor.wait_capture()
        except Exception:  # noqa: BLE001
            cap = None
        sr = float(self.cfg.audio.sample_rate)
        if cap is not None and len(cap) / sr >= float(self.cfg.audio.min_seconds):
            self._pending_utterance = cap
            # BargeMonitor proved boss's voice exceeded her own via a volume
            # threshold — this one genuinely earns the echo-filter skip.
            self._pending_from_proven_barge = True

    def _resume_after_backchannel(self, st, monitor, verdict) -> None:
        """Pick up where she was cut off — someone only said "mhm".

        §11: BACKCHANNEL != INTERRUPT, != RESPONSE, != MEMORY TURN. So this
        clears the barge flag (or the turn would be recorded as interrupted
        and the grunt promoted into the next command), opens a NEW speaker
        because the old one was cut, and speaks what was held back while the
        verdict was pending.

        A fresh monitor is started too. The old one stops watching the moment
        it fires, so without this a resumed reply would be uninterruptible —
        and being unable to stop her after one accidental "mhm" is a worse
        bug than the one being fixed.
        """
        try:
            monitor.reset_barge()
            st["resumed"] = True
            st["spk"] = self.tts.say_stream()
            st["spk"].emotion = st.get("emotion")
            held, st["held"] = st["held"], []
            for chunk in held:
                cleaned = Brain._strip_for_tts(chunk)
                if not cleaned.strip():
                    continue
                for phrase in self._delivery().stream().feed(cleaned):
                    st["spk"].feed(phrase.tts_text)
                    st["spoken"].append(phrase.text)
            monitor.on_barge = None
            replacement = self._make_monitor()
            if replacement is not None:
                replacement.on_barge = monitor.on_barge
                replacement.start()
                st["monitor"] = replacement
        except Exception:  # noqa: BLE001
            # A failed resume must not take the turn down. The worst case is
            # the reply ending early, which is what happened before P1.4.3
            # every single time.
            pass

    def _classify_interruption(self, monitor):
        """Was that an interruption, or someone saying "mhm"?

        Returns a verdict, or None when there is nothing to judge (the
        classifier is unavailable, or the capture failed) — in which case the
        caller treats it as a real interruption, which is the safe direction:
        failing to stop for someone genuinely talking is the intolerable
        failure, while resuming after a false positive costs a short pause.
        """
        classifier = getattr(self, "_interruptions", None)
        if classifier is None:
            return None
        try:
            audio = monitor.wait_capture()
        except Exception:  # noqa: BLE001
            return None
        if audio is None or not len(audio):
            return None
        sr = float(getattr(self.cfg.audio, "sample_rate", 16000))
        try:
            text = self.stt.transcribe(audio)
        except Exception:  # noqa: BLE001
            return None
        return classifier.classify(transcript=text or "",
                                   seconds=len(audio) / sr)

    def _truncate_to_heard(self, heard: str) -> bool:
        """Cut the last assistant turn in history down to what was spoken."""
        brain = getattr(self, "brain", None)
        if brain is None:
            return False
        try:
            return brain.truncate_last_reply(heard)
        except Exception:  # noqa: BLE001 — never let bookkeeping break a turn
            return False

    def _stream_speak(self, produce_reply) -> TurnOutput:
        """Speak the reply AS the brain generates it (talks while thinking), and let
        boss INTERRUPT — talk over her and she stops mid-sentence and listens.
        `produce_reply(on_sentence) -> reply` runs the streaming brain turn."""
        with self._speak_lock:
            self._harvest_think()   # hand over: barge monitor owns the mic from here
            self._emit("state", "speaking")
            monitor = self._make_monitor()
            if monitor:
                monitor.start()
            _gate = getattr(self, "_source_gate", None)
            if _gate is not None:
                # Recorded BEFORE the first phrase is fed, so audio captured
                # during synthesis is already inside a playback window.
                _gate.playback_started("")
            spk = self.tts.say_stream()
            delivery_stream = self._delivery().stream()
            # Everything fed to the speaker, in order. This is what history
            # gets after an interruption (P1.4.2) — what she actually said out
            # loud, not what she generated.
            st = {"first": True, "emotion": "neutral", "spoke_real": False,
                  "spoken": [],
                  # The live speaker. Held in state because a false
                  # interruption (P1.4.3) resumes on a NEW one — the
                  # interrupted stream has already been cut.
                  "spk": spk,
                  # Phrases produced while a barge-in is unconfirmed. Dropped
                  # if it was real; spoken if it turns out someone just said
                  # "mhm". Dropping them unconditionally is what made a grunt
                  # cost the rest of the answer.
                  "held": [],
                  "resumed": False}

            # Fill the dead air. In a cascade no audio can exist until a phrase
            # has been generated AND synthesized (~0.4-0.6s on top of the model),
            # so if this turn is still silent at opener_delay_ms a pre-rendered
            # phrase plays instantly and the real reply follows behind it in the
            # same ordered stream. Cancelled the moment real speech starts, so a
            # fast reply never gets a filler prefix.
            opener_timer = None
            _openers = getattr(self, "_openers", None)
            if _openers is not None:
                opener_timer = _openers.arm(
                    spk,
                    should_skip=lambda: st["spoke_real"] or bool(monitor and monitor.barged),
                )

            def on_sentence(s: str):
                if monitor and monitor.barged:
                    # Held rather than dropped: until the transcript comes
                    # back, this might be a backchannel and she might be about
                    # to carry on.
                    st["held"].append(s)
                    return
                if st["first"]:
                    st["first"] = False
                    emo, s = self._parse_emotion(s)   # strip + apply a leading [emotion]
                    st["emotion"] = emo or "neutral"
                    spk.emotion = emo
                
                # Strip JSON/thinking/markdown artifacts before feeding to TTS
                s = Brain._strip_for_tts(s)
                if s and s.strip():
                    if _gate is not None:
                        # The gate compares against WHAT SHE IS SAYING, so it
                        # needs the words as they are produced, not after.
                        _gate.playback_started(s)
                    st["spoke_real"] = True
                    if opener_timer is not None:
                        opener_timer.cancel()   # real speech won the race
                    for phrase in delivery_stream.feed(s):
                        st["spk"].feed(phrase.tts_text)
                        st["spoken"].append(phrase.text)

            # The cancellation chain (§9, P1.4.1). It runs on the monitor's
            # own thread the instant the interruption is confirmed, in the
            # order §9 specifies, and it is MEASURED: the acceptance criterion
            # is 250ms from confirmed speech to silence, which is not
            # something anyone can eyeball.
            #
            # This used to be a thread polling `monitor.barged` every 40ms,
            # which spent up to a sixth of that budget on a sleep loop before
            # doing anything at all.
            stop_evt = threading.Event()
            barge_span = {"stopped_ms": None}

            def cancel_chain():
                # Stage one: stop the audio. Immediately, unconditionally, and
                # without knowing what was said — being wrong here costs a
                # pause, and stopping fast is what makes her feel responsive.
                started = time.time()
                try:
                    st["spk"].interrupt()    # stop playback, drop pending TTS
                finally:
                    barge_span["stopped_ms"] = (time.time() - started) * 1000.0
                # Stage two: decide whether that was really an interruption
                # (P1.4.3). Cancelling the generation is NOT cheap to undo —
                # the answer is gone and has to be produced again — so unlike
                # the audio it waits for the words. On a background thread,
                # because the confirmation needs the user to finish and this
                # runs on the monitor's own thread.
                threading.Thread(target=confirm_chain, daemon=True).start()

            def confirm_chain():
                verdict = self._classify_interruption(monitor)
                barge_span["verdict"] = str(verdict) if verdict else "unconfirmed"
                if verdict is not None and verdict.resume:
                    self._resume_after_backchannel(st, monitor, verdict)
                    return

                # THE REPLY THIS BELONGS TO IS OVER. Confirmation waits for
                # the user to stop talking, which routinely outlasts the turn
                # that armed it — and a barge fires repeatedly during one long
                # utterance, so several of these are in flight at once.
                # Cancelling here reached into the NEXT turn's generation and
                # killed it before it produced a token.
                #
                # Live, that was: a long sentence heard correctly, its turn
                # silently cancelled by a leftover confirmation from the
                # previous one, and "sorry, blanked for a second — go again?"
                # to something she had understood perfectly.
                if stop_evt.is_set():
                    return
                # Real, or unjudgeable. Stop generating: the model is
                # otherwise producing an answer nobody will hear, on the GPU
                # the next turn is about to need.
                _brain = getattr(self, "brain", None)
                if _brain is not None:
                    try:
                        _brain.cancel_generation("barge-in")
                    except Exception:  # noqa: BLE001
                        pass

            if monitor:
                monitor.on_barge = cancel_chain

            reply = None
            delivery_error: Exception | None = None
            delivery_report: TTSDelivery | None = None
            try:
                with logbook.timer("brain+tts(stream)"):
                    reply = produce_reply(on_sentence)
                if not (monitor and monitor.barged):
                    for phrase in delivery_stream.close():
                        st["spk"].feed(phrase.tts_text)
                        st["spoken"].append(phrase.text)
            finally:
                stop_evt.set()
                # Reached through getattr because harnesses build the
                # assistant with object.__new__ — the fourth feature to learn
                # this the same way.
                _brain = getattr(self, "brain", None)
                if _brain is not None:
                    _brain.resume_generation()   # the next turn must speak
                if monitor and monitor.barged:
                    # §10 (P1.4.2): history records what he HEARD, not what she
                    # generated. Phase 2 builds beliefs on this history, so a
                    # sentence recorded as said-but-never-heard becomes a fact
                    # she is confident he was told.
                    self._truncate_to_heard(" ".join(st["spoken"]))
                    # Measured end to end, from the instant the interruption
                    # was CONFIRMED (not from when a poll noticed it) to
                    # silence. Recorded whether or not it met the budget —
                    # a latency target with no measurement is a wish.
                    stopped = barge_span["stopped_ms"]
                    with span("barge.cancel", component="assistant") as bsp:
                        bsp.set(stop_ms=round(stopped, 1) if stopped else None,
                                within_budget=bool(stopped is not None
                                                   and stopped <= 250.0),
                                verdict=barge_span.get("verdict", "pending"),
                                captured=bool(getattr(monitor, "captured", None)
                                              is not None))
                if _gate is not None:
                    _gate.playback_stopped()
                if opener_timer is not None:
                    opener_timer.cancel()
                try:
                    delivery_report = spk.close()
                except TTSDeliveryError as exc:
                    delivery_error = exc
                if monitor:
                    if monitor.barged:
                        self._grab_interruption(monitor)
                    monitor.stop()

            if delivery_report is not None:
                self._record_tts_delivery(delivery_report, "stream")

            # A provider can fail before the first streamed phrase or after a
            # partial phrase. Retry the final speech text once through the batch
            # path; if that also fails the visible reply remains on screen and a
            # classified error is emitted instead of claiming voice success.
            #
            # This must ALSO fire when the stream was simply never fed anything.
            # The turn's speech text — including _turn_loop's own empty-reply
            # fallback — only reaches TTS through on_sentence, so a model round
            # that streamed no content leaves real text to say and an untouched
            # speaker. That case used to be caught only by accident, because
            # close() raised a bogus "produced no playable audio"; once that
            # false error was removed she went completely SILENT on those turns
            # instead. Decide on whether audio was DELIVERED, not on whether
            # something threw.
            # An opener is not the reply. If it played but no real sentence
            # ever did, the turn still owes the user actual speech — otherwise
            # a "sure thing, boss." on its own would look like a delivery and
            # suppress the fallback the batch retry exists to speak.
            nothing_delivered = (
                delivery_report is not None
                and not delivery_report.interrupted
                and (not delivery_report.delivered or not st["spoke_real"])
            )
            if ((delivery_error is not None or nothing_delivered)
                    and not (monitor and monitor.barged)):
                if delivery_error is not None:
                    self._report_tts_error(delivery_error, "stream")
                fallback_text = self._speech_or_fallback(
                    reply.display_text if reply else "",
                    reply.speech_text if reply else "",
                )
                if fallback_text:
                    try:
                        fallback_plan = self._delivery().plan(
                            fallback_text, emotion=st["emotion"]
                        )
                        delivery_report = self.tts.say(
                            fallback_plan.synthesis_text, emotion=st["emotion"]
                        )
                        self._record_tts_delivery(delivery_report, "batch retry")
                        if delivery_error is not None:
                            delivery_error = None
                            self._emit("info", "voice stream recovered through batch playback")
                    except Exception as exc:  # noqa: BLE001
                        self._report_tts_error(exc, "batch retry")

            display_text = reply.display_text if reply else ""
            if monitor and monitor.barged:
                self._emit("info", "interrupted — listening")
                self._last_reply = ""                 # cut off → don't echo-filter
                self._awake_until = time.time() + self.window
                if reply:
                    reply.interrupted = True
                self._mark(outcome="interrupted")
            else:
                self._emit("reply", display_text)
                self._last_reply = display_text.lower()
                # Everything upstream can succeed and the user still hear
                # nothing — that exact regression shipped once already. If
                # there was something to say and no audio was delivered, say
                # so here rather than letting the turn look healthy.
                spoke = bool(delivery_report and delivery_report.delivered)
                wanted_to_speak = bool(
                    (reply.speech_text if reply else "") or display_text)
                # Record the FACTS on the turn, separately from the verdict
                # below. INV-002 derives its own conclusion from these, so
                # deleting the classification that follows does not silence
                # the invariant — it trips it. That distinction is the whole
                # reason the silent-turn regression could ship unnoticed.
                self._mark(had_speech_text=wanted_to_speak, audio_delivered=spoke)
                if wanted_to_speak and not spoke:
                    fail(FridayError.OUT_004,
                         "speech text existed but no audio was delivered",
                         had_text=True)
                    self._mark(outcome="silent_failure")
                else:
                    self._mark(outcome="spoken" if spoke else "nothing_to_say")
            self._spoke_at = time.time()
            return reply

    def _speak(self, text: str | TurnOutput):
        if not text:
            return
        with self._speak_lock:  # ambient + main loop never talk over each other
            self._speak_locked(text)

    def _announce_speak(self, text: str) -> bool:
        """Low-priority speak for notifications: if she's already talking, DROP it
        rather than queue it (queued announcements were the cause of the flood +
        lag). Returns True only if it actually spoke."""
        if not text or not self._speak_lock.acquire(blocking=False):
            return False
        try:
            self._speak_locked(text)
        finally:
            self._speak_lock.release()
        return True

    def _speak_locked(self, text: str | TurnOutput):
        """The actual speak. Caller MUST already hold self._speak_lock."""
        self._harvest_think()   # hand over: barge monitor owns the mic from here
        if isinstance(text, TurnOutput):
            display_text = text.display_text
            speech_text = text.speech_text
            emotion = "neutral"
        else:
            emotion, clean = self._parse_emotion(text)
            display_text = Brain._strip_for_tts(clean)
            speech_text = display_text

        speech_text = self._speech_or_fallback(display_text, speech_text)
        if not speech_text:
            return
        plan = self._delivery().plan(speech_text, emotion=emotion)
        speech_text = plan.synthesis_text
        if not speech_text:
            return
        self._emit("reply", display_text)
        self._emit("state", "speaking")
        print(f"[friday] ({emotion or 'neutral'}) {speech_text}")
        self._last_reply = speech_text.lower()

        # barge-in: let boss cut her off by talking over her
        monitor = self._make_monitor()
        if monitor:
            monitor.start()
        try:
            with logbook.timer("tts"):
                report = self.tts.say(
                    speech_text,
                    emotion=emotion,
                    should_stop=(monitor.should_stop if monitor else None),
                )
                self._record_tts_delivery(report, "batch")
        except TypeError:
            try:
                report = self.tts.say(speech_text)  # engine without these kwargs
                if isinstance(report, TTSDelivery):
                    self._record_tts_delivery(report, "legacy engine")
            except Exception as exc:  # noqa: BLE001
                self._report_tts_error(exc, "legacy engine")
        except Exception as exc:  # noqa: BLE001
            self._report_tts_error(exc, "batch")
        finally:
            if monitor:
                if monitor.barged:
                    self._grab_interruption(monitor)
                monitor.stop()
        self._spoke_at = time.time()  # mark when audio finished, for echo guard
        if monitor and monitor.barged:
            self._emit("info", "interrupted — listening")
            self._last_reply = ""  # she was cut off; don't echo-filter the reply
            self._awake_until = time.time() + self.window

    def _delivery(self) -> DeliveryPlanner:
        """Return the configured planner, with a default for lightweight tests."""
        planner = getattr(self, "delivery_planner", None)
        if planner is None:
            planner = DeliveryPlanner()
            self.delivery_planner = planner
        return planner

    def _speech_or_fallback(self, display_text: str, speech_text: str) -> str:
        """Never let a non-empty accepted turn disappear after sanitization."""
        if (speech_text or "").strip():
            return speech_text.strip()
        if not (display_text or "").strip():
            return ""
        message = "speech text was empty after sanitization; using deterministic fallback"
        try:
            logbook.event("tts-empty", message)
        except Exception:  # noqa: BLE001
            pass
        self._emit("info", message)
        return _EMPTY_SPEECH_FALLBACK

    @staticmethod
    def _record_tts_delivery(report: TTSDelivery, stage: str) -> None:
        """Persist provider and output-stream evidence for each audible turn."""
        if not isinstance(report, TTSDelivery):
            return
        message = (
            f"stage={stage} engine={report.engine} "
            f"synthesized={report.synthesized_chunks} played={report.played_chunks} "
            f"interrupted={report.interrupted}"
        )
        evidence = report.evidence_summary()
        if evidence:
            message += " " + evidence
        try:
            logbook.event("tts-delivery", message)
        except Exception:  # noqa: BLE001 — observability cannot break speech
            pass

    def _report_tts_error(self, exc: Exception, stage: str) -> None:
        """Record a voice-delivery failure without losing the visible answer."""
        message = f"voice delivery failed during {stage}: {type(exc).__name__}: {exc}"
        print(f"[tts-error] {message}")
        try:
            logbook.event("tts-error", message)
        except Exception:  # noqa: BLE001 — reporting must not crash the turn
            pass
        self._emit("error", message)
        self._emit("info", "voice unavailable — the reply remains visible")

    # ── proactive: announce phone notifications the moment they arrive ──────
    _NOTIF_SKIP = ("systemui", "com.android.system", "launcher", "com.android.settings",
                   "clock", "battery", "android.process", "inputmethod", "keyboard")
    # apps whose message body she should READ aloud (chats)
    _NOTIF_READ = ("whatsapp", "telegram", "messaging", "mms", "sms", "messages",
                   "signal", "messenger", "discord", "slack", "google.android.gm", "gmail", "mail")
    # apps she should just ANNOUNCE (social/private — don't read the content)
    _NOTIF_ANNOUNCE = ("instagram", "snapchat", "facebook", "twitter", ".x", "linkedin",
                       "youtube", "dialer", "phone", "incallui", "reddit", "pinterest")
    # transient / progress / ONGOING junk — never announce. this is what made it spam:
    # apps post "message sending…", "media uploading…", "updating messages…" for HIS OWN
    # outgoing activity and for sync progress. we match these as the leading state word.
    _NOTIF_PROGRESS = re.compile(
        r"^\s*(message\s+|media\s+|photo\s+|video\s+|status\s+)?"
        r"(sending|uploading|downloading|updating|syncing|saving|recording|loading|"
        r"connecting|reconnecting|preparing|processing|compressing|backing up|backup|"
        r"typing|is typing|checking for|searching)\b", re.I)

    @staticmethod
    def _friendly_app(pkg: str) -> str:
        names = {"whatsapp": "whatsapp", "instagram": "instagram", "telegram": "telegram",
                 "snapchat": "snapchat", "messenger": "messenger", "discord": "discord",
                 "slack": "slack", "signal": "signal", "gm": "gmail", "gmail": "gmail",
                 "youtube": "youtube", "linkedin": "linkedin", "reddit": "reddit",
                 "spotify": "spotify", "dialer": "phone", "incallui": "phone",
                 "messaging": "messages", "mms": "messages", "twitter": "x", ".x": "x"}
        for k, v in names.items():
            if k in pkg:
                return v
        seg = [s for s in pkg.split(".") if s not in ("com", "org", "net", "android", "app")]
        return seg[-1] if seg else "your phone"

    def _announce_notification(self, item: dict):
        """Announce a phone notification — but SMARTLY. We had a flood because every
        single notification (incl. his own 'message sending…' progress + the same
        person spamming) was spoken. Now:
          • drop system + transient/progress junk + his own outgoing activity
          • dedup identical notifications
          • per-SENDER cooldown: announce the first message from a person, then go
            quiet for ~5 min no matter how many more they send (just count them)
          • never queue: if she's mid-sentence the announcement is dropped, not
            stacked (that stacking was the lag)."""
        if not getattr(self.cfg.phone, "announce", True):
            return
        label = (item.get("app") or "").strip()
        title = (item.get("title") or "").strip()
        text = (item.get("text") or "").strip()
        key = (item.get("pkg") or label).lower()   # package name is most reliable

        if any(s in key for s in self._NOTIF_SKIP):
            return
        important = any(k in key for k in (self._NOTIF_READ + self._NOTIF_ANNOUNCE))
        if not important and not getattr(self.cfg.phone, "announce_all", False):
            return

        # 1) drop progress/ongoing junk + his own outgoing ("message sending…",
        #    "media uploading…", "updating messages…", "X is typing…")
        if (not title and not text) \
                or self._NOTIF_PROGRESS.match(title) or self._NOTIF_PROGRESS.match(text) \
                or (not text and (title.endswith(("…", "...")) or title.lower() in ("messages", "chats"))):
            return

        now = time.time()
        name = label or self._friendly_app(key)
        src = f"{self._friendly_app(key)}|{title.lower()}"   # who this is from

        # 2) exact-duplicate guard (same app+sender+text re-posted)
        sig = f"{src}|{text}".lower()
        if sig == self._notif_last_sig and now - self._notif_last_sig_at < 180:
            return

        # 3) per-sender cooldown: first msg speaks, the rest just increment a counter
        cooldown = float(getattr(self.cfg.phone, "announce_cooldown", 300))
        last_at, supp = self._notif_seen.get(src, (0.0, 0))
        if now - last_at < cooldown:
            self._notif_seen[src] = (last_at, supp + 1)
            return
        # 4) optional global min gap (OFF by default — her speech duration + the
        #    non-blocking drop below are the natural throttle). set > 0 to force
        #    extra spacing between any two spoken notifications.
        min_gap = float(getattr(self.cfg.phone, "announce_min_gap", 0))
        if min_gap > 0 and now - self._last_notif_at < min_gap:
            self._notif_seen[src] = (last_at, supp + 1)
            return
        # 5) never interrupt an active conversation with a notification
        if now < self._awake_until or getattr(self, "_turn_active", False):
            self._notif_seen[src] = (last_at, supp + 1)
            return

        more = f", plus {supp} more" if supp else ""
        if any(k in key for k in self._NOTIF_READ) and text:
            line = (f"boss, {name} from {title}: {text}" if title else f"boss, on {name}: {text}") + more
        else:  # social / private -> just flag it, don't read content
            art = "an" if name[:1].lower() in "aeiou" else "a"
            line = f"boss, you've got {art} {name} notification" + (f" from {title}" if title else "") + more

        # 6) speak it. if boss is in conversational mode on his phone, read it into
        #    his earbuds (he's away from the pc); otherwise speak on the pc, non-
        #    blocking (if she's mid-sentence, drop it and count it).
        if self.phone is not None and getattr(self.phone, "conversational", False):
            self.phone.say(line[:240])
        elif not self._announce_speak("[neutral] " + line[:240]):
            self._notif_seen[src] = (last_at, supp + 1)
            return
        self._emit("info", f"phone notification: {name}")
        self._notif_last_sig, self._notif_last_sig_at = sig, now
        self._last_notif_at = now
        self._notif_seen[src] = (now, 0)

    # ── proactive companion loop (brain + phone + tasks + occasional eyes) ──
    def start_ambient(self, interval: float | None = None):
        if self._ambient_on:
            return
        self._ambient_on = True
        iv = float(interval or getattr(self.cfg.vision, "ambient_interval", 90))
        threading.Thread(target=self._ambient_loop, args=(iv,), daemon=True).start()
        self._emit("info", f"proactive mode on (checking every {iv:.0f}s)")

    def stop_ambient(self):
        self._ambient_on = False

    def _proactive_context(self) -> str:
        parts = []
        if self.phone is not None and self.phone.connected:
            s = self.phone.state
            if s.get("current_app"):
                parts.append(f"phone is on {s['current_app']}")
            if s.get("battery") not in (None, "", "?"):
                parts.append(f"battery {s.get('battery')}%{' charging' if s.get('charging') else ''}")
            if self.phone.notifications:
                n = self.phone.notifications[0]
                parts.append(f"recent phone notif: {n['app']} {n['title']} {n['text']}"[:120])
        if self.chief is not None:
            t = self.chief.top_task()
            if t:
                parts.append(f"current task: {t}")
        return "; ".join(parts)

    def _ambient_loop(self, interval: float):
        tick = 0
        while self._ambient_on:
            time.sleep(interval)
            if not self._ambient_on or self._is_awake() or getattr(self, "_turn_active", False):
                continue  # don't butt into an active conversation
            tick += 1
            # affective awareness: glance at boss's mood now and then, so she adapts
            if (getattr(getattr(self.cfg, "affect", None), "enabled", False)
                    and self.vision is not None and tick % 4 == 0):
                self._update_mood()
            # share something she explored on her own (curiosity surfacing)
            if self._pending_learned:
                import random
                if random.random() < 0.5:
                    msg = self._pending_learned.pop(0)
                    self._speak("[curious] boss, " + msg + ". want the full picture?")
                    continue
            # get-to-know-boss curiosity: she's curious about HIM, not just topics —
            # this is what makes her feel like she's building a relationship with
            # you instead of just answering calls when summoned.
            pc = getattr(self.cfg, "proactive", None)
            getknow_cd = float(getattr(pc, "getknow_cooldown", 1200))
            getknow_chance = float(getattr(pc, "getknow_chance", 0.35))
            if (time.time() - self._last_getknow_at) > getknow_cd:
                import random
                if random.random() < getknow_chance:
                    q = self._maybe_get_to_know()
                    if q:
                        self._last_getknow_at = time.time()
                        if self.chief is not None:
                            self.chief.log("getknow", q)
                        self._speak("[curious] " + q)
                        continue
            ctx = self._proactive_context()
            screen = self.perception_state if getattr(self, "_perceive_on", False) else ""
            # peek at the screen every 3rd cycle (skip if live perception already watches)
            if self.vision is not None and not getattr(self, "_perceive_on", False) and tick % 3 == 0:
                try:
                    g = (self.vision.glance(self.chief.top_task() if self.chief else "") or "").strip()
                    if g.upper().strip(". ") != "NOTHING":
                        screen = g
                except Exception:  # noqa: BLE001
                    screen = ""
            if not ctx and not screen:
                continue
            # remember what boss was doing — the day's trail she reflects on at night
            if self.chief is not None:
                obs = ctx + (f" | screen: {screen}" if screen else "")
                if obs.strip():
                    self.chief.log("observe", obs[:200])
            prompt = (
                "you are FRIDAY, quietly keeping boss company while he works. based ONLY on the "
                "context, is there ONE genuinely useful, non-annoying thing to offer right now — a "
                "suggestion, a heads-up, or a small offer (e.g. 'that song's nearly over, want "
                "something similar?', 'battery's getting low', 'you've been on this a while, want a "
                "hand?')? if yes, reply with a SHORT spoken line starting with 'boss,'. if not, reply "
                "EXACTLY: NOTHING.\n\ncontext: " + ctx + (f"\nscreen: {screen}" if screen else "")
            )
            try:
                note = (self.brain.simple_chat(prompt) or "").strip()
            except Exception:  # noqa: BLE001
                continue
            if note and note.upper().strip(". ") != "NOTHING" and len(note) > 4:
                self._emit("info", "proactive suggestion")
                if self.chief is not None:
                    self.chief.log("proactive", note)
                self._speak("[calm] " + note)

    # device routing: one mind, two bodies. tells the brain where the request came
    # from so it acts on the right device (phone for media/calls, pc for shell/work).
    _DEVICE_NOTE = {
        "phone": ("(this request came from boss's PHONE — he's away from the pc, likely "
                  "on the move or wearing earbuds. for music/calls/texts/opening apps, act "
                  "on the PHONE using the phone_* tools. for pc/work things ('set up my "
                  "workspace', 'what's failing in my repo', run a build) use the pc tools "
                  "(run_shell, open_app, see_screen). it's the SAME you and the SAME memory "
                  "on both. keep the reply short — it's spoken aloud in his earbuds.)"),
        "phone_voice": ("(boss is talking to you by VOICE from his phone, hands-free — "
                        "maybe driving. answer in ONE short spoken sentence. act on the "
                        "phone for media/calls; use the pc tools for pc/work tasks. same "
                        "mind, same memory across both devices.)"),
    }

    # spoken turns: keep it to ONE short sentence so the voice is fast + gapless
    #: The voice response contract (P1.3.4, `first.talk.md` §18). Lives in
    #: friday_core so the LiveKit worker and the phone path get the same
    #: instruction — three copies of this is three subtly different
    #: assistants. The previous version asked for ONE sentence, never
    #: mentioned code/urls/json/logs, never permitted an acknowledgement
    #: before a slow tool, and never forbade narrating reasoning.
    _VOICE_BREVITY = VOICE_SYSTEM_PROMPT

    def _voice_note(self, source: str) -> str | None:
        """Per-voice-turn context: device + mood + a hard brevity instruction."""
        return "\n".join(x for x in (self._turn_note(source), self._VOICE_BREVITY) if x) or None

    # ── programmatic API (used by GUI text box + phone chat) ──────────────
    def handle_text(self, text: str, speak: bool = True, source: str = "pc") -> str:
        """Process a typed/spoken command directly (no wake word), return the reply.
        NOTE: we do NOT lowercase the input — that was making her dumb (it broke
        proper nouns, file paths, urls and case-sensitive shell commands). she
        replies in lowercase because of her persona, not because we mangle input.
        `source` ('pc' | 'phone' | 'phone_voice') tells her which device to act on."""
        text = (text or "").strip()
        if not text:
            return ""

        # Deterministic Wake Word handling
        # Use the configured wake word, not a hardcoded name — otherwise
        # renaming her in config.yaml leaves a stale name working here.
        # Aliases count here too, or a mis-transcribed bare wake word ("freddy")
        # falls through and gets answered as if it were a real question.
        if text.lower().strip(".!?,… ") in {self.wake, *self.wake_aliases}:
            if speak:
                self._speak("yes?")
            return "yes?"

        self._turn_active = True
        try:
            self._emit("heard", text)
            logbook.event("heard", f"{text}  (source={source})")
            self._emit("state", "thinking")
            # voice-from-phone → short + capped (fast, gapless); typed/chat → full answers
            is_voice = source == "phone_voice"
            note = self._voice_note(source) if is_voice else self._turn_note(source)
            cap = self._voice_cap if is_voice else None
            # Every turn goes through the orchestrator — that is what populates the
            # kernel TurnContext (so R2 verbal confirmation works) and runs the
            # FastPath interceptor. Calling Brain directly here skips both.
            if speak and self._stream_ok():
                def produce(on_sentence):
                    return self.orchestrator.process_turn(
                        text, source=source, on_sentence=on_sentence, speak=True,
                        extra_system=note, num_predict=cap)
                with self._brain_lock:
                    reply = self._stream_speak(produce)
            else:
                with self._brain_lock:            # don't let voice + gui + phone race the brain
                    with logbook.timer("brain"):
                        reply = self.orchestrator.process_turn(
                            text, source=source, speak=speak,
                            extra_system=note, num_predict=cap)
                if speak:
                    self._speak(reply)
            display_text = reply.display_text if reply else ""
            logbook.event("reply", display_text)
            self._spawn_skill_learn(text)      # learn from what she just did
            self._awake_until = time.time() + self.window
            self._emit("state", "awake")
            return display_text
        finally:
            self._turn_active = False

    def _phone_chat(self, text: str, voice: bool = False) -> str:
        """Boss chatting/commanding from the companion app. Runs the full brain +
        tools, so 'open spotify', 'run_shell …', 'what's failing in my repo' all
        work remotely. Speaks on the PC only if phone.chat_speak is on (the phone
        speaks the reply itself in conversational mode)."""
        speak = bool(getattr(self.cfg.phone, "chat_speak", False))
        return self.handle_text(text, speak=speak, source="phone_voice" if voice else "phone")

    # ── one voice turn (record -> maybe act). returns the reply or None ────
    def tick(self) -> str | None:
        """One listen/transcribe/respond cycle, wrapped in a trace.

        Every turn produces exactly one causal record (plan.exucation.md
        P0.1.3). The trace is opened here, at microphone capture, because that
        is the earliest point a turn exists — anything opened later cannot
        explain a turn that died before it got there, which is the failure
        mode that made "I said something and nothing happened" so expensive to
        debug.

        The `outcome` attribute set on this span is what P0.4.1's invariant
        will assert on: an accepted turn must terminate in speech, a display
        fallback, cancellation, or a classified failure — never in silence
        with no explanation.
        """
        # Anything that finished while we were talking about something else
        # (P1.4.5). Delivered BEFORE the next capture rather than during one:
        # a mission completing is not a reason to interrupt, and speaking into
        # an open microphone is how she ends up transcribing herself.
        self._deliver_mission_reports()
        self._attend_to_self()
        self._update_context()

        with start_trace(baggage={"source": "pc", "mode": "voice"}):
            with span("voice.turn", component="assistant") as turn:
                self._turn_span = turn
                try:
                    reply = self._tick_traced()
                finally:
                    self._turn_span = None
                # Default outcome for paths that did not set a more specific
                # one. Absence of an outcome is itself a bug and shows up as
                # "unknown" rather than as a silently healthy turn.
                turn.attributes.setdefault(
                    "outcome", "answered" if reply else "unknown")
                # How the turn ended, as structure rather than as a log line
                # (Phase 2 Workstream C). A SIGNAL, not an OBSERVATION: this
                # is a fact about FRIDAY's operation, and putting it in the
                # ledger as a world fact would make the ledger a log.
                try:
                    from friday_core.cognition.observe import observe_turn

                    observe_turn(turn.attributes.get("outcome", "unknown"),
                                 trace_id=getattr(turn, "trace_id", "") or "")
                except Exception:  # noqa: BLE001
                    pass
                return reply

    def _commit_draft(self, text: str, *, reason: str):
        """Turn the utterance in progress into the user's turn, exactly once.

        Reads the assembler through getattr because harnesses build the
        assistant with `object.__new__` — the lesson the span instrumentation
        and the source gate both taught.
        """
        mic = getattr(self, "mic", None)
        drafts = getattr(mic, "drafts", None)
        if drafts is None:
            return None
        return drafts.commit(text, reason=reason)

    # ── preemptive generation (P1.3.2) ──────────────────────────────────────
    def _speculate(self, text: str):
        """Start a tool-free generation on a transcript that is not final yet.

        Nothing here can act: `Brain.speculate` sends the tool schemas so the
        model behaves as it would on the real turn, but there is no execution
        path in it, and a guess whose first move is a tool call is void.
        """
        return self.brain.speculate(text, num_predict=self._voice_cap)

    def _maybe_speculate(self, draft) -> None:
        """Called each capture frame while the user is mid-utterance.

        Two things happen at this tick, both of which need the same signals
        (how long they have been talking, how long the text has been still)
        and neither of which the microphone should know about.
        """
        gen = getattr(self, "_preemptive", None)
        if gen is not None:
            gen.maybe_start(draft.text, draft.stable_for)
        self._maybe_backchannel(draft)

    def _with_resume_note(self, command: str, note: str | None) -> str | None:
        """Add "here is where the conversation was" when he asks to continue.

        P1.5.1. "Continue" is only meaningful against a conversation that
        travelled, and it is the utterance the acceptance criterion is written
        around — but it is equally useful on the same device after a long
        silence, which is the more common case.

        Matched as a whole utterance: a substring match would fire on
        "continue the deployment", which is a command.
        """
        session = getattr(self, "session", None)
        if session is None:
            return note
        try:
            from friday_core.realtime.handoff import (is_continuation,
                                                      resume_prompt)

            if not is_continuation(command):
                return note
            resume = resume_prompt(session)
        except Exception:  # noqa: BLE001
            return note
        if not resume:
            # Nothing to resume. Better she answers "continue what?" honestly
            # than invents a thread.
            return note
        return "\n\n".join(x for x in (note, resume) if x)

    #: How often she checks her own condition. Continuous in principle, and
    #: not on every turn in practice — sensing costs something, and a
    #: self-model that slows the system down to observe it is measuring
    #: something it caused.
    _SELFCARE_INTERVAL = 60.0

    def _update_context(self) -> None:
        """Work out where she is, so the trust matrix has something to read.

        Phase 3's fourth criterion. `set_context` was never called, so the
        context was permanently UNKNOWN and the matrix — correct in every
        other respect — applied to nothing.
        """
        try:
            from friday_core.life.trust import detect_context, trust

            context, _why = detect_context()
            trust().set_context(context)
        except Exception:  # noqa: BLE001
            pass

    def _attend_to_self(self) -> int:
        """Notice a degradation and quietly try the safe half of the fix.

        Phase 3's third exit criterion. Every correction taken here is R0 and
        read-only; anything heavier is left for the trust matrix and the
        kernel, which exist to authorise it. The user is never told — §3's
        example ends in recovery, not in a notification.
        """
        now = time.time()
        if now - getattr(self, "_last_selfcare", 0.0) < self._SELFCARE_INTERVAL:
            return 0
        self._last_selfcare = now
        try:
            from friday_core import epistemics
            from friday_core.life.drives import evaluate
            from friday_core.life.interoception import sense
            from friday_core.life.selfcare import selfcare

            deviations = evaluate(sense().read(),
                                  beliefs=epistemics.graph().beliefs(),
                                  contradictions=epistemics.contradictions())
            return len(selfcare().attend(deviations))
        except Exception:  # noqa: BLE001 — self-care never breaks a turn
            return 0

    def _deliver_mission_reports(self) -> int:
        """Say what finished while we were talking about something else.

        §13's "Also, the tests finished. Two failed." — delivered between
        turns, not into the middle of one, because a mission completing is not
        a reason to interrupt.

        Deliberately NOT a turn: no user message is fabricated, nothing enters
        conversation history as a question that was asked, and the wake window
        is untouched. She is telling you something, not answering you.
        """
        runner = getattr(self, "_missions", None)
        if runner is None:
            return 0
        try:
            runner.reap()
            reports = runner.take_reports()
        except Exception:  # noqa: BLE001
            return 0
        if not reports:
            return 0
        from friday_core.realtime.missions import report_text

        # Reporting back is an INTERRUPTION she chose to make (L7, P3.3.4).
        # Something the user asked for is never budgeted; this is not that.
        try:
            from friday_core.life.budget import Resource, budget

            _budget = budget()
        except Exception:  # noqa: BLE001
            _budget = None

        for report in reports:
            if _budget is not None and not _budget.spend(
                    Resource.INTERRUPTION, f"mission report: {report.tool}"):
                # Out of budget. The mission still finished and the report is
                # still in the record — she just does not interrupt with it.
                continue
            try:
                with span("mission.report", component="assistant") as sp:
                    sp.set(tool=report.tool, ok=report.ok,
                           seconds=report.seconds)
                    self._speak(report_text(report))
            except Exception:  # noqa: BLE001
                # A report that cannot be spoken must not take the voice loop
                # down — the mission itself already succeeded or failed.
                pass
        return len(reports)

    def _maybe_backchannel(self, draft) -> None:
        """Make a listening noise — almost never (P1.4.4).

        Deliberately NOT routed through `_speak`: that records her last reply
        (which the echo filter compares against), emits a speaking state, and
        would make a grunt look like an answer. §11 says a backchannel is not
        an interrupt, not a response and not a memory turn, and the only way
        to hold that is to keep it off every path that makes turns.
        """
        manager = getattr(self, "_backchannels", None)
        if manager is None or not manager.enabled:
            return
        gate = getattr(self, "_source_gate", None)
        decision = manager.consider(
            utterance_id=getattr(draft, "id", ""),
            speech_seconds=getattr(draft, "age_seconds", 0.0),
            pause_seconds=getattr(draft, "stable_for", 0.0),
            she_is_speaking=bool(gate is not None and gate.is_speaking()),
        )
        if not decision.speak:
            return
        try:
            self.tts.say(decision.phrase)
        except Exception:  # noqa: BLE001
            # A listening noise is the least important thing in the system.
            pass

    def _abandon_speculation(self, reason: str) -> None:
        """Throw away a guess for a turn that never became a command.

        Without this a speculation started mid-utterance keeps generating
        after the utterance was rejected as self-echo or dropped for having no
        wake word — GPU spent on an answer nobody will ever hear.
        """
        gen = getattr(self, "_preemptive", None)
        if gen is not None:
            gen.abandon(reason)

    def _use_speculation(self, committed_text: str):
        """The guess, if it turned out to be about this sentence.

        Returns the reusable text or None. None is the normal case and costs
        nothing: the real turn runs exactly as it always did.
        """
        gen = getattr(self, "_preemptive", None)
        if gen is None:
            return None
        spec = gen.confirm(committed_text)
        if spec is None:
            return None
        handle = spec.handle
        # It has to have finished. A guess still generating is not an answer,
        # and waiting on it here would spend the very time it was meant to save.
        if handle is None or not handle.wait(0.0):
            gen.abandon("still generating when the turn committed")
            return None
        if not getattr(handle, "usable", False):
            gen.abandon("wanted a tool, errored, or produced nothing")
            return None
        return handle.text

    def _mark(self, **attrs) -> None:
        """Annotate the TURN span — not the innermost open one.

        Outcomes are a property of the whole turn, and every caller sets one
        from inside some nested stage span (capture, the wake gate, the speech
        leg). Using `current_span()` here silently recorded the outcome on
        whichever child was open, so the turn itself always read as "unknown".
        """
        sp = getattr(self, "_turn_span", None)
        if sp is not None:
            sp.set(**attrs)

    def _tick_traced(self) -> str | None:
        """The turn itself. See tick() for why this is wrapped.

        A captured barge-in (boss talked over her) takes priority: those words are
        the next command — he shouldn't have to wait and repeat himself."""
        audio, self._pending_utterance = self._pending_utterance, None
        has_pending = audio is not None
        # Only a PROVEN barge-in (BargeMonitor: boss's voice detected over her
        # own via a volume threshold) skips echo-filtering below. Audio handed
        # over by the passive think-listener hot mic is not proven — it ran
        # through her own speech too, so it must still pass _should_ignore()
        # like any other capture (this is what let her hear her own replies
        # and treat them as commands, before this fix).
        from_barge = has_pending and self._pending_from_proven_barge
        self._pending_from_proven_barge = False
        if not has_pending:
            self._emit("state", "awake" if self._is_awake() else "listening")
            
            def _on_partial(partial_audio):
                try:
                    partial_text = self.stt.transcribe(partial_audio)
                    if partial_text:
                        self._emit("partial_transcript", partial_text)
                        
                        # Semantic barge-in: stop TTS playback if stop words are detected
                        words = partial_text.lower().split()
                        stop_words = {"stop", "cancel", "wait", "hold", "no", "quiet", "shush", "friday"}
                        if any(w in stop_words for w in words):
                            print(f"[barge-in] User interrupted semantically with: '{partial_text}'")
                            self.tts.stop()
                    # Returned so the capture loop's turn detector can consult
                    # the WORDS at end-of-speech without paying for a second
                    # transcription — this one already happened.
                    return partial_text
                except Exception:
                    pass
                return ""
                    
            with span("audio.capture", component="audio") as cap:
                audio = self.mic.record_utterance(on_partial=_on_partial)
                # WHEN the audio was captured, not when we get round to
                # judging it. The source gate's echo tail is 0.8s and
                # classification happens after transcription, so passing
                # "now" meant the tail had always expired by the time it was
                # checked — and her own voice sailed through every time.
                self._captured_at = time.time()
                # The device counters ride out on the capture span (P1.2.1).
                # The acceptance criterion is a number in telemetry, and the
                # process that owns the microphone is not the process that
                # serves the dashboard — spans are already the transport
                # between them, so this needs no second mechanism.
                _mic = _capture_stream()
                if _mic is not None:
                    cap.set(mic_opens=_mic.stats.opens,
                            mic_recreations=_mic.stats.recreations,
                            mic_dropped=_mic.stats.dropped)
                if audio is None:
                    # Not a failure — the listen loop idles here between
                    # utterances. Recorded so a turn that never got audio is
                    # distinguishable from one that got audio and lost it.
                    cap.set(frames=0, reason="no_utterance")
                    self._mark(outcome="no_audio")
                    return None
                cap.set(frames=len(audio),
                        seconds=round(len(audio) / float(self.cfg.audio.sample_rate), 2))
        self._turn_active = True
        try:
            self._emit("state", "thinking")
            with span("stt.transcribe", component="stt",
                      engine=str(getattr(self.cfg.stt, "engine", ""))) as stt_span:
                with logbook.timer("stt"):
                    text = self.stt.transcribe(audio)
                # Fix a mis-heard wake word before ANYTHING else sees it — the
                # ignore filter, the logs, and the text handed to the model.
                text = self._normalize_wake(text)
                stt_span.set(chars=len(text or ""))
                # Commit the draft (P1.3.1). This is the one place the
                # utterance becomes the user's turn: the final transcription
                # is a better pass than the partials, and committing here
                # rather than in each of the three code paths that can END an
                # utterance is what makes "exactly once" structural.
                _draft = self._commit_draft(text, reason="transcribed")
                # Settle the guess against what was actually said (P1.3.2).
                # Confirming here — at the one place the turn becomes real —
                # is what keeps a speculation from outliving the sentence it
                # was guessing at and being cancelled by nobody.
                _spec_text = self._use_speculation(text)
                # Held for the generation step below. Set here because this is
                # where the guess is settled against what was actually said;
                # using it anywhere earlier would be acting on an unconfirmed
                # transcript, which is the one thing P1.3.2 must never do.
                self._speculated_reply = _spec_text
                _gen = getattr(self, "_preemptive", None)
                if _gen is not None:
                    stt_span.set(speculation_hit=bool(_spec_text),
                                 speculation_saved_ms=round(
                                     _gen.stats.total_saved_ms, 1))
                if _draft is not None and _draft.drifted:
                    # The partials said something materially different, so
                    # anything that acted on them early was speculating on the
                    # wrong words. P1.3.2 will need to know.
                    stt_span.set(draft_drifted=True,
                                 draft_partial=_draft.text[:120])
                if not text:
                    # Audio came in and no words came out. Whether that is a
                    # real failure depends on whether there was speech in it,
                    # which VAD knows and STT does not — so it is classified,
                    # not silently dropped.
                    fail(FridayError.STT_001, "empty transcript for captured audio")

            with span("vad.filter", component="assistant") as filt:
                reason = self._should_ignore(text, from_barge=from_barge) if text else "no speech"
                filt.set(ignored=bool(reason), reason=reason or "")
                if reason:
                    if text:
                        print(f"[ignored] {text}  ({reason})")
                        logbook.halluc(text, reason)
                        # Echo and hallucination rejections are the two that
                        # have historically eaten REAL commands, so they get
                        # distinct codes rather than one "ignored" bucket.
                        # Order matters: "stt bias-prompt echo" contains
                        # "echo", so the more specific hallucination reasons
                        # must be tested FIRST or every whisper hallucination
                        # is misfiled as her own voice echoing back — two
                        # different bugs with two different fixes.
                        if "hallucination" in reason or "bias-prompt" in reason:
                            fail(FridayError.STT_004, reason, transcript=text[:120])
                        elif "echo" in reason:
                            fail(FridayError.VAD_002, reason, transcript=text[:120])
                    self._abandon_speculation("the turn was ignored")
                    self._emit("state", "awake" if self._is_awake() else "listening")
                    self._mark(outcome="ignored")
                    return None
            print(f"[heard] {text}")
            logbook.event("heard", text)

            command = None
            with span("wake.gate", component="assistant") as gate:
                awake = self._is_awake()
                gate.set(awake=awake, wake_word=self.wake)
                if awake:
                    command = text
                elif self._wake_re.search(text):
                    command = self._strip_wake(text)
                    if not command:
                        gate.set(bare_wake=True)
                        self._emit("heard", text)
                        self._speak("yes?")
                        self._awake_until = time.time() + self.window
                        self._mark(outcome="acknowledged")
                        return None

                if command is None:
                    # Heard real words and dropped them because she was not
                    # awake and the wake word was absent. From the user's side
                    # this is indistinguishable from a crash, so it is recorded
                    # explicitly rather than being a bare `return None`.
                    gate.set(dropped=True, transcript=text[:120])
                    self._abandon_speculation("no wake word")
                    self._emit("state", "listening")
                    self._mark(outcome="dropped_no_wake_word")
                    return None

            self._emit("heard", command)

            if command in {"go to sleep", "sleep", "never mind", "stand down"}:
                self._awake_until = 0.0
                self._speak("going to sleep.")
                # §18's continue_listening (P1.3.4): the mic does not stay hot
                # after she is told to stand down. Emitted rather than
                # inferred — a client guessing "did that sound like an ending?"
                # from the wording guesses wrong in both directions.
                self._emit("continue_listening", False)
                self._mark(outcome="slept")
                return None
            if command in {"stop listening", "quit", "shut down", "exit"}:
                self._speak("shutting down. bye.")
                self._running = False
                self._emit("continue_listening", False)
                self._mark(outcome="shutdown")
                return None

            self._emit("state", "thinking")
            self._start_think_listener()        # stay hot-mic'd while she thinks
            note = self._voice_note("pc")       # device + mood + brevity (fast, gapless voice)
            note = self._with_resume_note(command, note)
            try:
                # Spoken turns route through the orchestrator too, so the kernel
                # gets a populated TurnContext and FastPath can intercept.
                if self._stream_ok():
                    # A confirmed preemptive guess is already the answer
                    # (P1.3.2). It goes through Brain.accept_speculation rather
                    # than being returned directly, because that is the one
                    # place the exchange is recorded in history — otherwise she
                    # answers and then has no memory of having been asked.
                    _guess, self._speculated_reply = (
                        getattr(self, "_speculated_reply", None), None)

                    def produce(on_sentence):
                        if _guess:
                            output = self.brain.accept_speculation(
                                command, _guess, extra_system=note)
                            if output.speech_text and on_sentence:
                                on_sentence(output.speech_text)
                            return output
                        return self.orchestrator.process_turn(
                            command, source="pc", on_sentence=on_sentence, speak=True,
                            extra_system=note, num_predict=self._voice_cap,
                            session=getattr(self, "session", None))
                    with self._brain_lock:
                        with span("brain.stream_speak", component="assistant",
                                  speculated=bool(_guess)):
                            reply = self._stream_speak(produce)
                else:
                    with self._brain_lock:
                        with span("brain.generate", component="brain"):
                            with logbook.timer("brain"):
                                reply = self.orchestrator.process_turn(
                                    command, source="pc", speak=True,
                                    extra_system=note, num_predict=self._voice_cap,
                                    session=getattr(self, "session", None))
                    with span("tts.batch", component="tts"):
                        self._speak(reply)
            finally:
                self._harvest_think()           # no leak if the brain errored before speaking
            
            display_text = reply.display_text if reply else ""
            logbook.event("reply", display_text)
            self._spawn_skill_learn(command)   # learn from what she just did
            self._awake_until = time.time() + self.window
            return display_text
        finally:
            self._turn_active = False

    # ── main voice loop (headless) ────────────────────────────────────────
    def run(self):
        self._running = True
        self._speak(f"{self.cfg.assistant_name} online. say {self.wake} to wake me.")
        self._emit("state", "listening")
        print("[friday] listening. ctrl+c to quit.\n")
        while self._running:
            self.tick()

    def stop(self):
        self._running = False
        self._ambient_on = False
        self._sched_on = False
        self._explore_on = False
        self._perceive_on = False
        if self.phone is not None:
            try:
                self.phone.stop()
            except Exception:  # noqa: BLE001
                pass
        if self.vision is not None:
            try:
                self.vision.stop_preview()
            except Exception:  # noqa: BLE001
                pass
        if self.mcp is not None:
            try:
                self.mcp.shutdown()
            except Exception:  # noqa: BLE001
                pass


def main(cfg_path: str | None = None):
    def log(kind, data):
        if kind == "info":
            print(f"[info] {data}")

    try:
        FRIDAY(cfg_path, on_event=log).run()
    except KeyboardInterrupt:
        print("\n[friday] stopped.")

# Back-compat aliases. The class kept its original name so existing imports and
# ~1200 tests keep working; everything the model reads and the user hears says
# FRIDAY.
BAYMAX = Baymax
AK = Baymax
Friday = Baymax
