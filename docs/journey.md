# PROJECT FRIDAY — The Journey

> **This is a diary, not a manual.** It tells how the project grew, in the order it
> happened. Several parts were replaced later: the voice is now Kokoro, the hearing is
> faster-whisper, and it runs on Linux. For the current setup read the
> [README](../README.md).

> Building a real, local, JARVIS/FRIDAY-style AI that *lives with you* — sees, acts,
> remembers, talks, learns, and grows. Everything runs on your own machine.
> This file is the full story: what we built, why, and how — from day one to now.

---

## The dream

Not a voice-command box. A **living presence** like FRIDAY in the Iron Man films:
always there, sees what you're doing, acts on your whole PC and phone, talks *with*
you (not *at* you), remembers you, learns on its own, and gets to know you better
every day. The north star: behave like movie-FRIDAY, on local hardware.

## The machine & stack

- **Hardware:** RTX 5090 (32GB), AMD Ryzen 9 9950X, 128GB RAM.
- **Brain:** `gpt-oss:20b` via **Ollama** (MoE, tool-calling). Vision: `qwen2.5vl:3b`.
- **Ears:** `openai-whisper` (turbo) on CUDA + `silero-vad`.
- **Voice:** `edge-tts` neural, Irish `en-IE-EmilyNeural` (the real FRIDAY — Kerry Condon).
- **UI:** PySide6 + QML HUD (arc-reactor). **Phone:** native Android (Kotlin) companion.
- **The hard constraint we designed around:** this machine **cannot reach huggingface.co**.
  So STT uses openai-whisper (Azure CDN), not faster-whisper/Parakeet (HF). Ollama,
  edge-tts, npm/uvx, ChromaDB CDNs all work — only HF is blocked.

## How we work (the rhythm)

Every feature was built, **compiled, and tested against the real models** before
moving on. Backend changes verified with `py_compile` + live Ollama tests; Android
verified by actually building the APK; UI verified with offscreen renders. Honest
measurement over hope — several big wins came from *measuring* (see "the think
discovery" below).

---

## The build, chapter by chapter

### 1. The core voice pipeline
mic → whisper STT → gpt-oss (tool-calling) → edge-tts → speaker. Wake word **"friday"**,
everything lowercase. Smart endpointing (silero VAD), wake/awake state machine.

### 2. Backend / frontend split + the HUD
Made the brain a real server (`server.py` + `guihub.py`, WebSocket :8766) and the
PySide6/QML Iron-Man HUD a separate thin client — genuine client-server.

### 3. Memory & persona (who she is, who you are)
- `soul.md` — her identity & behaviour (rich movie-FRIDAY persona).
- `profile.md` — durable facts about you, **auto-learned** from conversation.
- `memory.py` — ChromaDB RAG over an Obsidian vault (semantic recall).
- All injected every turn, so she always knows you.

### 4. The agent layer (MCP) + the three giants
- `mcp_client.py` — connects to MCP servers over stdio ("USB-C for AI tools"):
  filesystem, fetch, memory-graph, browser, time, sequential-thinking, sqlite,
  context7, **github** (Docker), **docker**.
- Gave her three "mega-giants": **full terminal**, **full local Docker**, **YouTube**.

### 5. Eyes (vision)
`vision.py` — NDI camera (your webcam over NDI) + screen capture (mss), understood by
`qwen2.5vl:3b`. `see_camera` / `see_screen` / `look_around`. Small vision model so it
fits in VRAM *beside* gpt-oss (no model-swap thrash).

### 6. Chief of staff (goals, tasks, routines)
`chief.py` — goals, tasks, a running journal, reminders/cron, focus/pomodoro, nap
mode, and daily routines (morning brief, night report, weekly review).

### 7. The phone (a real companion app)
Native Android app (`mobile/`): WebSocket to the PC, streams battery/app/notifications,
and lets FRIDAY **control the phone** — open apps, call, text, uninstall, open URLs.
Notification intelligence: read chats, just-flag private/social.

### 8. The arc reactor UI — 3D attempt → premium 2D
Tried a true 3D reactor (QtQuick3D) — it felt wrong, so we went back to **2D done
right**: hand-shaded copper coils, glowing crystal panels, a turbine hub, a blooming
core — rendered and tuned by actually viewing the output.

### 9. HUD layout fix
The left-column boxes overlapped (TELEMETRY graphs spilling into AGENT). Re-balanced
the whole column; verified with an offscreen render.

### 10. Voice mastering (broadcast-grade)
`voicefx.py` — a real vocal-engineer chain on every sentence: high-pass → warmth →
de-harsh → air → compression → subtle room → limiter. Turned flat TTS into a *present,
warm* voice (+~4 dB perceived). Tuned to `voice.md`: 1.1x pace, confident, low-medium emotion.

### 11. Smart notifications + the lag fix
The flood ("speaks every notification") was also causing lag — every notification
queued behind the speak lock. Fixed with: progress/own-activity filter, dedup, a
**per-sender 5-min cooldown**, and **non-blocking** announce (drop, never queue).

### 12. Mobile becomes a full client — glass UI, voice, bubble, persistent service
- Glassmorphism chat UI (frosted blur, animated glows, smooth bubbles).
- **Conversational voice mode** (on-device STT + TTS, hands-free, voice-first by default).
- A **floating bubble** to talk from any app.
- A **microphone foreground service** that lives with the phone (survives app close/reboot).
- One brain, two bodies: **device routing** — media/calls → phone, shell/work → PC.

### 13. Her own MCP server (workspace + music)
`mcp_servers/friday_server.py` — `play_music`/`next`/`prev`/`pause` (media keys),
`setup_workspace` (opens Claude/Spotify/Notes + reads yesterday's log), `daily_recap`.

### 14. Logging, the camera fix, and THE speed fix
- `logbook.py` — `logs/friday.log` (events, tool calls, **timings**) + `hallucinations.log`.
- Camera "first try wrong" → pre-warm NDI at startup + fresh-grab + retry.
- **The big one:** there was no `keep_alive`, so Ollama unloaded gpt-oss after 5 min
  idle and reloaded ~13GB every command (the 9–10s lag). Fix: `keep_alive: -1` +
  startup preload. Plus the smartness fix: stop lowercasing typed input.

### 15. Skills + engineer autonomy + the sandbox
- `skills.py` — teachable how-tos (`skills/*.md`): `list_skills` / `use_skill` /
  `learn_skill`. The index is injected every turn.
- Soul: "you are a real engineer — OWN the task end to end" (verify each step, retry,
  wait for installs).
- `run_shell` became a **persistent terminal sandbox** (cwd persists, background tasks,
  per-command timeouts).

### 16. The agentic coder
`coder.py` + `code_task` — autonomous **plan → write files → run test → read error →
fix → re-test** loop. Verified live: wrote + tested a fibonacci function, green on
iteration 1.

### 17. The living brain (grows like child → expert)
`persona.py` gained `growth.md` — her **evolving understanding of you** (rhythm,
preferences, how to help), injected every turn. `reflect()` rewrites it nightly from
the day's observations. She compounds: each day she knows you a little better.

### 18. Self-directed exploration (curiosity)
`learner.py` + `learn_about` — she researches topics on her own (web → distill → save
to memory, RAG-recallable), with a curiosity queue and an autonomous explore loop that
runs when idle. She also **surfaces** what she learned ("boss, I read up on X…").

### 19. The snappy core — the think discovery
Measured it: gpt-oss is a *reasoning* model that thinks ~5s before answering. Setting
**`"think": false`** dropped first-token from **4.96s → 0.54s** — same model, full
tools, zero extra VRAM. So: think OFF by default (instant), **auto-escalate to deep
reasoning** only for hard tasks (build/debug/plan/etc).

### 20. Streaming voice (talks while thinking)
`brain.respond_streaming` + `tts.say_stream` — she speaks each sentence as it's
generated, overlapping thinking and speaking. Net latency stack: keep_alive (no reload)
+ think:false (no reasoning pause) + streaming = **~0.5–1s to first word** (was 10–13s).

### 21. Real-time perception
`_perception_loop` — watches the screen live and reacts to events as they happen.
**Cheap frame-diff gates the expensive vision model** (still screen = skip; a popup/
error = look closely), so it's real-time without melting the GPU. Speaks up on errors,
finished builds, crashes.

### 22. Self-improvement (learns from doing)
After a multi-step task, she distills it into a reusable **skill** in the background —
so next time she's faster and surer. Verified: turned a "set up a Vue app" run into a
saved `create-vue-project` skill.

### 23. Interruptible conversation (talk *with* her)
Researched the frontier (full-duplex is the industry's 2025–26 leap). Built real
**barge-in**: she listens while speaking, and when you talk over her she **stops
mid-sentence and listens** — echo-gated so she won't trip on her own voice, wired into
the streaming path with an instant-cut watcher. The walkie-talkie feel is gone.

---

## Architecture at a glance

```
backend/
  server.py            entry: singleton + Friday + GUI hub + job loop
  config.yaml          one place to tune everything
  friday/
    assistant.py       the orchestrator: loops, routing, proactivity, perception,
                       reflection, self-improvement, barge-in
    brain.py           gpt-oss tool-loop + streaming + think-control
    audio.py           mic + silero VAD + BargeMonitor (interruption)
    stt.py  tts.py     whisper  /  edge-tts (+ streaming + mastering)
    voicefx.py         the vocal mastering chain
    vision.py          NDI camera + screen + change-detection
    memory.py persona.py  RAG vault  /  soul+profile+growth (+reflect)
    chief.py           goals, tasks, routines, reminders
    skills.py learner.py coder.py   teachable skills / curiosity / agentic coding
    mcp_client.py      the MCP agent layer
    phone.py guihub.py logbook.py   phone hub / GUI ws / logging
  mcp_servers/friday_server.py   her own workspace+music MCP server
frontend/              PySide6 + QML Iron-Man HUD (thin client)
mobile/                native Android companion (chat + voice + bubble + control)
persona/               soul.md, profile.md, growth.md
skills/  knowledge/  agenda/  friday-notes/  logs/   her files
```

## Roadmap status

**Done — every original pillar:** perception (eyes + real-time screen) · hands
(terminal/phone/MCP/docker/github) · one brain across PC+phone · on-demand research ·
autonomous exploration · daily growth/reflection · proactive voice · streaming speech ·
snappy core · curiosity surfacing · agentic coder · self-improvement · interruptible
conversation.

**Where it goes next** (refinement, not new pillars):
- Affective awareness — read mood from voice tone + face and adapt.
- Autonomous goal pursuit — make progress on your goals over hours, unprompted.
- True full-duplex — neural echo cancellation for seamless overlap.
- A bigger core model — the one knob that raises raw reasoning.
- And the real work: **living with her**, letting the compounding loops (growth,
  skills, exploration) make her a little more *her* every day.

---

*Built one real piece at a time. The next chapter is using her.* 🔵
