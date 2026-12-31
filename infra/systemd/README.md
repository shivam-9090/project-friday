# FRIDAY process model

One control plane, one voice loop, one worker, one realtime agent. Nothing here
duplicates anything else — if two units ever bind the same port again, that is a
bug, not a configuration choice.

| Unit | Process | Port | Role |
|---|---|---|---|
| `friday-api.service` | `uvicorn apps.api.main:app` | 8000 | **The control plane.** Device pairing, JWTs, `/ws`, dashboard, confirmations, jobs, NightOps. The single authority for durable state. |
| `friday-voice.service` | `backend/server.py` | — | The desktop voice loop (mic → STT → orchestrator → TTS). Owns audio hardware. Publishes its events to the bus. |
| `friday-worker.service` | `arq apps.worker.main.WorkerSettings` | — | Background jobs: learning tasks, routines, reminders, the NightOps mission loop. |
| `friday-agent.service` | `apps/agent/main.py` | — | LiveKit realtime voice agent for phone/remote clients. |

Postgres (5432), Redis (6379) and LiveKit (7880) come from
`infra/compose/docker-compose.yaml`.

## Two phone hub PROCESSES, one phone hub IMPLEMENTATION

Two hub *instances* run, because they live inside two different *processes*,
and a phone can only be plugged into one of them at a time:

| Hub instance | Lives in | Port | Auth |
|---|---|---|---|
| `PhoneHub` (`backend/friday/phone.py`) | `friday-voice.service` (raw `websockets`, started by `Baymax.__init__`) | 8765 | `PHONE_HUB_TOKEN` via the `friday-auth-<token>` subprotocol |
| `FastAPIPhoneHub` (`friday_core/phone_hub.py`) | `friday-api.service`, via `/ws` | 8000 | device JWT (pair via `/device/pair`), or the same local token over loopback only |

Point `Prefs.host`/`Prefs.port` in the Android app at whichever process you
actually run day-to-day — for the common single-machine setup that's
`friday-voice.service`, port 8765.

These two used to be **two independent reimplementations** of the same
state/notification/command logic — that's exactly how the standalone one kept
a query-string-token auth path alive for months after the ASGI one was
hardened. Both now subclass `friday_core.phone_hub.PhoneHubCore`, which holds
everything except the one thing that genuinely differs between an ASGI
WebSocket and a raw `websockets` socket: how a frame actually gets sent. See
`tests/test_phone_hub_unification.py`.

## Why there is no separate kernel or FVPU unit

There used to be a `friday-kernel.service` and a `friday-fvpu.service`.

- `friday-kernel.service` ran the *exact same* uvicorn command on the *same
  port* as `friday-api.service`. Enabling both guaranteed a bind conflict. It
  has been deleted.
- `friday-fvpu.service` actually launched the legacy voice server, not the FVPU.
  It is now `friday-voice.service`, named for what it does.

The cognitive kernel and the FVPU are **libraries** (`friday_core/kernel/`), not
processes. They are loaded in-process by whichever component runs a turn, which
is why every client must go through `ConversationOrchestrator.process_turn` —
that is the only place the kernel is wired in.

## Turn routing

```
desktop mic ─┐
QML HUD ─────┤
phone app ───┼─→ ConversationOrchestrator.process_turn ─→ kernel ─→ tools
LiveKit ─────┤        (FastPath, policy, TurnContext)
REST API ────┘
```

Calling `Brain.respond()` directly bypasses the kernel TurnContext and FastPath.
`tests/kernel/test_turn_context_propagation.py` fails the build if that happens.

## Secrets

`friday.env` is **git-ignored** and holds live secrets. The tracked template is
`friday.env.example`. Generate real values with:

```bash
./scripts/rotate-secrets.sh
```

## Install

First change `/opt/project-friday` and `YOUR_USER` in the `.service` files to your own folder and user.

```bash
sudo cp infra/systemd/*.service /etc/systemd/system/ && sudo systemctl daemon-reload
```
