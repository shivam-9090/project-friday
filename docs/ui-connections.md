# FRIDAY UI connection map

## Runtime flow

`run_backend.sh` starts the API control plane first, waits for it, then starts the desktop voice/vision adapter in strict runtime-client mode. The API is the authoritative reasoning, policy, tools, memory, job, and approval runtime.

- Desktop QML sends conversation/listen/eye/ambient commands to the local GUI WebSocket at `ws://127.0.0.1:8766` (configured by `gui.port`).
- Desktop QML separately reads paired-phone presence from the authenticated API WebSocket at `ws://127.0.0.1:8000/ws` (configured by `api.port`).
- Android uses the configured HTTPS gateway for pairing, auth, chat, voice tokens, events, notifications, and approval polling.
- The browser dashboard uses same-origin authenticated `/api/...` requests. Its bearer token is sent in the Authorization header, never export or log-stream URLs.

## UI endpoint mapping

| UI | Method / endpoint | Purpose |
|---|---|---|
| Android | `POST /device/pair` | Pair public device identity |
| Android | `POST /device/challenge` | Request one-time auth challenge |
| Android | `POST /device/auth` | Exchange signed challenge for tokens |
| Android | `GET /device/approvals/pending` | Poll real pending R2/R3 actions |
| Android | `POST /device/approvals/{id}/approve` | Submit payload-bound biometric signature |
| Android | `POST /device/approvals/{id}/reject` | Reject pending action |
| Android | `POST /voice/token` | Create authenticated realtime voice session |
| Android | API WebSocket `/ws` | Chat, durable events, replies, device state |
| Dashboard | `GET /api/dashboard/status` | Real CPU, RAM, DB, Redis and counts |
| Dashboard | `/api/dashboard/memories...` | Search, create, edit, approve, archive, export memory |
| Dashboard | `/api/dashboard/jobs...` | Inspect and dispatch durable work |
| Dashboard | `GET /api/dashboard/logs/stream` | Authenticated streaming logs |
| Dashboard | `/api/traces`, `/api/doctor` | Black-box turns and component health |
| Desktop | GUI WebSocket command `text` | Typed conversation turn |
| Desktop | GUI WebSocket command `listen` | Toggle voice listening |
| Desktop | GUI WebSocket command `eye` | Toggle camera/file visual input |
| Desktop | GUI WebSocket command `ambient` | Toggle ambient vision |

All phone approval decisions synchronize the mobile `ExecutionApproval` audit row and the executor's `PendingConfirmation` token. Dashboard approval/rejection synchronizes the same two records.
