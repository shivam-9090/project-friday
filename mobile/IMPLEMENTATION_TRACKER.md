# Android app: implementation tracker

Last audited: 2026-08-05  
Branch: `develop`  
Source audit: `MOBILE-APP-ISSUE.MD`, a private working note that is not in this repository.

This is the implementation source of truth. The source audit explains the
architecture and risks; this file tracks repository work and verification.

Legend:

- `[x]` implemented and verified
- `[ ]` required
- `PARTIAL` useful infrastructure exists, but the product requirement is not met

## Release gates

- [ ] One Android microphone/media session survives 20 conversational turns.
- [ ] Phone audio uses central Faster-Whisper and Kokoro in normal operation.
- [ ] User barge-in stops stale agent audio and preserves the new utterance.
- [ ] Desktop, API and LiveKit use one authoritative conversation/runtime state.
- [ ] Reconnect replays missed events without duplicating turns or tool actions.
- [ ] Release APK rejects cleartext control traffic and protects credentials.
- [ ] Sensitive phone actions require device-side, payload-bound approval.
- [ ] Raw sensor data cannot bypass the Mobile Context Broker and Kernel.

## M0 — control-plane and security foundation

- [x] Backend exposes paired-device `/device/pair`, `/device/auth`, refresh and revocation-aware JWT validation.
- [x] Backend exposes one paired-device `/ws` control endpoint and durable event replay primitives.
- [x] Point the APK exclusively at the paired API gateway (`https` + `wss /ws`), not the production port-8765 hub.
- [x] Use one endpoint model for pairing, refresh, WebSocket control and voice-token requests.
- [x] Move access token, refresh token and legacy device secret into Keystore-backed encrypted storage.
- [x] `PARTIAL` Extend Keystore-encrypted storage to the local session/outbox state (MOBILE-APP-ISSUE.MD P1 "Encrypted local Room/outbox storage"): `SessionStore` (`conversation_id`, `voice_session_id`, `last_seen_event_id` replay cursor, `outbound_sequence`) now goes through `SecureCredentialStore` (Android Keystore AES-GCM — the same primitive already used for bearer credentials) instead of plaintext `SharedPreferences`. `SecureCredentialStore` was generalized to take a `prefsName`/`keyAlias` pair so each domain gets an isolated backing file and Keystore key — rotating or wiping the session bucket never touches credentials or vice versa. Also switched its writes from `apply()` to `commit()`, preserving the original plain-`SharedPreferences` `SessionStore`'s synchronous-durability guarantee for the replay cursor and outbound sequence number (losing the last write on a crash there would mean silently reusing or skipping an id). `assembleDebug`/`testDebugUnitTest` both clean. `PARTIAL` because this is encrypted key/value storage, not a Room-backed structured outbox — there's still no durable, replayable queue of not-yet-acknowledged outbound turns (that's the separate, still-open M2 "persist pending outbound turns" item).
- [x] Non-exportable asymmetric device identity replacing shared device secrets: `DeviceIdentity.kt` generates a Keystore-resident EC (P-256) keypair (`PURPOSE_SIGN` only, never exportable) and sends only the public key during `/device/pair`; auth is `/device/challenge` (fresh single-use nonce) → sign with the Keystore private key → `/device/auth` with `(challenge_id, signature)`. Backend: new `devices.public_key` column + `device_challenges` table (additive migration, applied via `init_db()` — no formal migration tool in this project), `friday_core.security.verify_device_signature` (ECDSA/SHA-256 via `cryptography.hazmat`), challenges are one-time-use (replay-rejected) and expiring. The legacy shared `device_key` path still works unmodified for devices that paired before this — both are accepted server-side; the mobile client itself now only ever takes the new path. 15 backend tests (real EC keypairs, full pair→challenge→sign→auth round trip, wrong-key/tampered-nonce/replay/expiry/malformed-input/RSA-confusion all verified rejected) + 4 mobile tests for the one Keystore-independent piece (PEM wrapping). Keystore key generation/signing itself is not unit-tested (needs Robolectric or a real device — not set up).
- [x] Disable release cleartext traffic and exclude credentials/databases from backup and device transfer.
- [x] Add persistent `conversation_id`, `voice_session_id`, `turn_id`, outbound sequence and replay cursor.
- [x] `PARTIAL` Signed sequence-numbered event envelopes (MOBILE-APP-ISSUE.MD P0 #9): a device with a `public_key` on file must sign its `chat` envelopes with the same Keystore private key used for device auth — `friday_core.security.envelope_payload_string`/`verify_envelope_signature` compute/verify a plain `"type:sequence:turn_id:text"` string (not the JSON blob, to avoid cross-platform JSON re-encoding drift), and the `/ws` handler in `apps/api/main.py` rejects a missing or invalid `sig` with `turn.failed` for any device that has a `public_key`. Mobile: `FridayService.signedChatEnvelope()` builds this signature via `DeviceIdentity.sign()` for both `sendChat` and `sendChatVoice`. Legacy shared-`device_key` devices (no Keystore keypair, no `public_key` on file) are unaffected — the server simply doesn't require `sig` for them. 5 new backend tests (`tests/test_signed_envelopes.py`): no-signature rejected, valid signature processes normally, tampered text invalidates a genuine signature, a signature from a different device's key is rejected, legacy device is unaffected. Full backend suite: 475 passed, 5 skipped. `PARTIAL` because only the `chat`/text-command envelope is signed — `mode`, `catch_up` and `event_ack` control messages are still unsigned (lower value: they don't trigger orchestrator/tool execution the way `chat` does).
- [x] Desktop HUD shows live mobile-companion connection status: `apps/api/main.py`'s `/ws` handler broadcasts a `device_status` event (`{connected, device_count}`) to every connected client whenever a real phone (not the desktop's own loopback connection, which registers under the dummy all-zero device id) registers/unregisters, and sends the current snapshot to a client immediately on connect so it doesn't have to wait for the next phone event. `friday_core.phone_hub.PhoneHubCore.connected_device_ids()` is the new public accessor this reads from. `frontend/main.py` (`BackendClient._loop`) translates the event into a Qt signal; `Main.qml` renders a second status dot next to the existing "backend online" one — "mobile linked" (cyan) / "mobile not connected" (gray), with a count when more than one phone is connected. 5 new backend tests (`tests/test_mobile_connection_signal.py`). **Manually verified live**: started the real backend + desktop HUD, screenshotted "mobile not connected", opened a real authenticated WebSocket connection standing in for a phone, screenshotted the dot flipping to "mobile linked" with no reconnect needed, closed it, screenshotted the dot reverting — full round trip confirmed working end-to-end, not just unit-tested.
- [x] Fixed a real desktop-HUD bug found during manual testing: after a dropped/reconnected `/ws` connection, `Main.qml` could get permanently stuck showing "loading"/"INITIALIZING" even though the backend was fully functional and chat was flowing — because typed/text chat turns never emit `state` transitions the way voice turns do (only `heard`/`reply`), so nothing ever cleared the reconnect placeholder state. Fixed by treating a successful reconnect (`"connected to backend"`) and the arrival of `heard` — both unambiguous proof the link is actually working — as implicit resets out of a stuck `"loading"` mode. **Reproduced and manually verified the fix**: killed the live API process mid-session (screenshotted the stuck "loading"/INITIALIZING" state, confirming the bug), restarted it, and screenshotted the HUD correctly recovering to "LISTENING" on reconnect instead of staying stuck.
- [x] Fixed mobile wake-word default drift: `backend/config.yaml`'s desktop wake word was deliberately changed to `"hey"` (tested more reliably than "baymax"), but `mobile/.../Prefs.kt`'s default was never updated to match (`"baymax"`) and `VoiceManager.kt`'s internal fallback said `"friday"` — three different defaults across the stack, with no in-app UI to even see or change it. `Prefs.wakeWord` and `VoiceManager.wakeWord`'s fallback now both default to `"hey"`, matching desktop.
- [x] Found (during a follow-up code-audit pass) that the "hey" default itself exposed a real, separate bug: `VoiceManager`'s wake-word matching (`containsWake`, and the wake-detection/stripping logic in `handle()`) used plain substring search (`String.contains`/`indexOf`), which was harmless with the old "baymax" default (unlikely to appear inside another word) but not with "hey" — a literal substring of "they", "obey", "whey", "grey", etc. Any sentence containing one of those words would false-trigger a wake. Fixed by extracting a pure, testable `WakeWordMatcher` (word-boundary regex matching, `\bhey\b` not bare `hey`) and wiring it into `VoiceManager`. 11 new unit tests, including the exact "they"/"obey"/"whey" false-positive cases. `friday_core.orchestrator`'s own server-side wake check is exact-match already (safe); `backend/friday/assistant.py`'s desktop `tick()` uses the same substring pattern (`self.wake in text`) and likely has the identical bug server-side — not fixed here (out of scope for this mobile-focused pass), flagged as a follow-up.
- [x] Scope replay to the authenticated device/conversation and acknowledge durable event delivery.
- [x] Fail a voice turn visibly and resume listening when WebSocket send/reply delivery fails or times out.
- [x] Restrict raw batch/stream Runtime endpoints to loopback or a strong service token.
- [x] Code-audit pass over today's bound-service refactor found and fixed two real regressions it introduced: (1) `MainActivity.statusPoll` — a self-rescheduling 1s `Handler` loop — was only ever stopped in `onDestroy()`, but the service bind/unbind lives in `onStart()`/`onStop()`; while merely backgrounded (not destroyed), the poll kept ticking, saw `service == null`, and silently re-bound to `FridayService` moments after `onStop()` had deliberately unbound it — defeating the whole bind lifecycle and leaking a live binding while the Activity wasn't visible. Fixed by starting/stopping `statusPoll` in `onStart()`/`onStop()` alongside the bind. (2) `TalkActivity.onDestroy()`'s "restore whatever Talk-mode you had" logic (`service?.setConversational(wasConversational)`) was dead code: `onStop()` always runs before `onDestroy()` in the normal Android lifecycle and already nulled `service` there, so the restore call never actually fired — silently broken since the refactor landed. Fixed by moving the restore into `onStop()` itself, before the service reference is cleared. `assembleDebug`/`testDebugUnitTest` both clean.
- [x] Replace static activity callbacks with a bound service plus `StateFlow`/durable repository: `FridayService` now exposes a real `Binder` (`LocalBinder.getService()`) and a multicast `SharedFlow<Pair<String,String>> events`, replacing the old single-slot static `chatListener` field that silently dropped one Activity's callback whenever another became resumed and overwrote it. `MainActivity` and `TalkActivity` bind/unbind in `onStart()`/`onStop()` and collect `events` inside `lifecycleScope.launch { repeatOnLifecycle(STARTED) { ... } }`, so any number of bound Activities observe concurrently without collision, and the collector is automatically paused/resumed with the Activity's lifecycle instead of a manual field being nulled in `onPause()`. `TalkActivity`'s old poll-until-`FridayService.instance`-is-non-null loop (`waitForServiceThenTalk`, up to 6s of 150ms polling) is replaced by the `ServiceConnection.onServiceConnected` callback itself as the "ready" signal. `FridayService.instance` (a plain read-only ambient status field, not a callback registration) is intentionally kept for the few remaining call sites that are Services, not Activities — `BubbleService` (a genuine app-wide singleton overlay) and `NotificationListenerService` — since those don't have the leak/collision failure mode this item targets and converting them would add binding complexity with no correctness benefit. Added `androidx.lifecycle:lifecycle-runtime-ktx:2.8.4` for `lifecycleScope`/`repeatOnLifecycle`. Verified: `./gradlew testDebugUnitTest` (48 tests, all passing) and `./gradlew assembleDebug --offline` both green. Not yet verified on a physical device (multi-window/simultaneous-Activity binding, the actual scenario this fixes, can't be exercised in this environment).
- [x] Add per-device revoke/list controls and lost-phone response: `GET /devices` (all paired devices, newest-first, each tagged `auth_method: "asymmetric"|"legacy"`) and `POST /devices/{device_id}/revoke` (sets `device.is_active = False` and bulk-revokes every outstanding `RefreshToken` row for that device) in `apps/api/main.py`. Both are local-operator endpoints — protected only by the existing global loopback/Tailscale middleware, not per-device JWT — since revoking a lost phone is necessarily done from a *different*, trusted machine. Already-issued short-lived access tokens are not individually blocklisted and remain valid until natural expiry (accepted limitation of stateless JWTs, documented in the endpoint docstring); the revoked device is immediately locked out of minting new tokens (`authenticate_device`'s existing `is_active` check rejects it, verified by test). 6 new backend tests (`tests/test_device_revocation.py`): auth-method reporting for both legacy and asymmetric devices, paired-newest-first ordering, deactivation + refresh-token revocation on a real round-tripped token, idempotent re-revoke (reports 0 the second time), revoked device can no longer authenticate, unknown device is a 404. Full backend suite: 458 passed, 5 skipped (no regressions).

## M1 — continuous central voice

- [x] `PARTIAL` Backend can issue LiveKit tokens and has local Whisper/Kokoro LiveKit adapters.
- [x] `PARTIAL` Backend LiveKit worker uses Silero VAD and the shared orchestrator class.
- [x] Restrict LiveKit grants to one ten-minute room, microphone-only publish and room-scoped subscribe.
- [x] Add the LiveKit Android SDK and a `RealtimeMediaClient`.
- [x] `PARTIAL` Use one continuous WebRTC microphone track during active sessions; physical 20-turn acceptance remains.
- [x] `PARTIAL` Bypass Android STT/TTS in the normal central-media path; an explicit degraded-mode UI/policy remains.
- [x] Add `VoiceStateMachine` and `VoiceSessionController` as the sole microphone/session owners; `FridayService` now delegates session lifecycle, media state, replies and turn-failure handling to the controller instead of ad hoc callback-flipping between `VoiceManager`/`RealtimeMediaClient`. 39 unit tests (JUnit, no Robolectric — pure logic + injected fakes). Not yet verified on a physical device.
- [x] Implement `OFF → ARMED → CONNECTING → LISTENING → USER_SPEAKING → THINKING → ASSISTANT_SPEAKING`.
- [x] `PARTIAL` Generation-aware cancellation: done (every state-changing call is generation-checked; a stale async callback is rejected, not applied). Barge-in: the fsm/controller fully support it and it's wired for the **local** backend (`VoiceManager.onSpeechStarted` during `ASSISTANT_SPEAKING` triggers `cutAssistantAudio` + `bargeIn()`), but the **central/LiveKit** path has no audio-level "user started talking over the agent" signal yet — subscribed agent audio just renders automatically with no interrupt hook — so central-media barge-in remains unimplemented pending that signal source.
- [ ] Verify AEC, noise suppression, gain control and actual communication route.
- [x] Fixed a real desktop-voice-loop self-echo bug found during manual testing (`backend/friday/assistant.py`, not mobile — the desktop PC's own voice loop): `_start_think_listener()`/`_harvest_think()` (the "stay hot-mic'd while she thinks" listener) keeps recording through her ENTIRE thinking+speaking phase, not just the thinking gap, and handed its capture to the next turn via the same `self._pending_utterance` field `_grab_interruption()` (the real, volume-threshold-proven barge-in monitor) uses. `tick()` couldn't tell the two apart and treated ANY pending utterance as `from_barge=True`, which — by design — skips `_should_ignore()`'s echo-filtering entirely, since a *proven* barge-in already established it's the user's voice. The hot-mic capture was never proven; it just picked up whatever the mic heard while she was talking, including her own reply through the speakers. Confirmed live: BAYMAX said "opening youtube for you", the mic caught it, and the exact same text came back as `[heard]` in the same second with zero filtering — then a YouTube video's own audio kept getting captured the same way, producing a cascade of nonsense replies. Fixed with a `_pending_from_proven_barge` flag set correctly by each source; only the BargeMonitor path (genuinely proven) skips filtering now. 4 new tests (`tests/test_echo_filter_barge_source.py`). Reproduced and fixed live on the running backend, not just unit-tested. Separately found (not yet fixed): the live backend leaks an idle-in-transaction DB connection (stuck `SELECT` on `queued_notifications`, observed twice, 5-15+ minutes each) that blocks schema-altering queries — needs investigation in `backend/friday/phone.py`'s `PhoneHub` DB usage.
- [ ] Add a local wake-word engine for ARMED mode without full transcription.
- [x] Session timeout, manual pause and fatal-route/network termination all route through `VoiceSessionController.stop()`/`endSession()`. Idle timeout: 5 minutes of armed silence (LISTENING, nobody talking, no turn in flight) auto-`endSession()`s via `FridayService`'s `Handler.postDelayed`, cancelled the moment the user actually speaks or a turn starts; timer logic is centralized on the fsm's transition hook so it can't be forgotten at a new call site. 5 unit tests using a fake manually-fired scheduler (no real time in tests).

## M2 — authoritative conversation and replay

- [ ] Persist or centrally own conversation message history instead of one `Brain.messages` list per process/job.
- [x] `PARTIAL` Carry device/session/conversation/turn/generation identity through control events, LiveKit metadata and Kernel evidence; durable turn-claim enforcement remains.
- [x] Remove the streaming-turn exception from central Runtime delegation via an NDJSON sentence/final-turn protocol.
- [x] Make the LiveKit worker a strict media/STT/TTS adapter to the authoritative Runtime rather than a fallback brain owner.
- [x] `PARTIAL` Server-side turn idempotency: `ProcessedTurn` (new `processed_turns` table, `friday_core/database.py`) records each completed `turn_id`'s terminal `display_text`/`speech_text`/`generation_id`. The `/ws` chat handler (`apps/api/main.py`) checks it before calling `orchestrator.process_turn` — a `turn_id` that's already completed replays the stored reply instead of re-running the orchestrator (and re-executing any tool calls the turn made). 4 new backend tests (`tests/test_turn_idempotency.py`, using this repo's established `MockWebSocket`-direct-call pattern): duplicate turn_id processes once and replays the reply, distinct turn_ids both process normally, the persisted row round-trips the exact terminal result, a message with no turn_id (legacy clients) is never deduplicated. Full backend suite: 462 passed, 5 skipped. `PARTIAL` because this is server-side dedup only — the mobile client still doesn't persist an outbox of not-yet-acknowledged sends across a process death, so it can't yet *originate* a deliberate retry; today's client only ever sends a turn_id once and reports failure on timeout (see `FridayService.sendChatVoice`/`armReplyTimeout`), so the duplicate-delivery path this protects against is currently a defense-in-depth measure (a WS message theoretically redelivered by a lower layer) rather than something reachable through today's mobile code paths.
- [ ] Resume the same conversation after APK, Runtime and network restart.
- [ ] Implement phone ↔ desktop session handoff.

## M3 — mobile presence and context

- [ ] Add explicit Presence modes: Off, Basic, Contextual and Journal.
- [ ] Add staged coarse/fine/background location and activity permissions.
- [ ] Add event-driven geofences and Activity Transition API integration.
- [ ] Add Bluetooth, network, charging, screen and foreground-app evidence.
- [ ] Correct the hard-coded `screen_on=true` telemetry.
- [ ] Add confidence, source, timestamp, TTL, evidence and hysteresis to fused context.
- [ ] Send semantic zones/activity by default; keep precise coordinates temporary and task-scoped.
- [ ] Add typed privacy, attention, audio, network and interaction states.
- [ ] Add deterministic context rules with cooldowns and Kernel authorization.
- [ ] Add semantic journal retention without default raw GPS history.

## M4 — mobile privacy and approvals

- [ ] Add a Mobile Context Broker between sensors and model-visible World State.
- [x] `PARTIAL` Filter notifications locally; block OTP/authentication and configured sensitive apps: `NotificationFilter.kt` (pure Kotlin, no Android dependency) runs every notification through `SensitiveNotificationDetector` before `NotificationListener` ever serializes or queues it — OTP codes, password-reset prompts, card numbers, CVV mentions, account-verification links and balance notifications are matched by regex heuristics and **never forwarded, in any mode** (matches MOBILE-APP-ISSUE.MD's "Never send or permanently store" list — they're dropped before construction, not filtered after). Per-app blocklist (`Prefs.blockedNotificationApps`) and a forward mode (`Prefs.notificationForwardMode`: `FULL`/`TITLE_ONLY`/`OFF`, defaulting to `TITLE_ONLY` — a behavior change from the previous unconditional full-content forwarding) are configurable, though there's no Settings UI to edit them yet (SharedPreferences keys only). 16 new unit tests (`NotificationFilterTest.kt`, `SensitiveNotificationDetectorTest.kt` — the first fully Android-independent test coverage outside `VoiceStateMachine`/`VoiceSessionController`), all passing; `assembleDebug` clean. `PARTIAL` because: no semantic `category`/AI-generated `summary` field (the doc's example payload implies LLM summarization, out of scope — no model work this pass), no per-app allow/block Settings UI, and the sensitive-content regexes are heuristic — they will have false negatives on notification formats not yet seen (e.g. non-English OTP phrasing).
- [ ] Add sensor-specific retention and redacted security/runtime audit streams.
- [ ] Require visible one-time authorization for camera and screen-sharing sessions.
- [ ] Replace direct call/SMS execution with prepare → visible review → biometric signed approval → execute.
- [x] `PARTIAL` Add payload-bound `BiometricPrompt` approval for R2/R3 actions: new `friday_core.security.approval_payload_string`/`verify_approval_signature` (a payload-bound extension of the same ECDSA verification used for device auth), `ExecutionApproval.device_id` column (additive migration, applied to the live DB), and three endpoints in `apps/api/main.py` — `GET /device/approvals/pending`, `POST /device/approvals/{id}/approve` (device-JWT + signature over the exact `(approval_id, tool_name, arguments)` tuple; wrong key, tampered arguments, another device's approval, expired, and already-decided are all verified-rejected), `POST /device/approvals/{id}/reject` (device-JWT only, no signature needed since a rejection grants no capability). The server computes the exact string the phone must sign and hands it back as `payload_to_sign`, so the two platforms never need to independently reconstruct matching JSON encoding. Mobile: `ApprovalManager.kt` (poll + submit), `ApprovalActivity.kt` (shows the action, gates "Approve" behind a real `BiometricPrompt.BIOMETRIC_STRONG` prompt, then calls `DeviceIdentity.sign()` — the same Keystore key already used for device auth — on the server-provided payload verbatim), `FridayService` polls `/device/approvals/pending` every 20s while running and posts a high-priority notification per new pending approval. 8 new backend tests (`tests/test_biometric_approval.py`). Full backend suite: 470 passed, 5 skipped. `PARTIAL` because the Kernel/orchestrator side that actually CREATES an `ExecutionApproval` row when an R2/R3 tool is about to execute is not wired up yet (`ExecutionApproval` has no producer anywhere in the codebase) — this is the verification primitive and device-facing API it depends on, not yet gating any real tool execution. Biometric prompt itself, and the Keystore signing call it triggers, cannot be exercised without a physical device (same limitation as `DeviceIdentity`'s Keystore calls generally).
- [x] `PARTIAL` Add E2EE media keys for LiveKit voice (MOBILE-APP-ISSUE.MD P0 #10): `/voice/token` (`apps/api/main.py`) generates a random 32-byte key per room and persists it in a new `livekit_room_keys` table (`friday_core.database.LiveKitRoomKey`, additive migration applied to the live DB), returned to the mobile client as a new `shared_key` field alongside the room token — same TLS+device-JWT-authenticated response, no separate secure channel needed. The LiveKit worker (`apps/agent/main.py`'s `_load_room_encryption`) looks the key up by room name and passes `rtc.E2EEOptions`/`KeyProviderOptions` to `ctx.connect(encryption=...)`; the mobile client (`RealtimeMediaClient.kt`) builds the matching `io.livekit.android.e2ee.E2EEOptions` and passes it via `RoomOptions` to `LiveKit.create(...)` before connecting. Both installed SDKs (`livekit-android:2.27.0`, Python `livekit`/`livekit-agents` 1.6.5) support this natively — confirmed by inspecting the actual installed AAR/package, not just docs. Both sides **fail open** (join unencrypted) if no key is on file, rather than refusing the session — deliberate for this rollout: E2EE here defends against a curious/compromised SFU operator, not the device's own auth boundary, so an older client or an unlucky race shouldn't just stop working. 9 new backend tests across `tests/test_mobile_voice_token.py` (key generation, per-call uniqueness, DB persistence) and `tests/test_livekit_e2ee.py` (worker finds/uses the right room's key, ignores another room's, fails open when none exists). Full backend suite: 480 passed, 5 skipped. Mobile `assembleDebug`/`testDebugUnitTest` both clean. `PARTIAL` because: no key rotation within a session (matches the "no rotation" note above — sessions are already single-use, 10-minute rooms, so this is arguably already met, but `ratchetSharedKey`/`ratchetKey` exist in both SDKs and aren't used); nothing has been done to confirm frames are actually encrypted on the wire (would need a packet capture against a live LiveKit server, not available in this environment); and no logging audit was done to confirm the key itself is never logged.
- [ ] Add Play Integrity policy for pairing and sensitive actions.
- [ ] Add Standard, Privacy, Emergency and isolated Developer security modes.

## M5 — mobile intelligence and device capabilities

- [ ] Register the Android device as a typed Local Software Fabric provider.
- [ ] Add camera capture, OCR and deliberate vision sessions.
- [ ] Add user-approved app-only screen sharing.
- [ ] Add notification classification and context-sensitive delivery.
- [ ] Add pocket/face-down/desk gesture inference with confidence and cooldowns.
- [ ] Add driving/walking/private interaction policies.
- [ ] Add offline wake word, VAD, emergency stop, queued requests and fixed safe commands.
- [ ] Add workspace prepare/handoff automations using verified context.

## M6 — human conversational speech runtime

- [ ] Add a typed conversational state controller between continuous audio and the authoritative Runtime.
- [ ] Add semantic turn completion so thinking pauses do not prematurely commit a turn.
- [ ] Distinguish sparse backchannels from committed turns and intentional interruption.
- [ ] Add conversational repair for uncertain STT and corrected/abandoned intentions.
- [ ] Add a typed speech-act plan for acknowledgement, answer, clarification, progress, result, warning and handoff.
- [ ] Stream honest acknowledgements and incremental answer segments tied to real execution.
- [ ] Preserve only actually delivered speech in history after interruption.
- [ ] Add delivery modes (Natural, Brief, Focused, Driving, Private, Quiet and Urgent).
- [ ] Add a bounded conversation-preference profile for timing, language switching and pronunciation.
- [ ] Improve Kokoro phrase segmentation, pronunciation, prosody, pause control and streaming phrase queues.
- [ ] Benchmark Sesame CSM 1B as an experimental context-conditioned renderer with Kokoro fallback.
- [ ] Benchmark Moshi only as a full-duplex interface while keeping Runtime memory/tools/safety authoritative.
- [ ] Verify first-audio latency, false-interruption recovery, stable voice identity and mixed-language pronunciation.

## Required verification

- [ ] `PARTIAL` Android unit tests: session state now covered (`VoiceStateMachineTest`, `VoiceSessionControllerTest`, 39 tests — first JUnit infra in this module, added alongside). Endpoint construction, outbox/replay and crypto envelope behavior remain uncovered.
- [ ] Android instrumentation tests cover permissions, foreground service and encrypted persistence.
- [x] `PARTIAL` Backend tests cover device-scoped replay and conversation identity; duplicate-turn rejection remains.
- [ ] Security tests cover MITM/cleartext rejection, replay, stolen-token-only auth and revocation.
- [ ] Physical Moto G54 test covers 20 turns, interruption, Wi-Fi loss, Bluetooth loss/recovery and privacy indicators.
- [ ] Human acceptance confirms central STT/Kokoro voice and no `thinking forever` state.

Current evidence: Android `:app:assembleDebug --offline` succeeds with LiveKit
Android 2.27.0; the strict focused mobile/API/auth/replay set passes 69 tests;
the maintained repository suite passes 437 tests with 5 skipped. Repository-root
collection additionally reaches an unrelated `sandbox/fib-demo` import error.
Physical Moto G54 and live WSS/LiveKit service acceptance are not yet complete.

Since then: `VoiceStateMachine`/`VoiceSessionController` added and wired into
`FridayService` (replacing its direct `VoiceManager`/`RealtimeMediaClient`
callback-flipping), idle session timeout, and asymmetric device identity
(`DeviceIdentity.kt` + backend `/device/challenge` + `verify_device_signature`)
replacing the client's use of the shared `device_key` pairing flow.
`./gradlew testDebugUnitTest` passes 48/48 (`VoiceStateMachineTest` 20,
`VoiceSessionControllerTest` 24, `DeviceIdentityTest` 4); `./gradlew
assembleDebug --offline` still succeeds. Backend: `pytest
tests/test_device_asymmetric_identity.py` passes 15/15 (real EC keypairs,
full round trip, all rejection paths); full repo suite passes 449 (up from
437). Not yet exercised on a physical device — the FSM/controller logic and
the crypto protocol's server-side half are both fully tested, but the real
`VoiceManager`/`RealtimeMediaClient` wiring and the actual Keystore
key-generation/signing calls are not (need Robolectric or a real device).

## Current implementation order

1. M0 secure unified control plane and durable identity/replay.
2. M1 continuous LiveKit media and state machine.
3. M2 authoritative streaming Runtime and conversation handoff.
4. M3 context collection/fusion.
5. M4 privacy broker and biometric approval.
6. M6 natural turn-taking and conversational speech mechanics using the reliable renderer baseline.
7. M5 higher-level mobile intelligence, with CSM/Moshi kept in experimental lanes until benchmarked.
