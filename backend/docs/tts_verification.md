# TTS stabilization verification

Updated: 2026-08-05
Branch: `develop`
Baseline described by `talk.md`: `82fd857`

## Current result

The P0 silent-TTS source defects and workstation-level delivery checks are now
implemented and verified. A successful report proves that non-empty PCM frames
were submitted to the selected sounddevice output stream and that the stream
completed. It does not claim acoustic proof at the listener's ears; that final
fact requires human confirmation or a physical loopback recording.

| Requirement from `talk.md` | Current status |
| --- | --- |
| Declare the actual Kokoro dependency | PASS |
| Propagate synthesis and playback failures | PASS |
| Verify non-empty synthesized audio | PASS |
| Deterministic response when sanitized speech is empty | PASS |
| Bound playback so stale devices cannot hang a turn | PASS |
| Record selected device, frames, rate, channels, start and completion timing | PASS |
| Primary-provider failure activates configured local fallback | PASS (automated test) |
| Real Kokoro synthesis | PASS |
| Real speaker output-stream completion | PASS |
| Normal `TurnOutput` through assistant delivery path | PASS |
| LiveKit audio-frame delivery | PASS |
| End-to-end human microphone conversation | HUMAN ACCEPTANCE PENDING |

## Latest live evidence

The controlled normal assistant turn produced:

```text
engine=kokoro
synthesized_chunks=1
played_chunks=1
output_device=13:default
frames=58628
sample_rate=24000
channels=1
expected_audio=2.443s
stream_start=0.000s
playback_elapsed=2.649s
total_tts=3.392s
interrupted=false
```

The durable event is stored in `logs/friday.log` as a `tts-delivery` record.

## Deliberate differences from the proposed patch

- Automatic recovery is Kokoro to pyttsx3. Edge remains an explicit opt-in
  engine because automatically sending assistant text to an external service
  would violate the local-first privacy boundary.
- Streaming and proactive mode remain configurable. They were not treated as
  proof of basic playback; the batch path was verified independently first.
- Playback evidence is output-stream evidence, not a fabricated claim that a
  physical speaker was audible.

## Remaining acceptance command

Run one ordinary voice turn and confirm the response is audible:

```bash
.venv/bin/python backend/selftest.py --mic
```

Then start the normal backend and speak one wake-word command. Microphone input
needs a person present, so this gate must not be marked automatically.

## Gate for the next milestone

Local Software Fabric implementation can proceed without reopening P0 TTS when:

1. the focused TTS suite remains green;
2. `backend/selftest.py --tts` returns delivery evidence;
3. TTS failures preserve the visible response; and
4. the human microphone acceptance gate is tracked explicitly if still pending.
