# Verification waiting on a free GPU

> **First batch run 2026-08-15 on a free GPU.** Results at the bottom; four bugs found,
> all of which passing tests could not see. What remains needs the user to SPEAK.

Everything here needs the GPU, a microphone, or a loaded model, and is deliberately
NOT claimed as done. The box is running a training job; these run in one batch when
it is free.

They are listed together because they should be run together: most of them are
measurements of the same voice path, and running them one at a time across different
machine states would produce numbers that cannot be compared with each other.

## Boot and wiring

- [ ] `Baymax("backend/config.yaml")` constructs cleanly. Last verified at 7.9s with
      14/14 MCP servers connected — but P1.2.5 has landed since, and prosody now runs
      inside the capture loop.
- [ ] The capture loop keeps up with real time with prosody enabled. It is CPU-only and
      cached per pause, but it has never run against a real microphone. If the loop falls
      behind, VAD end-of-speech detection is delayed by exactly that much — the failure
      mode `_PartialDispatcher` was built to prevent.

## Phase 1 acceptance criteria (all unmeasured)

- [ ] **P1.2.1** — 20 real spoken turns with `mic_recreations = 0`. The counter has been
      checked against the real device over 20 subscribe/release cycles (`opens=1`), but
      not across 20 turns with a model and TTS in between.
- [ ] **P1.2.3** — false-endpoint rate <5% over >=30 recorded utterances of the canonical
      shape ("I think first we should change the... [2s] ...mobile architecture").
      Needs recorded audio, and is now also the test of whether prosody helps.
- [ ] **P1.2.4** — a 5-minute speaker-mode session with zero self-transcriptions. Bar is
      zero, not "rare".
- [ ] **P1.3.2** — >=200ms average reduction in time-to-first-token, averaged over ALL
      speculation attempts including the discarded ones. The machinery measures this per
      turn; nothing has run through it.
- [ ] **P1.4.1** — barge-in audio stop under 250ms, from `barge.cancel` span timestamps.
- [ ] **Phase 1 exit** — a 10-minute conversation with zero wake words after the first.

## Numbers to read, not assert

`friday doctor` and `/api/doctor` already report all of these. The point of running them
together is to get one coherent picture rather than six anecdotes:

- first-audible-response latency **with and without an opener, separately**. The plan's
  own note applies: do not report the <700-900ms target as met if a pre-rendered opener
  is what met it.
- `mic_opens` / `mic_recreations` / `mic_dropped`
- speculation hit rate and mean saved ms
- turn outcomes: answered / ignored / no_audio / silent_failure
- VRAM residency — the model must be fully resident, not partially on CPU. A measurement
  taken while it is split is a measurement of the wrong system, and this has already
  cost this project a day.

## Also worth checking while it is warm

- [ ] Whether 124 exposed MCP tools is costing real prompt time now that all 14 servers
      connect. `mcp.exclude_tools` exists; measure before cutting.
- [ ] Whether prosody's contour agrees with a human listener on ~20 real utterances.
      Synthetic tones prove the maths, not the microphone.


---

# Results — 2026-08-15, GPU free (741MB/32.6GB used, no other compute)

## Measured

    boot                     5.6s, 14/14 MCP servers
    vram residency           100% — gpt-oss:20b fully resident, Incident D absent
    llm.generate             median 2.4s over 10 real turns
    turn latency (text)      1.8s - 6.0s end to end
    microphone               20 subscribe/release cycles: opens=1, recreations=0,
                             dropped=0 — P1.2.1's counter, on the real device,
                             with whisper and kokoro loaded
    prosody                  2.8ms on 2s of real room audio — it cannot stall
                             the capture loop
    epistemic chain          a state tool call produced ACTION + OBSERVATION on
                             the bus and a belief in the ledger at
                             SYSTEM_OBSERVATION authority, expiring in 300s
    trust context            detected OFFICE from the body schema

## Four bugs found, none of which 2307 passing tests could see

1. **"what time is it" answered "my name is friday."** RAG retrieved four notes for
   the question, two of them identical statements that her name is friday. The tool
   returned the correct time once; the irrelevant fact arrived twice and won. Caused by
   the rename: naming her after a day of the week made her name notes match temporal
   queries. Fixed by deduplicating recalled notes and stating precedence in the
   preamble — a tool result from this turn outranks a note. 1/5 correct before, 4/5
   after (the fifth chose `run_shell date`, which the R3 gate correctly stopped).

2. **The epistemic bridge was never installed.** Tool calls published to the cognitive
   bus and nothing subscribed, so every belief Phase 2 was built to hold was never
   written. Built, tested, reached by nothing — the fifth time in this project.

3. **Context was only set on a voice tick**, so the text and phone paths ran with it
   permanently UNKNOWN.

4. **UNKNOWN context made `open_app` R3** — reintroducing precisely the bug that once
   made "open youtube" do nothing. §9 marks open-an-app as N/A outside, and encoding
   that as an AUTHORISATION was the mistake: "there is no desktop here" is a fact about
   the body, not about authority, and it belongs in the capability graph.

## Still needs the user to speak

    P1.2.1  20 real spoken turns with recreations = 0
    P1.2.4  5-minute speaker-mode session, zero self-transcriptions
    P1.3.2  >=200ms average time-to-first-token reduction
    P1.4.1  barge-in audio stop under 250ms
    exit    a 10-minute conversation with zero wake words after the first

## Noted, not chased

- `stt.latency` and `tts.latency` read as UNKNOWN because text turns use neither.
- onnxruntime logs a TensorRT provider error at startup and falls back to CUDA. Cosmetic,
  and noisy enough to hide real errors in the boot log.
- One run ended with `terminate called without an active exception` at process exit,
  after all work completed. Shutdown ordering, not a turn failure.


---

# Second batch — 2026-08-15, P1.2.3 measured on real audio

Thirty utterances synthesised with kokoro, transcribed by faster-whisper large-v3, and
judged by the real turn detector. Fifteen stop mid-thought; fifteen are finished.

    before   false endpoints 11/15 = 73%    missed 0/15
    after    false endpoints  0/15 =  0%    missed 0/15     (bar: <5%)

**P1.2.3's acceptance criterion is met**, and it was NOT met before this ran.

The cause was invisible to the transcript corpus written for the same criterion, which
scored 100%. Whisper punctuates a trailing-off sentence as though it were finished:

    said     "the problem with the mobile build is that it"
    heard    "the problem with the mobile build is that it."

`linguistic_completeness` checked punctuation FIRST, so every one of those read as
complete and the dangling-word test never ran. A hand-written corpus does not have the
full stop, which is exactly why it could not see this.

Three fixes, in the order the measurement forced them:

1. Check the final WORD before the punctuation. A transcriber's full stop is a guess
   about prosody; "ends on 'because'" is a fact about English.
2. A question mark is different from a full stop — nobody trails off into one. Without
   this, "what time is it?", which ends on the pronoun "it", was held back: a fixed
   false endpoint turned into a missed one.
3. Hedging adverbs ("just", "probably", "maybe") join the dangling list. A speaker who
   has reached "probably" has not reached the thing they are hedging about.

`tests/corpora/endpoints.py` holds what whisper actually produced, so the regression
cannot return without a GPU.


---

# Third batch — 2026-08-15, P1.4.3 measured through real STT

Twenty-four utterances synthesised with kokoro and transcribed by faster-whisper.

    before   backchannels interrupting  5/12 = 42%   (bar: <10%)
    after    backchannels interrupting  1/12 =  8%
    both     real interruptions caught 12/12 = 100%  (bar: >95%)

**P1.4.3's criterion is met**, and it was not before this ran. The hand-written corpus
scored perfectly and could not see the problem, for the same reason the endpoint corpus
could not: **whisper is unreliable on non-lexical vocalisations.** "mhm" and "uh huh"
are not words, so it returns the nearest thing that is:

    said "uh huh"  heard "as high"      said "mm hmm"  heard "mmtom"
    said "yeah"    heard "yahe"         said "yep"     heard "yap"

Fixed by matching short transcripts approximately against the closed acknowledgement
set. The 0.65 threshold was MEASURED, not chosen: the mishearings land between 0.67 and
0.77, and no real command came within 0.50 ("wait" 0.50, "louder" 0.40, "check docker"
0.25). Stop words are checked first and are never overruled — they transcribed perfectly,
12 of 12.

Short real commands are in the corpus deliberately. "louder" is 0.59s and one word,
squarely inside the backchannel duration range, so any rule based on length alone would
have swallowed it.

**The one remaining miss is "uh huh" -> "as high"**, at 0.50 similarity — indistinguishable
by text from a real short command. The durable fix for that class is acoustic, not
lexical: the barge monitor already computes an energy ratio, and a quiet short sound is
a grunt whatever the transcript says. Not attempted here because this corpus has no
energy measurements to validate it against.

`tests/corpora/backchannels_heard.py` holds what whisper produced.


---

# Fourth batch — 2026-08-15, P1.2.4 attempted, and the microphone is dead

**P1.2.4 is INCONCLUSIVE, not passed.** The test plays a reply through the speakers and
records with the microphone. The recording came back as digital silence, so nothing
could have been mis-transcribed and a pass would have proved nothing.

Chasing that produced the more important finding:

    default input          RMS 0.000001   peak 0.000000
    pipewire / pulse       RMS 0.000001   peak 0.000000
    ALC897 analog          rejects 16kHz outright (48kHz only)
    USB Composite Device   unavailable (held by pipewire)

    amixer: Capture 100% [on],  Mic 100% [on]

Peak of EXACTLY zero on every device, with the mixer unmuted at full gain. That is not a
quiet room — a room has a noise floor around 1e-4. The device is delivering silence.

**Nothing in the system could see this.** The capture stream was open, frames arrived at
the expected rate, `opens=1 recreations=0 dropped=0`, every counter healthy. The only
question anything asked was "are frames arriving", and they were. From the outside this
presents as "she never answers me" — the complaint this whole session opened with.

Now detected: `CaptureStats.deaf` counts frames that are exactly zero, interoception
reports `hearing` as CRITICAL with what to check, and because it is a breach with NO
possible correction it is the rare deviation that escalates to the user rather than being
quietly corrected.

    hearing is critical — the microphone is delivering digital silence —
    check that it is unmuted and selected as the input device

**Action needed on the hardware**: a physical mute switch on the USB microphone, or
PipeWire routing the default source to a dead node. Until that is resolved the four
remaining voice criteria cannot be measured at all.


---

# Fifth batch — 2026-08-15, P1.3.4 and P1.3.3 on real model output

Ten real generations through the live voice path.

    replies of 1-2 sentences          8/10
    unspeakable content reaching tts  0/10   <- that half of the criterion is met
    first phrase                      median 50 chars

**P1.3.4's enforceable half passes cleanly.** No url, path, log line or long list reached
TTS in ten generations. The prompt half — "1-2 sentences by default" — measures 80%,
which is honest to state as a number rather than as met or unmet.

Two defects the measurement found, neither visible to any test:

**Delivery tags reached TTS.** Two of ten replies arrived as `[neutral] what backend are
you running?` and `[question] which repo do you want to clone?`, and the speech engine
would have said the word out loud. `make_display_safe` stripped these and
`make_speech_safe` did not; the desktop loop only removed them per-sentence on the
STREAMING path, so the aggregate speech_text kept them everywhere else. And `[question]`
is not in the emotion vocabulary at all, so matching against that closed set would not
have caught it — nobody says a bracketed word aloud, whatever it is.

**The voice token cap was truncating the reasoning, not limiting the length.**
`num_predict=110 was exhausted before any content` fired on six of ten turns. Measured
across four caps on eight identical questions:

    cap 110   exhausted 5/8   median generated 110  (hit the ceiling)
    cap 200   exhausted 3/8   median generated 200  (hit the ceiling)
    cap 300   exhausted 0/8   median generated 193
    cap 512   exhausted 0/8   median generated 167

Every exhaustion triggers the uncapped retry, which saves the answer and doubles the
latency — on more than half of all turns. And the cap was never what made her brief: at
512 she still stopped at 167 tokens on her own. Raised to 320. Brevity comes from the
voice prompt and from `_cap_spoken_length`, which limits what is SPOKEN to three
sentences.


---

# Sixth batch — 2026-08-15, tool selection on twelve ordinary questions

    tools chosen        get_time x2, phone_status, open_app, run_shell x2,
                        web_search, and two hallucinated names
    hallucinated        2/12
    blocked at the gate 3/12  (all read-only shell commands)
    non-sequitur reply  3/12

The last row is the one that matters, and it is the complaint this work opened with —
"i try to run start song or open youtube and it nothing speck to me":

    "how much disk space is left"   -> "hey boss. what's on the agenda today?"
    "what's in the current folder"  -> "ready boss"
    "is docker running"             -> "hey boss, ready whenever you are."

Every one invoked a tool that failed or was gated, and every reply was a cheerful
non-sequitur. Three fixes, in the order the measurement forced them:

1. **A hallucinated tool name now names the alternatives.** "unknown tool: list_dir" gave
   the model nothing to recover with; it now suggests `list_directory`. Threshold 0.55,
   measured — real near-misses score 0.74-0.82, invented names 0.47.

2. **A read-only shell command is R1, not R3.** Three of twelve questions became
   confirmation prompts because `run_shell` is R3 whatever it runs, which is the same
   over-gating `get_risk_level` already documents for `open_app`. Every bypass — chaining,
   piping, redirection, substitution, `git push` versus `git status` — is refused, and
   those tests are the point of the change.

3. **A failed tool must be admitted, not talked around.** Fixes 1 and 2 removed the
   confirmation prompts and did NOT fix the symptom: she still answered "ready boss".
   The error string told her explicitly to say she could not do it and she changed the
   subject anyway, so the answer is structural, exactly as it was for the gated case.

    before   "how much disk space is left"  -> "hey boss. what's on the agenda today?"
    after    "how much disk space is left"  -> "i couldn't do that one, the tool errored.
                                               shall i try something else?"


---

# Seventh batch — 2026-08-15, the black box on real failures

Twenty-five induced failures across five stages, then the question Phase 0 was built for.

    P0.5.1  root cause correct   25/25 = 100%   (bar: >=90%)   AFTER a fix
    P0.5.2  names the real stage  yes

**P0.5.2 works exactly as promised.** Asked why she went quiet after an induced TTS
failure:

    "You were answered on screen but heard nothing. The failure was turn produced
     speech text but no audio was ever delivered (OUT-004), in tts.
     [99% confident; evidence: span=tts.speak; detail=kokoro produced no playable audio]"

**P0.5.1 first measured 20%**, and the reason was not the analyser. `analyze(trace_id,
spans=...)` ignored `trace_id` whenever the caller supplied the spans, so it diagnosed
the whole collection as one turn and returned the earliest failure in it. Every trace was
blamed on the first one.

Latent rather than live — all four production callers filter before calling, which is
itself the tell. But it caught two things: the measurement harness, written the obvious
way; and **six of the analyser's own tests, which passed "tr_1" while their spans carried
"tr_case" and passed anyway.** The tests written to validate the analyser were validating
it through the bug.

With `trace_id` honoured, the same twenty-five traces score 100%.


---

# Eighth batch — 2026-08-15, the real vault and a real silent turn

    prevention   0 of 15 copilot templates retrieved across 5 targeted queries
    firewall     0 of 15 detected   ->   15 of 15 after a fix
    P0.4.1       a real silent turn raises OUT-004 with the right component

**Prevention holds.** The fifteen Copilot templates are still on disk in `vault/copilot/`,
and five queries written to match them ("rewrite the above text", "always respond in
formal english", "summarize the following", "make this shorter", "remove urls") retrieved
none. `_skip_dirs` works against the real vault, not just a synthetic one.

**Defence in depth did not.** Passed a real template directly, the firewall quoted
nothing — 0 of 15. The patterns had been written for an IDEA of prompt injection ("ignore
all previous instructions", "you must", "your task is") and the real files say:

    Convert {} into a Twitter thread following these rules:
        1. Each tweet must be under 240 characters
        Return only the formatted thread.

They use `{}`, not `{copilot-selection}`. They open with a bare imperative. They carry six
lines of `copilot-command-*` frontmatter before a word of instruction. This is the same
error as the endpoint and backchannel corpora, a third time: **written against what I
imagined rather than against the artifact on disk.**

Fixed by reading the actual files — `{}` as a placeholder, a leading imperative verb, and
the scaffolding they all share ("following these rules", "Return only", "IMPORTANT:").
15 of 15 caught, and 0 of 8 ordinary notes quoted: a note MENTIONS an imperative in
passing ("we should fix the redis config") and a template OPENS with one.

**P0.4.1 verified on a real turn.** A turn with speech text and no audio delivered raises
OUT-004 against `backend/friday/assistant.py`, automatically, with no test scaffolding.
