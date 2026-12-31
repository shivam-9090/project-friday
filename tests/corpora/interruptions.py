"""A labelled corpus of things said over FRIDAY while she was talking.

P1.4.3's acceptance criterion asks for >=40 labelled clips, with backchannels
interrupting <10% of the time and real interruptions succeeding >95%.

**These are transcripts, not audio.** The classifier's decision is made on the
transcript (plus duration and loudness), so the corpus tests exactly what is
being measured — but it does NOT test the speech recogniser, and a real
acoustic corpus would. What this cannot catch is a backchannel that whisper
transcribes as something else: "mhm" arriving as "hmm" is covered here, "mhm"
arriving as "mom" is not. That gap needs recorded clips and is stated in the
plan rather than papered over.

Entries are (transcript, seconds, energy_ratio, label). Duration and loudness
are set to plausible values from the barge monitor's own thresholds; where
they are None, the classifier is being asked to decide on words alone, which
is the case that actually occurs when a clip is still being transcribed.
"""
from __future__ import annotations

BACKCHANNEL = "backchannel"
INTERRUPTION = "interruption"

CORPUS = [
    # ── backchannels: keep talking ──────────────────────────────────────────
    ("mhm", 0.22, 1.1, BACKCHANNEL),
    ("mm hmm", 0.30, 1.0, BACKCHANNEL),
    ("uh huh", 0.28, 1.2, BACKCHANNEL),
    ("right", 0.24, 1.1, BACKCHANNEL),
    ("okay", 0.26, 1.0, BACKCHANNEL),
    ("ok", 0.18, 1.1, BACKCHANNEL),
    ("yeah", 0.20, 1.2, BACKCHANNEL),
    ("yep", 0.19, 1.0, BACKCHANNEL),
    ("sure", 0.25, 1.1, BACKCHANNEL),
    ("got it", 0.35, 1.2, BACKCHANNEL),
    ("gotcha", 0.33, 1.0, BACKCHANNEL),
    ("i see", 0.31, 1.1, BACKCHANNEL),
    ("makes sense", 0.45, 1.2, BACKCHANNEL),
    ("of course", 0.40, 1.0, BACKCHANNEL),
    ("exactly", 0.38, 1.1, BACKCHANNEL),
    ("cool", 0.21, 1.0, BACKCHANNEL),
    ("nice", 0.22, 1.1, BACKCHANNEL),
    ("hmm", 0.27, 0.9, BACKCHANNEL),
    ("yeah yeah", 0.40, 1.2, BACKCHANNEL),
    ("ok ok", 0.36, 1.1, BACKCHANNEL),
    ("mhm mhm", 0.44, 1.0, BACKCHANNEL),
    ("right right", 0.42, 1.1, BACKCHANNEL),
    ("yeah ok", 0.39, 1.0, BACKCHANNEL),
    ("true", 0.20, 1.1, BACKCHANNEL),
    ("oh", 0.15, 1.2, BACKCHANNEL),

    # ── real interruptions: stop ────────────────────────────────────────────
    ("no stop", 0.40, 3.5, INTERRUPTION),
    ("no", 0.18, 3.8, INTERRUPTION),
    ("stop", 0.20, 3.6, INTERRUPTION),
    ("wait", 0.22, 3.2, INTERRUPTION),
    ("hold on", 0.35, 3.0, INTERRUPTION),
    ("hang on", 0.34, 2.9, INTERRUPTION),
    ("no wait", 0.38, 3.4, INTERRUPTION),
    ("no stop check docker", 0.90, 3.5, INTERRUPTION),
    ("actually check redis instead", 1.20, 2.8, INTERRUPTION),
    ("cancel that", 0.55, 3.1, INTERRUPTION),
    ("never mind do the other one", 1.30, 2.6, INTERRUPTION),
    ("hey friday open spotify", 1.40, 3.0, INTERRUPTION),
    ("sorry i meant the backend", 1.35, 2.7, INTERRUPTION),
    ("that's not what i asked", 1.25, 2.9, INTERRUPTION),
    ("shut up", 0.42, 4.0, INTERRUPTION),
    ("quiet", 0.24, 3.7, INTERRUPTION),
    ("enough", 0.30, 3.3, INTERRUPTION),
    ("skip it", 0.36, 3.0, INTERRUPTION),
    ("what about redis", 0.95, 2.5, INTERRUPTION),
    ("can you check the logs first", 1.50, 2.4, INTERRUPTION),
    ("okay but check docker too", 1.30, 2.6, INTERRUPTION),
    ("yeah but that's wrong", 1.10, 2.8, INTERRUPTION),
    ("no thats not it", 1.00, 3.2, INTERRUPTION),
    ("pause", 0.23, 3.4, INTERRUPTION),
    ("abort", 0.28, 3.5, INTERRUPTION),
    # loud agreement over the top of her is a request to stop, not agreement
    ("okay", 0.30, 4.2, INTERRUPTION),
    ("yeah", 0.26, 3.9, INTERRUPTION),
    # energy with nothing transcribed yet — the safe answer is "stop"
    ("", 0.30, 2.0, INTERRUPTION),
]
