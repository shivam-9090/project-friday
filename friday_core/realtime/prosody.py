"""The half of what you said that transcription throws away.

P1.2.5 of plan.exucation.md (added after reading OpenAI's GPT-Live write-up —
see DECISION-8).

A cascade destroys prosody at the transcription step. Whisper returns words;
it does not return that you trailed off, that your pitch rose at the end, that
you were speaking quickly, or that the last syllable stretched. Those are the
strongest end-of-turn cues human listeners use, and an end-to-end speech model
keeps all of them for free.

We cannot keep them for free — but we do not have to throw them away either.
The waveform is right there in `record_utterance`'s return value, used once for
transcription and then discarded. Everything here runs on that array, on the
CPU, in numpy.

**What this recovers, and what it does not.** It recovers coarse contour: is
the pitch falling, rising or flat at the end; is the energy decaying; how fast
are they talking. It does NOT recover emotion, sarcasm or emphasis, and
pretending otherwise would be worse than not doing it. The turn detector's
acoustic signal is currently a stopwatch — pause length and nothing else —
and this makes it a stopwatch plus the shape of the last half second.

**Unvoiced audio has no pitch, and saying so is the point.** Silence, noise
and whispering produce no f0, and the honest answer is UNKNOWN rather than a
number derived from noise. A confident pitch reading off a fan is worse than
no reading, because the detector would weigh it.

**Rising pitch is deliberately NOT treated as strong evidence of an ending.**
In English a final rise is a question (an ending) *or* a list continuation
(not an ending), and the two are indistinguishable from contour alone. Falling
pitch with decaying energy is the reliable one — that is phrase-final, and it
is the signal that separates "...we should change the" from "...mobile
architecture."
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

#: Human speech lives here. Lags outside this range are not pitch, they are
#: room resonance or harmonics being mistaken for one.
MIN_F0_HZ = 60.0
MAX_F0_HZ = 400.0

#: A frame with less energy than this is not speech. Deliberately generous —
#: the cost of skipping a quiet voiced frame is a slightly shorter contour;
#: the cost of including a noise frame is a fabricated pitch.
VOICED_RMS = 0.012
#: How periodic a frame must look before its lag counts as pitch.
VOICED_CORRELATION = 0.35

#: The window whose shape decides "did that sound finished?".
TAIL_SECONDS = 0.5
#: Below this fraction of voiced frames there is not enough signal to read.
MIN_VOICED_RATIO = 0.25


class Contour(str, Enum):
    FALLING = "falling"
    RISING = "rising"
    FLAT = "flat"
    #: Not enough voiced audio to say. The honest answer, and a common one.
    UNKNOWN = "unknown"


@dataclass
class Prosody:
    """The shape of an utterance, as far as it can be read from the waveform."""

    contour: Contour = Contour.UNKNOWN
    #: Median f0 over voiced frames, in Hz. None when nothing was voiced.
    median_f0: float | None = None
    #: How much the pitch moved across the tail, in semitones. Signed:
    #: negative is falling.
    tail_semitones: float = 0.0
    #: Ratio of the tail's energy to the utterance's. Below 1 means trailing
    #: off, which is what the end of a sentence sounds like.
    energy_decay: float = 1.0
    #: Fraction of frames that were voiced. The confidence of everything else.
    voiced_ratio: float = 0.0
    #: Voiced frames per second — a coarse speaking-rate proxy.
    speech_rate: float = 0.0
    seconds: float = 0.0

    @property
    def readable(self) -> bool:
        """Whether there was enough voiced audio to draw any conclusion."""
        return self.voiced_ratio >= MIN_VOICED_RATIO and self.median_f0 is not None

    def describe(self) -> str:
        """One line for the model's context.

        Deliberately about DELIVERY, not emotion. "he trailed off" is
        observable; "he sounded frustrated" is a guess dressed as an
        observation, and this project has spent enough time on claims that
        arrived looking more certain than they were.
        """
        if not self.readable:
            return ""
        parts = []
        if self.contour is Contour.FALLING and self.energy_decay < 0.8:
            parts.append("finished the sentence cleanly")
        elif self.contour is Contour.RISING:
            parts.append("ended on a rising tone — a question, or more coming")
        elif self.contour is Contour.FLAT and self.energy_decay > 0.85:
            parts.append("stopped mid-thought rather than finishing")
        # Only comment on pace when enough syllables were actually counted to
        # have a rate. Three peaks is the minimum that is a rhythm rather than
        # an accident, and without this guard a steady tone reads as "speaking
        # slowly" because it has no peaks at all.
        if self.speech_rate * self.seconds >= 3:
            if self.speech_rate > 6.5:
                parts.append("talking fast")
            elif self.speech_rate < 2.5:
                parts.append("speaking slowly")
        return "; ".join(parts)


def analyse(audio, sample_rate: int = 16000, *,
            frame_seconds: float = 0.04,
            hop_seconds: float = 0.02) -> Prosody:
    """Read the contour of an utterance. Never raises."""
    try:
        return _analyse(np.asarray(audio, dtype="float32"), int(sample_rate),
                        frame_seconds, hop_seconds)
    except Exception:  # noqa: BLE001 — prosody is an enrichment. A failure
        # here must cost the contour, never the turn.
        return Prosody()


def _analyse(audio: np.ndarray, sample_rate: int, frame_seconds: float,
             hop_seconds: float) -> Prosody:
    if audio.ndim > 1:
        audio = audio[:, 0]
    seconds = len(audio) / float(sample_rate or 1)
    frame = max(64, int(frame_seconds * sample_rate))
    hop = max(1, int(hop_seconds * sample_rate))
    if len(audio) < frame * 2:
        return Prosody(seconds=seconds)

    frames = _frames(audio, frame, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    voiced_energy = rms >= VOICED_RMS

    f0 = np.full(len(frames), np.nan, dtype="float32")
    min_lag = max(2, int(sample_rate / MAX_F0_HZ))
    max_lag = min(frame - 1, int(sample_rate / MIN_F0_HZ))
    if max_lag > min_lag:
        for i in np.flatnonzero(voiced_energy):
            lag, strength = _pitch_lag(frames[i], min_lag, max_lag)
            if lag and strength >= VOICED_CORRELATION:
                f0[i] = sample_rate / lag

    voiced = ~np.isnan(f0)
    voiced_ratio = float(voiced.mean()) if len(voiced) else 0.0
    prosody = Prosody(
        voiced_ratio=voiced_ratio,
        seconds=seconds,
        speech_rate=_syllable_rate(rms, hop_seconds, seconds),
    )
    if voiced_ratio < MIN_VOICED_RATIO or not voiced.any():
        return prosody

    prosody.median_f0 = float(np.median(f0[voiced]))

    # The tail is what decides "finished or not". Everything before it is
    # context; the last half second is the evidence.
    tail_frames = max(2, int(TAIL_SECONDS / hop_seconds))
    tail = f0[-tail_frames:]
    tail_voiced = tail[~np.isnan(tail)]
    if len(tail_voiced) >= 3:
        prosody.tail_semitones = _semitones(tail_voiced)
        prosody.contour = _contour(prosody.tail_semitones)

    tail_rms = rms[-tail_frames:]
    overall = float(np.median(rms[voiced_energy])) if voiced_energy.any() else 0.0
    if overall > 0:
        prosody.energy_decay = float(np.median(tail_rms) / overall)
    return prosody


def _syllable_rate(rms: np.ndarray, hop_seconds: float, seconds: float) -> float:
    """Syllables per second, roughly, from peaks in the energy envelope.

    Counting VOICED FRAMES per second was the first version and is not a rate
    at all — continuous voicing at a 20ms hop is 50 frames per second whatever
    the speaker does, so every utterance came back as "talking fast". Syllable
    nuclei show up as local maxima in a smoothed envelope, which is the
    standard cheap proxy and actually varies with delivery. English
    conversation runs about 3-7 per second.
    """
    if seconds <= 0 or len(rms) < 5:
        return 0.0
    # ~100ms smoothing: shorter and every glottal pulse is a syllable.
    width = max(3, int(0.1 / max(hop_seconds, 1e-6)))
    kernel = np.ones(width) / width
    envelope = np.convolve(rms, kernel, mode="same")
    floor = float(np.median(envelope)) * 1.1
    peaks = 0
    for i in range(1, len(envelope) - 1):
        if (envelope[i] > envelope[i - 1] and envelope[i] >= envelope[i + 1]
                and envelope[i] > floor):
            peaks += 1
    return peaks / seconds


def _frames(audio: np.ndarray, frame: int, hop: int) -> np.ndarray:
    count = 1 + (len(audio) - frame) // hop
    if count <= 0:
        return np.zeros((0, frame), dtype="float32")
    strides = (audio.strides[0] * hop, audio.strides[0])
    return np.lib.stride_tricks.as_strided(audio, (count, frame), strides)


def _pitch_lag(frame: np.ndarray, min_lag: int, max_lag: int):
    """Normalised autocorrelation peak — the cheapest honest pitch estimate.

    Not YIN and not trying to be: this needs to be right about DIRECTION over
    half a second, not about the exact frequency of any one frame.
    """
    frame = frame - frame.mean()
    energy = float(np.dot(frame, frame))
    if energy <= 1e-9:
        return 0, 0.0
    correlation = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
    window = correlation[min_lag:max_lag + 1]
    if not len(window):
        return 0, 0.0
    peak = int(np.argmax(window))
    return min_lag + peak, float(window[peak] / energy)


def _semitones(contour: np.ndarray) -> float:
    """Total pitch movement across the tail, in semitones.

    A least-squares fit over log2(f0), scaled by the span — NOT the difference
    between the medians of the two halves, which was the first version and
    measured roughly half the real movement: comparing midpoints of halves
    spans only half the window, so a clear fall read as drift and the contour
    came back FLAT for audio that was obviously falling.

    Semitones rather than Hz because pitch is perceived logarithmically. A
    30Hz drop is a shrug for a low voice and a plummet for a high one, and a
    threshold in Hz would behave differently for different people.
    """
    if len(contour) < 2:
        return 0.0
    positive = contour[contour > 0]
    if len(positive) < 2:
        return 0.0
    x = np.arange(len(positive), dtype="float64")
    y = np.log2(positive.astype("float64"))
    slope = float(np.polyfit(x, y, 1)[0])
    return 12.0 * slope * (len(positive) - 1)


def _contour(semitones: float) -> Contour:
    #: Two semitones is roughly the smallest pitch movement a listener hears
    #: as deliberate. Below it, this is drift.
    if semitones <= -2.0:
        return Contour.FALLING
    if semitones >= 2.0:
        return Contour.RISING
    return Contour.FLAT


def completeness(prosody: Prosody) -> tuple[float, str]:
    """How finished the DELIVERY sounds. Returns (probability, reason).

    Evidence, not an oracle — blended by the turn detector exactly like the
    linguistic and acoustic signals, and returning 0.5 whenever the audio does
    not support a conclusion. Half the utterances in a real conversation are
    too short or too quiet to read, and inventing a number for those would be
    worse than the stopwatch this is meant to improve on.
    """
    if not prosody.readable:
        return 0.5, "not enough voiced audio to read the contour"

    if prosody.contour is Contour.FALLING and prosody.energy_decay < 0.8:
        return 0.9, "pitch fell and energy trailed off — phrase-final"
    if prosody.contour is Contour.FALLING:
        return 0.75, "pitch fell at the end"
    if prosody.contour is Contour.FLAT and prosody.energy_decay > 0.85:
        # The canonical case: "I think first we should change the..." — still
        # at full volume, pitch going nowhere. Nobody ends a sentence like
        # that.
        return 0.2, "flat pitch at full volume — mid-thought"
    if prosody.contour is Contour.RISING:
        # A question (ending) or a list item (not). Indistinguishable from
        # contour alone, so it says so instead of guessing.
        return 0.5, "rising tone — a question, or more coming"
    return 0.5, "no clear contour"
