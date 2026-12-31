"""What faster-whisper made of acknowledgements and interruptions.

Twenty-four utterances synthesised with kokoro and transcribed by
faster-whisper large-v3 on 2026-08-15, captured verbatim.

**Whisper is unreliable on non-lexical vocalisations**, and that is the whole
reason this file exists. "mhm" and "uh huh" are not words, so it returns the
nearest thing that is:

    said "uh huh"  heard "as high"
    said "yeah"    heard "yahe"
    said "mm hmm"  heard "mmtom"
    said "yep"     heard "yap"

The hand-written corpus for P1.4.3 scored perfectly and could not see any of
this. Measured through the real recogniser, 42% of backchannels were read as
interruptions against a <10% bar — a system that stops talking every time you
grunt at it.

Short real commands are included deliberately: "louder" is 0.59s and one word,
squarely inside the backchannel duration range, so any rule based on length
alone would swallow it.
"""

#: (what whisper heard, what was actually said, the truth)
HEARD = [
    ('mhm.', 'mhm', 'backchannel'),
    ('as high.', 'uh huh', 'backchannel'),
    ('right.', 'right', 'backchannel'),
    ('okay.', 'okay', 'backchannel'),
    ('yahe.', 'yeah', 'backchannel'),
    ('got it.', 'got it', 'backchannel'),
    ('mmtom.', 'mm hmm', 'backchannel'),
    ('sure.', 'sure', 'backchannel'),
    ('yap.', 'yep', 'backchannel'),
    ('i see it.', 'i see', 'backchannel'),
    ('makes sense.', 'makes sense', 'backchannel'),
    ('cool', 'cool', 'backchannel'),
    ('no stop.', 'no stop', 'interruption'),
    ('wait.', 'wait', 'interruption'),
    ('no stop check docker.', 'no stop check docker', 'interruption'),
    ('hold on.', 'hold on', 'interruption'),
    ('cancel that.', 'cancel that', 'interruption'),
    ("actually check riddy's instead.", 'actually check redis instead', 'interruption'),
    ('quiet.', 'quiet', 'interruption'),
    ("no that's not it.", 'no thats not it', 'interruption'),
    ('check docker.', 'check docker', 'interruption'),
    ('open spotify.', 'open spotify', 'interruption'),
    ('louder.', 'louder', 'interruption'),
    ('read it again.', 'read it again', 'interruption'),
]
