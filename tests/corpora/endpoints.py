"""What faster-whisper actually produced, for utterances a person really says.

Thirty utterances synthesised with kokoro and transcribed by faster-whisper
large-v3 on 2026-08-15, captured verbatim. Fifteen stop mid-thought and fifteen
are finished.

**The punctuation is the point.** A hand-written corpus of the same sentences
does not have it, which is why the transcript corpus written for P1.2.3
scored 100% while the real pipeline scored 27%: whisper punctuates a
trailing-off sentence as though it were finished. "the problem with the mobile
build is that it" comes back as "...is that it." and "let me think about this
for a second because" as "...because."

This file exists so that regression cannot come back without a GPU. The audio
is gone; what it produced is not.
"""

#: (transcript as whisper produced it, whether the speaker had finished)
REAL_TRANSCRIPTS = [
    ('i think first we should change the', 'incomplete'),
    ('so what i want to do is basically', 'incomplete'),
    ('can you check whether the', 'incomplete'),
    ('the problem with the mobile build is that it.', 'incomplete'),
    ('let me think about this for a second because.', 'incomplete'),
    ('i was going to ask you about they.', 'incomplete'),
    ('we need to fix the thing wear it.', 'incomplete'),
    ('actually hold on the other one is.', 'incomplete'),
    ('my main concern with this approach is.', 'incomplete'),
    ('before we do that can you just', 'incomplete'),
    ('the reason it keeps failing is probably.', 'incomplete'),
    ('what if instead of doing that we', 'incomplete'),
    ('i want the voice loop to feel more.', 'incomplete'),
    ('there is something wrong with the way it.', 'incomplete'),
    ('could you have a look at they.', 'incomplete'),
    ('what time is it?', 'complete'),
    ('open spotify.', 'complete'),
    ('check the docker containers.', 'complete'),
    ('how are you running?', 'complete'),
    ('restart the back-end please.', 'complete'),
    ('tell me about the mobile architecture.', 'complete'),
    ('no stop.', 'complete'),
    ('that is exactly what i meant.', 'complete'),
    ('run the tests and let me know.', 'complete'),
    ('i think we should change the mobile architecture.', 'complete'),
    ('the build finished about 10 minutes ago.', 'complete'),
    ('yes go ahead.', 'complete'),
    ('show me the last failure.', 'complete'),
    ('what did we decide about the barge and problem?', 'complete'),
    ('thanks that is all for now.', 'complete'),
]
