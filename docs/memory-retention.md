# Memory retention

The storage-growth policy L5 asks to be documented separately from the
immutability rule, because they are different decisions that are easy to
conflate — and conflating them is how "we were running out of disk" becomes
"we deleted the evidence".

## The three layers

    RAW EPISODE     immutable         what actually happened
    DERIVED         replaceable       a summary, regenerable from raw
    ABSTRACTION     confidence-rated  a pattern claimed across episodes

Only raw is permanent. Everything else exists to be thrown away and rebuilt.

## What is allowed

**Archival.** Old raw episodes may be moved to cold storage: compressed,
moved to slower disk, moved off the machine. They remain readable and remain
evidence. `EpisodeStore.archive` marks them; retrieval still finds them and
consolidation still uses them, because excluding archived episodes would make
archival a quiet form of deletion.

**Deleting derived memory.** Summaries are disposable by design. A wrong
summary is fixed by regenerating it from raw, which is the entire argument for
keeping raw.

**Deleting on request.** If the user asks for something to be forgotten, it is
forgotten — this policy is about what the SYSTEM may do on its own initiative,
not about overriding the person whose data it is.

## What is not

**Destruction by summarisation.** `raw -> summary -> delete raw` is forbidden
by L5. `5th.talk.md` §14 cites the finding behind it: repeatedly
LLM-consolidated memories degraded over time while an episodic-only control
stayed competitive. Each pass loses something and invents something, and
neither is visible from the summary alone. After enough rounds what remains is
a confident account of events that did not happen, with the evidence for what
did already deleted.

**Compaction that cannot be reversed.** If the bytes cannot be read back, it
was deletion, whatever it was called.

## Why the code has no delete at all

`EpisodeStore` has no method that removes a raw episode — not a guarded one,
none. A delete that exists and is guarded is a delete somebody will eventually
call with the guard disabled, usually at the moment disk is full and the
guard looks like the problem.

Consolidation is verified after the fact rather than trusted: the callback is
arbitrary code, and a model-driven consolidation step is exactly the sort of
thing that would try to be helpful.
