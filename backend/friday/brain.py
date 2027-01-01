"""The brain: gpt-oss:20b via Ollama, with a tool-calling loop.

Holds short conversation history. Given a user utterance, it may call tools
(possibly several rounds) before producing a final spoken answer.
"""
from __future__ import annotations

import json
import random
import re
import threading
import time

import requests

from . import grounding, logbook
from .delivery import DeliveryPlanner
from friday_core.turn import TurnOutput, ToolEvent
from friday_core.observability.errors import FridayError
from friday_core.observability.spans import fail, span

# ── Last-resort fallback replies (see _turn_loop) ──────────────────────────
# Only used when the model's own reply came back completely empty. Varied and
# low-key on purpose — a single fixed "Done." every time reads as a status
# ping, not a person talking.
_TOOL_DONE_FALLBACKS = (
    "there you go.",
    "all set.",
    "sorted.",
    "got it done.",
    "that's handled.",
)
_EMPTY_REPLY_FALLBACKS = (
    "hm, lost that thought — say it again?",
    "sorry, blanked for a second — go again?",
    "didn't quite land that one — one more time?",
)
# A tool call that was BLOCKED (needs verbal confirmation, or genuinely
# failed) must never fall back to a _TOOL_DONE_FALLBACKS success phrase —
# "there you go"/"all set" told the user an action succeeded when it was
# actually rejected and never ran. This only fires when the model's own
# reply came back empty (the fallback path below), so the phrasing needs
# to carry the truth on its own, not just react to something the model said.
#: Said when a tool failed and the model tried to move on regardless. Short,
#: honest, and it names the situation rather than apologising decoratively.
_TOOL_FAILURE_FALLBACKS = (
    "that didn't work — the tool i tried isn't available. want me to try another way?",
    "i couldn't do that one, the tool errored. shall i try something else?",
    "that failed on my end. want me to try a different approach?",
)

#: Whether a reply admits something went wrong AT ALL. Broad on purpose: the
#: bar is acknowledgement, not phrasing.
_MENTIONS_FAILURE = re.compile(
    r"\b(?:could\s?n[o']?t|cannot|can't|failed|failing|error|unable|"
    r"was\s?n[o']?t able|am\s?n[o']?t able|"
    r"did\s?n[o']?t work|no tool|not available|unavailable|went wrong|"
    r"sorry|trouble|problem)\b", re.IGNORECASE)

_CONFIRMATION_FALLBACKS = (
    "I'll need your OK before I do that — want me to go ahead?",
    "that needs your go-ahead first — should I proceed?",
    "I have to check with you before doing that — go ahead?",
)
_TOOL_ERROR_FALLBACKS = (
    "that didn't go through — want me to try again?",
    "hit a snag doing that — try again?",
    "that didn't work — should I retry?",
)

# Models sometimes emit a JSON blob like {"tool": "run_shell", "args": {...}}
# or {"name": "run_shell", "arguments": {...}} instead of using the native
# tool_calls API. Detect both patterns so _extract_fallback_calls can still
# run them as real tool calls (this is the ONE thing TurnOutput's sanitizer
# doesn't need to do — it only strips, never parses).
_FALLBACK_TOOL_RE = re.compile(
    r'\{\s*"(tool|name)"\s*:\s*"([^"]+)"\s*,\s*"(args|arguments)"\s*:\s*(\{.*?\})\s*\}',
    re.DOTALL
)


class Brain:
    def __init__(self, cfg, tools, memory=None, persona=None, skills=None, habits=None, kernel=None):
        self.host = cfg.llm.host.rstrip("/")
        self.model = cfg.llm.model
        self.temperature = float(cfg.llm.temperature)
        # cap context so ollama doesn't reserve a giant 64k KV cache in VRAM
        self.num_ctx = int(getattr(cfg.llm, "num_ctx", 16384))
        # keep the model resident (no reload between commands) — the big speed fix
        self.keep_alive = getattr(cfg.llm, "keep_alive", -1)
        # gpt-oss is a REASONING model — its "thinking" adds ~5s before it answers.
        # Baseline reasoning effort; auto-escalates to full reasoning for genuinely
        # hard / multi-step tasks (see _want_think). Accepts an ollama effort level
        # ("low"/"medium"/"high") as well as a bool, so NOT coerced to bool — for a
        # reasoning model, "low" is what keeps the hidden reasoning preamble small
        # enough to leave the voice token budget for the actual answer.
        _think = getattr(cfg.llm, "think", False)
        self.think_default = _think if isinstance(_think, str) else bool(_think)
        self.tools = tools
        self.memory = memory
        self.persona = persona
        self.skills = skills
        self.habits = habits
        # ── Cognitive Runtime Kernel (optional) ──────────────────────────────────
        # When kernel is provided, tool calls are routed through the kernel's
        # compile → policy → schedule → execute pipeline instead of tools.call().
        # FRIDAY_KERNEL_MODE=shadow (default) — legacy path is authoritative;
        # FRIDAY_KERNEL_MODE=enforce — kernel is the only execution path.
        self.kernel = kernel
        self._kernel_context = None  # Set per-turn by respond()/respond_streaming()
        # ────────────────────────────────────────────────────────────────────────
        self.base_prompt = cfg.llm.system_prompt.strip()
        # rolling session summary: what fell off the trimmed history, distilled —
        # so a long conversation stays ONE continuous conversation, not amnesia.
        self._session_summary = ""
        self._summ_lock = threading.Lock()
        self.background_max_tokens = int(
            getattr(cfg.llm, "background_max_tokens", 1024))
        # Per-turn system blocks (recalled notes, habit hints, the voice note).
        # They are retrieved FOR ONE QUESTION and go stale the moment the next
        # one arrives, but nothing used to remove them — so they piled up.
        # Live consequence, both halves measured on logs/live-buds.log:
        #   * asked "what's the difference between them?" about ML vs deep
        #     learning, she answered about SQLite — a note recalled for an
        #     earlier question was still sitting in her context, outranking a
        #     conversation that had already scrolled away.
        #   * they ate a third of the window (7 of 21 messages), which is why
        #     only ~5 of boss's turns ever survived.
        # Held by identity, not index: trim() reslices the list underneath.
        self._ephemeral: list[dict] = []
        self.messages = [{"role": "system", "content": self._system()}]
        self._turns = 0
        self.last_trace: list = []   # tool calls of the most recent turn (for self-improvement)
        self.delivery_planner = DeliveryPlanner.from_config(getattr(cfg, "tts", None))
        # Barge-in cancellation (P1.4.1). Held on the brain rather than passed
        # through every call site, because the thing that needs to cancel (the
        # barge monitor's thread) is nowhere near the thing that is generating.
        self._cancelled = threading.Event()
        self._cancel_reason = ""
        self._live_response = None
        self._check()

    def _exec_tool(self, name: str, args: dict) -> str:
        """Execute a tool via the kernel (if available) or the legacy ToolRegistry.

        This is the single call-site boundary that the kernel wraps. Brain
        never calls self.tools.call() directly — always _exec_tool().
        """
        if self.kernel is not None:
            return self.kernel.execute_tool_sync(
                tool=name,
                arguments=args,
                context=self._kernel_context,
            )
        return self.tools.call(name, args)

    def _system(self) -> str:
        """The system prompt: soul + live user profile (persona) or the base, plus
        the index of learned skills so she always knows what she can already do."""
        if self.persona is not None and self.persona.enabled:
            base = self.persona.system_context(self.base_prompt)
        else:
            base = self.base_prompt
        if self.skills is not None:
            idx = self.skills.index()
            if idx:
                base = base + "\n\n" + idx
        if self._session_summary:
            base = (base + "\n\nearlier in this conversation (rolling summary — these "
                    "things already happened, treat them as remembered):\n"
                    + self._session_summary)
        return base + "\n\n" + grounding.RULES

    def _check(self):
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=5)
            names = [m["name"] for m in r.json().get("models", [])]
            if self.model not in names and f"{self.model}:latest" not in names:
                print(f"[brain] warning: '{self.model}' not in ollama. have: {names}")
            else:
                print(f"[brain] ollama ok, using {self.model}")
        except Exception as e:  # noqa: BLE001
            print(f"[brain] cannot reach ollama at {self.host}: {e}")

    # signals that a turn is worth deep reasoning (multi-step / technical / hard)
    _DEEP_RE = re.compile(
        r"\b(build|implement|debug|refactor|optimi[sz]e|architect|analy[sz]e|algorithm|"
        r"set ?up|install|deploy|compile|migrat|plan |design (a|the)|fix (the|this|a|my)|"
        r"step by step|think (it )?through|write (a |the )?(code|script|program|function)|"
        r"create (a|an) (project|app|script|server|api)|"
        r"configure|automate|research|how do i|troubleshoot|diagnose|multi.?step|"
        r"walk me through|run a series|do multiple|sequence of|chain of)\b",
        re.IGNORECASE)

    def _want_think(self, user_text: str) -> bool | str:
        """Reasoning effort for this turn. A hard/multi-step task always earns
        FULL reasoning; everything else uses the configured default, which may
        be a bool or an ollama effort level ("low"/"medium"/"high") — passed
        through to the API verbatim, so it must not be coerced to a bool."""
        if self._DEEP_RE.search(user_text or ""):
            return True
        return self.think_default

    def _emergency_trim(self, keep: int = 6):
        """Hard-trim after an ollama 500 — but absorb what's dropped into the
        rolling summary instead of losing it."""
        if len(self.messages) <= keep + 1:
            return
        dropped = self.messages[1:-keep]
        self.messages = [self.messages[0]] + self.messages[-keep:]
        threading.Thread(target=self._absorb, args=(dropped,), daemon=True).start()

    def _post_chat(self, payload: dict, **kw):
        """POST one chat request, coping with models that only allow a system
        message at the very start.

        Every turn adds small system notes (the time, recalled memories) after
        the history, which keeps the start of the prompt identical so ollama can
        reuse its cache. Some chat templates (Qwen 3.5 imports, for example)
        refuse that with HTTP 400 "System message must be at the beginning", and
        the only thing the user heard was "say it again?" on every single turn.
        The first refusal is retried with the notes moved into the first message,
        and the model is remembered as strict so it happens once, not per turn.
        """
        url = f"{self.host}/api/chat"
        strict = getattr(self, "_strict_system", False)
        body = {**payload, "messages": self._one_system_message(payload["messages"])} if strict else payload
        resp = requests.post(url, json=body, **kw)
        if resp.status_code == 400:
            detail = str(getattr(resp, "text", ""))[:300]
            if not strict and "system message" in detail.lower():
                logbook.get().info(
                    "[brain] this model only takes a system message at the start — "
                    "moving the per-turn notes there from now on")
                self._strict_system = True
                body = {**payload, "messages": self._one_system_message(payload["messages"])}
                resp = requests.post(url, json=body, **kw)
            else:
                logbook.get().error(f"[brain] ollama refused the request: {detail}")
        return resp

    @staticmethod
    def _one_system_message(messages: list[dict]) -> list[dict]:
        """Copy of `messages` with every system note moved into the first message.

        They go at its END: the long fixed part before them still comes out of
        ollama's cache, and the model keeps treating them as background instead
        of as something the user said.
        """
        notes = [str(m.get("content") or "") for m in messages if m.get("role") == "system"]
        rest = [m for m in messages if m.get("role") != "system"]
        return [{"role": "system", "content": "\n\n".join(notes)}, *rest] if notes else rest

    def _chat(self, messages: list[dict], think: bool = False, num_predict: int | None = None) -> dict:
        opts = {"temperature": self.temperature, "num_ctx": self.num_ctx}
        if num_predict:
            opts["num_predict"] = int(num_predict)   # cap length for fast voice replies
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": self.tools.schemas(),
            "stream": False,
            "think": think,                  # off = instant; on = deep reasoning
            "keep_alive": self.keep_alive,   # never unload between commands
            "options": opts,
        }
        # P0.3.2 covered _chat_stream (the voice path) but not _chat — which
        # is what every API and WebSocket turn actually uses, so those turns
        # produced no model span at all and their traces looked empty.
        # span() is a @contextmanager, so the object it returns is the manager
        # and __enter__() is what yields the Span. _chat has several exits, so
        # it is entered/exited explicitly rather than wrapped in a `with`.
        _gen_cm = span("llm.generate", component="brain",
                       model=getattr(self, "model", "?"),
                       num_predict=num_predict, think=str(think), streaming=False)
        _gen = _gen_cm.__enter__()
        try:
            r = self._post_chat(payload, timeout=300)
            if r.status_code == 500:
                # Ollama 500 usually means the KV cache / context is corrupted by a
                # long conversation history. Trim to the last 6 messages and retry once.
                logbook.get().warning(
                    f"[brain] ollama 500 (likely context overflow) — trimming and retrying")
                self._emergency_trim()
                payload["messages"] = self.messages
                r = self._post_chat(payload, timeout=300)
            r.raise_for_status()
        except requests.exceptions.HTTPError as exc:
            logbook.get().error(f"[brain] ollama http error: {exc} — returning empty reply")
            fail(FridayError.LLM_001, str(exc))
            _gen_cm.__exit__(None, None, None)
            return {"role": "assistant", "content": "sorry boss, hit a glitch. try again?"}
        data = r.json()
        msg = data["message"]
        _gen.set(done_reason=data.get("done_reason"),
                 content_chars=len((msg.get("content") or "")),
                 tool_calls=len(msg.get("tool_calls") or []))
        # Whether the cap stopped generation mid-sentence, for _turn_loop.
        self._last_truncated = bool(data.get("done_reason") == "length")
        # Same truncated-before-any-content guard as _chat_stream (see there for
        # the full explanation): num_predict caps TOTAL tokens including a
        # reasoning model's hidden preamble, so a long preamble can consume the
        # entire budget and return a completely empty reply. A tool round
        # legitimately has empty content, hence the tool_calls check.
        if (num_predict and data.get("done_reason") == "length"
                and not (msg.get("content") or "").strip() and not msg.get("tool_calls")):
            logbook.get().warning(
                f"[brain] num_predict={num_predict} was exhausted before any content "
                f"(reasoning preamble ate the budget) — retrying uncapped")
            opts.pop("num_predict", None)
            try:
                r = self._post_chat(payload, timeout=300)
                r.raise_for_status()
                msg = r.json()["message"]
            except requests.exceptions.RequestException as exc:
                logbook.get().error(f"[brain] uncapped retry failed: {exc}")
        _gen_cm.__exit__(None, None, None)
        return msg

    # ── history truncation after an interruption (P1.4.2) ───────────────────
    def truncate_last_reply(self, heard: str) -> bool:
        """Rewrite the last assistant turn to only what the user actually heard.

        `first.talk.md` §10. She generated:

            "Docker is healthy. Redis restarted, though, and I think the
             reason might be memory pressure."

        You interrupted after "Docker is healthy." History must not claim she
        told you about the memory pressure, because on the next turn she will
        reason as though you already know — and Phase 2 builds beliefs on top
        of this history, so a sentence recorded as "said" that was never heard
        becomes a fact she is confident you were told.

        `heard` is what was fed to the speaker before the cut, which is a
        slight over-estimate: the final phrase may have been playing when the
        audio stopped. Over-estimating by one phrase is enormously better than
        over-estimating by three sentences, and under-estimating would make
        her repeat things you did hear.

        Returns whether anything was actually truncated.
        """
        heard = (heard or "").strip()
        for msg in reversed(self.messages):
            if msg.get("role") != "assistant":
                continue
            content = (msg.get("content") or "").strip()
            if not content or content == heard:
                return False
            if heard and len(heard) >= len(content):
                return False
            # Recorded as an interruption rather than silently shortened: a
            # reply that simply looks terse is indistinguishable from one that
            # was cut off, and only one of those means "he did not hear the
            # rest".
            msg["content"] = heard
            msg["interrupted"] = True
            msg["unheard_chars"] = len(content) - len(heard)
            return True
        return False

    # ── generation cancellation (P1.4.1) ────────────────────────────────────
    def cancel_generation(self, reason: str = "barge-in") -> None:
        """Stop the turn in flight.

        §9's chain ends with "cancel unnecessary GPT generation", and until
        this existed it did not happen: after a barge-in the model kept
        generating a reply nobody would hear, holding the GPU while the user
        was already speaking their next sentence. The next turn then queued
        behind it.

        Closing the streaming response is what actually stops ollama. Setting
        a flag alone leaves the tokens coming and merely ignores them.
        """
        self._cancel_reason = reason
        self._cancelled.set()
        resp = self._live_response
        if resp is not None:
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass

    def resume_generation(self) -> None:
        """Clear the cancellation so the next turn can generate."""
        self._cancelled.clear()
        self._cancel_reason = ""

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    _SENT_END = re.compile(r"[.!?…।\n]+(\s|$)")

    # How many sentences FRIDAY will actually SPEAK before summarizing the
    # rest into a pointer instead of monologuing. Voice turns are already
    # short (voice_max_tokens caps generation to ~1-2 sentences), so this
    # mostly matters for typed-but-spoken replies, which have no token cap —
    # a GPT/Claude-style model asked something open-ended will happily write
    # a genuinely long, well-structured multi-paragraph answer. That's the
    # RIGHT answer for `display_text` (the chat log/screen), but reading all
    # of it aloud turns a conversation into a lecture. `display_text` always
    # keeps the full content; only `speech_text` gets this cap.
    _MAX_SPOKEN_SENTENCES = 3

    @classmethod
    def _cap_spoken_length(cls, speech_text: str) -> str:
        """Keep only the first few sentences of `speech_text` for TTS,
        appending a short pointer to the rest if anything was cut. Pure
        post-processing — no extra model round-trip, so it costs no latency.
        """
        if not speech_text:
            return speech_text
        ends = list(cls._SENT_END.finditer(speech_text))
        if len(ends) <= cls._MAX_SPOKEN_SENTENCES:
            return speech_text
        cutoff = ends[cls._MAX_SPOKEN_SENTENCES - 1].end()
        kept = speech_text[:cutoff].strip()
        return kept + " ...i wrote more than that — take a look at the screen for the rest."

    @classmethod
    def _drop_truncated_tail(cls, text: str) -> str:
        """Drop a trailing half-finished sentence left by the token cap.

        voice_max_tokens caps generation mid-stream, so a long answer stops
        wherever the budget ran out — mid-word. Live:

          i help you get work done—run code, set up projects, launch apps,
          control your phone, manage tasks and reminders, pull docs from
          context7, play music or lofi, keep track of goals and daily

        "goals and daily" is where the budget ended. Spoken aloud that just
        trails off into nothing, which is what "after a long answer it says
        nothing" was describing.

        Only trims when there IS a complete sentence to fall back to, so a
        short reply with no punctuation is never emptied out.
        """
        if not text:
            return text
        ends = list(cls._SENT_END.finditer(text))
        if not ends:
            return text
        last_end = ends[-1].end()
        tail = text[last_end:].strip()
        # A couple of trailing words is a cut-off fragment; keep anything
        # substantial rather than silently discarding real content.
        if tail and len(tail.split()) <= 12:
            return text[:last_end].strip()
        return text

    @staticmethod
    def _strip_for_tts(text: str) -> str:
        """Remove markdown code fences / inline code / JSON blobs / thinking
        blocks / tool-call XML so they are never spoken aloud by TTS.

        Delegates to TurnOutput.make_speech_safe() — the FINAL full-reply
        sanitization at the end of every turn already used that
        implementation, while this per-sentence streaming path used to run
        its own separate, weaker regex-based JSON stripper (plain
        non-greedy `.*?` matching, not brace-aware, so nested or multi-line
        JSON tool-call blobs could survive it half-stripped). Two sanitizers
        doing the same job meant a leak either one of them didn't catch could
        still reach TTS depending on whether streaming or batch mode was
        active — now there is exactly one implementation for both paths.
        """
        return TurnOutput.make_speech_safe(text)

    def _extract_fallback_calls(self, text: str) -> list[dict]:
        """If the model emitted JSON tool-call blobs as plain text (instead of
        using the native tool_calls API), parse them and return them in the
        same structure as real tool_calls so they can be executed."""
        calls = []
        for m in _FALLBACK_TOOL_RE.finditer(text):
            name = m.group(2)
            try:
                args = json.loads(m.group(4))
            except Exception:  # noqa: BLE001
                args = {}
            calls.append({"id": f"fallback_{name}",
                           "function": {"name": name, "arguments": args}})
        return calls

    def _find_semantic_boundary(self, buf: str) -> int:
        """Compatibility wrapper around the shared TTS delivery policy."""
        index, _kind = self.delivery_planner.find_boundary(buf)
        return index

    def _chat_stream(self, messages: list[dict], on_sentence, think: bool = False,
                     num_predict: int | None = None) -> tuple[str, list]:
        """Stream one model turn, retrying uncapped if the token cap ate the
        whole reply. See `_stream_once` for the streaming/parsing itself.

        A reasoning model (gpt-oss) emits a hidden reasoning preamble BEFORE
        its first content token, and `num_predict` caps TOTAL generated tokens
        — reasoning included. So on any turn whose reasoning ran long, the
        voice cap (110 tokens) was spent entirely inside the reasoning phase
        and the model was cut off having emitted ZERO content. That surfaced
        live as: every single voice turn answered "sorry, blanked for a second
        — go again?" (the empty-reply fallback), plus a bogus "Kokoro stream
        produced no playable audio" error, because a stream that is never fed
        a single sentence has, correctly, nothing to play.

        Capping length must never cost the user their answer entirely, on any
        model: if the cap truncated us before a single content token, redo the
        round without it. Nothing was spoken yet (there was no content), so
        the retry cannot double-speak.
        """
        with span("llm.generate", component="brain",
                  model=getattr(self, "model", "?"),
                  num_predict=num_predict, think=str(think)) as gen:
            full, calls, done_reason = self._stream_once(
                messages, on_sentence, think, num_predict)
            gen.set(done_reason=done_reason, content_chars=len(full),
                    tool_calls=len(calls))
            if done_reason == "cancelled":
                gen.set(cancelled=True, reason=self._cancel_reason)
            if num_predict and not full and not calls and done_reason == "length":
                # THE Incident B root cause, now named. A reasoning model that
                # spends its whole budget before emitting a content token is a
                # budget bug with a specific fix, not a model that chose
                # silence — conflating the two sent debugging at the TTS engine
                # for hours.
                fail(FridayError.LLM_004,
                     f"num_predict={num_predict} exhausted during reasoning preamble",
                     retried_uncapped=True)
                logbook.get().warning(
                    f"[brain] num_predict={num_predict} was exhausted before any content "
                    f"(reasoning preamble ate the budget) — retrying uncapped")
                full, calls, done_reason = self._stream_once(
                    messages, on_sentence, think, None)
                gen.set(retry_content_chars=len(full))
        # Whether the cap stopped generation mid-sentence, for _turn_loop.
        self._last_truncated = bool(done_reason == "length")
        return full, calls

    def _stream_once(self, messages: list[dict], on_sentence, think: bool = False,
                     num_predict: int | None = None) -> tuple[str, list, str | None]:
        """One streaming round. Emits speakable chunks to on_sentence as they
        arrive (so TTS can start), and returns (full_content, tool_calls,
        done_reason). Tool rounds carry empty content, so nothing is spoken
        prematurely. Chunks are MERGED to >=24 chars at a sentence boundary so
        the voice isn't choppy (one tiny network synth per fragment was the
        cause of the gaps).

        Also detects when the model emits a JSON tool-call blob as plain text
        (instead of the native tool_calls API) and converts it to real calls."""
        opts = {"temperature": self.temperature, "num_ctx": self.num_ctx}
        if num_predict:
            opts["num_predict"] = int(num_predict)
        payload = {
            "model": self.model, "messages": messages, "tools": self.tools.schemas(),
            "stream": True, "think": think, "keep_alive": self.keep_alive, "options": opts,
        }
        full, buf, calls = "", "", []
        done_reason: str | None = None
        in_code_block = False  # track whether we're mid-fence so we don't emit it
        in_json = False
        brace_count = 0
        json_chunk = ""
        try:
            resp = self._post_chat(payload, stream=True, timeout=300)
            if resp.status_code == 500:
                logbook.get().warning(
                    "[brain] ollama 500 on stream — trimming context and retrying")
                self._emergency_trim()
                payload["messages"] = self.messages
                resp = self._post_chat(payload, stream=True, timeout=300)
            resp.raise_for_status()
        except requests.exceptions.HTTPError as exc:
            logbook.get().error(f"[brain] ollama stream http error: {exc}")
            if on_sentence:
                on_sentence("sorry boss, hit a glitch — try again?")
            return "", [], None
        self._live_response = resp
        with resp as r:
            stream = r.iter_lines()
            while True:
                try:
                    line = next(stream)
                except StopIteration:
                    break
                except Exception:  # noqa: BLE001
                    # cancel_generation() closes this response from the barge
                    # monitor's thread — that close is what actually stops
                    # ollama. If it lands while urllib3 is mid-read, the read
                    # raises before the check below can run, and the whole
                    # turn died with a traceback that reached server.py:
                    #   AttributeError: 'NoneType' object has no attribute 'read'
                    # Twice in one live session. A cancelled read IS the
                    # cancellation, not an error.
                    if self._cancelled.is_set():
                        done_reason = "cancelled"
                        break
                    raise
                if self._cancelled.is_set():
                    # Barge-in (P1.4.1). Everything after this point would be
                    # generated for an answer nobody will hear, on a GPU the
                    # next turn is about to need.
                    done_reason = "cancelled"
                    break
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                msg = obj.get("message") or {}
                c = msg.get("content") or ""
                if c:
                    full += c
                    # Track code-block open/close fences so we don't send them to TTS
                    for fence in re.findall(r"```", c):
                        in_code_block = not in_code_block
                    
                    if in_json:
                        json_chunk += c
                        for char in c:
                            if char == '{':
                                brace_count += 1
                            elif char == '}':
                                brace_count -= 1
                        if brace_count <= 0:
                            in_json = False
                            if not self._extract_fallback_calls(json_chunk):
                                buf += json_chunk
                            json_chunk = ""
                    else:
                        start_idx = c.find("{")
                        if start_idx != -1:
                            in_json = True
                            brace_count = 0
                            pre_text = c[:start_idx]
                            if pre_text and not in_code_block:
                                buf += pre_text
                            json_chunk = c[start_idx:]
                            for char in json_chunk:
                                if char == '{':
                                    brace_count += 1
                                elif char == '}':
                                    brace_count -= 1
                            if brace_count <= 0:
                                in_json = False
                                if not self._extract_fallback_calls(json_chunk):
                                    buf += json_chunk
                                json_chunk = ""
                        elif not in_code_block:
                            buf += c

                    best = self._find_semantic_boundary(buf)
                    if best > 0 and on_sentence:
                        sent, buf = buf[:best].strip(), buf[best:]
                        # strip any residual JSON blobs before speaking
                        sent = self._strip_for_tts(sent)
                        if sent:
                            on_sentence(sent)
                if msg.get("tool_calls"):
                    calls.extend(msg["tool_calls"])
                if obj.get("done"):
                    done_reason = obj.get("done_reason")
                    break
        self._live_response = None
        if done_reason == "cancelled":
            # Whatever is in the buffer was never spoken and never will be —
            # the user is already talking over it. Flushing it to on_sentence
            # here would feed TTS the very words the barge-in cancelled.
            # `full` is still returned, because P1.4.2 needs to know what was
            # generated in order to store only the part that was heard.
            return full.strip(), calls, done_reason
        # flush buffer, stripping code/JSON before TTS
        tail = self._strip_for_tts(buf)
        if tail and on_sentence:
            on_sentence(tail)
        # if no native tool_calls came back, check whether the model wrote JSON blobs
        if not calls:
            calls = self._extract_fallback_calls(full)
        return full.strip(), calls, done_reason

    # ── Shared turn machinery ────────────────────────────────────────────────
    # respond() and respond_streaming() differ only in HOW one model round is
    # produced. Everything else — history setup, the tool loop, dedup, error
    # budget, voice deadline, TurnOutput assembly — is identical and lives here.
    # They used to be two ~130-line copies, so a fix to one silently missed the
    # other.

    _VOICE_MAX_TOOL_ROUNDS = 3
    _VOICE_DEADLINE_S = 20.0
    # Real historical logs (logs/friday.log) show typed/non-voice turns with
    # NO overall deadline at all — only the per-round cap (max_tool_rounds,
    # usually 24) and a per-LLM-call timeout (300s). 24 rounds x up to 300s
    # LLM + up to 120s tool each is a THEORETICAL worst case over 2 hours; the
    # observed real-world worst case was 4329s (~72 minutes) for one turn,
    # much of it spent retrying after the model called a literal placeholder
    # tool name ("<function-name>") it hallucinated. A living assistant that
    # occasionally goes silent for over an hour isn't acceptable, regardless
    # of how good the eventual answer is — this is the hard backstop.
    _MAX_TURN_SECONDS = 90.0
    _MAX_TOOL_ERRORS = 2
    _FIRST_ROUND_NUM_PREDICT = 1024

    # A tool's own failure vocabulary, anchored to the START of the result.
    # The old check was a substring search for "error"/"failed" anywhere in the
    # output, so a web_search hit titled "...common errors..." counted as a tool
    # failure and could abort the turn after two of them.
    # Does a reply actually ask the user for the go-ahead? Used only to decide
    # whether the model's own wording already covers a pending confirmation,
    # so a generic ask doesn't clobber a good specific one.
    _ASKS_TO_PROCEED = re.compile(
        r"\b(go ahead|proceed|should i|shall i|want me to|would you like me to|"
        r"do you want me to|may i|confirm|is that ok|okay\?|your ok)\b",
        re.IGNORECASE,
    )

    _TOOL_ERROR_RE = re.compile(
        r"^\s*(?:"
        r"error\b"
        r"|unknown tool\b"
        r"|tool\s+\S+\s+failed\b"
        r"|shell error\b"
        r"|command timed out\b"
        r"|could not open\b"
        r"|couldn't start\b"
        r"|no such (?:path|directory)\b"
        # run_shell prefixes a NONZERO exit code (and only a nonzero one) —
        # an unambiguous failure marker that this heuristic used to miss
        # entirely, so a shell command that failed was handed to the model
        # looking like a success ("[exit 1] done (no output).") and never
        # counted against the repeated-tool-error budget either.
        r"|\[exit\s+[1-9][0-9]*\]"
        r")",
        re.IGNORECASE,
    )

    @classmethod
    def _looks_like_tool_error(cls, result) -> bool:
        """True when a tool result is the tool reporting its own failure."""
        return bool(cls._TOOL_ERROR_RE.match(str(result or "")))

    def _retire_ephemeral(self) -> int:
        """Drop last turn's injected system blocks. They answered last turn's
        question; carrying them forward is how a note about SQLite ends up
        answering a question about deep learning."""
        if not self._ephemeral:
            return 0
        stale = {id(m) for m in self._ephemeral}
        before = len(self.messages)
        self.messages = [m for m in self.messages if id(m) not in stale]
        self._ephemeral.clear()
        return before - len(self.messages)

    def _inject(self, content: str) -> None:
        """Add a system block that belongs to THIS turn only."""
        msg = {"role": "system", "content": content}
        self.messages.append(msg)
        self._ephemeral.append(msg)

    def _begin_turn(self, user_text: str, extra_system: str | None) -> bool:
        """Set up history for one turn. Returns whether to use deep reasoning."""
        self._turns += 1
        if self.tools:
            self.tools.current_user_text = user_text
        # refresh always-on memory (soul + live profile) so edits/learning apply
        self.messages[0] = {"role": "system", "content": self._system()}
        self._retire_ephemeral()

        ctx = self._memory_context(user_text)
        if ctx:
            self._inject(ctx)
        hint = self._habit_hint(user_text)
        if hint:
            self._inject(hint)
        # One block, not two: every injected message takes a place in the live
        # window that a real turn could have had.
        self._inject("\n".join(x for x in (grounding.clock(), extra_system) if x))
        self.messages.append({"role": "user", "content": user_text})
        return self._want_think(user_text)

    @staticmethod
    def _extract_thinking(content: str) -> str:
        blocks = re.findall(r"<think>(.*?)</think>", content or "", re.DOTALL | re.IGNORECASE)
        return "".join(b.strip() + "\n" for b in blocks)

    def _run_tool_calls(self, calls: list, tool_events: list, executed: set,
                        error_count: list) -> bool:
        """Execute one round of tool calls. Returns True if the loop should stop."""
        for call in calls:
            fn = call["function"]
            name = fn["name"]
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}

            # Deduplicate identical tool calls
            call_sig = (name, json.dumps(args, sort_keys=True))
            if call_sig in executed:
                logbook.get().warning(f"[brain] Prevented repeated identical tool call: {name}")
                return True
            executed.add(call_sig)

            risk = "?"
            if self.tools is not None:
                try:
                    risk = self.tools.get_risk_level(name)
                except Exception:  # noqa: BLE001 — never let a span attribute break a tool call
                    pass
            with span(f"tool.{name}", component="tools", risk=risk) as tsp:
                result = self._exec_tool(name, args)
                tsp.set(result_chars=len(str(result)))
                # Classify here rather than leaving the model to infer failure
                # from prose. A blocked call and a failed call have different
                # fixes, and both used to be indistinguishable from success.
                text = str(result or "")
                if "REQUIRES_CONFIRMATION:" in text:
                    fail(FridayError.KRN_001, "blocked pending verbal confirmation",
                         tool=name)
                elif self._looks_like_tool_error(text):
                    fail(FridayError.TOOL_001, text[:200], tool=name)
            print(f"[tool] {name}({args}) -> {result}")

            if self._looks_like_tool_error(result):
                error_count[0] += 1
                if error_count[0] >= self._MAX_TOOL_ERRORS:
                    logbook.get().warning("[brain] Breaking tool loop due to repeated tool errors.")
                    self.messages.append({"role": "tool", "name": name, "content": result})
                    return True

            # full record in logs/friday.log so we can see EVERYTHING she did
            logbook.event("tool", f"{name}({json.dumps(args, ensure_ascii=False)[:400]}) -> "
                                  f"{str(result)[:600]}")
            self.last_trace.append({"name": name, "args": args, "result": str(result)[:400]})

            risk_level = self.tools.get_risk_level(name)
            tool_events.append(ToolEvent(name=name, args=args, result=str(result),
                                         risk_level=risk_level))
            self.messages.append({"role": "tool", "name": name, "content": result})
        return False

    @staticmethod
    def _deliver_grounded(skipped, msg: dict, deliver, say) -> str:
        """Speak the final reply, or an honest line if it is still a guess."""
        if skipped is None:
            deliver()
            return (msg.get("content") or "").strip()
        logbook.get().warning(f"[brain] '{skipped.kind}' is still a guess — not saying it")
        msg["content"] = skipped.sorry           # history must not keep the guess either
        if say:
            say(skipped.sorry)
        return skipped.sorry

    def _tool_names(self) -> list[str]:
        return [s["function"]["name"] for s in self.tools.schemas()] if self.tools else []

    def _turn_loop(self, user_text: str, generate, max_tool_rounds: int,
                   extra_system: str | None, num_predict: int | None,
                   say=None) -> TurnOutput:
        """The tool-calling loop shared by both response modes.

        Args:
            generate: callable(messages, think, num_predict) -> (assistant_message,
                calls, deliver). `deliver` is a zero-arg callable the loop invokes
                once, on the final round only, to flush buffered speech.
            say: speaks one sentence. Only for a line written here instead of by
                the model, which `deliver` therefore cannot flush.
        """
        think = self._begin_turn(user_text, extra_system)
        self.last_trace = []
        reply = ""
        tool_events: list = []
        raw_content = ""
        thinking = ""

        # Deterministic confirmation retry: relying on the model to notice
        # "yes, do it" means "re-call the tool you just told me needed my
        # OK" turned out to be unreliable — live testing showed it going
        # conversationally silent instead, so the blocked action just never
        # happened and the user got a generic "didn't quite land that one."
        # If the LAST turn left a tool blocked pending confirmation and THIS
        # turn's text reads as an affirmative, retry it for real before the
        # model says anything, so whatever reply follows is grounded in
        # what actually happened (not a guess).
        pending = getattr(self.tools, "last_blocked_call", None) if self.tools else None
        if pending and self.tools.is_user_confirming(user_text):
            name, args = pending["name"], pending["args"]
            # Cleared here, not left to _exec_tool's own bookkeeping — the
            # kernel path (self.kernel.execute_tool_sync) may not route
            # through ToolRegistry.call() at all, and either way this is
            # "consumed" the moment we act on it, not conditional on how
            # the retry itself turns out.
            self.tools.last_blocked_call = None
            result = self._exec_tool(name, args)
            print(f"[tool] {name}({args}) -> {result}  (auto-retried on verbal confirmation)")
            logbook.event("tool", f"{name}({json.dumps(args, ensure_ascii=False)[:400]}) -> "
                                  f"{str(result)[:600]} (auto-retried)")
            self.last_trace.append({"name": name, "args": args, "result": str(result)[:400]})
            risk_level = self.tools.get_risk_level(name)
            tool_events.append(ToolEvent(name=name, args=args, result=str(result), risk_level=risk_level))
            self.messages.append({"role": "tool", "name": name, "content": result})

        # Enforce voice turn limits
        is_voice = num_predict is not None
        if is_voice:
            max_tool_rounds = min(max_tool_rounds, self._VOICE_MAX_TOOL_ROUNDS)

        start_time = time.time()
        executed_tool_calls: set = set()
        error_count = [0]

        got_final_answer = False
        nudged = False
        round_idx = -1
        while round_idx + 1 < max_tool_rounds:
            round_idx += 1
            elapsed = time.time() - start_time
            if is_voice and elapsed > self._VOICE_DEADLINE_S:
                logbook.get().warning("[brain] Voice turn exceeded 20s total deadline, breaking loop.")
                break
            if elapsed > self._MAX_TURN_SECONDS:
                logbook.get().warning(
                    f"[brain] Turn exceeded {self._MAX_TURN_SECONDS:.0f}s overall deadline "
                    f"after {round_idx} tool round(s) — breaking loop instead of running unbounded."
                )
                break

            # respect an EXPLICIT cap (e.g. voice_max_tokens) even on round 0
            cur_num_predict = num_predict if num_predict else (
                self._FIRST_ROUND_NUM_PREDICT
                if (self.tools.schemas() and round_idx == 0) else None)

            msg, calls, deliver = generate(self.messages, think, cur_num_predict)
            content = msg.get("content") or ""
            raw_content += content + "\n"
            thinking += self._extract_thinking(content)
            self.messages.append(msg)

            if not calls:
                # Nothing has been spoken yet, so a guess can still be taken back.
                skipped = grounding.check(user_text, content, tool_events)
                note = (grounding.nudge(skipped, self._tool_names(), [e.name for e in tool_events])
                        if skipped and not nudged else None)
                if note:
                    logbook.get().warning(
                        f"[brain] the '{skipped.kind}' answer was a guess — asking again")
                    nudged = True
                    self.messages.pop()          # or the guess becomes the next example
                    correction = {"role": "user", "content": note}
                    self.messages.append(correction)
                    self._ephemeral.append(correction)
                    max_tool_rounds += 1         # the guess must not cost the real answer
                    continue
                reply = self._deliver_grounded(skipped, msg, deliver, say)
                got_final_answer = True
                break

            if self._run_tool_calls(calls, tool_events, executed_tool_calls, error_count):
                break

        # Every early-exit path above (deadline, repeated tool errors, or
        # simply running out of rounds) leaves `reply` empty — the model's
        # last turn was a tool call, not an answer. Rather than immediately
        # falling back to a generic "there you go", give it exactly one more
        # chance to say something coherent with what it has so far. This used
        # to only happen when max_tool_rounds ran out; a deadline or
        # tool-error break skipped straight to the generic fallback instead.
        if not got_final_answer:
            msg, _, deliver = generate(
                self.messages + [{"role": "user",
                                  "content": "give me your final spoken answer now."}],
                think, num_predict)
            content = (msg.get("content") or "").strip()
            raw_content += content + "\n"
            reply = self._deliver_grounded(
                grounding.check(user_text, content, tool_events),
                msg, deliver, say)

        # A capped generation stops wherever the budget ran out, mid-word.
        # Spoken aloud that trails off into nothing.
        if getattr(self, "_last_truncated", False):
            reply = self._drop_truncated_tail(reply)
        display_text = TurnOutput.make_display_safe(reply)
        speech_text = self._cap_spoken_length(TurnOutput.make_speech_safe(reply))

        if not speech_text and self.cancelled:
            # She was interrupted, so there is nothing to say and nobody
            # waiting to hear it. Live, boss talked over her and got
            # "didn't quite land that one — one more time?" spoken back at
            # him while he was still mid-sentence: she asked him to repeat
            # something he had not finished saying, because the empty reply
            # she was apologising for was one SHE had cancelled at his
            # request. The next turn already carries what he said. Silence
            # is the correct answer to being interrupted.
            return TurnOutput(display_text="", speech_text="",
                              tool_events=tool_events, interrupted=True)

        if not speech_text:
            # Last-resort fallback for a genuinely empty model reply. Vary the
            # phrasing and keep it low-key/conversational — a flat "Done." /
            # "I completed that task." every single time reads as a status
            # ping, not a person talking, and it's the one place in a turn
            # where the persona's voice (soul.md: warm, human, never
            # templated) doesn't get a chance to come through at all.
            last_result = str(tool_events[-1].result) if tool_events else ""
            if "REQUIRES_CONFIRMATION:" in last_result:
                speech_text = random.choice(_CONFIRMATION_FALLBACKS)
            elif tool_events and self._looks_like_tool_error(last_result):
                speech_text = random.choice(_TOOL_ERROR_FALLBACKS)
            else:
                speech_text = random.choice(_TOOL_DONE_FALLBACKS if tool_events else _EMPTY_REPLY_FALLBACKS)
        elif tool_events and "REQUIRES_CONFIRMATION:" in str(tool_events[-1].result):
            # A gated tool did NOTHING and is waiting on the user's go-ahead,
            # so the reply has to be the question that asks for it. The model
            # often just carries on instead: live, a blocked open_app(spotify)
            # was answered with "what's on your plate today, boss?" — the user
            # is never asked, nothing happens, and it reads as the tool being
            # broken. Merely ending in "?" is not enough to count as asking:
            # that non-sequitur IS a question, just not one the user can say
            # "yes" to. Require the reply to actually ask to go ahead.
            if not self._ASKS_TO_PROCEED.search(speech_text):
                speech_text = random.choice(_CONFIRMATION_FALLBACKS)
                display_text = speech_text
        elif tool_events and self._TOOL_ERROR_RE.search(str(tool_events[-1].result)):
            # A tool FAILED and the reply does not mention it. Measured live:
            # asked "how much disk space is left" she invoked a tool that does
            # not exist and answered "hey boss. what's on the agenda today?";
            # asked "what's in the current folder", "ready boss". The error
            # string told her explicitly to say she could not do it, and she
            # changed the subject anyway.
            #
            # This is the same failure the confirmation fallback above was
            # written for, from a different cause, and it needs the same
            # structural answer rather than a better instruction: an
            # unrelated cheerful non-sequitur is indistinguishable from the
            # assistant being broken, which is exactly what it was reported
            # as.
            if not _MENTIONS_FAILURE.search(speech_text):
                speech_text = random.choice(_TOOL_FAILURE_FALLBACKS)
                display_text = speech_text
        if not display_text:
            display_text = speech_text

        self._learn_async(user_text, reply)
        return TurnOutput(
            display_text=display_text,
            speech_text=speech_text,
            tool_events=tool_events,
            thinking=thinking.strip(),
            raw_content=raw_content.strip(),
        )

    def respond_streaming(self, user_text: str, on_sentence, max_tool_rounds: int = 24,
                          extra_system: str | None = None, num_predict: int | None = None) -> TurnOutput:
        """Like respond(), but streams the spoken answer sentence-by-sentence to
        on_sentence so she talks while she thinks. Returns the full TurnOutput."""

        def generate(messages, think, cur_num_predict):
            # Buffer this round's sentences; only the FINAL round is spoken, so
            # intermediate tool-round chatter never reaches TTS.
            buffered: list[str] = []
            content, calls = self._chat_stream(
                messages, buffered.append, think=think, num_predict=cur_num_predict)

            msg: dict = {"role": "assistant", "content": content}
            if calls:
                msg["tool_calls"] = calls

            def deliver():
                if on_sentence:
                    for sent in buffered:
                        on_sentence(sent)

            return msg, calls, deliver

        return self._turn_loop(user_text, generate, max_tool_rounds, extra_system, num_predict,
                               say=on_sentence)

    # ── preemptive generation (P1.3.2) ──────────────────────────────────────
    def speculate(self, user_text: str, num_predict: int | None = None):
        """Start answering `user_text` before the user has finished saying it.

        Returns a handle with `cancel()`, `first_token_at` and `text`, which is
        what `PreemptiveGenerator` needs and all it needs.

        **This path cannot take an action.** The tool schemas are sent — the
        model must behave exactly as it would on the real turn, or the guess is
        a guess about a different question — but nothing here can execute one.
        A speculation whose first move is a tool call is discarded on the spot
        and the real, tool-capable turn runs instead. Side-effect freedom is
        therefore structural: there is no execution code in this path to reach.

        Cancellation closes the HTTP response, which is what actually tells
        ollama to stop generating. A "cancelled" generation still streaming
        tokens has not been cancelled, it has been ignored, and it is still
        holding the GPU.
        """
        return _Speculation(self, user_text, num_predict)

    def accept_speculation(self, user_text: str, reply: str,
                           extra_system: str | None = None) -> TurnOutput:
        """Adopt a confirmed preemptive generation as this turn's answer.

        The missing half of P1.3.2. A guess that matched the committed
        transcript is already a complete, tool-free reply — but returning it
        without going through here would skip the ONE thing `_turn_loop` does
        that nothing else does: recording the exchange in `self.messages`. She
        would answer, and then have no memory of having been asked.

        Only valid for a guess that wanted no tools. `Brain.speculate`
        discards any generation whose first move is a tool call, so by the
        time a speculation is confirmed there is nothing here to authorize —
        which is what makes it safe to skip the tool loop rather than merely
        convenient.
        """
        self._begin_turn(user_text, extra_system)
        reply = (reply or "").strip()
        self.messages.append({"role": "assistant", "content": reply,
                              "speculative": True})

        speech_text = self._cap_spoken_length(TurnOutput.make_speech_safe(reply))
        display_text = TurnOutput.make_display_safe(reply) or speech_text
        self._learn_async(user_text, reply)
        return TurnOutput(display_text=display_text, speech_text=speech_text,
                          raw_content=reply)

    def simple_chat(self, prompt: str) -> str:
        """One-shot completion with no tools — used by background self-learning."""
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,                  # background helpers stay snappy
            "keep_alive": self.keep_alive,
            # MUST be self.num_ctx, not a smaller "it's only a background job"
            # value. ollama keys a loaded model on its context size, so a
            # different num_ctx is a DIFFERENT instance: every background
            # self-learning call evicted the main resident model and reloaded
            # it at 4096, then the next real user turn reloaded it back to
            # 16384. Measured on this box: ~3.8s each way, ~7.5s of pure
            # reload burned per learning cycle, landing on the user's next
            # turn. num_predict still caps the work; only num_ctx thrashes.
            # num_predict caps TOTAL tokens on gpt-oss — the hidden reasoning
            # preamble is spent first, and the answer gets whatever is left.
            # Measured on this box for the rolling-summary prompt: ~773 chars
            # of reasoning, done_reason=length, and a 118-char summary cut off
            # mid-word. That is what "she doesn't remember what we just talked
            # about" actually was: every summary of the trimmed-away history
            # was a truncated fragment, and each one folded the last mangled
            # fragment into the next. Uncapped the same prompt stops on its
            # own at 209 tokens, so the cap was never what bounded the work.
            "options": {"temperature": 0.0, "num_ctx": self.num_ctx,
                        "num_predict": self.background_max_tokens},
        }
        r = self._post_chat(payload, timeout=120)
        r.raise_for_status()
        data = r.json()
        out = (data["message"].get("content") or "").strip()
        if not out and data.get("done_reason") == "length":
            # Reasoning ate the whole budget. Same recovery as the voice path.
            logbook.get().warning(
                f"[brain] background num_predict={self.background_max_tokens} was "
                f"exhausted before any content — retrying uncapped")
            payload["options"].pop("num_predict", None)
            r = self._post_chat(payload, timeout=120)
            r.raise_for_status()
            out = (r.json()["message"].get("content") or "").strip()
        return out

    def preload(self) -> None:
        """Warm the model into VRAM at startup so the FIRST command is already fast
        (otherwise the first query pays the full ~9s load). Runs keep_alive so it
        stays resident."""
        try:
            requests.post(
                f"{self.host}/api/chat",
                json={"model": self.model, "messages": [{"role": "user", "content": "hi"}],
                      "stream": False, "think": self.think_default, "keep_alive": self.keep_alive,
                      "options": {"num_ctx": self.num_ctx, "num_predict": 1}},
                timeout=300,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[brain] preload skipped: {e}")

    def vram_residency(self) -> tuple[int, int] | None:
        """(bytes_in_vram, total_bytes) for this model, or None if unknown.

        Delegates to friday_core.observability.doctor, which owns the canonical
        implementation — `friday doctor` reports the same number, and two
        copies of "is the model actually on the GPU?" drifting apart is exactly
        the class of bug this codebase keeps paying for.
        """
        from friday_core.observability.doctor import ollama_residency

        return ollama_residency(self.host, self.model)

    def _learn_async(self, user_text: str, reply: str):
        """Update the user profile AND the pattern-recognition store in the
        background so learning never blocks the reply."""
        trace = list(self.last_trace)  # snapshot now — self.last_trace resets next turn

        def work():
            if self.habits is not None:
                try:
                    self.habits.observe(user_text, trace, reply)
                except Exception:  # noqa: BLE001
                    pass
            if self.persona is None or not self.persona.enabled or not self.persona.auto_learn:
                return
            try:
                self.persona.learn(user_text, reply, self.simple_chat)
                if self.persona.heartbeat_every and self._turns % self.persona.heartbeat_every == 0:
                    summary = self.simple_chat(
                        "in one short lowercase sentence, summarize what the user asked "
                        f"and what was done.\nuser: {user_text}\nfriday: {reply}"
                    )
                    if summary:
                        self.persona.append_heartbeat(summary)
            except Exception:  # noqa: BLE001
                pass

        threading.Thread(target=work, daemon=True).start()

    def _habit_hint(self, user_text: str) -> str | None:
        """A recognized-pattern hint: 'you've done this before, here's exactly
        what worked' — the fast path for recurring tasks regardless of phrasing."""
        if self.habits is None:
            return None
        try:
            return self.habits.hint(user_text)
        except Exception:  # noqa: BLE001
            return None

    def _memory_context(self, user_text: str) -> str | None:
        """Pull relevant long-term memories to ground the answer (RAG)."""
        if self.memory is None:
            return None
        try:
            hits = self.memory.recall(user_text)
        except Exception:  # noqa: BLE001
            return None
        if not hits:
            return None

        # The ingestion firewall (P2.2.3). THIS is the exploit path: retrieved
        # notes used to be joined raw under "relevant notes from the user's
        # memory", which is how a file in an indexed vault became something
        # the user apparently said. Fifteen of thirty-four indexed memories
        # were Obsidian Copilot prompt templates — "Always respond in formal
        # English", "Rewrite the above text" — and they were followed.
        try:
            from friday_core.epistemics.firewall import (RECALL_PREAMBLE,
                                                         screen_recalled)

            rendered, quoted = screen_recalled(hits)
        except Exception:  # noqa: BLE001 — a screening failure must not lose
            # the memories, but it must not silently un-screen them either:
            # falling back to quoting EVERYTHING is the safe direction.
            from friday_core.epistemics.firewall import (RECALL_PREAMBLE,
                                                         quote)
            from friday_core.epistemics.provenance import Origin

            rendered = [quote(h, Origin.REPOSITORY) for h in hits]
            quoted = len(rendered)

        joined = "\n---\n".join(rendered)
        return f"{RECALL_PREAMBLE}\n\n{joined}"

    def respond(self, user_text: str, max_tool_rounds: int = 24,
                extra_system: str | None = None, num_predict: int | None = None) -> TurnOutput:
        """Run a full turn (with tool calls) and return FRIDAY's spoken reply.
        `extra_system` is a one-turn note (e.g. which device the request came from)
        so she routes actions to the right body — phone vs pc."""

        def generate(messages, think, cur_num_predict):
            msg = self._chat(messages, think=think, num_predict=cur_num_predict)
            calls = msg.get("tool_calls") or []
            if not calls:
                # Some local models write the JSON tool call as plain text
                # instead of using the native tool_calls API. The message is
                # appended to history unmodified — the raw JSON stays in the
                # content, which is what Ollama saw and what it echoes back.
                calls = self._extract_fallback_calls((msg.get("content") or "").strip())
            return msg, calls, lambda: None

        return self._turn_loop(user_text, generate, max_tool_rounds, extra_system, num_predict)

    def trim(self, keep: int = 20):
        """Keep history bounded: system prompt + last `keep` messages. What falls
        off is NOT forgotten — it's distilled into the rolling session summary
        (injected via the system prompt), so she can still reference something
        from an hour ago even though the raw messages are gone."""
        if len(self.messages) <= keep + 1:
            return
        dropped = self.messages[1:-keep]
        self.messages = [self.messages[0]] + self.messages[-keep:]
        # summarize in the background so trimming never adds latency to a turn
        threading.Thread(target=self._absorb, args=(dropped,), daemon=True).start()

    #: A replacement summary shorter than this fraction of the current one has
    #: not folded anything in — it has thrown the session away. Set from what
    #: legitimate compression actually looks like: the summariser is told to
    #: keep to ~12 lines, and the sharpest honest drop measured live was
    #: 1032 -> 546 chars (0.53). The collapse it must catch was 1583 -> 27
    #: (0.02), so a third leaves room on both sides.
    _SUMMARY_KEEP_RATIO = 0.33
    #: Below this the summary cannot be holding a conversation at all.
    _SUMMARY_FLOOR_CHARS = 100

    def _summary_collapsed(self, candidate: str) -> bool:
        """Whether `candidate` would destroy the summary rather than update it."""
        current = self._session_summary or ""
        if len(current) < 200:      # nothing much to lose yet
            return False
        return (len(candidate) < self._SUMMARY_FLOOR_CHARS
                or len(candidate) < len(current) * self._SUMMARY_KEEP_RATIO)

    def _absorb(self, dropped: list[dict]):
        """Fold trimmed-away messages into the running session summary."""
        lines = []
        for m in dropped:
            role = m.get("role")
            if role == "user":
                lines.append(f"boss: {str(m.get('content', ''))[:300]}")
            elif role == "assistant" and (m.get("content") or "").strip():
                lines.append(f"FRIDAY: {str(m.get('content', ''))[:300]}")
            elif role == "tool":
                lines.append(f"[did {m.get('name', 'a tool call')}] -> {str(m.get('content', ''))[:120]}")
        if not lines:
            return
        with self._summ_lock:   # absorb strictly in order, one at a time
            prompt = (
                "you keep the running summary of an ongoing conversation between boss and "
                "his assistant FRIDAY. fold the new exchange below into the summary.\n"
                # A summary of TOPICS is useless for the question boss actually
                # asks, which is "what did I just tell you?". Naming the topic
                # ("discussed machine learning") loses the dog's name, and the
                # dog's name is the thing he expects her to still have.
                "keep the SPECIFICS: names, numbers, dates, decisions, tasks he "
                "asked for, results, preferences, and anything he said about "
                "himself. write them as facts, not as topics — 'boss's dog is "
                "Rocky', never 'boss mentioned his dog'. keep what is already in "
                "the summary unless the new exchange contradicts it. drop "
                "pleasantries and filler. reply with ONLY the updated summary, "
                "at most 12 short lines.\n\n"
                f"current summary:\n{self._session_summary or '(empty)'}\n\n"
                "new exchange:\n" + "\n".join(lines))
            try:
                out = (self.simple_chat(prompt) or "").strip()
            except Exception as exc:  # noqa: BLE001 — never crash a turn...
                # ...but never do it silently either. This path was invisible:
                # no log on success, a bare `return` on failure, and the only
                # symptom was boss saying "you're still wrong" out loud.
                logbook.get().warning(f"[memory] rolling summary failed: {exc}")
                return
            if out and self._summary_collapsed(out):
                # A fold that loses almost everything is not a fold. Live, one
                # generation replaced a 1583-character summary with 27
                # characters and the whole session's memory was gone in a
                # single background call nobody was watching. The prompt says
                # "fold the new exchange INTO the summary", and a correct fold
                # never drops 98% of what it was given — so when it does, the
                # generation is wrong and the old summary is the better one.
                logbook.get().warning(
                    f"[memory] rejected a collapsed summary: "
                    f"{len(self._session_summary)} chars -> {len(out)}; "
                    f"keeping the existing one")
                return
            if out:
                # Cut on a line boundary, never mid-word. `out[:1500]` is the
                # same mistake as the token cap in miniature: it produced a
                # summary ending in half a fact, and half a fact reads as a
                # whole one. Live, the summary reached 1490 characters inside
                # nine minutes, so this was about to start firing.
                if len(out) > 1500:
                    kept, total = [], 0
                    for ln in out.splitlines():
                        if total + len(ln) + 1 > 1500:
                            break
                        kept.append(ln)
                        total += len(ln) + 1
                    out = "\n".join(kept) or out[:1500].rsplit(" ", 1)[0]
                self._session_summary = out
                logbook.get().info(
                    f"[memory] rolling summary updated: {len(lines)} messages "
                    f"absorbed, summary now {len(out)} chars")
            else:
                logbook.get().warning(
                    "[memory] rolling summary came back empty — "
                    f"{len(lines)} messages absorbed into nothing")


class _Speculation:
    """One tool-free generation started before the user stopped talking."""

    def __init__(self, brain, user_text: str, num_predict: int | None = None):
        self.brain = brain
        self.user_text = user_text
        self.text = ""
        self.first_token_at: float | None = None
        self.wanted_tool = False
        self.error: str | None = None
        self.done = threading.Event()
        self._cancelled = threading.Event()
        self._response = None
        self._thread = threading.Thread(target=self._run, args=(num_predict,),
                                        daemon=True)
        self._thread.start()

    # ── the generation ──────────────────────────────────────────────────────
    def _run(self, num_predict: int | None) -> None:
        brain = self.brain
        # The prompt the real turn would use, so the KV prefix matches and the
        # guess is about the same question. num_ctx MUST match: ollama keys a
        # loaded model on its context size, so a different one is a different
        # instance and every speculation would evict the resident model.
        messages = list(brain.messages) + [
            {"role": "system", "content": grounding.clock()},
            {"role": "user", "content": self.user_text}]
        payload = {
            "model": brain.model, "messages": messages,
            "tools": brain.tools.schemas(),
            "stream": True, "think": False, "keep_alive": brain.keep_alive,
            "options": {"temperature": brain.temperature,
                        "num_ctx": brain.num_ctx,
                        "num_predict": int(num_predict) if num_predict else 110},
        }
        try:
            resp = brain._post_chat(payload,
                                    stream=True, timeout=120)
            self._response = resp
            resp.raise_for_status()
            for line in resp.iter_lines():
                if self._cancelled.is_set():
                    break
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                msg = obj.get("message") or {}
                if msg.get("tool_calls"):
                    # It needs to DO something. Speculation cannot, so this
                    # guess is void and the real turn must run.
                    self.wanted_tool = True
                    break
                chunk = msg.get("content") or ""
                if chunk:
                    if self.first_token_at is None:
                        self.first_token_at = time.time()
                    self.text += chunk
                if obj.get("done"):
                    break
        except Exception as exc:  # noqa: BLE001
            # A speculation that fails must cost nothing but the speculation.
            self.error = str(exc)
        finally:
            self._close()
            self.done.set()

    # ── ending it ───────────────────────────────────────────────────────────
    def cancel(self) -> None:
        self._cancelled.set()
        self._close()

    def _close(self) -> None:
        resp, self._response = self._response, None
        if resp is not None:
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass

    @property
    def usable(self) -> bool:
        """Whether this guess can be spoken as the answer.

        A guess that wanted a tool, errored, or produced nothing is not an
        answer — it is a reason to run the real turn. Nor is one that should
        have used a tool and did not: this path skips the check in _turn_loop.
        """
        return (bool(self.text.strip()) and not self.wanted_tool and self.error is None
                and grounding.check(self.user_text, self.text, []) is None)

    def wait(self, timeout: float = 0.0) -> bool:
        return self.done.wait(timeout)
