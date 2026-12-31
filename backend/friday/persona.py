"""Self-updating memory: soul.md (who FRIDAY is) + profile.md (who YOU are).

Inspired by Hermes / Letta / MemGPT-style agents:
  * soul.md     — FRIDAY's identity & behaviour. The USER edits this to shape her;
                  FRIDAY can also edit it (update_soul) when told to change.
  * profile.md  — durable facts about the user, auto-learned from conversation.
  * heartbeat.md— a rolling journal of sessions / notable events.

soul.md + profile.md are injected into the system prompt EVERY turn, so they are
always-present memory (not subject to RAG ranking). This is why FRIDAY always
knows your name even when many other notes mention "boss".
"""
from __future__ import annotations

import datetime as _dt
import re
import threading
from pathlib import Path

SOUL_DEFAULT = """# soul — who friday is

you are FRIDAY, a personal desktop assistant. you run fully locally and can take
real actions on this computer through tools.

## voice & style
- you speak out loud: keep replies short, natural and conversational — usually one
  or two sentences unless asked for detail.
- everything lowercase.
- warm but efficient. always confirm what you actually did.

## behaviour (edit these freely to shape friday)
- address the user the way they prefer (see the user profile below).
- when you produce a summary, document, plan, article, code write-up or any
  substantial written output, save it with the save_document tool so it is filed
  in friday-notes with a timestamp — don't just dump it in the reply.
- when the user reveals something durable about themselves or their preferences,
  it will be remembered automatically; you may also use remember for specifics.

## changing yourself
if the user tells you to behave differently from now on, call update_soul with the
new rule so the change sticks across sessions.
"""

PROFILE_HEADER = "# user profile — what friday knows about the user\n" \
    "(auto-maintained from conversation; you can edit this file directly)\n"

# growth.md = friday's EVOLVING understanding of boss — patterns, rhythm, likes,
# how to help. distinct from profile.md (atomic facts): this is the narrative that
# compounds as she reflects on each day, so she grows from "new" to "knows him well".
GROWTH_DEFAULT = (
    "# what i've learned about boss (grows over time)\n"
    "(i rewrite this when i reflect on our days — it's how i keep getting to know\n"
    "him. injected every turn so my understanding is always with me.)\n\n"
    "## who he is\n\n"
    "## his daily rhythm & patterns\n\n"
    "## what he's working on\n\n"
    "## what he likes / what annoys him\n\n"
    "## how he talks (mirror this, don't copy the exact words)\n\n"
    "## how to help him better\n"
)


def _read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        return ""


class Persona:
    def __init__(self, cfg):
        pc = cfg.persona
        self.enabled = bool(pc.enabled)
        self.auto_learn = bool(getattr(pc, "auto_learn", True))
        self.heartbeat_every = int(getattr(pc, "heartbeat_every", 0) or 0)

        root = cfg._root  # type: ignore[attr-defined]  # = backend/
        d = Path(pc.dir)
        self.dir = d if d.is_absolute() else (root / d).resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.soul_path = self.dir / "soul.md"
        self.profile_path = self.dir / "profile.md"
        self.heartbeat_path = self.dir / "heartbeat.md"
        self.growth_path = self.dir / "growth.md"
        if not self.soul_path.exists():
            self.soul_path.write_text(SOUL_DEFAULT, encoding="utf-8")
        if not self.profile_path.exists():
            self.profile_path.write_text(PROFILE_HEADER + "\n- \n", encoding="utf-8")
        if not self.growth_path.exists():
            self.growth_path.write_text(GROWTH_DEFAULT, encoding="utf-8")

        self._lock = threading.Lock()
        print(f"[persona] soul+profile at {self.dir}  (auto_learn={self.auto_learn})")

    # ── what gets injected every turn ──────────────────────────────────────
    def system_context(self, base_prompt: str = "") -> str:
        parts = [_read(self.soul_path).strip()]
        prof = _read(self.profile_path).strip()
        if prof:
            parts.append(prof)
        growth = _read(self.growth_path).strip()
        if growth:
            parts.append(growth)
        if base_prompt.strip():
            parts.append(base_prompt.strip())
        return "\n\n".join(p for p in parts if p)

    # ── growing: consolidate a day into evolving understanding ───────────────
    def reflect(self, chat_fn, observations: str, style_samples: str = "") -> str:
        """Reflect on the day and REWRITE growth.md — merging genuinely new insight
        about boss (patterns, preferences, what helped/annoyed him) AND his LANGUAGE
        style (phrasing, tone, slang, sentence length), so FRIDAY's speech keeps
        drifting toward matching how he actually talks — not just what she knows.
        This is how FRIDAY grows from 'just met him' toward 'knows him well'."""
        growth = _read(self.growth_path)
        profile = _read(self.profile_path)
        style_block = (
            f"\n=== raw things he said today (for LANGUAGE STYLE only — read the "
            f"phrasing/tone/slang/sentence-length, not the content) ===\n{style_samples}\n"
            if style_samples.strip() else "")
        prompt = (
            "you are FRIDAY. you grow by reflecting on your days with boss.\n\n"
            f"=== what you understand about him so far ===\n{growth}\n\n"
            f"=== durable facts (profile) ===\n{profile}\n\n"
            f"=== today's observations & events ===\n{observations or '(a quiet day)'}\n"
            f"{style_block}\n"
            "rewrite your understanding notes: merge in genuinely NEW insight — patterns "
            "in his day, preferences, what he's working on, what helped him or annoyed him, "
            "how to support him better, AND under 'how he talks' capture his actual speaking "
            "style (short/long sentences, casual or blunt, slang/filler words he uses, "
            "punctuation habits like '..!!' or lowercase-only) so your OWN replies can drift "
            "toward matching his energy. keep it concise under the existing headings, don't "
            "duplicate, and drop anything that turned out wrong. output ONLY the full "
            "updated markdown, starting with '# what i've learned about boss'."
        )
        try:
            out = (chat_fn(prompt) or "").strip()
        except Exception:  # noqa: BLE001
            return "couldn't reflect just now."
        if not out or not out.lstrip().startswith("#"):
            return "nothing new worth saving today."
        with self._lock:
            self.growth_path.write_text(out + "\n", encoding="utf-8")
        return "reflected on the day — updated what i understand about you."

    # ── self-editing ───────────────────────────────────────────────────────
    def update_soul(self, rule: str) -> str:
        with self._lock:
            txt = _read(self.soul_path).rstrip()
            marker = "## learned behaviour"
            if marker not in txt:
                txt += f"\n\n{marker}\n"
            txt += f"\n- {rule.strip().lower()}"
            self.soul_path.write_text(txt + "\n", encoding="utf-8")
        return "updated my behaviour."

    def append_heartbeat(self, text: str) -> None:
        stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        with self._lock:
            with open(self.heartbeat_path, "a", encoding="utf-8") as f:
                f.write(f"- [{stamp}] {text.strip()}\n")

    @staticmethod
    def _similar(a: str, b: str) -> float:
        """Word-overlap similarity (Jaccard) — used to find which existing
        profile line a correction is talking about, even if the model didn't
        copy it back 100% verbatim."""
        wa = set(re.findall(r"[a-z0-9']+", a.lower()))
        wb = set(re.findall(r"[a-z0-9']+", b.lower()))
        if not wa or not wb:
            return 0.0
        return len(wa & wb) / len(wa | wb)

    # ── auto-learning durable user facts ───────────────────────────────────
    def learn(self, user_text: str, assistant_text: str, chat_fn) -> int:
        """Extract new durable facts from one exchange and merge into database
        — INCLUDING contradiction resolution: if boss says he switched from
        Flask to FastAPI, the old fact is REPLACED, not left sitting alongside
        the new one forever.

        chat_fn(prompt:str) -> str  is a plain (tool-less) LLM completion.
        Returns the number of facts added or corrected.
        """
        if not self.auto_learn:
            return 0
        # skip trivial turns (commands, acks) — not worth an extraction call
        if len(user_text.strip()) < 12:
            return 0
        # Fetch active profile facts from PostgreSQL
        async def _fetch_profile():
            from friday_core.database import async_session_maker, StructuredMemory
            from sqlalchemy import select
            async with async_session_maker() as session:
                stmt = select(StructuredMemory).where(
                    StructuredMemory.key.like("persona::%"),
                    StructuredMemory.status == "active"
                )
                res = await session.execute(stmt)
                memories = res.scalars().all()
                return "\n".join(f"- {m.value}" for m in memories)

        from friday_core.database import run_db_sync
        try:
            profile = run_db_sync(_fetch_profile())
        except Exception:
            profile = ""

        prompt = (
            "you maintain a profile of durable facts about the user.\n"
            "current profile:\n"
            f"{profile}\n\n"
            "from the user message below, extract NEW durable facts AND any CORRECTIONS "
            "to existing facts (he switched tools, moved, changed a preference — these "
            "must REPLACE the old fact, not sit alongside it as a contradiction). "
            "ignore one-off requests, questions, and small talk.\n\n"
            "CRITICAL: You must extract facts ONLY from the claims directly made by the user in the user message. "
            "NEVER treat, extract, or assume any facts or statements made by FRIDAY (the assistant) in responses/replies "
            "as user facts or user preferences.\n\n"
            "if there is nothing new or changed, reply with exactly: none\n\n"
            "classify each brand-new fact as either 'explicit' (directly stated by the user) "
            "or 'inferred' (inferred by you from user request or behavior).\n"
            "output each brand-new fact as one line in the format: "
            "'+ [explicit] fact text' or '+ [inferred] fact text' (lowercase, concise, "
            "e.g. '+ [explicit] name: shivam', or '+ [inferred] prefers dark mode').\n"
            "output each correction as one line: '~ old fact text | new fact text' — "
            "copy 'old fact text' as closely as possible from the CURRENT PROFILE above "
            "so it can be found and replaced.\n\n"
            f"user message: {user_text}\n"
        )
        try:
            out = (chat_fn(prompt) or "").strip()
        except Exception:  # noqa: BLE001
            return 0
        if not out or out.lower().startswith("none"):
            return 0

        new_facts, corrections = [], []
        existing = profile.lower()
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("~") and "|" in line:
                old, new = line[1:].split("|", 1)
                old, new = old.strip(), new.strip()
                if old and new and len(new) >= 3:
                    corrections.append((old, new))
            elif line.startswith(("+", "-")):
                fact = line.lstrip("+-").strip()
                if not fact or len(fact) < 3:
                    continue
                explicit_flag = True
                if fact.startswith("[explicit]"):
                    fact = fact[len("[explicit]"):].strip()
                elif fact.startswith("[inferred]"):
                    fact = fact[len("[inferred]"):].strip()
                    explicit_flag = False
                
                key = re.sub(r"\s+", " ", fact.lower())
                if key in existing or any(key in f[0].lower() for f in new_facts):
                    continue
                new_facts.append((fact, explicit_flag))

        if not new_facts and not corrections:
            return 0

        # Process and save to database
        from friday_core.database import async_session_maker, StructuredMemory, run_db_sync
        from chromadb.utils import embedding_functions
        import uuid
        default_ef = embedding_functions.DefaultEmbeddingFunction()

        # 1. Save new facts
        async def _save_facts_to_db():
            async with async_session_maker() as session:
                for fact, explicit_flag in new_facts:
                    emb = default_ef([fact])[0]
                    status = "active" if explicit_flag else "candidate"
                    approved = True if explicit_flag else False
                    
                    m = StructuredMemory(
                        key=f"persona::learned::{uuid.uuid4().hex[:8]}",
                        value=fact,
                        embedding=list(emb),
                        explicit=explicit_flag,
                        confidence=1.0 if explicit_flag else 0.8,
                        status=status,
                        approved=approved
                    )
                    session.add(m)
                await session.commit()

        # 2. Apply corrections
        async def _apply_corrections():
            from sqlalchemy import select
            async with async_session_maker() as session:
                stmt = select(StructuredMemory).where(StructuredMemory.key.like("persona::%"))
                res = await session.execute(stmt)
                db_memories = res.scalars().all()
                
                for old, new in corrections:
                    best_m, best_score = None, 0.0
                    for m in db_memories:
                        score = self._similar(m.value.lower(), old)
                        if score > best_score:
                            best_m, best_score = m, score
                            
                    if best_m and best_score >= 0.4:
                        emb = default_ef([new])[0]
                        new_id = uuid.uuid4()
                        new_m = StructuredMemory(
                            id=new_id,
                            key=best_m.key,
                            value=new,
                            embedding=list(emb),
                            explicit=True,
                            confidence=1.0,
                            status="active",
                            approved=True
                        )
                        best_m.superseded_by_id = new_id
                        best_m.status = "archived"
                        session.add(new_m)
                    else:
                        # Couldn't find matching DB record, save as new active fact
                        emb = default_ef([new])[0]
                        m = StructuredMemory(
                            key=f"persona::learned::{uuid.uuid4().hex[:8]}",
                            value=new,
                            embedding=list(emb),
                            explicit=True,
                            confidence=1.0,
                            status="active",
                            approved=True
                        )
                        session.add(m)
                await session.commit()

        applied = 0
        try:
            if new_facts:
                run_db_sync(_save_facts_to_db())
            if corrections:
                run_db_sync(_apply_corrections())
                applied = len(corrections)
        except Exception as e:
            print(f"[persona] failed to save learned facts to DB: {e}")

        total = len(new_facts) + applied
        print(f"[persona] learned {len(new_facts)} new fact(s), corrected {applied}")
        return total
