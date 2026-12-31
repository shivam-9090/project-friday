"""Chief of Staff — the layer that makes FRIDAY manage, not just answer.

Per smartness.md: goals, tasks, a running journal, and routines (morning brief /
night report / weekly review). FRIDAY tracks progress, watches for drift, and
quietly handles routine work so boss gets summaries instead of having to ask.

Storage is plain JSON in an `agenda/` folder (with human-readable .md mirrors so
you can open/edit it in Obsidian). gpt-oss composes the briefs.
"""
from __future__ import annotations

import datetime as _dt
import json
import threading
import uuid
from pathlib import Path

import requests


def _now() -> _dt.datetime:
    return _dt.datetime.now()


def _today() -> str:
    return _now().strftime("%Y-%m-%d")


def _safe_path_str(value, default: str) -> str:
    """Return `value` if it's a real path-like string, else `default`.

    Guards against config values that aren't actually strings — notably an
    unconfigured `unittest.mock.MagicMock` attribute, which implements
    `__fspath__` and so doesn't raise when handed to Path()/os.makedirs. It
    silently stringifies into something like 'MagicMock/mock.chief.dir/139...'
    and gets created as a real directory instead of failing loudly.
    """
    if isinstance(value, (str, Path)) and str(value).strip():
        return str(value)
    return default


class Chief:
    def __init__(self, cfg):
        self.cfg = cfg
        c = cfg.chief
        self.enabled = bool(c.enabled)
        self.host = cfg.llm.host.rstrip("/")
        self.model = cfg.llm.model

        root = _safe_path_str(getattr(cfg, "_root", None), default=".")
        d = Path(_safe_path_str(getattr(c, "dir", None), default="../agenda"))
        self.dir = d if d.is_absolute() else (Path(root) / d).resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.goals_p = self.dir / "goals.json"
        self.tasks_p = self.dir / "tasks.json"
        self.sched_p = self.dir / "schedule.json"
        self.journal_p = self.dir / "journal.jsonl"

        self._lock = threading.Lock()
        self.goals = self._load(self.goals_p, [])
        self.tasks = self._load(self.tasks_p, [])
        self.reminders = []  # pg-backed scheduler
        self.focus = None       # active pomodoro: {until, task, minutes}
        self.away_since = None   # nap/away mode start time (epoch)
        open_n = len([t for t in self.tasks if t.get("status") == "open"])
        print(f"[chief] agenda at {self.dir} — {len(self.goals)} goals, {open_n} open tasks")

    # ── persistence ──────────────────────────────────────────────────────────
    @staticmethod
    def _load(p: Path, default):
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return default

    def _save(self):
        self.goals_p.write_text(json.dumps(self.goals, indent=2), encoding="utf-8")
        self.tasks_p.write_text(json.dumps(self.tasks, indent=2), encoding="utf-8")
        self._render_md()

    def _render_md(self):
        (self.dir / "goals.md").write_text("# goals\n\n" + self.list_goals() + "\n", encoding="utf-8")
        (self.dir / "tasks.md").write_text("# tasks\n\n" + self.list_tasks("all") + "\n", encoding="utf-8")

    # ── the chief's own llm voice (for composing briefs) ─────────────────────
    def _chat(self, prompt: str) -> str:
        try:
            r = requests.post(
                f"{self.host}/api/chat",
                json={"model": self.model, "stream": False,
                      "messages": [{"role": "user", "content": prompt}],
                      "options": {"temperature": 0.5}},
                timeout=300,  # headroom for a cold model swap
            )
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
        except Exception as e:  # noqa: BLE001
            return f"(couldn't compose: {e})"

    # ── goals ────────────────────────────────────────────────────────────────
    def add_goal(self, title: str, due: str | None = None) -> str:
        with self._lock:
            self.goals.append({"id": uuid.uuid4().hex[:8], "title": title.strip(),
                               "due": due, "progress": 0, "created": _today()})
            self._save()
        self.log("goal", f"new goal: {title}")
        return f"goal added: {title}" + (f" (due {due})" if due else "")

    def _find_goal(self, ref: str):
        ref = str(ref).lower()
        for g in self.goals:
            if g["id"] == ref or ref in g["title"].lower():
                return g
        return None

    def set_goal_progress(self, ref: str, progress: int) -> str:
        g = self._find_goal(ref)
        if not g:
            return f"no goal matching '{ref}'"
        with self._lock:
            g["progress"] = max(0, min(100, int(progress)))
            self._save()
        self.log("goal", f"{g['title']} -> {g['progress']}%")
        return f"{g['title']} is now at {g['progress']}%"

    def list_goals(self) -> str:
        if not self.goals:
            return "no goals set yet."
        return "\n".join(
            f"- {g['title']} — {g['progress']}%" + (f" (due {g['due']})" if g.get("due") else "")
            for g in self.goals
        )

    # ── tasks ────────────────────────────────────────────────────────────────
    def add_task(self, title: str, due: str | None = None, goal: str | None = None) -> str:
        with self._lock:
            self.tasks.append({"id": uuid.uuid4().hex[:8], "title": title.strip(),
                               "due": due, "goal": goal, "status": "open", "created": _today()})
            self._save()
        return f"task added: {title}" + (f" (due {due})" if due else "")

    def _find_task(self, ref: str):
        ref = str(ref).lower()
        for t in self.tasks:
            if t.get("status") == "open" and (t["id"] == ref or ref in t["title"].lower()):
                return t
        return None

    def complete_task(self, ref: str) -> str:
        t = self._find_task(ref)
        if not t:
            return f"no open task matching '{ref}'"
        with self._lock:
            t["status"] = "done"
            t["done_at"] = _today()
            self._save()
        self.log("task", f"completed: {t['title']}")
        return f"done: {t['title']}"

    def list_tasks(self, which: str = "open") -> str:
        ts = [t for t in self.tasks if which == "all" or t.get("status") == which]
        if not ts:
            return f"no {which} tasks."
        return "\n".join(
            f"- [{'x' if t.get('status') == 'done' else ' '}] {t['title']}"
            + (f" (due {t['due']})" if t.get("due") else "")
            for t in ts
        )

    def top_task(self) -> str:
        for t in self.tasks:
            if t.get("status") == "open":
                return t["title"]
        return ""

    # ── journal ──────────────────────────────────────────────────────────────
    def log(self, kind: str, text: str):
        with self._lock:
            with open(self.journal_p, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": _now().isoformat(timespec="seconds"),
                                    "kind": kind, "text": text}) + "\n")

    def _events_since(self, since: _dt.datetime):
        out = []
        try:
            for line in self.journal_p.read_text(encoding="utf-8").splitlines():
                e = json.loads(line)
                if e["ts"] >= since.isoformat():
                    out.append(e)
        except Exception:  # noqa: BLE001
            pass
        return out

    # ── routines (composed by gpt-oss) ───────────────────────────────────────
    def daily_brief(self) -> str:
        ctx = f"goals:\n{self.list_goals()}\n\nopen tasks:\n{self.list_tasks('open')}\n\ndate: {_today()}"
        return self._chat(
            "you are FRIDAY, boss's chief of staff. give a short spoken MORNING BRIEF: today's top "
            "priorities from his goals and open tasks, anything due soon, and a suggested focus. "
            "3-5 short lowercase lines, address him as boss.\n\n" + ctx
        )

    def night_report(self) -> str:
        start = _now().replace(hour=0, minute=0, second=0, microsecond=0)
        evs = self._events_since(start)
        done = [t for t in self.tasks if t.get("done_at") == _today()]
        ctx = ("completed today:\n" + ("\n".join("- " + t["title"] for t in done) or "nothing logged")
               + "\n\nevents:\n" + ("\n".join("- " + e["text"] for e in evs) or "none"))
        return self._chat(
            "you are FRIDAY, boss's chief of staff. give a short spoken NIGHT REPORT: what got done, "
            "notable events, and one suggestion for tomorrow. 3-5 short lowercase lines, call him boss.\n\n" + ctx
        )

    def weekly_review(self) -> str:
        evs = self._events_since(_now() - _dt.timedelta(days=7))
        ctx = (f"goals:\n{self.list_goals()}\n\nthis week's events:\n"
               + ("\n".join("- " + e["text"] for e in evs[-50:]) or "none"))
        return self._chat(
            "you are FRIDAY. write a WEEKLY REVIEW for boss in markdown (max one page): wins, what "
            "slipped, progress vs goals, and 3 concrete recommendations for next week.\n\n" + ctx
        )

    def missed_summary(self, hours: float = 1.0) -> str:
        since = _now() - _dt.timedelta(hours=hours)
        if self.away_since:  # if he set an away/nap window, summarize since then
            since = _dt.datetime.fromtimestamp(self.away_since)
            self.away_since = None
        evs = self._events_since(since)
        if not evs:
            return "nothing notable happened while you were away, boss."
        ctx = "\n".join("- " + e["text"] for e in evs)
        return self._chat(
            "in 2-3 short spoken lines, tell boss what he missed while away:\n" + ctx
        )

    # ── reminders / cron ─────────────────────────────────────────────────────
    # ── reminders / cron ─────────────────────────────────────────────────────
    @staticmethod
    def _parse_time(s: str):
        """'15:30' / '3pm' / '9 am' / '9:30pm' -> (hour, minute) or None."""
        import re
        s = s.strip().lower()
        m = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", s)
        if not m:
            return None
        hh = int(m.group(1)); mm = int(m.group(2) or 0); ap = m.group(3)
        if ap == "pm" and hh < 12:
            hh += 12
        if ap == "am" and hh == 12:
            hh = 0
        return (hh % 24, mm % 60)

    def _next_fire(self, at: str, repeat: str) -> str:
        import re
        now = _now()
        at = (at or "").strip().lower()
        if at.startswith("+"):  # relative: +25m / +2h
            n = int(re.findall(r"\d+", at)[0] or 0)
            delta = _dt.timedelta(hours=n) if "h" in at else _dt.timedelta(minutes=n)
            return (now + delta).isoformat(timespec="seconds")
        hm = self._parse_time(at) or (now.hour, now.minute)
        fire = now.replace(hour=hm[0], minute=hm[1], second=0, microsecond=0)
        if repeat == "weekdays":
            while fire <= now or fire.weekday() >= 5:
                fire += _dt.timedelta(days=1)
        elif repeat in ("once", "daily", "weekly"):
            if fire <= now:
                fire += _dt.timedelta(days=7 if repeat == "weekly" else 1)
        return fire.isoformat(timespec="seconds")

    def add_reminder(self, text: str, at: str, repeat: str = "once", misfire_policy: str = "run_late") -> str:
        repeat = (repeat or "once").lower()
        nxt_str = self._next_fire(at, repeat)
        nxt_dt = _dt.datetime.fromisoformat(nxt_str)

        async def _db_add():
            from friday_core.database import async_session_maker, Reminder
            async with async_session_maker() as session:
                r = Reminder(
                    text=text.strip(),
                    target_time=nxt_dt,
                    recurrence=repeat,
                    at_str=at,
                    timezone="Asia/Kolkata",
                    misfire_policy=misfire_policy
                )
                session.add(r)
                await session.commit()
                return r.id

        try:
            from friday_core.database import run_db_sync
            run_db_sync(_db_add())
        except Exception as e:
            print(f"[chief] failed to save reminder to DB: {e}")

        when = nxt_dt.strftime("%a %H:%M")
        return f"reminder set: \"{text}\" — next {when}" + (f", repeats {repeat}" if repeat != "once" else "")

    def due_reminders(self):
        """Return reminders due now; advance recurring, drop one-offs."""
        now = _now()

        async def _db_due():
            from friday_core.database import async_session_maker, Reminder
            from sqlalchemy import select
            import datetime
            async with async_session_maker() as session:
                stmt = select(Reminder).where(Reminder.fired == False, Reminder.target_time <= now)
                res = await session.execute(stmt)
                due = res.scalars().all()

                fired_list = []
                for r in due:
                    # Check if misfire (more than 2 minutes late)
                    is_misfire = (now - r.target_time) > datetime.timedelta(minutes=2)
                    policy = getattr(r, "misfire_policy", "run_late")

                    if is_misfire and policy in ("skip", "ask"):
                        if policy == "ask":
                            from friday_core.database import PendingConfirmation
                            c = PendingConfirmation(
                                tool_name="fire_reminder",
                                args={"reminder_id": str(r.id), "text": r.text},
                                status="pending",
                                expires_at=now + datetime.timedelta(hours=24)
                            )
                            session.add(c)

                        # Advance/Deactivate without firing
                        if r.recurrence == "once" or not r.recurrence:
                            r.fired = True
                        else:
                            nxt_str = self._next_fire(r.at_str, r.recurrence)
                            r.target_time = _dt.datetime.fromisoformat(nxt_str)
                        continue

                    # Otherwise fire
                    fired_list.append({
                        "id": str(r.id),
                        "text": r.text,
                        "at": r.at_str,
                        "repeat": r.recurrence,
                        "next": r.target_time.isoformat()
                    })

                    if r.recurrence == "once" or not r.recurrence:
                        r.fired = True
                    else:
                        nxt_str = self._next_fire(r.at_str, r.recurrence)
                        r.target_time = _dt.datetime.fromisoformat(nxt_str)
                await session.commit()
                return fired_list

        try:
            from friday_core.database import run_db_sync
            return run_db_sync(_db_due())
        except Exception as e:
            print(f"[chief] failed to query due reminders: {e}")
            return []

    def list_reminders(self) -> str:
        async def _db_list():
            from friday_core.database import async_session_maker, Reminder
            from sqlalchemy import select
            async with async_session_maker() as session:
                stmt = select(Reminder).where(Reminder.fired == False).order_by(Reminder.target_time)
                res = await session.execute(stmt)
                return res.scalars().all()

        try:
            from friday_core.database import run_db_sync
            records = run_db_sync(_db_list())
        except Exception as e:
            print(f"[chief] failed to list reminders: {e}")
            return "failed to query reminders from DB."

        if not records:
            return "no reminders set."

        return "\n".join(
            f"- {r.text} @ {r.target_time.strftime('%a %H:%M')}"
            + (f" ({r.recurrence})" if r.recurrence != "once" else "")
            for r in records
        )

    def cancel_reminder(self, ref: str) -> str:
        ref_lower = str(ref).lower()

        async def _db_cancel():
            from friday_core.database import async_session_maker, Reminder
            from sqlalchemy import select, delete
            import uuid
            async with async_session_maker() as session:
                stmt = select(Reminder).where(Reminder.fired == False)
                res = await session.execute(stmt)
                all_active = res.scalars().all()

                target_ids = []
                try:
                    ref_uuid = uuid.UUID(ref)
                except ValueError:
                    ref_uuid = None

                for r in all_active:
                    if (ref_uuid and r.id == ref_uuid) or (str(r.id).startswith(ref_lower)) or (ref_lower in r.text.lower()):
                        target_ids.append(r.id)

                if not target_ids:
                    return 0

                del_stmt = delete(Reminder).where(Reminder.id.in_(target_ids))
                await session.execute(del_stmt)
                await session.commit()
                return len(target_ids)

        try:
            from friday_core.database import run_db_sync
            count = run_db_sync(_db_cancel())
            if count > 0:
                return "cancelled."
            return f"no reminder matching '{ref}'"
        except Exception as e:
            print(f"[chief] failed to cancel reminder: {e}")
            return "failed to cancel reminder in DB."

    # ── pomodoro / focus ─────────────────────────────────────────────────────
    def start_focus(self, minutes: int = 25, task: str = "") -> str:
        import time as _t
        self.focus = {"until": _t.time() + minutes * 60, "task": task.strip(), "minutes": minutes}
        self.log("focus", f"started {minutes}m focus" + (f" on {task}" if task else ""))
        return f"focus timer running — {minutes} min" + (f" on {task}" if task else "") + "."

    def focus_status(self) -> str:
        import time as _t
        if not self.focus:
            return "no focus timer running."
        rem = max(0, int((self.focus["until"] - _t.time()) / 60))
        return f"{rem} min left" + (f" on {self.focus['task']}" if self.focus["task"] else "")

    def stop_focus(self) -> str:
        self.focus = None
        return "focus timer stopped."

    def focus_elapsed(self):
        """Called by the scheduler; returns the session dict the moment it ends."""
        import time as _t
        if self.focus and _t.time() >= self.focus["until"]:
            done = self.focus
            self.focus = None
            self.log("focus", f"completed {done['minutes']}m focus")
            return done
        return None

    # ── nap / away mode ──────────────────────────────────────────────────────
    def start_away(self) -> str:
        import time as _t
        self.away_since = _t.time()
        return "got it, boss — i'll keep an eye on things and brief you when you're back."

    # ── NightOps ─────────────────────────────────────────────────────────────
    def start_nightops(self) -> str:
        """Starts a new NightOps autonomous execution session."""
        async def _db_start():
            import uuid
            from friday_core.database import async_session_maker, NightSession
            async with async_session_maker() as session:
                session_id = uuid.uuid4()
                ns = NightSession(
                    id=session_id,
                    name=f"night-run-{datetime.date.today()}",
                    status="running",
                    allowed_workspaces=[str(self.cfg._root)],
                    capabilities_contract={"allow": ["read_files", "run_tests", "write_files"]},
                    budgets={"runtime_hours": 8}
                )
                session.add(ns)
                await session.commit()
                return session_id

        try:
            import datetime
            from friday_core.database import run_db_sync
            sid = run_db_sync(_db_start())
            return f"started NightOps session {sid}. i will run tasks overnight boss."
        except Exception as e:
            print(f"[chief] failed to start nightops: {e}")
            return "failed to start NightOps in DB."

    def get_nightops_report(self) -> str:
        """Retrieves summary report of the latest NightOps session."""
        async def _db_report():
            from sqlalchemy import select
            from sqlalchemy.orm import selectinload
            from friday_core.database import async_session_maker, NightSession, Mission
            async with async_session_maker() as session:
                stmt = select(NightSession).order_by(NightSession.created_at.desc()).options(
                    selectinload(NightSession.missions)
                )
                res = await session.execute(stmt)
                ns = res.scalars().first()
                if not ns:
                    return "no nightops sessions found."

                msg = f"session '{ns.name}' status is {ns.status}.\n"
                if ns.missions:
                    msg += "missions run:\n"
                    for m in ns.missions:
                        msg += f"- {m.title}: {m.status}\n"
                else:
                    msg += "no missions were registered for this session."
                return msg

        try:
            from friday_core.database import run_db_sync
            return run_db_sync(_db_report())
        except Exception as e:
            print(f"[chief] failed to get nightops report: {e}")
            return "failed to retrieve NightOps report from DB."
