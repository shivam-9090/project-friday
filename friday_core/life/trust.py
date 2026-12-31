"""What she may do depends on where she is.

P3.3.3 of plan.exucation.md, implementing `4th-talk.md` §9.

    Not just risk classes. FRIDAY should understand: what can I do? where?
    when? for whom?

                    Home   Office   Outside   NightOps
    Open VS Code     AUTO    AUTO      N/A       AUTO
    Restart dev
      container      ASK     AUTO      ASK       AUTO
    Send email       ASK     ASK       ASK       ASK
    Deploy prod      BIO     BIO       BIO       BIO
    Camera           USER    USER      USER      NEVER AUTO

    Acceptance: the same capability requires different authorisation by
    context, enforced by the existing policy engine rather than a parallel
    one.

That last clause is the constraint that shapes everything here. A second gate
would eventually disagree with the first, and the one that disagrees is always
the one standing in front of the dangerous action — this project has already
had two implementations of the same thing with the weaker one live, several
times, and a security path is the worst possible place to do it again.

So this produces no enforcement of its own. It adjusts the EFFECTIVE RISK
LEVEL of a call, and the kernel's existing R0-R3 machinery — the same code
that already asks for verbal confirmation at R2 and blocks R3 — does the
enforcing. Context makes an action more or less dangerous; it does not open a
second door.

**The default is the base risk, unmodified.** A matrix that has to enumerate
every capability would be wrong the first time someone adds a tool, and wrong
in the permissive direction, which is the one that matters. An unlisted
capability keeps exactly the risk it already had.

**Restrictions win over permissions.** Where the table and the base risk
disagree, the stricter of the two applies. A context can make something
harder; it can only make something easier when the table says so explicitly
and the base risk is not already above it.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum

#: The kernel's own scale, reused. Ordered so "stricter" is comparable.
RISK_ORDER = ("R0", "R1", "R2", "R3")


class Context(str, Enum):
    """Where and when. §9's columns."""

    HOME = "home"
    OFFICE = "office"
    OUTSIDE = "outside"
    NIGHTOPS = "nightops"
    #: Nothing has said where she is. Treated as the most restrictive real
    #: context rather than as a free pass — not knowing where you are is not a
    #: reason to act as though you are somewhere safe.
    UNKNOWN = "unknown"


class Authorisation(str, Enum):
    """§9's cells."""

    #: Just do it.
    AUTO = "auto"
    #: Ask out loud, every time.
    ASK = "ask"
    #: Biometric approval. §9's BIO.
    BIO = "bio"
    #: Never without the user physically initiating it. §9's "NEVER AUTO" for
    #: the camera, which is a different thing from ASK: no amount of the model
    #: asking nicely makes it available.
    USER_ONLY = "user_only"
    #: Not possible here at all. §9's N/A.
    UNAVAILABLE = "unavailable"


#: How each authorisation maps onto the risk the kernel already enforces.
#: This mapping is the whole integration: nothing here gates anything, it
#: raises the number the existing gate reads.
AS_RISK = {
    Authorisation.AUTO: "R0",
    Authorisation.ASK: "R2",          # the kernel's "ask out loud" level
    Authorisation.BIO: "R3",          # explicit local approval
    Authorisation.USER_ONLY: "R3",
    Authorisation.UNAVAILABLE: "R3",
}

def _rank(risk: str) -> int:
    try:
        return RISK_ORDER.index(risk)
    except ValueError:
        # An unrecognised risk is treated as the highest. A typo must not
        # become a permission.
        return len(RISK_ORDER)


def _restrictive(row: dict) -> dict:
    """Fill in UNKNOWN with the strictest cell in the row.

    Without this the matrix was CORRECT AND INERT: nothing set the context, so
    it was permanently UNKNOWN, UNKNOWN had no rows, and every capability fell
    through to its base risk. A default that quietly means "no rule applies"
    is the most permissive possible reading of "I do not know where I am",
    which is exactly backwards.
    """
    strictest = max(row.values(), key=lambda a: _rank(AS_RISK[a]))
    return {**row, Context.UNKNOWN: strictest}


#: §9's table, as capability-name fragments. Deliberately small: every entry
#: is a deliberate decision, and a long table is one nobody has read.
MATRIX: dict[str, dict[Context, Authorisation]] = {
    # §9 marks "open VS Code" as N/A outside, and encoding that here was a
    # mistake caught by booting the thing: N/A outside means THERE IS NO
    # DESKTOP TO OPEN IT ON, which is a fact about the body, not about
    # authority. Expressed as an authorisation it propagated to UNKNOWN as the
    # strictest cell, made open_app R3, and reintroduced precisely the bug
    # that once made "open youtube" do nothing — a locally reversible action
    # the user just asked for out loud, blocked pending confirmation.
    #
    # Whether a desktop exists is the capability graph's question
    # (device.desktop.online). This table is only about authority.
    "open_app": {c: Authorisation.AUTO for c in Context},
    "restart": _restrictive({
        Context.HOME: Authorisation.ASK, Context.OFFICE: Authorisation.AUTO,
        Context.OUTSIDE: Authorisation.ASK,
        Context.NIGHTOPS: Authorisation.AUTO,
    }),
    "email": _restrictive({
        Context.HOME: Authorisation.ASK, Context.OFFICE: Authorisation.ASK,
        Context.OUTSIDE: Authorisation.ASK, Context.NIGHTOPS: Authorisation.ASK,
    }),
    "deploy": {c: Authorisation.BIO for c in Context},
    "camera": _restrictive({
        Context.HOME: Authorisation.USER_ONLY,
        Context.OFFICE: Authorisation.USER_ONLY,
        Context.OUTSIDE: Authorisation.USER_ONLY,
        Context.NIGHTOPS: Authorisation.UNAVAILABLE,
    }),
}


@dataclass
class Ruling:
    """What context says about one call."""

    capability: str
    context: Context
    base_risk: str
    effective_risk: str
    authorisation: Authorisation | None = None
    reason: str = ""

    @property
    def raised(self) -> bool:
        return _rank(self.effective_risk) > _rank(self.base_risk)

    def as_dict(self) -> dict:
        return {"capability": self.capability, "context": self.context.value,
                "base_risk": self.base_risk,
                "effective_risk": self.effective_risk,
                "authorisation": (self.authorisation.value
                                  if self.authorisation else None),
                "raised": self.raised, "reason": self.reason}

    def __str__(self) -> str:  # pragma: no cover - debugging convenience
        if not self.authorisation:
            return f"{self.capability}: {self.effective_risk} (no context rule)"
        return (f"{self.capability} in {self.context.value}: "
                f"{self.authorisation.value} -> {self.effective_risk}")


class TrustMatrix:
    """Capability x context authority, expressed as risk."""

    def __init__(self, matrix=None):
        self._lock = threading.RLock()
        self.matrix = dict(matrix if matrix is not None else MATRIX)
        self.context = Context.UNKNOWN
        #: Every ruling that raised a risk, so "why did it ask me that?" is
        #: answerable without reasoning about a table.
        self.history: list[Ruling] = []
        self.max_history = 200

    def set_context(self, context: Context) -> None:
        with self._lock:
            self.context = context

    def authorisation_for(self, capability: str,
                          context: Context | None = None) -> Authorisation | None:
        """The table's opinion, or None if it has none."""
        context = context or self.context
        lowered = (capability or "").lower()
        for fragment, row in self.matrix.items():
            if fragment in lowered:
                return row.get(context)
        return None

    def rule(self, capability: str, base_risk: str = "R0",
             context: Context | None = None) -> Ruling:
        """The effective risk for this call, here.

        Returns a ruling; the CALLER hands the effective risk to the existing
        gate. Nothing is enforced in this module, deliberately.
        """
        context = context or self.context
        authorisation = self.authorisation_for(capability, context)

        if authorisation is None:
            # An unlisted capability keeps exactly the risk it had. A matrix
            # that must enumerate everything is wrong the first time somebody
            # adds a tool, and wrong permissively.
            return Ruling(capability, context, base_risk, base_risk,
                          reason="no context rule; base risk applies")

        from_table = AS_RISK[authorisation]
        # Restrictions win. A context can make something harder; it makes
        # something easier only when the table says so and the base risk is
        # not already above it.
        effective = from_table if _rank(from_table) > _rank(base_risk) else base_risk
        if authorisation is Authorisation.AUTO and _rank(base_risk) <= _rank("R1"):
            effective = base_risk

        ruling = Ruling(capability, context, base_risk, effective, authorisation,
                        reason=f"{authorisation.value} in {context.value}")
        if ruling.raised:
            with self._lock:
                self.history.append(ruling)
                if len(self.history) > self.max_history:
                    del self.history[:-self.max_history]
        return ruling

    def as_dict(self) -> dict:
        return {
            "context": self.context.value,
            "matrix": {name: {c.value: a.value for c, a in row.items()}
                       for name, row in self.matrix.items()},
            "recent_restrictions": [r.as_dict() for r in self.history[-10:]],
        }


#: Devices that mean she is at a particular place. Named rather than
#: inferred: a desktop called "office-pc" is at the office because someone
#: said so, and guessing a location from a hostname is how a laptop taken home
#: keeps office permissions.
PLACE_DEVICES: dict[str, Context] = {
    "office-pc": Context.OFFICE,
    "office-monitor": Context.OFFICE,
    "home-pc": Context.HOME,
}

#: NightOps hours. Outside them, an autonomous night context is not available
#: however quiet the machine looks.
NIGHT_START, NIGHT_END = 1, 6


def detect_context(*, now=None, nightops: bool = False) -> tuple[Context, str]:
    """Work out where she is, from the body she currently has.

    Returns (context, why). Reads the body schema rather than probing,
    because the body schema is already the answer to "which devices do I
    have" and asking twice would give two answers.

    Returns UNKNOWN whenever it genuinely cannot tell, which is now the
    RESTRICTIVE case rather than a free pass.
    """
    import datetime

    if nightops:
        hour = (now or datetime.datetime.now()).hour
        if NIGHT_START <= hour < NIGHT_END:
            return Context.NIGHTOPS, "nightops is running, and it is the small hours"

    try:
        from friday_core.life.body import Faculty, body

        devices = body().devices()
        hands = body().state(Faculty.HANDS).provider
    except Exception:  # noqa: BLE001
        return Context.UNKNOWN, "could not read the body schema"

    if not devices:
        return Context.UNKNOWN, "no devices attached"

    for device in devices:
        place = PLACE_DEVICES.get(device.lower())
        if place is not None:
            return place, f"{device} is attached"

    if hands:
        # Something can act, but nothing says where. Not "outside" — that is a
        # guess, and a wrong guess here grants or denies permissions silently.
        return Context.UNKNOWN, f"acting through {hands}, which has no place"

    # Only mobile organs: a phone and earbuds and nothing that can act on a
    # desk. That is a reasonable reading of "not at a machine".
    return Context.OUTSIDE, f"only mobile devices attached ({', '.join(devices)})"


_MATRIX: TrustMatrix | None = None
_LOCK = threading.Lock()


def trust() -> TrustMatrix:
    global _MATRIX
    with _LOCK:
        if _MATRIX is None:
            _MATRIX = TrustMatrix()
        return _MATRIX


def reset() -> None:
    global _MATRIX
    with _LOCK:
        _MATRIX = None
