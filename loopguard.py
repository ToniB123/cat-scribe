"""Spot a model that is thinking in circles, and turn the moment into questions for the user.

Reasoning arrives as streamed chunks (`stream.delta`, kind="reasoning"). Nothing is stored:
each chunk is folded into counters, so memory stays flat however long a local model rambles.
A "block" is one model response; the worst block of a turn decides.

The numbers below come from the profile's own transcripts: looping reasoning blocks
(ornith-1.5:9b) ran 8k-22k chars with 16-70 self-corrections (1.5-6.3 per 1000 chars),
while long-but-productive thinking across the cloud models stayed under 1.1 per 1000.
"""

import re
from dataclasses import dataclass

# Self-correction phrases: "Wait,", "Hmm", "Actually,", "hold on", "let me reconsider",
# "on second thought", "second-guess", "let me re-read/check/think", "backtrack", "but wait",
# "not sure", "why would", "that doesn't make sense", "confused/confusing", "probably".
_RESTART = re.compile(
    r"(?i)(?:\bwait[,—\-–:.!]|\bwait\b(?=\s+(?:no|what|but|that|i))|\bh+m+\b|\bactually[,—\-–:]"
    r"|\bhold on\b|\blet me reconsider\b|\bon second thought\b|\bsecond[- ]guess\w*"
    r"|\blet me re-?(?:read|check|think|examine|verify)\b|\bback(?:track|up)\b|\bbut wait\b"
    r"|\bnot sure\b|\bi'?m not sure\b|\bwhy would\b|\bthat doesn'?t make sense\b"
    r"|\bconfus(?:ed|ing)\b|\bprobably\b)"
)

# Chunk tail kept so a marker split across two chunks ("Hm" + "m,") still counts once.
_OVERLAP = 48
# A match this close to the open end of the block may still grow with the next chunk, so it is
# reported but not committed until more text has arrived.
_SAFE = 12

MAX_QUESTIONS = 5

# Two gates, both from the profile's transcripts (857 real reasoning blocks):
#   LOOP    — the model thrashed and the answer is thin: replace the guess with questions.
#   RUNAWAY — one block this extreme has never belonged to productive cloud thinking, so the
#             next tool result tells the model to stop mid-turn and ask.
#             (ornith-1.5:9b loops: 22,552 chars / 70 restarts / 3.1 per 1000;
#              the densest productive deepseek-v4.1 block: 11,860 / 37 / 3.1.)
LOOP_LIMITS = {"min_chars": 8000, "min_restarts": 16, "min_density": 1.6}
RUNAWAY_LIMITS = {"min_chars": 14000, "min_restarts": 30, "min_density": 1.9}
MIN_THRASH_RATIO = 10  # reasoning chars per reply char: below this the model worked it out

# Marks a loop-guard note inside a tool result, so a second pass never stacks a copy.
NUDGE_MARK = "<<<loop-guard>>>"


@dataclass
class BlockStats:
    """Counters for one streamed reasoning block: characters, self-corrections, their ratio."""

    chars: int = 0
    _counted: int = 0
    _committed: int = 0
    _tail: str = ""

    def add(self, delta: str) -> None:
        if not delta:
            return
        joined = self._tail + delta
        base = self.chars - len(self._tail)  # block offset of joined[0]
        self.chars += len(delta)
        frontier = self.chars - _SAFE  # everything up to here is too old to grow
        for match in _RESTART.finditer(joined):
            end = base + match.end()
            # New (past the committed frontier) and settled (not touching the open end, where a
            # later chunk could still extend it — "Hm" + "m,").
            if self._committed < end <= frontier:
                self._counted += 1
        self._committed = max(self._committed, frontier)
        self._tail = joined[-_OVERLAP:]

    @property
    def restarts(self) -> int:
        """Settled self-corrections plus any still touching the open end of the block."""
        base = self.chars - len(self._tail)
        frontier = self.chars - _SAFE
        pending = sum(1 for m in _RESTART.finditer(self._tail) if base + m.end() > frontier)
        return self._counted + pending

    @property
    def density(self) -> float:
        return self.restarts / (self.chars / 1000) if self.chars else 0.0

    def snapshot(self) -> "Verdict":
        return Verdict(False, self.chars, self.restarts, round(self.density, 2))


@dataclass(frozen=True)
class Verdict:
    """A block's counters, judged against the thresholds."""

    looping: bool
    chars: int
    restarts: int
    density: float


def passes(chars: int, restarts: int, density: float, limits: dict) -> bool:
    """Do these counters clear the gate?"""
    return (
        chars >= limits["min_chars"]
        and restarts >= limits["min_restarts"]
        and density >= limits["min_density"]
    )


def judge(
    stats: BlockStats,
    *,
    min_chars: int = LOOP_LIMITS["min_chars"],
    min_restarts: int = LOOP_LIMITS["min_restarts"],
    min_density: float = LOOP_LIMITS["min_density"],
) -> Verdict:
    """A block loops when it is long AND keeps correcting itself AND does so densely."""
    looping = passes(stats.chars, stats.restarts, stats.density,
                     {"min_chars": min_chars, "min_restarts": min_restarts,
                      "min_density": min_density})
    return Verdict(looping, stats.chars, stats.restarts, round(stats.density, 2))


def judged(stats: BlockStats, limits: dict) -> Verdict:
    """judge() with a limits mapping (LOOP_LIMITS / RUNAWAY_LIMITS / plugin settings)."""
    return judge(stats, **limits)


def is_thin_answer(verdict: Verdict, reply_chars: int, *, ratio: float = MIN_THRASH_RATIO) -> bool:
    """Did the model burn this much reasoning and still only manage a thin answer?

    A model that thought for 20k chars and then wrote a 2k-char answer worked the problem out;
    one that thrashed 20k and emitted 300 chars did not.
    """
    return verdict.chars >= ratio * max(reply_chars, 1)


def nudge_text(verdict: Verdict, *, max_questions: int = MAX_QUESTIONS) -> str:
    """Directive appended to a tool result so the model stops and asks the user instead."""
    return (
        f"\n\n{NUDGE_MARK}\n"
        f"[system note] You have reasoned {verdict.chars:,} characters on this turn and corrected "
        f"yourself {verdict.restarts} times, going back over the same ground. Stop deliberating: "
        "more thinking will not settle this, you are missing information only the user can give. "
        "Do not call another tool. Reply to the user now with at most "
        f"{max_questions} short, specific questions whose answers would let you finish correctly — "
        "one per line, no preamble. If you truly have enough to answer, answer briefly and say "
        "what you assumed instead.\n"
        f"{NUDGE_MARK}\n"
    )


_LINE_PREFIX = re.compile(r"^\s*(?:[-*•–—]|\(?\d+\s*[.)\]:]|Q\d+\s*[:.)]|Question\s*\d*\s*[:.)])\s*", re.IGNORECASE)


# Model-drafted questions end up in the reply text, where the desktop renders MEDIA directives and
# markdown/HTML as content (a MEDIA tag becomes an image card for any local file). Questions are
# plain text only: strip everything that could address a file or raw markup, and cap the length.
_UNSAFE_IN_QUESTION = re.compile(
    r"MEDIA:\s*\S+|!\[[^\]]*\]\([^)]*\)|<[^>]{0,200}>|https?://\S+",
    re.IGNORECASE,
)
MAX_QUESTION_CHARS = 200


def parse_questions(text: str, limit: int = MAX_QUESTIONS) -> list[str]:
    """Pull question lines out of a model reply: strips bullets/numbering, keeps only questions."""
    out: list[str] = []
    for raw in (text or "").splitlines():
        line = _LINE_PREFIX.sub("", raw).strip().strip("*_`").strip()
        line = _UNSAFE_IN_QUESTION.sub(" ", line)
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) < 8 or "?" not in line:
            continue
        line = line.split("?")[0].strip()[:MAX_QUESTION_CHARS].strip() + "?"
        if len(line) < 9:
            continue
        if line not in out:
            out.append(line)
        if len(out) >= limit:
            break
    return out


def looks_like_questions(reply: str) -> bool:
    """True when the reply already asks the user something (nothing to replace)."""
    text = reply or ""
    if text.count("?") >= 2:
        return True
    return text.rstrip().endswith("?") and len(text) < 3000


def loop_lead(verdict: Verdict) -> str:
    """The line under a thrashing model's own answer, introducing the questions."""
    return (
        f"I went in circles on this one — {verdict.chars:,} characters of thinking and "
        f"{verdict.restarts} self-corrections without settling — so I'd rather ask than guess:"
    )


def loop_situation(verdict: Verdict) -> str:
    """What the question-writing model is told about the loop."""
    return (
        f"(Its reasoning ran {verdict.chars:,} characters with {verdict.restarts} "
        f"self-corrections and never settled.)"
    )


def render_reply(questions: list[str], lead: str, tag: str, answer: str = "") -> str:
    """The reply carrying the suggested questions: the model's own answer first (when there is
    one), then the lead, then the numbered questions, and the gif tag at the very end.

    With no answer and no gif available (``tag`` empty) the questions stand on their own, with
    no trailing blank line.
    """
    numbered = "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1))
    parts = [p for p in ((answer or "").strip(), lead, numbered, tag) if p]
    return "\n\n".join(parts)


QUESTION_SYSTEM = (
    "You write the clarifying questions an AI agent should ask its user instead of guessing. "
    "Ask only what the agent cannot work out by itself: the user's intent, scope, which of "
    "several targets, preferences, missing inputs or values. Never ask permission to proceed, "
    "never offer options back to the agent, never ask 'can you clarify'. One question per line, "
    "no numbering, no preamble, each line a question ending in '?', at most {limit} lines."
)


def question_prompt(
    user_message: str, draft: str, situation: str, limit: int = MAX_QUESTIONS
) -> str:
    return (
        f"User's request:\n{user_message.strip()[:1200]}\n\n"
        f"The agent's unsent draft reply:\n{draft.strip()[:1500] or '(no draft)'}\n\n"
        f"{situation}\n\n"
        f"Write at most {limit} questions now, one per line."
    )
