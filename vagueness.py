"""Spot a user prompt that is missing details only the user can supply.

No model call and nothing added to the conversation: the prompt is scanned with a handful of
narrow patterns, so the cost is microseconds and zero context tokens. Every signal is a defect
more work cannot fix — a target with nothing after it, a count the list does not reach, a
placeholder left in place, a sentence that stops mid-thought, or (on a session's first message)
an imperative aimed at "it".
"""

import re
from dataclasses import dataclass

_COUNT_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}

# "go to the folder at, set ..." — a target preposition with nothing after it.
_DANGLING = re.compile(r"(?i)\b(at|to|into|onto|from|inside|under|within)\s*(?=[,.;:!?\n]|$)")

# "set the data type to" / "count =" with no value.
_EMPTY_VALUE = re.compile(
    r"(?i)\b(?:set|change|make|rename|move|copy|put|save|write|update|convert)\b[^.\n]{0,40}?"
    r"\b(?:to|as|=)\s*(?=[,;:!?\n]|$)"
)

# A placeholder someone forgot to replace.
_PLACEHOLDER = re.compile(
    r"(?i)(?:<[a-z][\w -]{1,25}>|\[(?:insert|your|placeholder|todo|fill)\b[^\]]{0,40}\]|"
    r"\bTBD\b|\bTODO\b|\?{3,}|your\s+\w+\s+here|_{3,})"
)

# A prompt that stops mid-thought ("...int, string, char and").
_OPEN_END = re.compile(r"(?i)(?:,|\b(?:and|or|with|to|the|a|an|of|for|in|at))\s*$")

# An imperative aimed at a pronoun: only a defect on the first message of a session, where
# there is nothing for "it" to refer to.
_BARE_PRONOUN = re.compile(
    r"(?i)^\s*(?:do|fix|move|delete|run|check|update|change|set|make|use|apply|keep|rename|"
    r"copy|send|open|edit|review)\s+(?:it|that|this|these|those)\b"
)
# A pointer to something the message never names, vague in any session.
_NO_REFERENT = re.compile(
    r"(?i)\b(?:the other (?:one|file|folder|thing)|same as (?:last time|before)|the thing we)\b"
)

_NUMBER = re.compile(
    r"(?i)\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d{1,2})\b"
)
_SPLIT = re.compile(r"(?i)\s*(?:,|;|\band\b|\bor\b)\s*")

# The most gaps worth reporting in one go.
MAX_GAPS = 4
# A pasted log or dump can be megabytes; the gap signals live at the end of the message, and
# scanning a whole 1 MB string costs ~0.1-0.3 s on every turn, so only the tail is read.
MAX_SCAN_CHARS = 100_000
# A reply longer than this is treated as real work that resolved the ambiguity by itself.
MAX_REPLY_CHARS = 2500


@dataclass(frozen=True)
class Gap:
    """One missing detail, plus the words in the prompt that gave it away."""

    signal: str
    detail: str


def _items(segment: str) -> list[str]:
    parts = [part.strip(" .;:") for part in _SPLIT.split(segment)]
    return [p for p in parts if p and not p.lower().startswith("etc")]


def _count_mismatch(prompt: str) -> Gap | None:
    for match in _NUMBER.finditer(prompt):
        word = match.group(1).lower()
        stated = _COUNT_WORDS.get(word) or int(word)
        if stated < 2:
            continue
        line = prompt[match.end():].split("\n", 1)[0]
        _head, colon, listed = line.partition(":")
        if not colon:
            continue  # no enumeration, just a number in a sentence
        items = _items(listed)
        if len(items) < 2 or len(items) >= stated or max(len(i) for i in items) > 40:
            continue
        return Gap(
            "count_mismatch",
            f'it announces {stated} ("{match.group(1)}") but the list gives {len(items)}: '
            f"{listed.strip()[:120]}",
        )
    return None


def find_gaps(prompt: str, *, first_turn: bool = False) -> list[Gap]:
    """The details this prompt fails to give. Empty when nothing is missing."""
    text = (prompt or "").strip()
    if len(text) < 4:
        return []
    if len(text) > MAX_SCAN_CHARS:
        text = text[-MAX_SCAN_CHARS:]
    gaps: list[Gap] = []

    dangling = _DANGLING.search(text)
    if dangling:
        gaps.append(Gap("dangling_target", f'the target after "{dangling.group(1)}" is missing'))

    empty = _EMPTY_VALUE.search(text)
    if empty:
        gaps.append(Gap("empty_value", f'the value after "{empty.group(0).strip()}" is missing'))

    placeholder = _PLACEHOLDER.search(text)
    if placeholder:
        gaps.append(Gap("placeholder", f'"{placeholder.group(0)}" is still a placeholder'))

    count = _count_mismatch(text)
    if count:
        gaps.append(count)

    if _OPEN_END.search(text):
        gaps.append(Gap("open_end", f"the message stops mid-thought: \"...{text[-40:]}\""))

    pointer = _NO_REFERENT.search(text) or (first_turn and _BARE_PRONOUN.search(text))
    if pointer:
        gaps.append(
            Gap("bare_reference", f'"{pointer.group(0).strip()}" points at something the message never names')
        )

    return gaps[:MAX_GAPS]


def is_vague(prompt: str, *, first_turn: bool = False) -> bool:
    return bool(find_gaps(prompt, first_turn=first_turn))


def context_note(gaps: list[Gap], max_questions: int = 5) -> str:
    """A short note appended to the user's message, telling the model to ask instead of guess."""
    missing = "; ".join(gap.detail for gap in gaps)
    return (
        f"\n\n[system note] This message is missing details only the user can supply: {missing}. "
        f"Pause and ask the user before acting — at most {max_questions} short, specific "
        "questions, one per line, no preamble. Do not guess and do not start the task until "
        "they answer."
    )


def situation(gaps: list[Gap]) -> str:
    """What the question-writing model is told about the missing details."""
    lines = ["The user's message is missing details the agent cannot invent:"]
    lines += [f"- {gap.detail}" for gap in gaps]
    return "\n".join(lines)


def lead(gaps: list[Gap]) -> str:
    """First line of a reply that asks instead of guessing."""
    if any(gap.signal == "count_mismatch" for gap in gaps):
        return "Your message doesn't give me everything I need, and guessing would be wrong:"
    return "Your message leaves out something I can't guess, so before I start:"
