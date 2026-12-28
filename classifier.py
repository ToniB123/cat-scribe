"""Decide when a reply is asking the user for missing information, and attach the gif.

Pure logic: no Hermes imports, so the tests load this file directly.
"""

import re
from pathlib import Path

# The gif ships inside the plugin package, so no machine-specific path is hardcoded.
GIF_PATH = (Path(__file__).resolve().parent / "assets" / "cat-scribe.gif").as_posix()
MEDIA_TAG = f"MEDIA:{GIF_PATH}"

# A long report that happens to end in a question is not a clarifying ask.
MAX_REPLY_CHARS = 3000

# Clarifying asks live at the end of a reply; matching the whole text let a word like
# "advanced-clarify" in a list of plugin names count as an ask.
TAIL_CHARS = 800

_SENTENCE_SPLIT = re.compile(r"(?<=\?)\s+|\n+")

# Explicit requests to the user for information. "tell me" only counts as a request when it
# opens a clause ("Tell me …", ", tell me:", "or tell me …") or is addressed to the user
# ("can you tell me …") — not when a report says "the log will tell me what broke".
_VERB_ME = r"(?:tell|show|give|send|point)\s+me\b"
_REQUEST_CUE = re.compile(
    r"(?:"
    r"(?:^|[.!?:;,]\s+|\n)\s*(?:please\s+|just\s+)?(?:tell|show|give|send|point)\s+me\b"
    r"|(?:please\s+|just\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+)" + _VERB_ME +
    r"|\b(?:or|and|then|also)\s+" + _VERB_ME +
    r"|(?:please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+)(?:clarify|specify)\b"
    r"|(?:^|[.!?:;,]\s+|\n)\s*(?:clarify|specify)\s+(?:which|what|where|who|how|whether|the|your|if)\b"
    r"|confirm\s+(?:which|what|whether|the)\b"
    r"|\b(?:i|we)\s+(?:need|require)\s+(?:more|the)\s+(?:context|info|information|detail|details|specifics)\b"
    r"|\b(?:i|we)\s+(?:need|require)\b[^.\n]{0,40}\bfrom\s+you\b"
    r"|(?:please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+)(?:fill\s+(?:in|out)|provide|share)\b"
    r"|\bpoint\s+me\s+(?:at|to)\b"
    r"|\b(?:i|we)\s+(?:don't|do\s+not|can't|cannot)\s+(?:see|have)\s+(?:the|your|what)\b[^.\n]{0,40}\b(?:path|file|name|detail|details|info|information|link|folder|target)\b"
    r"|\b(?:not\s+sure|unsure|can(?:'t|\s+not)\s+tell|don(?:'t|\s+not)\s+know)\s+(?:what|which|who|whose|how|where|whether)\b"
    r")",
    re.MULTILINE,
)

# "If you see a flicker, tell me and I'll look" asks for a report later, not for missing
# information now. An object after "me" ("tell me what it was, and I'll do it") is a real ask.
_REPORT_BACK = re.compile(
    r"\b(?:tell|show|give|send|point)\s+me\b\s*,?\s*(?:and|so|then)\s+(?:i|we)(?:'ll|\s+will|\s+can)\b"
)

# A question sentence that asks for information ("Which folder?" but not "Does that help?").
_ASK_WORD = re.compile(r"\b(?:which|what|where|who|whose|when|how|why)\b")

# Offers to act or opinion checks: "Want me to build it?" is not a clarifying ask. Nor is
# picking between options the agent itself just wrote ("Which option do you want?", "Which
# approach do you prefer: A or B?") — a decision between options is not a clarifying ask: the
# agent knows the choices, it is only waiting for a decision.
_SUPPRESS = re.compile(
    r"\b(?:should i|shall i|shall we|want me to|would you like|do you want me to|"
    r"ok(?:ay)? (?:to|if) i|happy to|good to go|ready to proceed|want that|"
    r"what do you think|any questions|does that (?:help|make sense)|sound good|"
    r"how does that sound|thoughts|let me know|"
    r"do you (?:want|prefer|need|rather)|would you (?:want|prefer|rather)|"
    r"which (?:option|one|of (?:these|those|the two))\b[^?]{0,30}\b(?:want|prefer|choose|pick))\b"
)

# Any MEDIA directive (whatever the path), so a model-emitted tag from the SOUL.md rule is
# never duplicated, and a badly placed one is normalised instead of left glued inline.
_ANY_MEDIA = re.compile(r"MEDIA:\s*\S+\.\w{2,5}", re.IGNORECASE)
_CLEAN_TAG_LINE = re.compile(r"^MEDIA:\s*\S+\.\w{2,5}$", re.IGNORECASE)


def _tail(text: str) -> str:
    """The closing part of the reply, starting at a sentence boundary."""
    if len(text) <= TAIL_CHARS:
        return text
    window = text[-TAIL_CHARS:]
    boundary = re.search(r"[.?!:]\s+|\n", window)
    return window[boundary.end():] if boundary else window


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def is_clarifying_ask(text: str) -> bool:
    """True when the reply is the agent asking the user for missing information."""
    if not text or len(text) > MAX_REPLY_CHARS:
        return False
    closing = _tail(text).lower()
    if _REQUEST_CUE.search(_REPORT_BACK.sub(" ", closing)):
        return True
    for sentence in _sentences(closing):
        if "?" in sentence and _ASK_WORD.search(sentence) and not _SUPPRESS.search(sentence):
            return True
    return False


def deliverable(text: str, tag: str = MEDIA_TAG) -> bool:
    """True when the tag already sits where :func:`with_tag` would put it.

    The desktop renders the tag where it appears in the reply text, as a block-level image
    card (never inline), so the gif is placed directly above the closing ask block.
    """
    bare = _strip_tags(text)
    return bool(bare) and with_tag(bare, tag) == text.strip()


def _strip_tags(text: str) -> str:
    """The reply with any MEDIA tag removed (ours, or one the model emitted itself)."""
    stripped = _ANY_MEDIA.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", stripped).strip()


# A markdown list item: numbered ("1.") or bulleted ("-", "*").
_LIST_ITEM = re.compile(r"^\s*(?:\d+[.)]|[-*+•])\s+\S")


def _ask_start(text: str) -> int | None:
    """Offset of the line that opens the closing ask, or None when nothing looks like one.

    The first ask-shaped line in the tail: a lead-in ending in ":" that introduces a list
    ("... so the options are:"), an explicit request for information, or a question sentence.
    """
    lines = text.splitlines(keepends=True)
    offsets = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)

    window = max(0, len(text) - TAIL_CHARS)
    start = next((i for i, o in enumerate(offsets) if o >= window), len(lines))
    lead_ins, questions, cues = [], [], []
    for i in range(start, len(lines)):
        stripped = lines[i].strip()
        if not stripped:
            continue
        lower = stripped.lower()
        following = next((rest.strip() for rest in lines[i + 1:] if rest.strip()), "")
        if stripped.endswith(":") and _LIST_ITEM.match(following):
            lead_ins.append(i)
        elif "?" in stripped and _ASK_WORD.search(lower) and not _SUPPRESS.search(lower):
            questions.append(i)
        elif _REQUEST_CUE.search(lower):
            cues.append(i)
    # A lead-in that introduces a list is the strongest marker of where the ask begins, and
    # the last one is the closing ask ("... so the options are:"); a plain cue often appears
    # earlier, in the sentence that explains why the agent is asking at all.
    picked = lead_ins[-1:] or questions[:1] or cues[:1]
    return offsets[_block_start(lines, offsets, picked[0])] if picked else None


def _block_start(lines: list[str], offsets: list[int], index: int) -> int:
    """Line index that starts the block holding ``index`` (the whole list, plus its lead-in)."""
    first = index
    if _LIST_ITEM.match(lines[index].strip()):
        while first > 0 and _LIST_ITEM.match(lines[first - 1].strip()):
            first -= 1
        above = first - 1
        while above >= 0 and not lines[above].strip():
            above -= 1
        if above >= 0 and lines[above].strip().endswith(":"):
            return above
        return first
    while first > 0 and lines[first - 1].strip():
        first -= 1
    return first


def with_tag(text: str, tag: str = MEDIA_TAG) -> str:
    """The tag on its own line directly above the closing ask block."""
    body = text.strip()
    start = _ask_start(body) or 0
    head = body[:start].rstrip()
    tail = body[start:]
    return f"{head}\n\n{tag}\n\n{tail}" if head else f"{tag}\n\n{tail}"


def rewrite(text: str, tag: str = MEDIA_TAG) -> str | None:
    """Return the reply with the gif tag above its ask block, or None to leave it alone."""
    if not text:
        return None
    bare = _strip_tags(text)
    if not is_clarifying_ask(bare):
        return None
    placed = with_tag(bare, tag)
    return None if placed == text.strip() else placed
