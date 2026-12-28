"""Decide when a reply is asking the user for missing information, and attach the gif.

Pure logic: no Hermes imports, so the tests load this file directly.
"""

import re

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
_ANY_MEDIA = re.compile(r"MEDIA:\s*(?P<path>\S+\.\w{2,5})", re.IGNORECASE)
_CLEAN_TAG_LINE = re.compile(r"^MEDIA:\s*\S+\.\w{2,5}$", re.IGNORECASE)

# The gifs this plugin can point at: the cached random cat (either size, so an upgraded cache
# name is still recognised), the bundled names, and anything under the plugin's own directory.
_CAT_GIFS = frozenset({"cat-200.gif", "cat-420.gif", "cat-scribe.gif", "confused-cat.gif"})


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


def deliverable(text: str, tag: str) -> bool:
    """True when the tag already sits at the end of the reply, where :func:`with_tag` puts it.

    The gif is the last thing in the reply, on its own line after everything else, so the
    desktop's reserved frame never leaves a gap in the middle of the text.
    """
    bare = _strip_tags(text)
    return bool(bare) and with_tag(bare, tag) == text.strip()


def _strip_tags(text: str) -> str:
    """The reply with any MEDIA tag removed (ours, or one the model emitted itself)."""
    stripped = _ANY_MEDIA.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", stripped).strip()


def _is_cat_gif(path: str) -> bool:
    """True when a MEDIA path is one of our cat gifs (not the user's own image)."""
    normalized = path.replace("\\", "/").lower()
    return (
        normalized.rsplit("/", 1)[-1] in _CAT_GIFS
        or "/cat-scribe/" in normalized
    )


def _has_cat_tag(text: str) -> bool:
    """True when ``text`` carries a MEDIA tag pointing at one of our cat gifs."""
    return any(_is_cat_gif(match.group("path")) for match in _ANY_MEDIA.finditer(text))


def strip_cat_tags(text: str) -> str:
    """Drop our own cat gif tags, leaving every other MEDIA tag (a user's image) untouched."""
    stripped = _ANY_MEDIA.sub(
        lambda match: "" if _is_cat_gif(match.group("path")) else match.group(0), text
    )
    return re.sub(r"\n{3,}", "\n\n", stripped).strip()


def with_tag(text: str, tag: str) -> str:
    """The tag on its own line at the very end of the reply, after everything else."""
    body = text.strip()
    return f"{body}\n\n{tag}"


def rewrite(text: str, tag: str) -> str | None:
    """Return the reply with the gif tag at its end, or None to leave it alone.

    With no gif available (``tag`` empty) a cat gif tag the model wrote is removed; every
    other MEDIA tag is left exactly where it is. With a gif, only a clarifying ask is touched.
    """
    if not text:
        return None
    if not tag:
        if not _has_cat_tag(text):
            return None
        cleaned = strip_cat_tags(text)
        return None if cleaned == text.strip() else cleaned
    bare = _strip_tags(text)
    if not is_clarifying_ask(bare):
        return None
    placed = with_tag(bare, tag)
    return None if placed == text.strip() else placed
