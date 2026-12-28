"""cat-scribe: ask the user instead of guessing, and add the cat-scribe gif when asking.

Three triggers, in the order the reply hook checks them:

1. Loop guard (any model, any size). A model that thinks in circles streams its reasoning to
   us; loopguard.py folds it into counters. Past the RUNAWAY gate the next tool result tells
   the model to stop and ask; past the LOOP gate the turn's thin answer is kept and the
   questions the model itself drafts (at most 5) are added after it.
2. Vague prompt (opt-in, `vague_prompt` setting, any model, any size). vagueness.py reads the
   user's message for details that are simply absent — "go to the folder at, ...", "the four
   types are: int, string, char". Detection costs no model call; the note appended to the
   user's message tells the model to pause and ask up to 5 questions. If it answers anyway
   with a short guess, the questions are drafted and added after the answer.
3. Clarifying-question gif. When the reply already asks the user for context, the gif rides
   along (classifier.py).

Context cost: the loop guard adds nothing to the conversation; the nudge is the only text that
ever reaches the model's context, and only when a single reasoning block runs away. The vague
prompt adds one short note, only when its setting is on and the message really is missing a
detail.
"""

# ruff: noqa: N999 -- the directory name is the Hermes plugin's name, hyphen and all.

from __future__ import annotations

import threading
import time
from pathlib import Path

from hermes_sdk import HookContext, ModelOutput, Plugin, model, stream, tool
from hermes_sdk import turn as turn_hooks
from hermes_sdk.hooks import (  # action records live here, not in .actions
    AddContext,
    ReplaceResult,
)

if not __package__:
    # Imported as a bare file (a test runner collecting this directory treats it as a
    # package root and loads __init__.py on its own): make the sibling imports below work.
    __package__ = __name__
    __spec__ = None
    __path__ = [str(Path(__file__).resolve().parent)]

from . import loopguard, remote, vagueness
from .classifier import rewrite

plugin = Plugin()

# Per-turn state, keyed by (session_id, turn_id). Dropped once the turn's reply lands.
_TURNS: dict[tuple[str, str], _Turn] = {}
_STALE_AFTER = 30 * 60  # seconds; a turn that died mid-flight must not stay in memory forever
_MAX_NUDGES_PER_TURN = 2

# Remote cat cache: at most one fetch in flight, and no retry for RETRY_SECONDS after a failure.
# Guarded because the reply hooks may run on worker threads.
_CAT = {"busy": False, "retry_at": 0.0}
_CAT_LOCK = threading.Lock()


class _Turn:
    __slots__ = ("block", "config", "gaps", "loop", "nudges", "runaway", "touched")

    def __init__(self, config: _Config) -> None:
        self.block = loopguard.BlockStats()
        self.loop = loopguard.Verdict(False, 0, 0, 0.0)
        self.runaway = loopguard.Verdict(False, 0, 0, 0.0)
        self.gaps: list[vagueness.Gap] = []
        self.nudges = 0
        self.touched = time.time()
        self.config = config


class _Config:
    """Thresholds for one turn, read from the plugin's settings."""

    __slots__ = (
        "gif_enabled", "gif_path", "gif_refresh_seconds", "gif_url", "loop", "max_questions",
        "ratio", "runaway", "timeout", "vague_prompt",
    )

    def __init__(
        self, loop: dict, runaway: dict, ratio: float, max_questions: int, timeout: float,
        vague_prompt: bool, gif_path: str = "", gif_url: str = "",
        gif_refresh_seconds: int = remote.DEFAULT_REFRESH_SECONDS,
        gif_enabled: bool = True,
    ):
        self.loop = loop
        self.runaway = runaway
        self.ratio = ratio
        self.max_questions = max_questions
        self.timeout = timeout
        self.vague_prompt = vague_prompt
        self.gif_path = gif_path
        self.gif_url = gif_url
        self.gif_refresh_seconds = gif_refresh_seconds
        self.gif_enabled = gif_enabled


def _key(event: object) -> tuple[str, str]:
    return (getattr(event, "session_id", "") or "", getattr(event, "turn_id", "") or "")


def _user_text(user_message: object) -> str:
    """The user's message as plain text; TurnInput's message may be a string or a content list."""
    if isinstance(user_message, str):
        return user_message
    if isinstance(user_message, dict):
        content = user_message.get("content", user_message.get("text", ""))
    elif isinstance(user_message, (list, tuple)):
        content = user_message
    else:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for item in content or []:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict) and isinstance(item.get("text"), str):
            parts.append(item["text"])
    return "\n".join(parts)


def _flag(value: object) -> bool:
    """A bool setting; config files and env overrides may hand us the word instead of a bool."""
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _config(ctx: HookContext) -> _Config:
    try:
        settings = ctx.services.settings
    except Exception:  # noqa: BLE001 — deliberate: fail-open, a settings read must not cost a reply
        settings = None

    def get(key: str, default):
        if settings is None:
            return default
        try:
            value = settings.get(key, default)
        except Exception:  # noqa: BLE001 — deliberate: fail-open, same reason as above
            return default
        return default if value is None else value

    def number(key: str, default: float, cast=int):
        """A numeric setting; a typo in config.yaml falls back to the default instead of raising."""
        try:
            return cast(get(key, default))
        except (TypeError, ValueError):
            return default

    def limits(prefix: str, defaults: dict) -> dict:
        return {
            "min_chars": number(f"{prefix}min_reasoning_chars", defaults["min_chars"]),
            "min_restarts": number(f"{prefix}min_restarts", defaults["min_restarts"]),
            "min_density": number(f"{prefix}min_density", defaults["min_density"], float),
        }

    return _Config(
        loop=limits("", loopguard.LOOP_LIMITS),
        runaway=limits("runaway_", loopguard.RUNAWAY_LIMITS),
        ratio=number("min_thrash_ratio", loopguard.MIN_THRASH_RATIO, float),
        max_questions=max(1, min(loopguard.MAX_QUESTIONS, number("max_questions", 5))),
        timeout=max(5.0, number("question_timeout_seconds", 60, float)),
        vague_prompt=_flag(get("vague_prompt", False)),
        gif_enabled=_flag(get("gif_enabled", True)),
        gif_path=_path(get("gif_path", "")),
        gif_url=remote.safe_url(get("gif_url", remote.DEFAULT_URL)),
        gif_refresh_seconds=max(
            0, min(86400, number("gif_refresh_seconds", remote.DEFAULT_REFRESH_SECONDS))
        ),
    )


def _path(value: object) -> str:
    """A configured gif path, cleaned of quotes/whitespace and newlines; empty when unset."""
    if not isinstance(value, str) or not value.strip():
        return ""
    return value.strip().strip("\"'").splitlines()[0].strip()


def _data_dir(ctx: HookContext) -> Path | None:
    """The host's data directory for this plugin; None when there is none (no cached cat)."""
    try:
        directory = ctx.services.data_dir
    except Exception:  # noqa: BLE001 — deliberate: fail-open, no data dir just means no cache
        return None
    if directory is None or directory == "":
        return None
    try:
        return directory if isinstance(directory, Path) else Path(directory)
    except (TypeError, ValueError):
        return None


def _fetch_cat(ctx: HookContext, url: str, path: Path) -> None:
    """Worker: fetch, verify and write the cat; a failure schedules the next retry."""
    failed = False
    try:
        data = remote.fetch(ctx.services.http.request, url, timeout=25.0)
        remote.write_atomic(path, data)
    except Exception:  # noqa: BLE001 — deliberate: fail-open, a cached cat or no gif still works
        failed = True
    with _CAT_LOCK:
        _CAT["busy"] = False
        _CAT["retry_at"] = time.time() + remote.RETRY_SECONDS if failed else 0.0


def _start_cat_fetch(ctx: HookContext, url: str, path: Path, now: float) -> None:
    """One daemon fetch, unless one is in flight or a recent failure is still cooling down."""
    with _CAT_LOCK:
        if _CAT["busy"] or now < _CAT["retry_at"]:
            return
        _CAT["busy"] = True
    try:
        threading.Thread(
            target=_fetch_cat, args=(ctx, url, path), name="cat-scribe-cat", daemon=True
        ).start()
    except Exception:  # noqa: BLE001 — deliberate: fail-open, no thread means no cached cat
        with _CAT_LOCK:
            _CAT["busy"] = False


def cat_file(ctx: HookContext, config: _Config) -> str:
    """Posix path to the cached random cat gif, or "" when there is none yet.

    Never blocks on the network: a missing or stale cache file starts one background fetch and
    the reply uses whatever is already on disk (any age) until it lands. Any exception here, or
    in the fetch, leaves the reply untouched and without a gif.
    """
    if not config.gif_enabled:
        return ""
    try:
        url = remote.safe_url(config.gif_url)
        if not url:
            return ""
        directory = _data_dir(ctx)
        if directory is None:
            return ""
        path = remote.cat_path(directory)
        now = time.time()
        cached = path.is_file()
        if not cached or not remote.fresh(path, config.gif_refresh_seconds, now):
            _start_cat_fetch(ctx, url, path, now)
        return path.as_posix() if cached else ""
    except Exception:  # noqa: BLE001 — deliberate: fail-open, the reply must not depend on the cat
        return ""


def _media_tag(gif_path: str, cat_file: str = "") -> str:
    """MEDIA tag: the user's own gif wins, then the cached random cat, else none at all."""
    if gif_path:
        candidate = Path(gif_path).expanduser()
        if candidate.is_file():
            return f"MEDIA:{candidate.as_posix()}"
    if cat_file and Path(cat_file).is_file():
        return f"MEDIA:{cat_file}"
    return ""


def _prune() -> None:
    if len(_TURNS) < 64:
        return
    cutoff = time.time() - _STALE_AFTER
    for key in [k for k, turn in _TURNS.items() if turn.touched < cutoff]:
        _TURNS.pop(key, None)


@plugin.on(turn_hooks.before_start)
def read_the_ask(ctx: HookContext, event) -> AddContext | None:
    """Opt-in: note the details the user's message never gave, and tell the model to ask."""
    config = _config(ctx)
    if not config.vague_prompt:
        return None
    text = _user_text(getattr(event, "user_message", ""))
    gaps = vagueness.find_gaps(text, first_turn=bool(getattr(event, "is_first_turn", False)))
    if not gaps:
        return None
    key = _key(event)
    turn = _TURNS.get(key)
    if turn is None:
        turn = _TURNS[key] = _Turn(config)
        _prune()
    turn.gaps = gaps
    turn.config = config
    turn.touched = time.time()
    return AddContext(vagueness.context_note(gaps, config.max_questions))


@plugin.on(stream.started)
def start_block(ctx: HookContext, event) -> None:
    """A new model response starts: its reasoning counts from zero."""
    key = _key(event)
    turn = _TURNS.get(key)
    if turn is None:
        _TURNS[key] = _Turn(_config(ctx))
        _prune()
    else:
        turn.block = loopguard.BlockStats()
        turn.config = _config(ctx)
        turn.touched = time.time()


@plugin.on(stream.delta)
def fold_reasoning(ctx: HookContext, event) -> None:
    """Fold one reasoning chunk into the turn's counters (runs on the stream-hook worker)."""
    if event.kind != "reasoning":
        return
    key = _key(event)
    turn = _TURNS.get(key)
    if turn is None:
        turn = _TURNS[key] = _Turn(_config(ctx))
    turn.block.add(event.delta)
    turn.touched = time.time()
    looping = loopguard.judged(turn.block, turn.config.loop)
    if looping.looping:
        turn.loop = looping
    runaway = loopguard.judged(turn.block, turn.config.runaway)
    if runaway.looping:
        turn.runaway = runaway


@plugin.on(tool.transform_result)
def nudge_looping_model(ctx: HookContext, event) -> ReplaceResult | None:
    """Append the stop-and-ask directive to a tool result while one block has run away."""
    turn = _TURNS.get(_key(event))
    if turn is None or not turn.runaway.looping or turn.nudges >= _MAX_NUDGES_PER_TURN:
        return None
    if not isinstance(event.result, str) or loopguard.NUDGE_MARK in event.result:
        return None
    turn.nudges += 1
    return ReplaceResult(
        text=event.result
        + loopguard.nudge_text(turn.runaway, max_questions=turn.config.max_questions)
    )


def _draft_questions(
    ctx: HookContext, event: ModelOutput, draft: str, situation: str, config: _Config
) -> list[str]:
    """Ask the active model for the questions the user should answer. [] on any failure."""
    try:
        services = ctx.services
        user_text = ""
        found = services.sessions.last_messages([event.session_id], roles=("user",))
        message = found.get(event.session_id) if found else None
        if message is not None:
            user_text = message.text or ""
        reply = services.llm.complete(
            [
                {
                    "role": "system",
                    "content": loopguard.QUESTION_SYSTEM.format(limit=config.max_questions),
                },
                {
                    "role": "user",
                    "content": loopguard.question_prompt(
                        user_text, draft, situation, config.max_questions
                    ),
                },
            ],
            max_tokens=300,
            temperature=0.2,
            purpose="cat-scribe questions",
            timeout=config.timeout,
        )
    except Exception:  # noqa: BLE001 — deliberate: fail-closed, reply left as-is
        return []
    return loopguard.parse_questions(reply, config.max_questions)


def _unattended(ctx: HookContext) -> bool:
    """True when no one is waiting to answer a follow-up question.

    Unattended: a scheduled (cron) run, a delegate_task child agent, a Kanban worker, a turn an
    internal process started (turn_origin), a forked background run (fork_origin), a webhook turn,
    a session whose source is "tool" or "oneshot", and a call with no session bound. On failure
    the answer is treated as unattended: the reply is left exactly as it came from the model.
    """
    try:
        session = ctx.session
    except Exception:  # noqa: BLE001 - fail-open: no bound session means nobody can answer
        return True
    try:
        if session.cron is not None or session.in_delegated_child():
            return True
        if session.kanban_task_id or session.turn_origin or session.fork_origin:
            return True
        if session.webhook_delivery_platforms is not None:
            return True
        if session.source in ("tool", "oneshot"):
            return True
        return not session.source and not session.platform
    except Exception:  # noqa: BLE001 - fail-open: an unreadable session keeps the answer
        return True


@plugin.on(model.output)
def append_clarifying_gif(ctx: HookContext, event: ModelOutput) -> str | None:
    """Final reply hook: the answer plus questions, else the gif on an ask."""
    turn = _TURNS.pop(_key(event), None)
    _prune()
    text = event.response_text or ""
    config = turn.config if turn is not None else _config(ctx)
    if config.gif_enabled:
        cat = cat_file(ctx, config)
        tag = _media_tag(config.gif_path, cat)
    else:
        tag = ""
    if (
        turn is not None
        and not loopguard.looks_like_questions(text)
        and not _unattended(ctx)
    ):
        if turn.loop.looping and loopguard.is_thin_answer(
            turn.loop, len(text), ratio=turn.config.ratio
        ):
            verdict = turn.runaway if turn.runaway.looping else turn.loop
            questions = _draft_questions(
                ctx, event, text, loopguard.loop_situation(verdict), turn.config
            )
            if questions:
                return loopguard.render_reply(
                    questions, loopguard.loop_lead(verdict), tag, answer=text
                )
        if turn.gaps and len(text) <= vagueness.MAX_REPLY_CHARS:
            questions = _draft_questions(
                ctx, event, text, vagueness.situation(turn.gaps), turn.config
            )
            if questions:
                return loopguard.render_reply(
                    questions, vagueness.lead(turn.gaps), tag, answer=text
                )
    return rewrite(text, tag)
