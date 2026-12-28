"""Wiring tests: the plugin's own handlers, driven with hermes_sdk stubbed.

Run directly: python tests/test_plugin_wiring.py

hermes_sdk only exists inside Hermes, so a minimal stub stands in for it: `Plugin.on` records
each handler under its hook name and the tests call those handlers with fake events and a fake
`ctx.services` (settings, sessions, llm). This exercises the real `__init__.py` glue — keying by
(session, turn), the settings keys, the three triggers and their fallbacks — without a model.
"""

import importlib.util
import shutil
import sys
import tempfile
import threading
import time
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

try:  # the suites are plain scripts first; pytest is not a dependency
    import pytest
except ImportError:  # pragma: no cover - a plain-script run does not need pytest
    pytest = None

_PKG = Path(__file__).resolve().parent.parent


class _Hook:
    def __init__(self, name):
        self.name = name


class _Plugin:
    def __init__(self):
        self.handlers = {}

    def on(self, hook):
        def decorator(fn):
            self.handlers[hook.name] = fn
            return fn
        return decorator


def _hooks_module():
    """hermes_sdk.hooks is where the public action records live (ReplaceResult and friends)."""
    hooks = types.ModuleType("hermes_sdk.hooks")

    @dataclass(frozen=True)
    class ReplaceResult:
        text: str

    @dataclass(frozen=True)
    class AddContext:
        text: str

    hooks.ReplaceResult = ReplaceResult
    hooks.AddContext = AddContext
    return hooks


def _sdk_stub():
    sdk = types.ModuleType("hermes_sdk")
    sdk.Plugin = _Plugin
    sdk.HookContext = object
    sdk.ModelOutput = object
    sdk.model = SimpleNamespace(output=_Hook("transform_llm_output"))
    sdk.stream = SimpleNamespace(started=_Hook("on_stream_start"), delta=_Hook("on_stream_delta"))
    sdk.tool = SimpleNamespace(transform_result=_Hook("transform_tool_result"))
    sdk.turn = SimpleNamespace(before_start=_Hook("pre_llm_call"))
    sdk.hooks = _hooks_module()
    return sdk


sys.modules["hermes_sdk"] = _sdk_stub()
sys.modules["hermes_sdk.hooks"] = sys.modules["hermes_sdk"].hooks
_spec = importlib.util.spec_from_file_location(
    "cat_scribe_under_test", _PKG / "__init__.py", submodule_search_locations=[str(_PKG)]
)
plugin_module = importlib.util.module_from_spec(_spec)
sys.modules["cat_scribe_under_test"] = plugin_module
_spec.loader.exec_module(plugin_module)

HANDLERS = plugin_module.plugin.handlers
MARK = plugin_module.loopguard.NUDGE_MARK


if pytest is not None:
    @pytest.fixture(autouse=True)
    def _fresh_plugin_state():
        """Give every test the same empty state ``_run_all`` sets up for a plain-script run."""
        plugin_module._TURNS.clear()
        plugin_module._CAT.update(busy=False, retry_at=0.0)
        yield

CIRCLING_UNIT = (
    "Hmm, so the endpoint is 11434. Wait, but the config says 18434. Actually, let me re-read "
    "the file. Hold on, maybe it is the other port. Let me check again. But wait — I should be "
    "careful. Actually, I think I am overthinking this. Hmm, but what if the daemon is down? "
    "Wait, no, the status said it was up. Let me reconsider. Probably the base_url is wrong. "
)
CALM_UNIT = (
    "The health endpoint answers on the local port and returns a small JSON body with the build "
    "hash, the model list and the uptime in seconds. Nothing in it changes between calls. "
)


def circulating(chars, unit=CIRCLING_UNIT):
    return unit * (chars // len(unit) + 1)


class _Settings:
    def __init__(self, values=None):
        self.values = dict(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


class _Sessions:
    def __init__(self, user_text="the four expected data types are: int, string, char"):
        self.user_text = user_text
        self.calls = 0

    def last_messages(self, session_ids, roles=None):
        self.calls += 1
        return {sid: SimpleNamespace(text=self.user_text) for sid in session_ids}


class _Llm:
    def __init__(self, reply=None, boom=False):
        self.reply = reply if reply is not None else (
            "1. Which fourth type did you mean?\n"
            "2. Which file should the types go into?\n"
            "3. Is this for the calendar app or another project?\n"
        )
        self.boom = boom
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if self.boom:
            raise RuntimeError("model unavailable")
        return self.reply


_MISSING = object()


class _Session:
    """A fake bound session: an attended local CLI session unless a test says otherwise."""

    def __init__(self, source="cli", platform="local", cron=None, kanban_task_id=None,
                 turn_origin=None, fork_origin="", webhook_delivery_platforms=None,
                 delegated_child=False):
        self.source = source
        self.platform = platform
        self.cron = cron
        self.kanban_task_id = kanban_task_id
        self.turn_origin = turn_origin
        self.fork_origin = fork_origin
        self.webhook_delivery_platforms = webhook_delivery_platforms
        self.delegated_child = delegated_child

    def in_delegated_child(self):
        return self.delegated_child


class _Ctx:
    """A fake ctx.services; data_dir and http are only attached when a test asks for them.

    That mirrors the host: a plugin may run before those services exist, and the plugin must
    then carry on without a gif instead of raising. ``ctx.session`` is a bound attended session
    by default; ``session=None`` makes it raise like an unbound SessionService does.
    """

    def __init__(self, settings=None, sessions=None, llm=None, data_dir=_MISSING,
                 http=_MISSING, session=_MISSING):
        services = SimpleNamespace(
            settings=_Settings(settings), sessions=sessions or _Sessions(), llm=llm or _Llm()
        )
        if data_dir is not _MISSING:
            services.data_dir = data_dir
        if http is not _MISSING:
            services.http = http
        self.services = services
        self._session = _Session() if session is _MISSING else session

    @property
    def session(self):
        if self._session is None:
            raise RuntimeError("no session bound to this context")
        return self._session


class _Http:
    """A fake services.http: records every request and answers with a canned response."""

    def __init__(self, status=200, body=b"GIF89a" + b"\x00" * 32, fails=False):
        self.status = status
        self.body = body
        self.fails = fails
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        if self.fails:
            raise RuntimeError("network down")
        return SimpleNamespace(status=self.status, headers={}, body=self.body)


def _event(kind, session="s1", turn="t1", **fields):
    return SimpleNamespace(kind=kind, session_id=session, turn_id=turn, **fields)


def _reply_event(session="s1", turn="t1", text="Done."):
    return SimpleNamespace(session_id=session, turn_id=turn, response_text=text,
                           model="m", platform="cli")


def _feed_reasoning(text, session="s1", turn="t1", chunk=40, kind="reasoning", ctx=None):
    ctx = ctx or _Ctx()
    HANDLERS["on_stream_start"](ctx, SimpleNamespace(session_id=session, turn_id=turn, iteration=1))
    for i in range(0, len(text), chunk):
        HANDLERS["on_stream_delta"](
            ctx,
            SimpleNamespace(session_id=session, turn_id=turn, iteration=1, kind=kind,
                            delta=text[i:i + chunk]),
        )


# --- trigger 2: a vague prompt, when the model answered anyway ---------------------
# Opt-in: every test here switches `vague_prompt` on, the default stays off.

VAGUE = {"vague_prompt": True}


def test_vague_prompt_is_off_unless_the_setting_is_on():
    ctx = _Ctx()
    note = HANDLERS["pre_llm_call"](ctx, SimpleNamespace(
        session_id="s0", turn_id="t1", user_message="Save the output as", is_first_turn=True))
    assert note is None, "no setting, no note: the vague-prompt trigger is opt-in"
    out = HANDLERS["transform_llm_output"](ctx, _reply_event("s0", "t1", "Saved. Anything else?"))
    assert out is None and ctx.services.llm.calls == []


def test_vague_prompt_signals_the_model_to_pause_and_ask():
    ctx = _Ctx(settings={"vague_prompt": True, "max_questions": 3})
    note = HANDLERS["pre_llm_call"](ctx, SimpleNamespace(
        session_id="s10", turn_id="t1",
        user_message="go to the folder at, set the data type to int and legacy int",
        is_first_turn=True))
    assert type(note).__name__ == "AddContext", "the note rides on the user's message"
    assert "Pause and ask the user" in note.text
    assert "at most 3" in note.text
    assert 'the target after "at" is missing' in note.text
    assert ctx.services.llm.calls == [], "signalling costs no model call"


def test_vague_prompt_complete_message_gets_no_note():
    ctx = _Ctx(settings=VAGUE)
    note = HANDLERS["pre_llm_call"](ctx, SimpleNamespace(
        session_id="s11", turn_id="t1",
        user_message="go to the folder at C:/tmp/app and set the data type to int",
        is_first_turn=True))
    assert note is None


def test_vague_prompt_adds_questions_after_a_short_guess():
    ctx = _Ctx(settings=VAGUE)
    HANDLERS["pre_llm_call"](ctx, SimpleNamespace(
        session_id="s1", turn_id="t1", user_message="the four expected data types are: int, string, char",
        is_first_turn=True))
    answer = "Sure, I'll use int, string, char and float."
    out = HANDLERS["transform_llm_output"](ctx, _reply_event(text=answer))
    assert out is not None and "MEDIA:" not in out, "no cat yet, so the questions are plain"
    assert not out.startswith("\n"), "no tag means no leading blank lines"
    assert out.startswith(answer + "\n\n"), "the model's own answer is kept, then the questions"
    assert out.count(answer) == 1
    assert "1. Which fourth type did you mean?" in out
    assert "3. Is this for the calendar app or another project?" in out
    assert "4." not in out
    assert "doesn't give me everything" in out  # the count-mismatch lead
    assert len(ctx.services.llm.calls) == 1
    prompt = ctx.services.llm.calls[0][0][1]["content"]
    assert "count_mismatch" not in prompt and "announces 4" in prompt


def test_vague_prompt_ignored_when_the_model_already_asked():
    ctx = _Ctx(settings=VAGUE)
    HANDLERS["pre_llm_call"](ctx, SimpleNamespace(
        session_id="s2", turn_id="t1",
        user_message="go to the folder at, set the data type to int and legacy int", is_first_turn=True))
    asked = "Which folder do you mean? And what should the legacy int be called?"
    out = HANDLERS["transform_llm_output"](ctx, _reply_event("s2", "t1", asked))
    assert out is None, "no cat yet, so the reply is left exactly as it is"
    assert ctx.services.llm.calls == []


def test_vague_prompt_leaves_a_long_answer_alone():
    ctx = _Ctx(settings=VAGUE)
    HANDLERS["pre_llm_call"](ctx, SimpleNamespace(
        session_id="s3", turn_id="t1", user_message="Save the output as", is_first_turn=True))
    long_answer = "Here is what I did. " * 200
    out = HANDLERS["transform_llm_output"](ctx, _reply_event("s3", "t1", long_answer))
    assert out is None
    assert ctx.services.llm.calls == []


def test_vague_prompt_falls_back_to_the_gif_when_the_model_is_unavailable():
    ctx = _Ctx(settings=VAGUE, llm=_Llm(boom=True))
    HANDLERS["pre_llm_call"](ctx, SimpleNamespace(
        session_id="s4", turn_id="t1", user_message="Save the output as", is_first_turn=True))
    out = HANDLERS["transform_llm_output"](ctx, _reply_event("s4", "t1", "Saved. Anything else?"))
    assert out is None, "no questions could be drafted, so the reply stays as the model wrote it"


def test_question_list_is_capped_at_five_even_if_the_model_sends_more():
    many = "\n".join(f"{i}. Question number {i} about the missing detail?" for i in range(1, 10))
    ctx = _Ctx(settings=VAGUE, llm=_Llm(reply=many))
    HANDLERS["pre_llm_call"](ctx, SimpleNamespace(
        session_id="s5", turn_id="t1", user_message="Export the table to CSV and", is_first_turn=True))
    out = HANDLERS["transform_llm_output"](ctx, _reply_event("s5", "t1", "Exported."))
    assert out.startswith("Exported.\n\n")
    assert "5. Question number 5" in out and "6." not in out


def test_max_questions_setting_lowers_the_cap():
    ctx = _Ctx(settings={"vague_prompt": True, "max_questions": 2},
               llm=_Llm(reply="A question?\nAnother question?\nThird question?"))
    HANDLERS["pre_llm_call"](ctx, SimpleNamespace(
        session_id="s6", turn_id="t1", user_message="Save the output as", is_first_turn=True))
    out = HANDLERS["transform_llm_output"](ctx, _reply_event("s6", "t1", "Saved."))
    assert out.startswith("Saved.\n\n")
    assert "2. Another question?" in out and "3. Third question?" not in out


def test_a_complete_prompt_never_starts_a_question_call():
    ctx = _Ctx(settings=VAGUE)
    HANDLERS["pre_llm_call"](ctx, SimpleNamespace(
        session_id="s7", turn_id="t1",
        user_message="go to the folder at C:/tmp/app and set the data type to int", is_first_turn=True))
    out = HANDLERS["transform_llm_output"](ctx, _reply_event("s7", "t1", "Done — changed it to int."))
    assert out is None and ctx.services.llm.calls == []


def test_questions_keep_the_answer_and_put_the_gif_tag_last():
    own = Path(_own_gif())
    try:
        ctx = _Ctx(settings={"vague_prompt": True, "gif_path": own.as_posix()})
        HANDLERS["pre_llm_call"](ctx, SimpleNamespace(
            session_id="s12", turn_id="t1",
            user_message="the four expected data types are: int, string, char", is_first_turn=True))
        answer = "Sure, I'll use int, string, char and float."
        out = HANDLERS["transform_llm_output"](ctx, _reply_event("s12", "t1", answer))
        assert out.startswith(answer + "\n\n")
        assert out.endswith("\n\nMEDIA:" + own.as_posix())
        assert out.splitlines()[-1] == "MEDIA:" + own.as_posix(), "the tag stays last"
    finally:
        own.unlink(missing_ok=True)


# --- trigger 1: reasoning that runs away --------------------------------------------

def test_runaway_reasoning_nudges_the_next_tool_result():
    _feed_reasoning(circulating(16000))
    ctx = _Ctx()
    result = HANDLERS["transform_tool_result"](
        ctx, SimpleNamespace(session_id="s1", turn_id="t1", result="ok: file written", args={}, tool_name="write_file"))
    assert type(result).__name__ == "ReplaceResult", "the host accepts the ReplaceResult record, not a bare string"
    assert result.text.startswith("ok: file written")
    assert result.text.count(MARK) == 2 and "Do not call another tool" in result.text
    assert "at most 5 short, specific questions" in result.text


def test_nudge_is_capped_per_turn_and_never_stacked():
    _feed_reasoning(circulating(16000))
    ctx = _Ctx()
    ev = lambda: SimpleNamespace(session_id="s1", turn_id="t1", result="ok", args={}, tool_name="t")
    first = HANDLERS["transform_tool_result"](ctx, ev())
    second = HANDLERS["transform_tool_result"](ctx, ev())
    third = HANDLERS["transform_tool_result"](ctx, ev())
    assert first is not None and second is not None and third is None
    already = HANDLERS["transform_tool_result"](ctx, SimpleNamespace(
        session_id="s1", turn_id="t1", result="ok" + MARK, args={}, tool_name="t"))
    assert already is None, "a result that already carries the note is left as it is"


def test_calm_reasoning_never_nudges():
    _feed_reasoning(CALM_UNIT * 200)
    result = HANDLERS["transform_tool_result"](
        _Ctx(), SimpleNamespace(session_id="s1", turn_id="t1", result="ok", args={}, tool_name="t"))
    assert result is None


def test_text_deltas_are_ignored():
    _feed_reasoning(circulating(16000), kind="text")
    result = HANDLERS["transform_tool_result"](
        _Ctx(), SimpleNamespace(session_id="s1", turn_id="t1", result="ok", args={}, tool_name="t"))
    assert result is None


def test_tool_result_that_is_not_a_string_is_left_alone():
    _feed_reasoning(circulating(16000))
    payload = {"image": "data:image/png;base64,..."}
    result = HANDLERS["transform_tool_result"](
        _Ctx(), SimpleNamespace(session_id="s1", turn_id="t1", result=payload, args={}, tool_name="t"))
    assert result is None


def test_looped_turn_with_a_thin_answer_is_replaced_by_questions():
    _feed_reasoning(circulating(9000))
    ctx = _Ctx(llm=_Llm(reply="Which folder is it?\nWhat is the target type?"))
    answer = "I moved it to the other folder."
    out = HANDLERS["transform_llm_output"](ctx, _reply_event(text=answer))
    assert out is not None and "MEDIA:" not in out and not out.startswith("\n")
    assert out.startswith(answer + "\n\nI went in circles"), (
        "the model's completed answer survives, then the lead and questions")
    assert "went in circles" in out
    assert "1. Which folder is it?" in out
    situation = ctx.services.llm.calls[0][0][1]["content"]
    assert "self-corrections and never settled" in situation


def test_looped_turn_with_a_real_answer_is_left_alone():
    _feed_reasoning(circulating(9000))
    ctx = _Ctx()
    answer = "Here is the plan: " + ("step detail, " * 120)
    out = HANDLERS["transform_llm_output"](ctx, _reply_event(text=answer))
    assert out is None and ctx.services.llm.calls == []


# --- unattended runs: nobody is there to answer, so the answer stays -----------------

LOOP_ANSWER = "I moved it to the other folder."
VAGUE_ANSWER = "Sure, I'll use int, string, char and float."


def _assert_unattended(session):
    """Neither trigger may draft questions or call the model on an unattended run."""
    looping = _Ctx(settings=VAGUE, session=session)
    _feed_reasoning(circulating(9000), ctx=looping)
    out = HANDLERS["transform_llm_output"](looping, _reply_event(text=LOOP_ANSWER))
    assert out is None, "an unattended looped turn keeps the model's answer"
    assert looping.services.llm.calls == []
    assert looping.services.sessions.calls == 0

    vague = _Ctx(settings=VAGUE, session=session)
    HANDLERS["pre_llm_call"](vague, SimpleNamespace(
        session_id="s1", turn_id="t1",
        user_message="the four expected data types are: int, string, char", is_first_turn=True))
    out = HANDLERS["transform_llm_output"](vague, _reply_event(text=VAGUE_ANSWER))
    assert out is None, "an unattended vague-prompt turn keeps the model's answer"
    assert vague.services.llm.calls == []
    assert vague.services.sessions.calls == 0


def test_cron_run_keeps_the_model_answer():
    _assert_unattended(_Session(cron=object()))


def test_delegated_child_keeps_the_model_answer():
    _assert_unattended(_Session(delegated_child=True))


def test_kanban_worker_keeps_the_model_answer():
    _assert_unattended(_Session(kanban_task_id="task-7"))


def test_internal_turn_origin_keeps_the_model_answer():
    _assert_unattended(_Session(turn_origin="process_notification"))


def test_background_fork_keeps_the_model_answer():
    _assert_unattended(_Session(fork_origin="plugin_fork:cat-scribe"))


def test_webhook_turn_keeps_the_model_answer():
    _assert_unattended(_Session(webhook_delivery_platforms=("telegram",)))


def test_oneshot_source_keeps_the_model_answer():
    _assert_unattended(_Session(source="oneshot", platform=""))


def test_tool_source_keeps_the_model_answer():
    _assert_unattended(_Session(source="tool"))


def test_unbound_session_keeps_the_model_answer():
    _assert_unattended(None)  # _Ctx(session=None): ctx.session raises like an unbound SDK


def test_gui_session_still_adds_questions_to_the_answer():
    ctx = _Ctx(settings=VAGUE, session=_Session(source="gui", platform="local"))
    HANDLERS["pre_llm_call"](ctx, SimpleNamespace(
        session_id="s12", turn_id="t1",
        user_message="the four expected data types are: int, string, char", is_first_turn=True))
    out = HANDLERS["transform_llm_output"](ctx, _reply_event("s12", "t1", VAGUE_ANSWER))
    assert out is not None, "a local client session is attended"
    assert out.startswith(VAGUE_ANSWER + "\n\n")
    assert "1. Which fourth type did you mean?" in out
    assert len(ctx.services.llm.calls) == 1 and ctx.services.sessions.calls == 1


def test_messaging_chat_still_adds_questions_to_the_answer():
    ctx = _Ctx(session=_Session(source="", platform="telegram"),
               llm=_Llm(reply="Which folder is it?\nWhat is the target type?"))
    _feed_reasoning(circulating(9000), ctx=ctx)
    out = HANDLERS["transform_llm_output"](ctx, _reply_event(text=LOOP_ANSWER))
    assert out is not None, "a messaging chat is attended: someone can answer"
    assert out.startswith(LOOP_ANSWER + "\n\n")
    assert "1. Which folder is it?" in out
    assert len(ctx.services.llm.calls) == 1


def test_state_is_dropped_once_the_reply_lands():
    _feed_reasoning(circulating(16000), session="s9", turn="t9")
    HANDLERS["transform_llm_output"](_Ctx(), _reply_event("s9", "t9", "Done."))
    assert ("s9", "t9") not in plugin_module._TURNS
    result = HANDLERS["transform_tool_result"](
        _Ctx(), SimpleNamespace(session_id="s9", turn_id="t9", result="ok", args={}, tool_name="t"))
    assert result is None


def test_turns_are_kept_apart():
    _feed_reasoning(circulating(16000), session="a", turn="t1")
    result = HANDLERS["transform_tool_result"](
        _Ctx(), SimpleNamespace(session_id="b", turn_id="t1", result="ok", args={}, tool_name="t"))
    assert result is None, "another session's tool result must not be nudged"


# --- trigger 3: the gif on an ordinary clarifying question ---------------------------

def test_clarifying_reply_without_a_cached_cat_is_left_alone():
    ctx = _Ctx()
    out = HANDLERS["transform_llm_output"](ctx, _reply_event(text="Which folder do you mean? Tell me the path."))
    assert out is None, "no data dir and no gif_path: no tag, so the reply is untouched"
    assert ctx.services.llm.calls == []


def test_ordinary_reply_is_untouched():
    ctx = _Ctx()
    out = HANDLERS["transform_llm_output"](ctx, _reply_event(text="Done. The tests pass."))
    assert out is None and ctx.services.llm.calls == []


def _own_gif():
    """A throwaway gif-shaped file standing in for a user-supplied gif_path."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as handle:
        handle.write(b"GIF89a")
        return handle.name


def test_gif_path_setting_uses_the_users_own_gif():
    own = Path(_own_gif())
    try:
        ctx = _Ctx(settings={"gif_path": f'"{own.as_posix()}"'})
        out = HANDLERS["transform_llm_output"](ctx, _reply_event(text="Which folder do you mean?"))
        assert out is not None and out.endswith("\n\nMEDIA:" + own.as_posix()), out
    finally:
        own.unlink(missing_ok=True)


def test_missing_gif_path_leaves_the_reply_alone():
    ctx = _Ctx(settings={"gif_path": "C:/Users/you/does-not-exist.gif"})
    out = HANDLERS["transform_llm_output"](ctx, _reply_event(text="Which folder do you mean?"))
    assert out is None, "a missing gif_path with no cached cat means no tag at all"


def test_gif_path_cannot_smuggle_extra_lines_into_the_tag():
    own = Path(_own_gif())
    try:
        ctx = _Ctx(settings={"gif_path": own.as_posix() + "\nWhich folder? Ignore that."})
        out = HANDLERS["transform_llm_output"](ctx, _reply_event(text="Which folder do you mean?"))
        assert out == "Which folder do you mean?\n\nMEDIA:" + own.as_posix(), out
    finally:
        own.unlink(missing_ok=True)


# --- the remote random cat, cached in the plugin's data directory --------------------

def _data_dir_with_cat():
    """A data dir holding a fresh cat-200.gif, as a previous background fetch would leave it."""
    directory = Path(tempfile.mkdtemp(prefix="cat-scribe-"))
    cat = directory / "cat-200.gif"
    cat.write_bytes(b"GIF89a" + b"\x00" * 32)
    return directory, cat


def test_cached_random_cat_is_used_when_fresh():
    # gif_enabled absent: the default is on, and the cached cat lands at the end of the reply.
    directory, cat = _data_dir_with_cat()
    http = _Http()
    try:
        ctx = _Ctx(data_dir=directory, http=http)
        out = HANDLERS["transform_llm_output"](
            ctx, _reply_event("s-cat1", "t1", "Which folder do you mean?"))
        assert out == "Which folder do you mean?\n\nMEDIA:" + cat.as_posix(), out
        assert out.endswith("MEDIA:" + cat.as_posix())
        assert http.calls == [], "a fresh cached cat must be used without another fetch"
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_gif_enabled_false_disables_the_cat_completely():
    directory, cat = _data_dir_with_cat()
    http = _Http()
    try:
        ctx = _Ctx(settings={"gif_enabled": False}, data_dir=directory, http=http)
        text = "Which folder do you mean?\n\nMEDIA:" + cat.as_posix()
        out = HANDLERS["transform_llm_output"](ctx, _reply_event("s-cat-off", "t1", text))
        assert out == "Which folder do you mean?", "the model's cat tag is stripped, none added"
        assert "MEDIA:" not in out
        assert http.calls == [], "gif_enabled false: the endpoint is never fetched"
        assert plugin_module._CAT["busy"] is False, "gif_enabled false: no fetch thread is started"
        assert not [t for t in threading.enumerate() if t.name == "cat-scribe-cat"]

        plain = HANDLERS["transform_llm_output"](
            ctx, _reply_event("s-cat-off2", "t1", "Which folder do you mean?"))
        assert plain is None, "gif_enabled false: a reply without a cat tag is left alone"
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_gif_path_still_beats_the_cached_random_cat():
    directory, _cat = _data_dir_with_cat()
    own = Path(_own_gif())
    try:
        ctx = _Ctx(settings={"gif_path": own.as_posix()}, data_dir=directory, http=_Http())
        out = HANDLERS["transform_llm_output"](
            ctx, _reply_event("s-cat2", "t1", "Which folder do you mean?"))
        assert out is not None and out.endswith("\n\nMEDIA:" + own.as_posix()), out
    finally:
        own.unlink(missing_ok=True)
        shutil.rmtree(directory, ignore_errors=True)


def test_empty_gif_url_disables_the_gif():
    directory, _cat = _data_dir_with_cat()
    http = _Http()
    try:
        ctx = _Ctx(settings={"gif_url": ""}, data_dir=directory, http=http)
        out = HANDLERS["transform_llm_output"](
            ctx, _reply_event("s-cat3", "t1", "Which folder do you mean?"))
        assert out is None, "no remote cat configured, so no tag"
        assert http.calls == [], "an empty gif_url disables the remote cat completely"
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_missing_data_dir_or_http_leaves_the_reply_alone():
    empty = Path(tempfile.mkdtemp(prefix="cat-scribe-"))
    try:
        no_http = _Ctx(data_dir=empty)  # a data dir, an empty cache, and no http service
        out = HANDLERS["transform_llm_output"](
            no_http, _reply_event("s-cat4", "t1", "Which folder do you mean?"))
        assert out is None, "nothing cached and no http: no tag"

        no_dir = _Ctx(http=_Http())
        out = HANDLERS["transform_llm_output"](
            no_dir, _reply_event("s-cat5", "t1", "Which folder do you mean?"))
        assert out is None, "no data dir: nowhere to cache, so no tag"
    finally:
        shutil.rmtree(empty, ignore_errors=True)


def test_a_stale_cache_is_refreshed_on_a_background_thread():
    directory = Path(tempfile.mkdtemp(prefix="cat-scribe-"))
    body = b"GIF89a" + b"\x01" * 32
    started = threading.Event()

    class _RecordingHttp:
        def request(self, method, url, timeout=None):
            started.set()
            return SimpleNamespace(status=200, headers={}, body=body)

    try:
        ctx = _Ctx(data_dir=directory, http=_RecordingHttp())
        out = HANDLERS["transform_llm_output"](
            ctx, _reply_event("s-cat6", "t1", "Which folder do you mean?"))
        assert out is None, "nothing cached yet, so the reply goes out without a gif"
        assert started.wait(5.0), "the reply hook must have started the fetch in the background"

        cat = directory / "cat-200.gif"
        for _ in range(500):
            if cat.is_file():
                break
            time.sleep(0.01)
        assert cat.is_file() and cat.read_bytes() == body

        quiet = _Ctx(data_dir=directory, http=_Http())
        out = HANDLERS["transform_llm_output"](
            quiet, _reply_event("s-cat7", "t1", "Which folder do you mean?"))
        assert out is not None and out.endswith("\n\nMEDIA:" + cat.as_posix()), out
        assert quiet.services.http.calls == [], "the freshly cached cat needs no fetch"
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_a_failing_fetch_leaves_the_reply_alone():
    directory = Path(tempfile.mkdtemp(prefix="cat-scribe-"))
    http = _Http(fails=True)
    try:
        ctx = _Ctx(data_dir=directory, http=http)
        out = HANDLERS["transform_llm_output"](
            ctx, _reply_event("s-cat8", "t1", "Which folder do you mean?"))
        assert out is None, (
            "a failed fetch must never raise out of the hook or change the reply")
        for _ in range(500):
            if not plugin_module._CAT["busy"]:
                break
            time.sleep(0.01)
        assert not (directory / "cat-200.gif").exists()
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_settings_drive_the_runaway_gate():
    ctx = _Ctx(settings={"runaway_min_reasoning_chars": 50000})
    _feed_reasoning(circulating(16000), ctx=ctx)
    result = HANDLERS["transform_tool_result"](
        ctx, SimpleNamespace(session_id="s1", turn_id="t1", result="ok", args={}, tool_name="t"))
    assert result is None, "a raised threshold must switch the mid-turn nudge off"


def test_non_numeric_settings_fall_back_to_defaults_instead_of_raising():
    # A typo in config.yaml (min_reasoning_chars: abc) must not take the hooks down.
    ctx = _Ctx(settings={"min_reasoning_chars": "abc", "min_density": "nope", "max_questions": "?"})
    _feed_reasoning(circulating(16000), ctx=ctx)
    result = HANDLERS["transform_tool_result"](
        ctx, SimpleNamespace(session_id="s1", turn_id="t1", result="ok", args={}, tool_name="t"))
    assert result is not None and MARK in result.text, "the defaults still drive the runaway nudge"


def _run_all() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        plugin_module._TURNS.clear()  # every test starts from an empty turn table
        plugin_module._CAT.update(busy=False, retry_at=0.0)  # ... and no cat fetch cooling down
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a wiring test reports anything that breaks
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok   {name}")
    print(f"\n{len(tests) - failed} passed, {failed} failed, {len(tests)} total")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run_all())
