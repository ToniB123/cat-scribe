"""Tests for loopguard.py. Run directly: python tests/test_loopguard.py

Pure logic, no Hermes imports and no pytest (see test_clarifying_gif.py for why).
The circling fixture is synthetic but the thresholds it is judged against come from the
profile's own transcripts: ornith-1.5:9b loops ran 8k-22k chars at 1.5-6.3 self-corrections
per 1000 chars, while long-but-productive cloud thinking stayed under 1.1.
"""

import importlib.util
import random
import sys as _sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("cat_scribe_loopguard", _PKG / "loopguard.py")
loopguard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(loopguard)

# One "lap" around the same question: the shape the real looping sessions kept repeating.
LAP = (
    "Hmm, so the endpoint is 11434. Wait, but the config says 18434. Actually, let me re-read "
    "the file before I assume anything. Hold on, maybe it's the other port and the daemon is "
    "listening elsewhere. Let me check again. But wait — I should be careful here. Actually, "
    "I think I'm overthinking the architecture. Hmm, but what if the service never started? "
    "Wait, no, the status line said it was up. Let me reconsider. Probably the base_url is the "
    "thing that is wrong. "
)
FILLER = (
    "The health endpoint answers on the local port and returns a small JSON body with the "
    "build hash, the model list and the uptime in seconds. Nothing in it changes between calls. "
)


def circling(chars=9000, laps=1, fillers=0) -> str:
    """A long reasoning block that keeps correcting itself: `laps` circling units per `fillers` calm ones."""
    out = []
    while sum(len(p) for p in out) < chars:
        out.append(LAP * laps)
        out.append(FILLER * fillers if fillers else "")
    return "".join(out)


def block(text: str, chunk: int = 0) -> loopguard.BlockStats:
    stats = loopguard.BlockStats()
    if chunk <= 0:
        stats.add(text)
        return stats
    for i in range(0, len(text), chunk):
        stats.add(text[i:i + chunk])
    return stats


# --- the verdict ---------------------------------------------------------------

def test_long_dense_circling_block_is_judged_looping():
    verdict = loopguard.judge(block(circling()))
    assert verdict.looping, verdict
    assert verdict.chars >= loopguard.LOOP_LIMITS["min_chars"]
    assert verdict.restarts >= loopguard.LOOP_LIMITS["min_restarts"]
    assert verdict.density >= loopguard.LOOP_LIMITS["min_density"]


def test_realistic_density_block_still_loops():
    # 1 lap of circling per 26 calm paragraphs ~ 2.2 self-corrections per 1000 chars, in the
    # 1.5-3.1 band measured on the ornith-1.5:9b blocks that never terminated.
    text = circling(chars=9000, laps=1, fillers=26)
    verdict = loopguard.judge(block(text))
    assert 1.6 <= verdict.density <= 3.0, verdict
    assert verdict.looping, verdict


def test_long_but_calm_reasoning_does_not_loop():
    verdict = loopguard.judge(block(FILLER * 80))
    assert verdict.chars >= loopguard.LOOP_LIMITS["min_chars"]
    assert verdict.restarts == 0
    assert not verdict.looping


def test_short_frantic_block_does_not_loop():
    text = "Wait, no. Actually, hmm. Hold on, probably not. But wait, let me reconsider."
    verdict = loopguard.judge(block(text))
    assert verdict.density >= loopguard.LOOP_LIMITS["min_density"]
    assert not verdict.looping, "density without length is just a nervous reply"


def test_dense_but_short_of_restarts_block_does_not_loop():
    # Long and dense, but only a couple of self-corrections spread thin: not circling.
    text = FILLER * 45 + LAP + FILLER * 45
    stats = block(text)
    assert stats.chars >= loopguard.LOOP_LIMITS["min_chars"]
    assert stats.restarts < loopguard.LOOP_LIMITS["min_restarts"]
    assert not loopguard.judge(stats).looping


def test_thresholds_are_overridable():
    stats = block(circling(chars=6000))
    assert not loopguard.judge(stats).looping
    assert loopguard.judge(stats, min_chars=4000, min_restarts=8, min_density=1.2).looping


# --- the two gates, against numbers recorded in the profile's transcripts --------

def test_runaway_gate_excludes_the_densest_productive_cloud_block():
    # deepseek-v4.1-flash:1214, 11,860 chars / 37 restarts / 3.12 per 1000, answered with 2,906 chars.
    assert loopguard.passes(11860, 37, 3.12, loopguard.LOOP_LIMITS)
    assert not loopguard.passes(11860, 37, 3.12, loopguard.RUNAWAY_LIMITS)


def test_runaway_gate_catches_the_stuck_local_blocks():
    for chars, restarts, density in [(22552, 70, 3.1), (20696, 44, 2.13)]:
        assert loopguard.passes(chars, restarts, density, loopguard.RUNAWAY_LIMITS)


def test_thin_answer_rule_separates_stuck_from_productive_turns():
    stuck = loopguard.Verdict(True, 20696, 44, 2.13)
    assert loopguard.is_thin_answer(stuck, 1255)
    assert loopguard.is_thin_answer(stuck, 0)
    for chars, reply in [(10239, 1684), (9783, 2481), (9229, 2892), (8328, 2906)]:
        assert not loopguard.is_thin_answer(loopguard.Verdict(True, chars, 20, 2.0), reply)


def test_thin_answer_keeps_the_answer_when_the_reply_is_close_to_the_reasoning():
    verdict = loopguard.Verdict(True, 8000, 16, 1.9)
    assert loopguard.is_thin_answer(verdict, 800)  # exactly 10x: still thin
    assert not loopguard.is_thin_answer(verdict, 801)


# --- streaming: counters must not drift -----------------------------------------

def test_chunked_stream_matches_one_shot():
    text = circling(chars=11000)
    whole, streamed = block(text), block(text, chunk=7)
    assert (streamed.chars, streamed.restarts) == (whole.chars, whole.restarts)


def test_random_chunking_matches_one_shot():
    text = circling(chars=9000) + FILLER * 5
    whole = block(text)
    rng = random.Random(7)
    stats = loopguard.BlockStats()
    i = 0
    while i < len(text):
        n = rng.randint(1, 40)
        stats.add(text[i:i + n])
        i += n
    assert (stats.chars, stats.restarts) == (whole.chars, whole.restarts)


def test_marker_split_across_two_deltas_counts_once():
    stats = loopguard.BlockStats()
    stats.add("so the port is 11434. Hm")
    stats.add("m, wait no, it is 18434. But wa")
    stats.add("it, that cannot be right, actu")
    stats.add("ally let me recheck.")
    assert stats.restarts == 4, stats.restarts  # hmm, wait, but wait, actually


def test_marker_fully_inside_carried_tail_is_not_counted_twice():
    stats = block("wait, " * 40, chunk=1)
    assert stats.restarts == 40, stats.restarts
    assert block("wait, " * 40).restarts == 40


def test_non_reasoning_deltas_add_nothing():
    stats = loopguard.BlockStats()
    stats.add("")
    assert (stats.chars, stats.restarts, stats.density) == (0, 0, 0.0)


# --- the nudge ------------------------------------------------------------------

def test_nudge_carries_marker_numbers_and_question_cap():
    verdict = loopguard.Verdict(True, 12345, 42, 3.4)
    text = loopguard.nudge_text(verdict)
    assert text.count(loopguard.NUDGE_MARK) == 2
    assert "12,345" in text and "42" in text
    assert "at most 5 short, specific questions" in text
    assert "Do not call another tool" in text


def test_nudge_respects_a_lower_question_cap():
    text = loopguard.nudge_text(loopguard.Verdict(True, 9000, 20, 2.2), max_questions=3)
    assert "at most 3 short, specific questions" in text


# --- parsing questions out of a model reply -------------------------------------

def test_parse_questions_strips_numbering_preamble_and_non_questions():
    reply = (
        "Sure! Here are the questions:\n\n"
        "1. Which folder do you mean by \"it\"?\n"
        "2) Should the backup stay in the same directory?\n"
        "- Do you want the old file renamed or copied?\n"
        "Note: I will assume UTC unless you say otherwise.\n"
        "Q3: Which of the two configs is the live one?\n"
    )
    questions = loopguard.parse_questions(reply)
    assert questions == [
        "Which folder do you mean by \"it\"?",
        "Should the backup stay in the same directory?",
        "Do you want the old file renamed or copied?",
        "Which of the two configs is the live one?",
    ], questions


def test_parse_questions_strips_media_tags_markdown_images_html_and_urls():
    reply = (
        "MEDIA:C:/Users/you/secret.png which one did you mean?\n"
        "![shot](C:/Users/you/state.db) what should I do with this?\n"
        "<img src=x onerror=alert(1)> which file is it?\n"
        "Check https://example.com/leak?token=abc — which token do you mean?\n"
    )
    questions = loopguard.parse_questions(reply)
    for q in questions:
        assert "MEDIA:" not in q and "![" not in q and "<" not in q and "http" not in q, q
    assert questions == [
        "which one did you mean?",
        "what should I do with this?",
        "which file is it?",
        "Check \u2014 which token do you mean?",
    ], questions


def test_parse_questions_caps_the_length_of_each_question():
    reply = "Which of " + ("x" * 500) + " do you mean?"
    (q,) = loopguard.parse_questions(reply)
    assert len(q) <= loopguard.MAX_QUESTION_CHARS + 1 and q.endswith("?"), len(q)


def test_parse_questions_caps_at_five_by_default():
    reply = "\n".join(f"{i}. Question number {i} about the target layout?" for i in range(1, 12))
    assert len(loopguard.parse_questions(reply)) == loopguard.MAX_QUESTIONS == 5


def test_parse_questions_caps_at_the_limit_asked_for():
    reply = "\n".join(f"Which target should I write to, option {i}?" for i in range(1, 8))
    assert len(loopguard.parse_questions(reply, limit=2)) == 2


def test_parse_questions_dedupes_repeats():
    reply = "Which folder do you mean?\nWhich folder do you mean?\nWhat should it be called?"
    assert loopguard.parse_questions(reply) == ["Which folder do you mean?", "What should it be called?"]


def test_parse_questions_trims_after_the_question_mark():
    reply = "Which port is the daemon on? (I will not assume 11434.)"
    assert loopguard.parse_questions(reply) == ["Which port is the daemon on?"]


def test_parse_questions_on_empty_or_junk_reply_is_empty():
    assert loopguard.parse_questions("") == []
    assert loopguard.parse_questions("No questions, I have everything I need.") == []


def test_looks_like_questions():
    assert loopguard.looks_like_questions("Which folder do you mean?\n\nWhere should it go?")
    assert loopguard.looks_like_questions("Which folder do you mean?")
    assert not loopguard.looks_like_questions("Done — the file is moved and tests pass.")
    assert not loopguard.looks_like_questions("Is that ok? " + "x" * 4000)


# --- the reply carrying the answer and the questions ---------------------------

def test_render_reply_numbers_questions_and_puts_the_gif_tag_last():
    verdict = loopguard.Verdict(True, 22552, 70, 3.1)
    tag = "MEDIA:C:/some/where/cat-200.gif"
    lead = loopguard.loop_lead(verdict)
    reply = loopguard.render_reply(
        ["Which folder do you mean?", "Where should it go?"], lead, tag
    )
    lines = reply.splitlines()
    assert lines[-1] == tag and lines[-2] == "", "the gif sits at the end, alone on its line"
    assert reply.endswith(tag)
    assert "22,552" in reply and "70" in reply
    assert "1. Which folder do you mean?" in reply
    assert "2. Where should it go?" in reply
    assert reply == lead + "\n\n1. Which folder do you mean?\n2. Where should it go?\n\n" + tag


def test_render_reply_without_a_tag_is_unchanged_and_has_no_trailing_blank_line():
    reply = loopguard.render_reply(["a?", "b?"], "Lead:", "")
    assert reply == "Lead:\n\n1. a?\n2. b?"
    assert not reply.startswith("\n")
    assert not reply.endswith("\n")
    assert reply == loopguard.render_reply(["a?", "b?"], "Lead:", "")


def test_render_reply_keeps_the_models_answer_before_the_questions():
    verdict = loopguard.Verdict(True, 22552, 70, 3.1)
    lead = loopguard.loop_lead(verdict)
    tag = "MEDIA:C:/some/where/cat-200.gif"
    reply = loopguard.render_reply(
        ["Which folder do you mean?", "Where should it go?"], lead, tag, answer="Done."
    )
    assert reply == (
        "Done.\n\n" + lead + "\n\n1. Which folder do you mean?\n"
        "2. Where should it go?\n\n" + tag
    )
    assert reply.startswith("Done.\n\n")
    assert reply.endswith(tag)


def test_render_reply_strips_the_answer_before_placing_it():
    stripped = loopguard.render_reply(["a?"], "Lead:", "TAG", answer="  Done.  ")
    assert stripped == loopguard.render_reply(["a?"], "Lead:", "TAG", answer="Done.")
    assert stripped == "Done.\n\nLead:\n\n1. a?\n\nTAG"


def test_render_reply_without_an_answer_is_byte_identical_to_before():
    lead = loopguard.loop_lead(loopguard.Verdict(True, 9000, 20, 2.2))
    assert loopguard.render_reply(["a?", "b?"], lead, "", answer="") == (
        lead + "\n\n1. a?\n2. b?"
    )
    assert loopguard.render_reply(["a?", "b?"], lead, "TAG", answer="") == (
        lead + "\n\n1. a?\n2. b?\n\nTAG"
    )


def test_render_reply_answer_without_a_tag_ends_with_the_numbered_list():
    reply = loopguard.render_reply(["a?", "b?"], "Lead:", "", answer="Done.")
    assert reply == "Done.\n\nLead:\n\n1. a?\n2. b?"
    assert reply.endswith("2. b?")


def test_question_prompt_carries_request_draft_and_numbers():
    verdict = loopguard.Verdict(True, 9000, 20, 2.2)
    prompt = loopguard.question_prompt(
        "Move it to the other folder", "I moved it. Done.", loopguard.loop_situation(verdict), 4
    )
    assert "Move it to the other folder" in prompt
    assert "I moved it. Done." in prompt
    assert "9,000" in prompt and "20" in prompt and "at most 4 questions" in prompt


def test_question_prompt_survives_an_empty_draft():
    prompt = loopguard.question_prompt(
        "Do the thing", "", loopguard.loop_situation(loopguard.Verdict(True, 9000, 20, 2.2))
    )
    assert "(no draft)" in prompt


def test_question_system_prompt_states_the_limit():
    text = loopguard.QUESTION_SYSTEM.format(limit=5)
    assert "at most 5 lines" in text and "question" in text


def _run_all() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {name}: {exc}")
        else:
            print(f"ok   {name}")
    print(f"\n{len(tests) - failed} passed, {failed} failed, {len(tests)} total")
    return 1 if failed else 0


if __name__ == "__main__":
    _sys.exit(_run_all())
