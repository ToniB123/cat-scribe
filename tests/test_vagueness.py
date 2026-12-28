"""Tests for vagueness.py. Run directly: python tests/test_vagueness.py

The VAGUE_* fixtures are the kinds of ask the user named: a target with no path, and a stated
count the list does not reach. The NOT_VAGUE_* fixtures are the same shapes once the detail is
present — a false positive here would replace a perfectly answerable reply with questions.
"""

import importlib.util
import sys as _sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("cat_scribe_vagueness", _PKG / "vagueness.py")
vagueness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vagueness)

VAGUE_DANGLING = "go to the folder at, set the data type to int and legacy int"
VAGUE_COUNT = "the four expected data types are: int, string, char"
VAGUE_COUNT_TAIL = "the four expected data types are: int, string, char and"

NOT_VAGUE = [
    "go to the folder at C:/Users/you/Desktop and set the data type to int and legacy int",
    "The four expected data types are: int, string, char, bool",
    "Move the report to C:/Users/you/Desktop.",
    "Rename foo.txt to bar.txt and run the tests.",
    "Fix the failing test in tests/test_x.py and rerun it.",
    "Summarize the report I saved under C:/tmp/report.pdf.",
    "Update the calendar app's data types to int, string and float.",
    "three things are broken, please fix them",
    "two files are missing, check the logs",
    "Can you check whether the four data types are: int, string, char, float?",
    "In, out, and sideways — summarize the three approaches: alpha, beta, gamma",
]


def signals(prompt, first_turn=False):
    return [gap.signal for gap in vagueness.find_gaps(prompt, first_turn=first_turn)]


# --- the asks the user named -----------------------------------------------------

def test_dangling_target_is_flagged():
    assert "dangling_target" in signals(VAGUE_DANGLING)


def test_count_mismatch_is_flagged():
    assert "count_mismatch" in signals(VAGUE_COUNT)


def test_count_mismatch_with_a_trailing_and_is_flagged():
    assert "count_mismatch" in signals(VAGUE_COUNT_TAIL)


def test_count_gap_names_both_numbers():
    gap = next(g for g in vagueness.find_gaps(VAGUE_COUNT) if g.signal == "count_mismatch")
    assert "4" in gap.detail and "3" in gap.detail, gap.detail
    assert "int, string, char" in gap.detail


def test_dangling_gap_names_the_preposition():
    gap = next(g for g in vagueness.find_gaps(VAGUE_DANGLING) if g.signal == "dangling_target")
    assert '"at"' in gap.detail, gap.detail


# --- the same shapes once the detail is there ------------------------------------

def test_nothing_flagged_when_the_ask_is_complete():
    for prompt in NOT_VAGUE:
        assert vagueness.find_gaps(prompt) == [], (prompt, vagueness.find_gaps(prompt))


def test_full_list_of_the_stated_length_is_fine():
    assert vagueness.find_gaps("The four expected data types are: int, string, char, bool") == []


def test_a_count_without_a_colon_list_is_not_a_mismatch():
    assert vagueness.find_gaps("three things are broken, please fix them") == []


# --- the other signals ------------------------------------------------------------

def test_empty_value_is_flagged():
    assert "empty_value" in signals("Save the output as")
    assert "empty_value" in signals("set the data type to, then run it")


def test_placeholder_is_flagged():
    assert "placeholder" in signals("Write the results into <path> and commit")
    assert "placeholder" in signals("Update the [insert file] with the new table")
    assert "placeholder" in signals("Set the limit to TBD for now")


def test_open_end_is_flagged():
    assert "open_end" in signals("Export the table to CSV and")
    assert "open_end" in signals("Please update the")
    assert "open_end" not in signals("Please update the config file.")


def test_bare_reference_only_counts_on_a_first_turn():
    assert "bare_reference" in signals("Do it", first_turn=True)
    assert "bare_reference" in signals("Move the other one to the backup", first_turn=True)
    assert signals("Do it", first_turn=False) == []
    assert "bare_reference" in signals("Run it again, same as last time", first_turn=False)


def test_tiny_messages_are_ignored():
    assert vagueness.find_gaps("") == []
    assert vagueness.find_gaps("ok") == []
    assert vagueness.find_gaps("   ") == []


def test_gaps_are_capped():
    prompt = "go to the folder at, set the type to, write it to <path>, and"
    assert len(vagueness.find_gaps(prompt)) <= vagueness.MAX_GAPS


def test_is_vague_matches_find_gaps():
    assert vagueness.is_vague(VAGUE_COUNT)
    assert not vagueness.is_vague("The four expected data types are: int, string, char, bool")


# --- what the reply and the question prompt say ------------------------------------

def test_situation_lists_every_gap():
    gaps = vagueness.find_gaps(VAGUE_COUNT)
    text = vagueness.situation(gaps)
    assert text.startswith("The user's message is missing details")
    assert "- it announces 4" in text


def test_lead_names_the_count_case():
    assert "doesn't give me everything" in vagueness.lead(vagueness.find_gaps(VAGUE_COUNT))
    assert "can't guess" in vagueness.lead(vagueness.find_gaps("Save the output as"))


def test_a_long_reply_is_left_alone():
    # The reply hook only replaces short replies: a long one is work that resolved the ask.
    assert vagueness.MAX_REPLY_CHARS == 2500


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


def test_a_huge_message_is_scanned_from_its_tail_only():
    # 200 KB of filler, with the gap signal at the end: still found, and the scan stays on the tail.
    text = ("lorem ipsum dolor sit amet " * 8000) + "the four expected types are: int, string, char"
    gaps = vagueness.find_gaps(text, first_turn=True)
    assert [g.signal for g in gaps] == ["count_mismatch"], gaps
    assert len(text) > vagueness.MAX_SCAN_CHARS


if __name__ == "__main__":
    _sys.exit(_run_all())
