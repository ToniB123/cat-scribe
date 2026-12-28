"""Tests for the cat-scribe plugin. Run directly: python tests/test_clarifying_gif.py

No pytest: the plugin package lives in this repo root, and pytest imports a test file's
parent package (__init__.py needs hermes_sdk, which only exists inside Hermes).

The ASK_* fixtures are verbatim final replies from real Hermes sessions that asked the
user a clarifying question; MARKETPLACE_OFFER is a real report whose list of catalog plugin
names contained "advanced-clarify" and must NOT trigger the gif.
"""

import importlib.util
import sys as _sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("cat_scribe_classifier", _PKG / "classifier.py")
classifier = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(classifier)

TAG = "MEDIA:C:/Users/you/AppData/Local/hermes/plugin-data/cat-scribe/cat-200.gif"

ASK_LIST = "I don't have a referent for \"it\" — this is a fresh conversation with no prior context, and there are several recent folders that could be the target (e.g. `calendar-test-1/2/3`, `live-fractal-generator/`, `Custom Office Templates/`, etc.).\n\nBefore I move anything, tell me:\n\n1. **Which item** — a folder or file, and its path (or just its name if it's in a folder I can find).\n2. **Where \"the other folder\"** is — give me the destination path (or name + parent folder).\n3. What the **old backup** should be named, if you have a preference (e.g. `foo.bak`, `foo-2026-12-28`, `foo.old`).\n\nIf you want, I can also list the modification times of the most recently touched items so we can pin down what changed just before now."

ASK_GLUED = "Two scripts sit at home level and are near-identical in structure — `hermes-claude.sh` (first) and `hermes-local.sh` (second). That's the most likely \"first/second\" pair, but I don't actually know which two things you mean. Before I reformat anything, one quick check:\n\nMEDIA:C:/Users/you/AppData/Local/hermes/assets/cat-420.gif\n\nIs it `hermes-local.sh` you want reformatted to match `hermes-claude.sh`'s style but more compact? Or something else (the CalendarApp files, another project)? Tell me the two targets and I'll do it."

ASK_PROSE = "I looked, but I can't find a \"second one\" to match. This is a fresh session with no prior context, and \"the first one\" / \"the second one\" only make sense relative to something I can't see.\n\nHere's what I found on the Desktop: `image.png` is a Windows Security notification (two \"Part of this app has been blocked\" messages about `_native.cp314-win_amd64.pyd`). That's the only recently-modified image I can pin down. There's no obvious \"pair\" of images near it.\n\nTo do this properly I need one of:\n\n1. **The second image** — re-attach it or tell me its path (e.g. a specific screenshot file).\n2. **Or a reminder of what both are** — e.g. \"the two ComfyUI render prompts\" or \"the two calendar layouts\" — so I know which files to open.\n\nOnce I can actually see both, \"make the second match the first but tighter\" is straightforward: I'll diff their layout/spacing/content and tighten the second to the first's rhythm. Tell me where they are and I'll pull them in."

ASK_TELLME = "I found the previous attempt to handle this exact prompt. Here's the honest picture, and why I'm not just re-running it:\n\n**The earlier \"attempt\" was self-defeating.** In session `local-72d6ac36...` (title \"Send a gif\"), the only thing done with this prompt was to spawn it recursively into itself:\n\n```\nhermes chat -q \"Do the thing we talked about, same as last time.\"\n```\n\nThat's an infinite loop waiting to happen — an agent with no memory of a prior conversation, handed a prompt that points at a nonexistent past, \"solving\" it by invoking the same ambiguous prompt again. It has no data to act on and can only ask itself the same question. That's the wrong answer, so I won't repeat it.\n\n**The real situation:** This is a fresh session. I have no stored record of what \"we talked about last time.\" My memory (MEMORY + USER profiles) is full of real project facts — CalendarApp, the fractal GPU work, the Python version split, the SDLC pipeline, the Serena/Grounded Docs/RTK MCP setup — but nothing in there is a pending \"the thing we agreed to do\" that you'd expect me to just pick up unasked.\n\nSo I'm stuck on the same boundary any correct agent hits here:\n\n- If \"the thing we talked about\" lives in a **different session** (not this one), I can't read it — you'd need to point me at that session or restate it.\n- If it lives in **this session**, there's nothing before your message.\n- If it's something we *intended* to do and it just slipped out of context, the fair move is for you to give me the one-line gist and I'll execute it properly this time — no recursion, no guessing.\n\nTell me what it was, and I'll do it. 🐈"

ASK_FILLIN = ("I need a bit more from you before I can check anything. Your message got cut off — I don't see the file path or the three things you want me to look at.\n\nCould you fill in:\n\n1. **The file** — path or name (and, if helpful, what project/directory it's in).\n2. **The three things you want me to check** — e.g. \"does X work, is Y broken, is Z configured correctly\".\n\nOnce I have those, I'll open the file and report.")

MARKETPLACE_OFFER = "No — it exists only on your machine. I checked the actual catalog, not just the fact that we just wrote it. 🐱\n\n## What the checks say\n\n- Local catalog cache (`plugin-catalog.json`, generated today): **3,333 entries**, and no `cat-scribe` — neither by name nor by description.\n- `hermes plugins search cat-scribe` → `No catalog entries matched 'cat-scribe'`.\n- Closest neighbours already listed, but none is this behavior: `hermes-persona-stickers`, `hermes-telegram-stickers`, `gif-tool`, `advanced-clarify`. `hermes plugins show cat-scribe` reports `Source: user` — a local plugin in `%LOCALAPPDATA%\\hermes\\plugins\\`.\n\nThe Marketplace pages are generated from `plugin-catalog/<name>.yaml` files merged into `NousResearch/hermes-agent` by a maintainer; there is no self-serve registry, so nothing can appear there without a reviewed PR.\n\n## What it would take to list it\n\n1. **Public repo** (GitHub/GitLab) holding `plugin.yaml` + `__init__.py`, with the catalog entry pinning a 40-char commit SHA.\n2. **Migrate to the Python SDK.** `hermes plugins validate` (default mode) passes all 15 checks on the current plugin, but with the catalog's `--require-sdk` rule it fails:\n   > ✗ Python SDK — Export a module-level `hermes_sdk.Plugin` as `plugin` instead of `register(ctx)`\n   New catalog entries must use `hermes_sdk.Plugin`, then `hermes plugins manifest PATH` → commit the output.\n3. **Drop the hardcoded personal path.** a hardcoded path points at `C:/Users/you/...`; a published plugin needs the gif shipped in the repo (or its own `config_schema` field) — and the gif's license has to allow redistribution.\n4. **Open a PR** adding `plugin-catalog/cat-scribe.yaml`; catalog CI clones the pinned commit, runs validate, a maintainer reviews.\n\n## Cheaper ways to share it meanwhile\n\n- Push it to a repo and anyone can install with `hermes plugins install <git-url>` (or `owner/repo`).\n- `hermes plugins pack export` emits a pack YAML pinning exact commits, so a friend can install the same set in one step.\n\nWant me to do the SDK port so the plugin is submission-ready? It's a small change to `register()` plus the manifest, and the 8 tests should still pass unchanged."

SHOULD_NOT_FIRE = [
    "Operation interrupted: waiting for model response (66.9s elapsed).",
    "4",
    "Done. Tests pass (12 passed, 0 failed) and the gif is attached.",
    "Here is what changed: the hook now appends the tag. Nothing else moved.",
    "The report is in C:/Users/you/report.pdf and the run took 3.2 s.",
    "Want me to build and test it? Say go and I'll do it.",
    "Should I also add a README? It takes a minute.",
    "Does that help?",
    "Any questions?",
    "What do you think?",
    "I fixed it. Let me know if you want it reverted.",
    "Closest neighbours: `hermes-persona-stickers`, `gif-tool`, `advanced-clarify`.",
    "I ran the tests and they pass; the log will tell me if anything else broke.",
    "Please review the diff when you get a chance.",
    "I need the tests to pass before I can merge this.",
    "Which approach do you prefer: A or B?",
    "Which option should I take: the fast one or the thorough one?",
    "MEDIA:" + "C:/Users/you/AppData/Local/hermes/assets/other.png",
]


def test_clarifying_asks_are_detected():
    for text in (ASK_LIST, ASK_GLUED, ASK_PROSE, ASK_TELLME, ASK_FILLIN,
                 "Which folder do you mean?",
                 "Which of the two files is the live one?",
                 "Please clarify which format you want.",
                 "Can you clarify what \"the second one\" refers to?"):
        assert classifier.is_clarifying_ask(text), text[:80]


def test_ordinary_replies_are_left_alone():
    for text in SHOULD_NOT_FIRE + [MARKETPLACE_OFFER]:
        assert not classifier.is_clarifying_ask(text), text[:80]


def test_report_with_a_tell_me_and_i_will_offer_is_not_a_clarifying_ask():
    report = (
        "Both done — cat-scribe v1.4.1.\n\n"
        "**Gif at the end of the reply**\n\n- the tag is written as the reply's last line.\n\n"
        "Not checked on screen: how the desktop shows the rewrite mid-stream. "
        "If you see a flicker in the app, tell me and I'll look at it."
    )
    assert not classifier.is_clarifying_ask(report), "a 'tell me and I'll look' offer is not an ask"
    assert classifier.rewrite(report, TAG) is None


def test_rewrite_puts_the_tag_at_the_end_of_the_reply():
    out = classifier.rewrite(ASK_LIST, TAG)
    assert out is not None
    assert out == ASK_LIST.strip() + "\n\n" + TAG, "the gif is the last thing in the reply"
    assert out.endswith(TAG)
    assert classifier.deliverable(out, TAG)
    assert not classifier.deliverable(TAG + "\n\n" + ASK_LIST.strip(), TAG), (
        "a tag anywhere but the end is not deliverable")


def test_rewrite_returns_none_for_a_non_clarifying_reply():
    for text in SHOULD_NOT_FIRE + [MARKETPLACE_OFFER]:
        assert classifier.rewrite(text, TAG) is None, text[:60]


def test_glued_model_tag_is_repaired_not_duplicated():
    out = classifier.rewrite(ASK_GLUED, TAG)
    assert out is not None
    assert out.count(TAG) == 1
    assert out.endswith(TAG), "the gif goes at the very end of the reply"
    assert classifier.deliverable(out, TAG)


def test_already_deliverable_reply_is_not_touched():
    clean = classifier.with_tag(ASK_LIST, TAG)
    assert classifier.deliverable(clean, TAG)
    assert classifier.rewrite(clean, TAG) is None


OPTIONS_REPLY = (
    "Not in the stored message — the desktop reserves the frame.\n\n"
    "I can't change the frame from the plugin, so the options are:\n\n"
    "- **(a) Leave it** — the app caches the size.\n"
    "- **(b) Put the tag back at the end.**\n\n"
    "Which option do you want?"
)

# A real reply that listed options and asked for a decision at the end: no missing context, no
# ambiguity, no loop — so no gif, even though it ends in a question with a numbered list.
ROUTINE_CHOICES_REPLY = (
    "Public meme isn't the same as public domain. Your options, plainly:\n\n"
    "1. **Ship without the meme** — make the gif replaceable.\n"
    "2. **Swap the asset** for one you can redistribute.\n"
    "3. **Keep the meme, stay local.**\n\n"
    "Which one do you want — should I wire up the `gif_path` setting now? And for the LICENSE "
    "file: what name/year do you want in the copyright line?"
)


def test_an_options_list_ending_in_a_decision_question_gets_no_gif():
    # "the options are: ... Which option do you want?" is a decision, not a clarifying ask.
    assert not classifier.is_clarifying_ask(OPTIONS_REPLY)
    assert classifier.rewrite(OPTIONS_REPLY, TAG) is None
    assert not classifier.is_clarifying_ask(ROUTINE_CHOICES_REPLY)
    assert classifier.rewrite(ROUTINE_CHOICES_REPLY, TAG) is None


def test_a_genuine_ask_that_has_a_list_keeps_the_tag_at_the_end():
    # The list alone never triggers the gif; the missing-info cue does, and the gif still goes
    # after everything the model wrote, never inside the list or above its lead-in.
    out = classifier.rewrite(ASK_LIST, TAG)
    assert out is not None
    assert out.endswith(TAG)
    assert out == ASK_LIST.strip() + "\n\n" + TAG
    assert classifier.deliverable(out, TAG)


def test_tag_from_model_on_a_non_clarifying_reply_is_left_alone():
    text = "All done.\n\n" + TAG
    assert classifier.rewrite(text, TAG) is None


def test_long_report_with_a_question_is_not_a_clarifying_ask():
    text = ("x" * 4000) + "\n\nWhich option do you prefer?"
    assert classifier.rewrite(text, TAG) is None


def test_ask_buried_early_in_a_report_does_not_count():
    text = "Tell me which folder you mean. " + ("Filler sentence here. " * 60)
    assert not classifier.is_clarifying_ask(text)


def test_rewrite_without_a_tag_removes_a_cat_gif_tag():
    # The model followed its SOUL.md rule and wrote the tag itself: with the gif off (or
    # nothing cached) that stale tag must not survive.
    text = "Which folder do you mean?\n\n" + TAG
    out = classifier.rewrite(text, "")
    assert out == "Which folder do you mean?"
    assert "MEDIA:" not in out

    glued = classifier.rewrite(ASK_GLUED, "")
    assert glued is not None
    assert "MEDIA:" not in glued
    assert glued == ASK_GLUED.replace(
        "\n\nMEDIA:C:/Users/you/AppData/Local/hermes/assets/cat-420.gif\n\n", "\n\n")
    assert classifier.rewrite(ASK_LIST, "") is None, "no cat tag: the reply is untouched"


def test_rewrite_without_a_tag_leaves_another_media_tag_alone():
    text = "Which folder do you mean?\n\nMEDIA:C:/Users/you/chart.png"
    assert classifier.rewrite(text, "") is None, "the user's own image tag is not ours to remove"
    mixed = "Which folder do you mean?\n\nMEDIA:C:/Users/you/chart.png\n\nMEDIA:" + TAG
    out = classifier.rewrite(mixed, "")
    assert out is not None and "MEDIA:C:/Users/you/chart.png" in out and TAG not in out


def test_strip_cat_tags_keeps_images_that_are_not_ours():
    prefix = "MEDIA:C:/Users/you/AppData/Local/hermes/plugin-data/cat-scribe/"
    for name in ("cat-200.gif", "cat-420.gif", "cat-scribe.gif", "confused-cat.gif"):
        text = "Which folder?\n\nMEDIA:" + prefix + name
        assert classifier.strip_cat_tags(text) == "Which folder?", name
    assert classifier.strip_cat_tags("Which folder?\n\nMEDIA:C:/some/cat-scribe/other.gif") == (
        "Which folder?"), "anything under the plugin directory is ours"
    assert classifier.strip_cat_tags("Which folder?\n\nMEDIA:C:/Users/you/chart.png") == (
        "Which folder?\n\nMEDIA:C:/Users/you/chart.png"), "the user's chart survives untouched"


def test_model_emitted_tag_from_soul_rule_is_moved_to_the_end():
    soul_path = "C:/Users/you/AppData/Local/hermes/assets/cat-420.gif"
    text = ASK_LIST + "\n\nMEDIA:" + soul_path
    out = classifier.rewrite(text, TAG)
    assert out is not None
    assert out.count(TAG) == 1, "one gif, never the model's copy plus ours"
    assert out == classifier.with_tag(ASK_LIST, TAG)
    assert not out.startswith(TAG), "not pinned to the top of a long report"
    assert out.endswith(TAG)
    assert classifier.deliverable(out, TAG)


def test_tag_lands_at_the_end_of_a_could_you_fill_in_reply():
    # The explaining sentence carries a cue too ("I need a bit more from you"), but whatever
    # the reply's shape, the gif is simply appended after everything else.
    out = classifier.rewrite(ASK_FILLIN, TAG)
    assert out == ASK_FILLIN.strip() + "\n\n" + TAG
    assert out.endswith(TAG)
    assert classifier.deliverable(out, TAG)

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
