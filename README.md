# cat-scribe

A Hermes Agent plugin that makes the agent ask instead of guessing. When a model is stuck in a
loop, when the user's message is missing a detail, or when a reply already asks a clarifying
question, cat-scribe steps in: it drafts up to five questions for the user and, optionally, adds
a random cat gif to the reply.

All detection is plain Python counters and regular expressions, so nothing is added to the
context window until a trigger actually fires. The plugin works with any model.

## Triggers

1. **Loop guard** (needs one Hermes setting, see below). A model thinking in circles streams its
   reasoning; cat-scribe counts it. Past a first threshold the next tool result carries a short
   note telling the model to stop and ask. Past a second threshold up to five questions the model
   drafts itself are added below its answer.
2. **Vague prompt** (opt-in, off by default). A user message that is visibly missing a detail, for
   example a blank path or "the four types are: int, string, char", gets a short note telling the
   model to pause and ask up to five questions. If it answers anyway with a short guess, the
   questions are drafted and added after the answer.
3. **Clarifying-question gif**. When a reply asks the user for missing information, a gif is
   appended at the end of the reply.

The model's own answer is always kept: questions are added below it, never in place of it. On
unattended runs (scheduled jobs, delegated child agents, Kanban workers, webhooks, background
forks and one-shot tool runs) no questions are added at all, because nobody is there to answer
them.

## The reasoning opt-in

The loop guard is only as awake as Hermes lets it be. Hermes streams reasoning to plugins only
when `plugins.stream_reasoning_deltas: true` is set in `config.yaml`; it defaults to `false`, and
with it off the loop guard never fires (the vague-prompt note and the gif still work).

That switch is global: once on, Hermes sends the model's reasoning text to every installed plugin
that listens on `on_stream_delta`, not just to cat-scribe. Turn it on only if you are happy for
all of your plugins to see that text.

## The gif

The gif is a random cat gif from Cataas, requested as a small 200x200 square and cached in the
plugin's data directory. A background thread refreshes it once it is older than
`gif_refresh_seconds` (600 by default, so the download repeats about every ten minutes while the
plugin is in use), and a reply never waits on the network. If nothing has been cached yet, or the
fetch fails, the reply is sent without a gif.

Set `gif_enabled: false` to switch the gif off completely: no fetch, no gif, and any cat gif tag
the model wrote itself is removed from the reply. Set `gif_path` to use your own gif file instead
of the fetched one.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `vague_prompt` | `false` | opt-in note on under-specified user messages |
| `gif_enabled` | `true` | master switch for the gif |
| `gif_url` | `https://cataas.com/cat/gif?width=200&height=200` | source of the random cat gif; empty or non-https disables the fetch |
| `gif_path` | `""` | path to your own gif; wins over the fetched cat |
| `gif_refresh_seconds` | `600` | how old the cached gif may get before a background refresh (the download repeats after that) |
| `max_questions` | `5` | most questions the agent may put to the user |
| `question_timeout_seconds` | `60` | timeout for the question-drafting model call |
| loop thresholds | see `plugin.yaml` | `min_reasoning_chars` 8000, `min_restarts` 16, `min_density` 1.6, `min_thrash_ratio` 10, and the three `runaway_*` values |

The loop thresholds only bite when `plugins.stream_reasoning_deltas: true` is set in `config.yaml`
(see "The reasoning opt-in" above).

## Privacy and security

- Standard library plus the Hermes plugin SDK only. No third-party dependencies, no subprocesses,
  and nothing is logged.
- The only network request is one HTTPS GET to `gif_url` through Hermes' own fetch service, so
  Hermes' network policy applies. It carries the width and height query parameters and nothing
  else: no user text, no cookies. It repeats when the cached copy is older than
  `gif_refresh_seconds` (about every ten minutes). A 25 second timeout, an 8 MB cap and a GIF
  header check guard the download before anything is written.
- The only local write is the cached gif in the plugin's data directory.
- One extra model call is made when a loop or vague-prompt trigger fires: it sends the user's
  last message, the agent's unsent draft and a one-line situation, and asks for at most five
  questions. If it fails, the reply is left exactly as it was.
- Per-turn counters live in memory only and are pruned.

## Install and manage

```bash
hermes plugins show cat-scribe
hermes plugins validate <path-to-plugin> --require-sdk
hermes plugins disable cat-scribe
hermes plugins enable cat-scribe   # also reloads changed code in a running gateway
```

## Files

- `__init__.py` - the plugin: hook handlers and settings
- `loopguard.py` - reasoning counters, thresholds, nudge and question rendering
- `vagueness.py` - missing-detail detection and the context note
- `classifier.py` - gif decision and placement (pure logic)
- `remote.py` - cat gif fetch, validation and cache write (pure logic)
- `tests/` - self-running suites: `python tests/<name>.py`
- `LICENSE` - MIT

## License

MIT. See [LICENSE](LICENSE).
