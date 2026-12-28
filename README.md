# cat-scribe

A cat that scribbles down the questions: when a reply is a clarifying question (or the agent
would be guessing), cat-scribe has the agent ask the user — and the cat-scribe gif rides along.

Works with any model at any context size: the detectors are regex/counter work in Python, not
prompt text, so nothing sits in the context window until a trigger actually fires.

## Triggers

1. **Loop guard** (always on). A model thinking in circles streams its reasoning; `loopguard.py`
   folds it into flat counters (chars, self-corrections, density) — no text stored.
   - Past the **runaway** gate (14,000 chars / 30 self-corrections / 1.9 per 1000) the next tool
     result carries a note telling the model to stop and ask the user at most 5 questions.
   - Past the **loop** gate (8,000 / 16 / 1.6) with a thin reply (`chars >= 10 × reply_chars`),
     the guess is replaced by questions the model itself drafts (one extra model call).
2. **Vague prompt** (opt-in: `vague_prompt: true`). `vagueness.py` spots details the user's
   message never gave — "go to the folder at, ...", "the four types are: int, string, char".
   A short note is appended to that message (`AddContext`) telling the model to pause and ask
   up to `max_questions`; no model call. If it answers anyway with a short guess, the questions
   are drafted and sent instead.
3. **Clarifying-question gif** (always on). `classifier.py` places the gif tag directly above
   the reply's closing ask block (the line that introduces the questions), and moves a MEDIA
   tag the model put anywhere else to that spot.

The gif marks **missing context**, not a list. A numbered or bulleted list never triggers it on
its own: the reply must ask the user for something the agent cannot know — a request cue
(`tell me`, `could you fill in`, `provide`/`share`, `I need … from you`, `point me at`,
`I don't see the path/file/…`) or a question about the user's referent ("Which folder do you
mean?"). Offers, opinion checks and decisions between options the agent itself wrote are
suppressed: `want me to`, `should I`, `let me know`, `does that help`, `do you want/prefer`,
`which option do you want` … So "the options are: … Which option do you want?" gets no gif.

Where the tag goes: above the lead-in line that introduces the ask list when there is one
(it is the strongest marker of where the ask starts, and the last one wins, so an explanatory
"I need a bit more from you" sentence above it doesn't drag the tag to the top), else above the
question sentence or the cue line. `tell me and I'll …` report-back offers are suppressed.

The gif itself is a random cute cat gif fetched from Cataas (`gif_url`) and cached as
`cat-420.gif` in the plugin's data directory; a background thread refreshes it once it is older
than `gif_refresh_seconds`, so a reply never waits on the network. The chain is: `gif_path`
(your own file) → the cached random cat from `gif_url` → no gif. The plugin ships no image of
its own, so when neither exists the reply is plain text — the first ask after install has no
gif until the background fetch lands.

The desktop renders the tag where it sits in the text — a block-level image card, never
inline — so the tag is a line of its own directly above the lead-in line
(`... so the options are:` / `Before I move anything, tell me:`) or the question paragraph,
instead of the top of a long report. The gif is requested as a 420×420 square
(`?width=420&height=420`) because the app reserves a 4:3 frame up to 420 px tall for a local
image until it has seen that file once, `clamp(14rem, 48dvh, 26.25rem)`, and draws the picture
at its natural size inside without upscaling — so a smaller square leaves a band underneath
it on that first paint. At 420×420 the gif fills the frame's height at any window size, so the
card sits flush against the text every time, cached or not.

## Privacy and security

- No network code of its own, no subprocesses, no third-party dependencies: the plugin
  imports the standard library plus `hermes_sdk` only, keeps per-turn state in memory (counters
  keyed by session/turn, pruned at 64 entries / 30 minutes), writes only the cached cat file in
  its data directory, and logs nothing.
- The only network request the plugin makes is one HTTPS GET to the configured `gif_url`
  (default cataas.com, carrying only the `width`/`height` query parameters that ask for a
  420×420 square, no cookies, no user text, a 25 s timeout, an 8 MB cap and a GIF magic-byte
  check before the bytes are written). It goes through Hermes' own `services.http`, so Hermes'
  fetch policy applies. `gif_url: ""` turns it off completely.
- The only outbound model call is one extra `llm.complete` to the model you have already
  configured, and only when a loop or vague-prompt trigger fires. It sends the user's last
  message (≤ 1200 chars), the agent's unsent draft (≤ 1500 chars) and a one-line situation
  string, and asks for at most 5 questions. If it fails, the reply is left exactly as it was.
- Drafted questions are plain text: `MEDIA:` directives, markdown images, HTML tags and URLs are
  stripped, and each question is capped at 200 chars, before they reach the reply.
- `vague_prompt` is off by default; its note is appended to the user's own message through
  `AddContext`, never to the system prompt.
- A `MEDIA:` tag only ever names one of two local paths: your configured `gif_path` (which
  must exist on disk, checked, and is stripped of quotes and newlines before use), or the
  cached `cat-420.gif` in the plugin's data directory — in that order. With neither, no tag is
  written and the reply is left exactly as it is.

## Settings

`hermes plugins settings cat-scribe`, or `hermes config set plugins.entries.cat-scribe.settings.<key> <value>`

| key | default | meaning |
| --- | --- | --- |
| `vague_prompt` | `false` | enable the vague-prompt trigger |
| `min_reasoning_chars` | `8000` | loop gate: reasoning chars in one block |
| `min_restarts` | `16` | loop gate: self-correction markers in the block |
| `min_density` | `1.6` | loop gate: self-corrections per 1000 chars |
| `min_thrash_ratio` | `10` | reasoning chars per reply char below which the answer stands |
| `runaway_min_reasoning_chars` | `14000` | runaway gate: chars |
| `runaway_min_restarts` | `30` | runaway gate: self-corrections |
| `runaway_min_density` | `1.9` | runaway gate: self-corrections per 1000 chars |
| `max_questions` | `5` | most questions per turn (capped at 5) |
| `question_timeout_seconds` | `60` | timeout for the question-drafting call |
| `gif_path` | `""` (no gif until a cat is cached) | path to your own gif, absolute or `~/...`; wins over the remote cat, and a path that does not exist falls back to the cached cat or no gif at all |
| `gif_url` | `https://cataas.com/cat/gif?width=420&height=420` | HTTPS endpoint for a random cute cat gif, requested as a 420×420 square; empty (or non-https) disables the remote cat |
| `gif_refresh_seconds` | `600` | how old the cached cat may get (0-86400) before a background refresh fetches a new one |

`plugins.stream_reasoning_deltas: true` is required for the loop guard (the only way a plugin
sees reasoning).

## Files

- `__init__.py` — SDK plugin: `pre_llm_call` (vague prompt), `on_stream_start` /
  `on_stream_delta` (reasoning counters), `transform_tool_result` (nudge), `transform_llm_output`
  (questions instead of a guess, gif)
- `loopguard.py` — counters, gates, nudge and question rendering
- `vagueness.py` — missing-detail detection, note and situation text
- `classifier.py` — gif decision (pure logic, no Hermes imports)
- `remote.py` — random-cat fetch, validation and atomic cache write (pure logic, no Hermes imports)
- `tests/test_clarifying_gif.py`, `tests/test_loopguard.py`, `tests/test_vagueness.py`,
  `tests/test_remote_gif.py`, `tests/test_plugin_wiring.py` — self-running:
  `python tests/<name>.py`
- `LICENSE` — MIT, Copyright (c) 2026 tonib

## Manage

```bash
hermes plugins show cat-scribe
hermes plugins validate C:/Users/you/AppData/Local/hermes/plugins/cat-scribe --require-sdk
hermes plugins disable cat-scribe
hermes plugins enable cat-scribe      # also reloads changed code in the running gateway
```

## License

MIT — Copyright (c) 2026 tonib. You may use, copy, modify, merge, publish, distribute,
sublicense and sell copies of this software, provided the copyright notice and this permission
notice are included in all copies or substantial portions of it. The software is provided "as
is", without warranty of any kind, express or implied.

[`LICENSE`](LICENSE) has the full text.
