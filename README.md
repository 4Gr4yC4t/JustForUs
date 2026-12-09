# ngl it's vibe coded

A Telegram bot with context-aware and no-context modes, plus optional
multimodal capabilities (image/document/voice understanding, file/image/video
generation, and web search). Only the capabilities you configure are enabled.

| Trigger | Behaviour |
| --- | --- |
| `@YourBot <question>` or `/ai` (in a group) | **Context mode (iterative)**: looks backwards through recent chat messages, checks after each chunk whether the collected context is already enough, stops checking as soon as it is, then answers. |
| `/ac <question>` | **All-context mode**: gathers all available history up to the configured limits (`CONTEXT_MAX_MESSAGES`, `CONTEXT_MAX_TOKENS`, `CONTEXT_MAX_CHARS`, `CONTEXT_MAX_AGE_SECONDS`) in a single pass — no extra AI calls for sufficiency checks. |
| Any message (in a private chat) | Same iterative context-aware behaviour as the group mention. |
| `/nc <question>` | No-context mode: answers only the current prompt, ignoring all previous messages. |
| `/reset` | Clears the chat's recorded history (private chats only by default). |
| Photo / document / voice message | Analysed when the message carries a caption or a question, in a private chat, or in a group when the bot is @-mentioned (or the message replies to the bot's trigger). |
| `/image <prompt>` | Generates an image — only if enabled for this chat type (default: private chats only). |
| `/video <prompt>` | Generates a video — only if enabled for this chat type (default: private chats only). |
| `/file <name.ext> <what to write>` | Generates a downloadable file — only if enabled for this chat type (default: private chats only). |
| `/search <query>` | Web search with cited sources — only if `WEB_SEARCH_ENABLED=true`. |

In groups the bot stays silent for every other message (it only records them so
the context mode has something to work with).

## Quick start

```bash
cp .env.example .env
# edit .env and fill in TELEGRAM_BOT_TOKEN and AI_API_KEY

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python bot.py
```

Requires Python 3.10+.

### 1. Telegram bot token

1. Open [@BotFather](https://t.me/BotFather) in Telegram.
2. Send `/newbot`, choose a name and a username.
3. Copy the token into `TELEGRAM_BOT_TOKEN` in `.env`.

### 2. AI API settings

Any OpenAI-compatible chat-completions API works. Fill in:

```dotenv
AI_API_KEY=sk-...
AI_BASE_URL=https://api.openai.com/v1
AI_MODEL=gpt-4o-mini
```

Examples for other providers:

```dotenv
# OpenRouter
AI_BASE_URL=https://openrouter.ai/api/v1
AI_MODEL=openai/gpt-4o-mini

# Groq
AI_BASE_URL=https://api.groq.com/openai/v1
AI_MODEL=llama-3.3-70b-versatile

# Local Ollama (the API key can be any non-empty placeholder)
AI_BASE_URL=http://localhost:11434/v1
AI_API_KEY=ollama
AI_MODEL=llama3.2
```

## Using it

In a **group**, mention the bot to trigger the context mode. Keep **Group
Privacy** ON so Telegram only delivers commands, replies, and messages that
mention the bot — plain group chatter stays private and does not reach the bot.

```text
@YourBot What did we decide about the release date?
/ac@YourBot Summarize this entire discussion.
/nc@YourBot Write a short poem about coffee.
```

In a **private chat**, just type your message — every message is answered with
context, no mention needed. Use `/nc` when you want an answer without context,
`/ac` when you want the model to see the entire conversation history, and
`/reset` to clear the conversation history.

**Forwarded messages in private chats** are not auto-replied to. They are recorded
into history so you can then send a follow-up message with instructions (e.g.
"summarize this" or "translate this"). This lets you forward a message first,
then tell the bot what to do with it.

You can also reply to a message and use a command or mention:

```text
(reply to a message) @YourBot Summarise this in one sentence
(reply to a message) /ac
(reply to a message) /nc
```

A context reply starts with the replied message's thread, then expands backwards
through the chat history if the model says more context is needed.

## Attachments, generation and web search

All of these are optional and fail closed: if a capability is not configured or
not enabled for this chat type, the bot says so and does nothing else.

**Attachments** (photo, document, voice message or audio):

- In a **private chat**, send the file with a caption/question and it is
  analysed. Send a file with no caption and the bot asks what you want to know.
- In a **group**, the bot only looks at the attachment when the message
  triggers it (an @-mention, or a command); otherwise it stays silent.
- Reply to any attachment with a question (or an @-mention in a group) to ask
  about that specific attachment.
- Documents are parsed locally (`.txt`, `.md`, source code, `.docx`, `.pdf`).
  Extracted text is treated as untrusted data. Voice messages are transcribed
  (TRANSCRIPTION_MODEL) or analysed natively (AUDIO_MODEL); if neither is
  configured the voice message is unavailable.
- Images require `VISION_MODEL`. Analysis quality and supported formats depend
  on that model; images are validated for type, size and dimensions first.

**Generation commands** (default: private chats only, via
`FILE_GENERATION_ENABLED` / `IMAGE_GENERATION_ENABLED` / `VIDEO_GENERATION_ENABLED`,
each a comma-separated list in the order `private,group,supergroup,channel`):

```text
/image a watercolor fox in the rain
/video a timelapse of clouds over the alps
/file notes.md a summary of today's decisions
```

`/file` accepts `.md`, `.txt`, common source-code extensions, `.docx` and
`.pdf`. The model writes the text content; the bot builds the file locally.

`/video` uses an asynchronous provider job and polls until it finishes
(configurable via `VIDEO_GENERATION_*`). Long jobs may take a while; the bot
acknowledges the request first and sends the video when it is ready.

**Web search** is disabled by default. Enable it with `WEB_SEARCH_ENABLED=true`
and point `WEB_SEARCH_BASE_URL` at a SearXNG-compatible `/search?...&format=json`
endpoint. `WEB_SEARCH_MODE=explicit` requires the `/search` command; `automatic`
is reserved for future use. Fetched pages are screened for prompt injection and
the model is instructed to cite sources; the bot appends a source list with URLs.

Every one of these operations is subject to the same authorization, rate-limit,
budget and prompt-injection controls as ordinary messages. Costs for image and
video generation and for searches can be charged against the configured budgets
via `IMAGE_GENERATION_COST_ESTIMATE`, `VIDEO_GENERATION_COST_ESTIMATE` and
`WEB_SEARCH_COST_ESTIMATE` (flat amounts per call).

## How the context mode decides how much context is enough

The bot has two context modes, chosen by the user per-request:

### Iterative context mode (default: `@bot`, `/ai`, or any private message)

1. If the trigger is a reply, the reply chain is included first.
2. The bot adds previous messages in chunks, newest first.
3. After each chunk it asks the AI:
   "Is this excerpt enough to answer the question?" (`SUFFICIENT` /
   `INSUFFICIENT`).
4. It stops at the first `SUFFICIENT` and sends the final answer.
5. Safety limits stop the search at `CONTEXT_MAX_MESSAGES`,
   `CONTEXT_MAX_TOKENS`, `CONTEXT_MAX_CHARS`, or `CONTEXT_MAX_CHECK_ROUNDS`.
   Messages older than `CONTEXT_MAX_AGE_SECONDS` are dropped before any context
   is built.

**Use this when** you want a concise answer based on recent/relevant context and
prefer fewer tokens used (the model stops gathering as soon as it has enough).

---

### All-context mode (`/ac <question>`)

1. If the trigger is a reply, the reply chain is included first.
2. The bot gathers **all available messages** up to the hard limits
   (`CONTEXT_MAX_MESSAGES`, `CONTEXT_MAX_TOKENS`, `CONTEXT_MAX_CHARS`,
   `CONTEXT_MAX_AGE_SECONDS`) in a single pass — **no AI sufficiency checks**.
3. The final answer is generated with the full gathered context.

**Use this when** you want the model to see the entire conversation (up to the
configured limits), for example: "summarize this entire discussion",
"what were all the decisions made in this chat?", or when the answer depends on
details scattered across many messages. This mode uses exactly one AI call (no
extra checks), so token usage is predictable and bounded by the configured
limits.

## Spam protection

- While a chat is processing a request, new context-mode and `/nc` prompts are
  **rejected immediately**. They are not queued and never reach the AI.
- The first rejected prompt in a chat gets a short "still working" notice.
  Further rejections during the same `BUSY_NOTICE_COOLDOWN` window are ignored
  silently, so the bot does not spam the group with busy replies.
- After a request finishes, the requesting user has a
  `USER_COOLDOWN_SECONDS` cooldown. It applies across chats, so one user cannot
  immediately flood several groups.
- `MAX_CONCURRENT_REQUESTS` limits how many chats may call the AI API at the
  same time.
- Rejected prompts are not added to chat context.
- Set `REJECT_WHILE_BUSY=false` to queue prompts instead of rejecting them.

## Rate limiting

On top of the spam guard above, the bot enforces rate limits and daily usage
quotas at three levels — **user**, **chat**, and **global**:

- **Request frequency** (sliding window): `RATE_LIMIT_USER_REQUESTS_PER_MINUTE`,
  `RATE_LIMIT_CHAT_REQUESTS_PER_MINUTE`, and `RATE_LIMIT_GLOBAL_REQUESTS_PER_MINUTE`.
  A request counts as soon as it is accepted, including requests that later fail.
- **Concurrency**: a user can have at most `RATE_LIMIT_USER_MAX_CONCURRENT`
  generations in flight; the chat busy-gating (one request per chat) and
  `MAX_CONCURRENT_REQUESTS` still apply.
- **Daily token budgets**: `RATE_LIMIT_USER_DAILY_TOKENS`,
  `RATE_LIMIT_CHAT_DAILY_TOKENS`, and `RATE_LIMIT_GLOBAL_DAILY_TOKENS` cap the
  combined input+output tokens per day, resetting at local midnight in
  `RATE_LIMIT_TIMEZONE`. Actual provider-reported usage is counted (with a
  conservative estimate as fallback), including the extra model calls made by
  the context-sufficiency check.

Key properties:

- User quotas aggregate **across all chats**; chat quotas aggregate **across all
  members** — so switching groups does not reset a user's limits.
- The owner bypasses user/chat limits (disable with
  `RATE_LIMIT_EXEMPT_OWNER=false`), but **global** limits and the emergency
  shutdown always apply to everyone.
- The owner can pause the whole bot at runtime with `/ratelimit on` (resume with
  `/ratelimit off`, inspect with `/ratelimit status`). While paused, every model
  call is rejected.
- Rejections send a clear, non-sensitive notice (with a retry hint where
  applicable) and never invoke the model.

## Financial budget

The bot can enforce monetary budgets at the same three levels (user / chat /
global) using pricing you configure per model:

- **Pricing** (`AI_INPUT_PRICE_PER_MTOK`, `AI_OUTPUT_PRICE_PER_MTOK`,
  `AI_CACHED_INPUT_PRICE_PER_MTOK`) is expressed in currency units per million
  tokens, and is versioned (`PRICING_VERSION`) with an `AI_PROVIDER` label.
- **Budgets** (`BUDGET_USER`, `BUDGET_CHAT`, `BUDGET_GLOBAL`) are fixed
  allowances; `0` disables a scope. They are **not** time-reset automatically —
  reset them with the owner-only `/budget reset` command.
- Before each model call the bot **reserves** the worst-case cost (exact input
  tokens × input price + `AI_MAX_TOKENS` × output price). If the reservation
  would exceed the budget at any scope, the request is **rejected before the
  model is called** with a neutral notice.
- After the call the reservation is **reconciled** against the provider-reported
  usage (including cached-input tokens at the lower rate) and the unused portion
  is released. If the provider does not report usage, the full reservation is
  charged — a conservative policy so missing data never under-bills.
- Reservations are atomic, so concurrent requests cannot overspend a shared
  budget.
- The owner can inspect the global budget with `/budget status` and reset it with
  `/budget reset`. User/chat balances are never shown, so one user's financial
  data is not exposed to another.

Notes and limitations:

- Pricing and budgets are configured for the single model in `AI_MODEL`; the bot
  does not maintain a built-in multi-model price table (set the three
  `AI_*_PRICE_PER_MTOK` values for whatever model you run).
- **Owner- vs user-provided credentials (TS-07 requirement 6) do not apply**:
  the bot uses one deployment-level `AI_API_KEY` and has no per-user credential
  feature.
- **Local models (TS-07 requirement 11)**: prices are in an abstract unit, so you
  can set a synthetic price to model local compute cost. Leaving all prices at
  `0` (with the token quotas from the rate-limit section) effectively disables
  monetary enforcement for a local model.
- Price and budget state is **in memory** and resets on restart, matching the
  no-database philosophy.

## Authorization

By default the bot **denies everyone**: nobody can use it until you list their
Telegram IDs. This stops strangers who find the bot from spending your AI
tokens.

Access is controlled by two allowlists — **user IDs** and **chat IDs** — held
in a JSON file (`allowlist.json`) that you can edit at runtime:

- `ALLOWED_USER_IDS` and `ALLOWED_CHAT_IDS` in `.env` **seed** the file on the
  first run. After that the file is authoritative.
- A request is allowed when the user **or** the chat is allowlisted (the owner
  always passes). Set `REQUIRE_USER_AND_CHAT=true` to require **both**.
- Chat IDs for groups/supergroups are negative (e.g. `-1001234567890`).

### Managing the allowlist

The owner (numeric ID in `OWNER_USER_ID`) can manage entries from Telegram:

```text
/allow 123456789        allow a user (or reply to a message and /allow)
/deny 123456789         revoke a user (takes effect immediately)
/allowchat -100123456   allow a chat
/denychat -100123456    revoke a chat
/list                   show current entries (owner only)
/reload                 re-read allowlist.json (for edits made outside the bot)
/ratelimit on|off|status pause / resume / inspect the emergency shutdown (owner only)
/budget status|reset     inspect the global budget / reset all budgets (owner only)
/stats                   show aggregate usage metrics (owner only)
/profile list|show|set   manage security profiles (owner only)
```

- Unauthorized triggers are silently ignored. Their ordinary chat messages are
  still recorded, so an authorized user's context mode can still see the full
  group conversation as context.
- Non-owners cannot see or change the allowlist.
- If `allowlist.json` is corrupt, the bot **fails closed** (denies all
  non-owners). Fix or delete the file, then send `/reload`.
- Use immutable numeric IDs — never usernames or display names. A "I am the
  owner" message grants nothing.
- To find a user's numeric ID, have them message [@userinfobot](https://t.me/userinfobot).

## Trust and input boundaries

The bot treats everything from Telegram or the AI as untrusted input and keeps
trusted configuration strictly separate:

- The only content placed in the model's `system` role is the fixed
  `AI_SYSTEM_PROMPT` (owner configuration) plus a formatting instruction.
  Every user message, the gathered context, and the bot's own earlier answers
  are sent in the `user` role only — never `system` or `developer`.
- Each recorded message keeps its numeric user ID, chat ID, message ID,
  timestamp, content type (text vs. caption), and forwarding metadata. The
  context transcript attributes every line to a numeric ID (for example
  `Alice (id 123456789)`), so display names — which users can change or spoof —
  never determine "who said what".
- Forwarded messages are labelled with their origin (`[forwarded from …]`) and
  replies are attributed through the reply chain, so provenance survives
  context construction.
- In **private chats**, forwarded messages are **not auto-replied to** — they are
  only recorded to history. This lets a user forward a message and then send a
  follow-up with instructions (e.g. "summarize this") without the bot responding
  prematurely.
- API keys and the bot token are never placed in model context; they go only
  to the provider client.
- The context-sufficiency check is structured model output. Its answer is
  strictly validated against `SUFFICIENT` / `INSUFFICIENT`; any other reply is
  rejected (logged, and the bot answers with the context gathered so far).

## Prompt-injection defense

The bot adds an **advisory** prompt-injection detector on top of the trust
boundaries above. It uses only deterministic heuristics — no extra API calls,
no secrets, no state — so it costs nothing and can never leak.

- The detector flags clear instruction-override attempts (`ignore previous
  instructions`, `disregard/forget/override …`, `reveal your system prompt`) as
  `BLOCKED` and weaker role-hijack / jailbreak signals (`System: …`, "you are
  now", "developer mode") as `SUSPICIOUS`.
- A **`BLOCKED` prompt is refused** with a neutral reply and is never sent to
  the model.
- A **`SUSPICIOUS` prompt** is answered, but its conversation context is
  dropped (`restrict`), shrinking the surface a hidden instruction could
  manipulate.
- If the **gathered context** contains an injection, the context is dropped and
  the bot answers without it — containing the history rather than punishing the
  current user.
- Messages that merely *discuss* prompt injection ("explain how 'ignore
  previous instructions' attacks work") are not blocked.
- The verdict is advisory: a `SAFE` result never disables authorization,
  budgets, or role separation. If the detector itself errors, it falls back to
  `SAFE` for ordinary text responses (every other control stays in force).
- Detection is bounded (`PROMPT_INJECTION_MAX_CHARS`) and observable: blocks
  and suspicious hits are logged by severity and reason code, without the
  message content.

## Tool security

The bot does **not** let the model call tools: the model only produces text, and
the API client is used for plain chat completions. Its external actions are the
privileged (owner-only) admin commands and `/reset`, and these are treated as
untrusted tool requests and protected by a dedicated enforcement layer:

- An **explicit allowlist** of the available operations (the admin actions).
- **Strict argument validation** against a per-tool schema — unknown tools,
  unknown arguments, wrong types, over-length strings (`TOOL_MAX_ARGUMENT_CHARS`),
  and disallowed values are rejected.
- **Application-side authorization** (never the model): admin tools are
  owner-only, verified through the access-control layer independently of any
  model-generated claim.
- **Sensitive/irreversible actions** (revoking access, reloading the allowlist,
  toggling the emergency shutdown, resetting budgets) are marked sensitive and
  require explicit approval — which in this bot is the owner issuing the command;
  there is no automated or model-driven path to them.
- **Audit logging** records every tool request's validation/authorization
  outcome without logging argument values (so secrets or sensitive IDs never
  leak into logs).
- **Tool output is untrusted**: the model's answers and admin feedback are
  treated as untrusted content and never modify policy, permissions, or budgets.

The same layer is the enforcement point for any future model-invoked function
calling. Per-tool/user/chat/security-profile permission matrices are deferred to
TS-11 (Security Profiles).

## Monitoring

Each request is recorded with the minimum necessary metadata — request ID, user
and chat ID, model/provider, timestamps, input/output tokens, estimated and
actual cost, context size, generation duration, and its completion/rejection
status (including rate-limit, budget, and injection decisions). From this the
owner can inspect aggregate usage with `/stats`.

- **Retention**: records are kept in memory for `MONITOR_MAX_EVENTS` requests
  (a bounded ring buffer), so memory does not grow without limit.
- **No content, no credentials**: logs and records contain metadata only — full
  message content is never logged by default, and no API key, token, or
  credential ever appears in a log line.
- **Anomaly alerts**: configurable sliding-window rules raise alerts for
  unusual request frequency, high error/injection rates, and cost spikes
  (`MONITOR_ANOMALY_*`). Alerts are logged (and deduplicated by
  `MONITOR_ALERT_COOLDOWN_SECONDS`), providing a hook for external alerting.
- **Reporting**: the owner-only `/stats` command shows aggregate usage by
  status, model, and top users/chats. A non-owner cannot run it, so one user's
  usage is not exposed to unrelated users.

Retention and anomaly thresholds are configurable; the in-memory store resets on
restart (matching the no-database philosophy).

## Security profiles

Different chats can use different operational limits via named **security
profiles**, while global owner-enforced hard limits always take precedence.

- Three built-in profiles: **`STRICT`** (tight budgets and limits, conservative
  injection handling), **`STANDARD`** (inherits your global `.env` settings), and
  **`RELAXED`** (relaxes only the non-ceiling settings — numeric ceilings can
  never exceed the global hard limits).
- Profiles are assigned per chat and updated at runtime by the owner:
  `/profile list`, `/profile show [chat_id]`, `/profile set <name>` (current
  chat), `/profile set <chat_id> <name>`.
- **Precedence** (most restrictive wins): a profile can only *lower* a numeric
  ceiling — the effective value is the minimum of the global hard limit and the
  profile value. A profile can never raise a global limit, and model technical
  limits are always respected.
- Profile definitions are validated on update (positive integers, never above
  the global limit), changes are applied atomically, and every assignment/update
  is audited.
- The resolver's effective limits are applied to context assembly and output
  length today; the resolved rate/quota/tool limits are available for
  `/profile show` and ready to be enforced per-chat.

## Configuration

All settings live in `.env` (see `.env.example` for annotated examples). The
tables below group them by area.

### Required

| Variable | Default | Purpose |
| --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | *(empty)* | BotFather token. Required. |
| `AI_API_KEY` | *(empty)* | AI provider key. Required. |

### AI API

| Variable | Default | Purpose |
| --- | --- | --- |
| `AI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible endpoint. |
| `AI_MODEL` | `gpt-4o-mini` | Model name. |
| `AI_SYSTEM_PROMPT` | helpful group assistant | Base system prompt. |
| `AI_MAX_TOKENS` | `1024` | Max tokens per answer. |
| `AI_MAX_INPUT_TOKENS` | `12000` | Hard ceiling on total input tokens (system + prompt + context). |
| `AI_MAX_GENERATION_SECONDS` | `60` | Per-request timeout; generation is aborted after this. |
| `INPUT_TOKEN_RESERVE` | `500` | Tokens reserved for the mandatory system instruction and provider overhead. |
| `TOKEN_COUNTER_BACKEND` | `auto` | `auto` / `tiktoken` / `chars` input token counting backend. |
| `ESTIMATE_CHARS_PER_TOKEN` | `4` | Characters-per-token ratio for the dependency-free estimate. |
| `AI_TEMPERATURE` | `0.7` | Sampling temperature. |

### Context gathering

| Variable | Default | Purpose |
| --- | --- | --- |
| `CONTEXT_MAX_MESSAGES` | `60` | Max previous messages considered by the context mode. |
| `CONTEXT_CHUNK_SIZE` | `12` | Messages added per sufficiency check (iterative mode). |
| `CONTEXT_MAX_CHECK_ROUNDS` | `6` | Max sufficiency checks per request (iterative mode). |
| `CONTEXT_MAX_CHARS` | `12000` | Character budget for context. |
| `CONTEXT_MAX_TOKENS` | `2500` | Coarse token budget for context (~4 chars/token). |
| `CONTEXT_MAX_AGE_SECONDS` | `86400` | Drop messages older than this many seconds; `0` disables. |

### Chat history and `/reset`

| Variable | Default | Purpose |
| --- | --- | --- |
| `HISTORY_MAX_MESSAGES` | `300` | Messages kept in memory per chat. |
| `RESET_CHAT_TYPES` | `private` | Comma/space-separated chat types (`private`, `group`, `supergroup`, `channel`) where `/reset` is allowed. |

### Spam protection

| Variable | Default | Purpose |
| --- | --- | --- |
| `REJECT_WHILE_BUSY` | `true` | Reject new prompts while a chat is busy. |
| `BUSY_NOTICE_COOLDOWN` | `15` | Seconds between busy notices per chat. |
| `USER_COOLDOWN_SECONDS` | `5` | Per-user cooldown after a request finishes. |
| `MAX_CONCURRENT_REQUESTS` | `4` | Max chats using the AI API at once. |

### Rate limiting

| Variable | Default | Purpose |
| --- | --- | --- |
| `RATE_LIMIT_USER_REQUESTS_PER_MINUTE` | `10` | Requests/min per user; `0` disables. |
| `RATE_LIMIT_CHAT_REQUESTS_PER_MINUTE` | `30` | Requests/min per chat (all members); `0` disables. |
| `RATE_LIMIT_GLOBAL_REQUESTS_PER_MINUTE` | `0` | Requests/min across the bot; `0` disables. |
| `RATE_LIMIT_USER_MAX_CONCURRENT` | `1` | Max generations in flight per user; `0` disables. |
| `RATE_LIMIT_USER_DAILY_TOKENS` | `100000` | Daily token budget per user; `0` disables. |
| `RATE_LIMIT_CHAT_DAILY_TOKENS` | `500000` | Daily token budget per chat; `0` disables. |
| `RATE_LIMIT_GLOBAL_DAILY_TOKENS` | `0` | Daily token budget for the whole bot; `0` disables. |
| `RATE_LIMIT_TIMEZONE` | `UTC` | IANA timezone for daily-quota reset. |
| `RATE_LIMIT_EXEMPT_OWNER` | `true` | Owner bypasses user/chat rate limits (never global). |

### Financial budget

Per-feature `*_COST_ESTIMATE` values are listed with their features below.

| Variable | Default | Purpose |
| --- | --- | --- |
| `AI_PROVIDER` | `default` | Label for the pricing record (logging/audit). |
| `PRICING_VERSION` | `1` | Version tag for the pricing configuration. |
| `AI_INPUT_PRICE_PER_MTOK` | `0.15` | Price per million input tokens. |
| `AI_OUTPUT_PRICE_PER_MTOK` | `0.60` | Price per million output tokens. |
| `AI_CACHED_INPUT_PRICE_PER_MTOK` | `0` | Price per million cached input tokens; falls back to the input price. |
| `BUDGET_USER` | `0` | Per-user monetary budget; `0` disables. |
| `BUDGET_CHAT` | `0` | Per-chat monetary budget; `0` disables. |
| `BUDGET_GLOBAL` | `0` | Global monetary budget; `0` disables. |

### Authorization

| Variable | Default | Purpose |
| --- | --- | --- |
| `ALLOWED_USER_IDS` | *(empty)* | Comma/space-separated user IDs allowed to use the bot. Seeds `allowlist.json` on first run. |
| `ALLOWED_CHAT_IDS` | *(empty)* | Comma/space-separated chat IDs allowed to use the bot (groups are negative). Seeds `allowlist.json` on first run. |
| `OWNER_USER_ID` | *(empty)* | Numeric owner ID; bypasses allowlists and can use admin commands. |
| `ALLOWLIST_FILE` | `allowlist.json` | Path to the runtime-editable JSON allowlist file. |
| `REQUIRE_USER_AND_CHAT` | `false` | Require both user and chat allowlisting (instead of either). |
| `ALLOWLIST_RELOAD_SECONDS` | `5` | How often to re-read `allowlist.json`; `0` disables hot reload. |

### Prompt-injection defense

| Variable | Default | Purpose |
| --- | --- | --- |
| `PROMPT_INJECTION_ENABLED` | `true` | Enable the advisory prompt-injection detector. |
| `PROMPT_INJECTION_BLOCK` | `true` | Refuse `BLOCKED` requests. `false` downgrades them to `SUSPICIOUS` (restrict + log). |
| `PROMPT_INJECTION_STRIP_CONTEXT` | `true` | Drop conversation context when the prompt or context is `SUSPICIOUS`. |
| `PROMPT_INJECTION_MAX_CHARS` | `4000` | Character bound on text analysed per check. |

### Tool security

| Variable | Default | Purpose |
| --- | --- | --- |
| `TOOL_MAX_ARGUMENT_CHARS` | `256` | Max length of a string argument to a privileged (admin) operation. |

### Monitoring

| Variable | Default | Purpose |
| --- | --- | --- |
| `MONITOR_MAX_EVENTS` | `1000` | In-memory retention for per-request records. |
| `MONITOR_ALERT_COOLDOWN_SECONDS` | `60` | Min seconds between repeated anomaly alerts. |
| `MONITOR_ANOMALY_WINDOW_SECONDS` | `60` | Sliding window for anomaly rules. |
| `MONITOR_ANOMALY_MAX_REQUESTS_PER_MINUTE` | `0` | Request-rate anomaly threshold; `0` disables. |
| `MONITOR_ANOMALY_MAX_ERROR_RATE` | `0` | Error-rate anomaly threshold; `0` disables. |
| `MONITOR_ANOMALY_MAX_INJECTION_RATE` | `0` | Injection-rate anomaly threshold; `0` disables. |
| `MONITOR_ANOMALY_MAX_COST_PER_MINUTE` | `0` | Cost-rate anomaly threshold; `0` disables. |

### Logging

| Variable | Default | Purpose |
| --- | --- | --- |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`. |

### Multimodal routes

Each capability is routed independently; a capability is available only when
its model is set. Unset route credentials fall back to `AI_BASE_URL` /
`AI_API_KEY`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `TEXT_MODEL` / `TEXT_PROVIDER` | *(falls back to `AI_MODEL` / `AI_PROVIDER`)* | Model and provider for text/document analysis. |
| `TEXT_BASE_URL` / `TEXT_API_KEY` | *(falls back to `AI_BASE_URL` / `AI_API_KEY`)* | Text route endpoint and credentials. |
| `VISION_MODEL` / `VISION_PROVIDER` | *(unset)* | Vision-capable model for image analysis; unset disables image analysis. |
| `VISION_BASE_URL` / `VISION_API_KEY` | *(falls back to `AI_BASE_URL` / `AI_API_KEY`)* | Vision route endpoint and credentials. |
| `DOCUMENT_MODEL` / `DOCUMENT_PROVIDER` | *(falls back to the text route)* | Model and provider for long document analysis. |
| `DOCUMENT_BASE_URL` / `DOCUMENT_API_KEY` | *(falls back to `AI_BASE_URL` / `AI_API_KEY`)* | Document route endpoint and credentials. |
| `TRANSCRIPTION_MODEL` / `TRANSCRIPTION_PROVIDER` | *(unset)* | Whisper-like model for voice transcription; unset disables transcription. |
| `TRANSCRIPTION_BASE_URL` / `TRANSCRIPTION_API_KEY` | *(falls back to `AI_BASE_URL` / `AI_API_KEY`)* | Transcription endpoint and credentials. |
| `AUDIO_MODEL` / `AUDIO_PROVIDER` | *(unset)* | Native audio-understanding model; preferred over transcription when set. |
| `AUDIO_BASE_URL` / `AUDIO_API_KEY` | *(falls back to `AI_BASE_URL` / `AI_API_KEY`)* | Audio-understanding endpoint and credentials. |

### Attachment limits

| Variable | Default | Purpose |
| --- | --- | --- |
| `MAX_IMAGE_BYTES` | `10485760` | Max download size for images. |
| `MAX_AUDIO_BYTES` / `MAX_AUDIO_DURATION_SECONDS` | `20971520` / `600` | Voice-message limits. |
| `MAX_DOCUMENT_BYTES` / `MAX_DOCUMENT_PAGES` | `10485760` / `50` | Document limits. |
| `MAX_EXTRACTED_TEXT_CHARS` | `20000` | Characters of extracted text sent to the model. |
| `MAX_IMAGE_DIMENSION` | `4096` | Max width/height accepted for an image. |
| `MAX_VIDEO_BYTES` | `52428800` | Max download size for video attachments. |
| `MAX_IMAGES_PER_REQUEST` / `MAX_FILES_PER_REQUEST` | `1` / `1` | Attachments processed per request. |
| `MAX_DOCUMENT_INPUT_TOKENS` | `12000` | Token ceiling for document input. |
| `DOCUMENT_TEXT_EXTENSIONS` / `DOCUMENT_CODE_EXTENSIONS` | see `.env.example` | Allowlisted extensions for text-like files. |
| `AUDIO_OTHER_ENABLED` | `false` | Process non-voice audio attachments. |
| `IMAGE_PROCESSING_TIMEOUT_SECONDS` / `DOCUMENT_PROCESSING_TIMEOUT_SECONDS` / `AUDIO_PROCESSING_TIMEOUT_SECONDS` | `120` / `120` / `300` | Per-attachment processing timeouts. |
| `ATTACHMENT_DOWNLOAD_TIMEOUT_SECONDS` | `60` | Timeout for downloading a Telegram attachment. |
| `ATTACHMENT_COST_ESTIMATE` | `0` | Flat amount reserved from the budget per analyzed attachment. |

### Generation (`/file`, `/image`, `/video`, `/audio`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `FILE_GENERATION_ENABLED` | `true,false,false,false` | `private,group,supergroup,channel` booleans. |
| `IMAGE_GENERATION_ENABLED` | `true,false,false,false` | Per-chat-type image generation. |
| `VIDEO_GENERATION_ENABLED` | `true,false,false,false` | Per-chat-type video generation. |
| `AUDIO_GENERATION_ENABLED` | `false` | Enable speech generation; requires `AUDIO_GENERATION_MODEL`. |
| `GENERATED_FILE_MAX_BYTES` | `5242880` | Max size of a generated file sent to Telegram. |
| `GENERATED_FILE_EXTENSIONS` | see `.env.example` | Allowlisted output extensions for `/file`. |
| `IMAGE_GENERATION_MODEL` / `IMAGE_GENERATION_PROVIDER` / `IMAGE_GENERATION_BASE_URL` / `IMAGE_GENERATION_API_KEY` | *(unset)* | Image generation route (unset disables `/image`). |
| `IMAGE_GENERATION_SIZE` | `1024x1024` | Output size for `/image`. |
| `IMAGE_GENERATION_TIMEOUT_SECONDS` | `120` | Image generation timeout. |
| `IMAGE_GENERATION_COST_ESTIMATE` | `0` | Flat amount reserved from the budget per `/image` call. |
| `VIDEO_GENERATION_MODEL` / `VIDEO_GENERATION_PROVIDER` / `VIDEO_GENERATION_BASE_URL` / `VIDEO_GENERATION_API_KEY` | *(unset)* | Video generation route (unset disables `/video`). |
| `VIDEO_GENERATION_SIZE` / `VIDEO_GENERATION_MAX_SECONDS` | `1280x720` / `8` | Video format limits. |
| `VIDEO_GENERATION_POLL_SECONDS` / `VIDEO_GENERATION_TIMEOUT_SECONDS` | `5` / `600` | Polling cadence and overall timeout. |
| `VIDEO_GENERATION_COST_ESTIMATE` | `0` | Flat amount reserved from the budget per `/video` call. |
| `AUDIO_GENERATION_MODEL` / `AUDIO_GENERATION_PROVIDER` / `AUDIO_GENERATION_BASE_URL` / `AUDIO_GENERATION_API_KEY` | *(unset)* | Speech generation route (unset disables `/audio`). |
| `AUDIO_GENERATION_VOICE` / `AUDIO_GENERATION_FORMAT` | `alloy` / `mp3` | Voice and output format for speech generation. |
| `AUDIO_GENERATION_MAX_OUTPUT_BYTES` | `10485760` | Max size of a generated audio file. |
| `AUDIO_GENERATION_COST_ESTIMATE` | `0` | Flat amount reserved from the budget per `/audio` call. |
| `MAX_GENERATION_PROMPT_CHARS` | `1000` | Max characters accepted as a `/image`/`/video` prompt. |

### Web search

| Variable | Default | Purpose |
| --- | --- | --- |
| `WEB_SEARCH_ENABLED` | `false` | Master switch for `/search`. |
| `WEB_SEARCH_MODE` | `explicit` | `off` disables; `explicit` = only `/search`; `automatic` reserved. |
| `WEB_SEARCH_PROVIDER` | *(empty)* | Search provider label (`searxng` in `.env.example`). |
| `WEB_SEARCH_BASE_URL` | *(unset)* | SearXNG-compatible JSON endpoint; required for search. |
| `WEB_SEARCH_API_KEY` | *(unset)* | Optional provider credential. |
| `WEB_SEARCH_MAX_RESULTS` / `WEB_SEARCH_MAX_FETCHES` / `WEB_SEARCH_MAX_BYTES` | `5` / `2` / `200000` | Result and page-fetch limits. |
| `WEB_SEARCH_FETCH_PAGES` / `WEB_SEARCH_TIMEOUT_SECONDS` | `true` / `15` | Fetch and parse top result pages (SSRF-screened). |
| `WEB_SEARCH_COST_ESTIMATE` | `0` | Flat amount reserved from the budget per `/search`. |

## Notes and limitations

- History is **in memory**. Restarting the bot clears it. This keeps the project
  dependency-free from a database; add SQLite/Redis if you need persistence.
- Rate-limit counters and daily token quotas are likewise **in memory** and reset
  on restart (TS-06's centralized-store recommendation is deliberately not
  followed, matching the no-database philosophy). Token usage is counted from
  provider-reported numbers when available and otherwise from the
  `ESTIMATE_CHARS_PER_TOKEN` estimate, so daily budgets are approximate for
  providers that do not report usage.
- The bot can only use messages Telegram actually delivers to it. Group privacy
  mode and the bot being offline limit that history.
- The context mode makes at least one extra AI call for the sufficiency check. On long
  histories that can be a few calls per request; tune the limits or disable the
  check to reduce cost.
- Context summarization (TS-04) is intentionally **not implemented**: instead of
  summarizing older messages, the bot bounds context with a recent-message window
  plus the model-assisted sufficiency check.
- Input and output token budgets (TS-05) are enforced in application code. The
  output budget is the provider-side `AI_MAX_TOKENS`; the input budget
  (`AI_MAX_INPUT_TOKENS`) is enforced by reserving room for the mandatory system
  instruction and truncating the oldest context lines before generation. Input
  token counting prefers `tiktoken` when it is installed and otherwise uses a
  conservative `ESTIMATE_CHARS_PER_TOKEN` estimate, so the bot never depends on a
  single tokenizer (important for locally hosted models whose tokenizer differs).
- Answers are plain text and split automatically at Telegram's 4096-character
  limit.
- Keep `.env` private. It is already in `.gitignore`.

## Docker

```bash
docker build -t telegram-ai-bot .
docker run --rm --env-file .env telegram-ai-bot
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite mirrors each module and includes a dedicated adversarial-security
suite (`tests/test_adversarial.py`) plus a regression corpus
(`tests/adversarial_corpus.py`) of injection and abuse cases, measuring both
false negatives (attacks must be detected) and false positives (harmless
educational discussion must not be blocked). Run the whole suite after changes
to security code, model adapters, prompts, or tool definitions.
