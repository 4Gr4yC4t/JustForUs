# AGENTS.md

Guidance for AI agents working in this repository.

## What this project is

A Telegram bot with context-aware and no-context modes, plus multimodal capabilities:

| Trigger | Behaviour |
| --- | --- |
| `@bot <question>` (groups) / any message (private) | Context-aware: gathers recent chat context, checks sufficiency, answers. |
| `/ai <question>` | Context-aware alias (shorter than mention, works in groups). |
| `/nc <question>` | No-context mode: answers only the current prompt. |
| `/reset` | Clears the chat's recorded history (chat types via `RESET_CHAT_TYPES`). |
| `/image <prompt>` | Generate an image (if enabled for this chat type). |
| `/video <prompt>` | Generate a video (async job, if enabled for this chat type). |
| `/file <name.ext> <prompt>` | Generate a document (text/code/DOCX/PDF). |
| `/search <query>` | Web search with cited sources (if enabled). |
| `/audio` / `/speech <text>` | Generate speech audio (TTS, if enabled). |

In groups the bot stays silent for non-trigger messages; it only records them for context.

- **Python 3.10+** (Docker image uses 3.12).
- Single async process, **all state in memory** (restart clears history).
- Async I/O via `asyncio` and `python-telegram-bot` (v21).
- AI via any **OpenAI-compatible** chat-completions API (`openai` client ≥2.0 for video/speech).

## Commands

```bash
# Run (requires .env with TELEGRAM_BOT_TOKEN and AI_API_KEY)
python bot.py

# Tests (unittest, not pytest)
python -m unittest discover -s tests -v

# Docker
docker build -t telegram-ai-bot .
docker run --rm --env-file .env telegram-ai-bot
```

## Module map

| File | Responsibility |
| --- | --- |
| `bot.py` | Entry point, update handler, answer sending. |
| `config.py` | `Settings` frozen dataclass, loaded from `.env` via `Settings.from_env()`. |
| `access.py` | `AllowlistStore`, `authorize()` policy, owner admin command parsing. |
| `ai_client.py` | `AIClient` wrapper over `openai.AsyncOpenAI`; raises `AIError`. |
| `attachments.py` | Attachment selection, validation, download. |
| `documents.py` | Document extraction (PDF/DOCX/text/code) and file generation. |
| `websearch.py` | Web search provider + bounded page fetch with SSRF protection. |
| `multimodal.py` | Capability routing, provider adapters (vision, document, audio, image/video/speech generation). |
| `context.py` | `ContextManager` bounded context assembly (selection, sufficiency loop). |
| `history.py` | `ChatHistory` in-memory per-chat ring buffer; `ChatMessage` dataclass. |
| `spam_guard.py` | `SpamGuard`: busy gating, per-user cooldown, global semaphore. |
| `rate_limit.py` | `RateLimiter` (frequency, concurrency, daily tokens, emergency shutdown). |
| `finance.py` | `Pricing`, `FinancialBudget` (atomic cost reservation/reconciliation), `BudgetExceeded`. |
| `tool_security.py` | `ToolRegistry`, `ToolGate` (allowlist, schema validation, authorization, audit). |
| `monitoring.py` | `Monitor`, `MetricsStore`, `AnomalyDetector` (per-request records, aggregates, alerts). |
| `profiles.py` | `ProfileManager`, `Profile`, resolver (named security profiles). |
| `prompt_injection.py` | `PromptInjectionDetector` (advisory detection, `SAFE`/`SUSPICIOUS`/`BLOCKED` outcomes). |
| `token_budget.py` | `TokenCounter`, `truncate_context_to_tokens` (tiktoken/char fallback, per-message overhead). |
| `utils.py` | `parse_trigger`, `split_message`, `format_transcript`, `estimate_tokens`. |
| `tests/` | `unittest` suites mirroring the modules above. |

> **Note:** This module map intentionally avoids referencing `TSs/*` documents (e.g., TS-01, TS-04, TS-06, etc.) because those specification documents are temporary and gitignored. All design rationale lives in the code, docstrings, and this `AGENTS.md`.

## Request flow

1. `on_message` (in `bot.py`) ignores edited messages and bot-authored messages.
2. `parse_trigger` finds the first `/nc` or `/reset` command, then an `@bot`
   mention, and finally (in a private chat) treats any message as a trigger.
3. Non-trigger text (groups) is recorded into `ChatHistory` and ignored.
4. `SpamGuard.try_begin` atomically reserves the request or returns a
   `"busy"` / `"cooldown"` rejection. Rejections send at most one notice per
   cooldown window.
5. Accepted request: recorded to history, then run under a per-chat
   `asyncio.Lock`. For the context mode, `ContextManager.build` walks history
   newest-first, checking sufficiency after each chunk; for `/nc`, no context
   is gathered.
6. `RateLimiter.reserve` checks request frequency, per-user concurrency, daily
   token budgets, and the emergency shutdown; on rejection the busy slot is
   released via `SpamGuard.cancel` and a notice is sent. After generation,
   `RateLimiter.account` debits actual token usage (the sufficiency checks
   included).
7. `AIClient.answer` generates the reply; the answer is stored back into history.
   Before each model call (sufficiency checks included), `AIClient._chat`
   reserves the worst-case cost against the `FinancialBudget` and reconciles it
   against actual usage afterwards, raising `BudgetExceeded` (handled in
   `bot.py` with a neutral notice) when the budget cannot fit.

Shared singletons (`settings`, `history`, `ai`, `context`, `chat_locks`,
`spam_guard`, `rate_limiter`, `budget`, `tool_gate`, `monitor`, `profiles`) live
in `application.bot_data`, set up in `main()`. Owner admin commands are routed
through the `tool_gate` for allowlist/schema validation, authorization,
and audit before they mutate state.

## Concurrency & safety invariants

- `SpamGuard.try_begin`/`finish` are **synchronous on purpose** so the
  check-and-reserve step is atomic in the event loop. Do not make them async.
- The AI semaphore is created lazily in `SpamGuard.semaphore` so it binds to the
  running event loop.
- Per-chat `asyncio.Lock` serializes requests within a chat; the global
  semaphore caps AI calls across all chats.
- Rejected prompts are **not** added to chat context.

## Configuration

All settings come from environment variables, documented in `README.md` and
implemented in `config.py` (with typed helpers `_env`, `_int_env`, `_float_env`,
`_bool_env`). When adding a setting:

1. Add a field to the `Settings` dataclass.
2. Populate it in `Settings.from_env()`.
3. Document it in the README configuration table and in `.env.example`.

## Code conventions

- `from __future__ import annotations` at the top of every module.
- Full type hints; dataclasses (`frozen=True` for immutable value types).
- Module-level `logger = logging.getLogger(__name__)`; log via that logger.
- Async functions use `async`/`await`; `AIClient` raises `AIError` on any API
  failure rather than leaking `openai` exceptions.
- Tests use `unittest` (not pytest) with lightweight `SimpleNamespace` fakes for
  Telegram messages and AI clients. Run them after any behavior change. The
  adversarial suite (`tests/test_adversarial.py`) and its regression
  corpus (`tests/adversarial_corpus.py`) must be extended whenever a new
  injection/abuse case is identified.

## Gotchas

- History is in memory only; there is no database. Persistence is explicitly
  out of scope unless the user asks for it. **Exception:** the
  allowlist persists in `allowlist.json` (runtime-editable, gitignored); this
  is the one piece of durable state, added because revocation and runtime
  updates need to survive restarts.
- The bot can only use messages Telegram actually delivers to it (group privacy
  mode limits this).
- The context mode makes at least one extra AI call for the sufficiency check.
- `.env.example` is committed and explicitly un-ignored via `!.env.example` in
  `.gitignore`; keep it in sync with `config.py` whenever a setting is added or
  changed.
- Keep `.env` out of the repo; it contains secrets.
