# Telegram AI Bot

A small Telegram bot with context-aware and no-context modes:

| Trigger | Behaviour |
| --- | --- |
| `@YourBot <question>` (in a group) | Looks backwards through recent chat messages, checks after each chunk whether the collected context is already enough, stops checking as soon as it is, then answers. |
| Any message (in a private chat) | Same context-aware behaviour as the group mention. |
| `/nc <question>` | No-context mode: answers only the current prompt, ignoring all previous messages. |
| `/reset` | Clears the chat's recorded history (private chats only by default). |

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
/nc@YourBot Write a short poem about coffee.
```

In a **private chat**, just type your message — every message is answered with
context, no mention needed. Use `/nc` when you want an answer without context
and `/reset` to clear the conversation history.

You can also reply to a message and use a command or mention:

```text
(reply to a message) @YourBot Summarise this in one sentence
(reply to a message) /nc
```

A context reply starts with the replied message's thread, then expands backwards
through the chat history if the model says more context is needed.

## How the context mode decides how much context is enough

1. If the trigger is a reply, the reply chain is included first.
2. The bot adds previous messages in chunks, newest first.
3. After each chunk it asks the AI:
   "Is this excerpt enough to answer the question?" (`SUFFICIENT` /
   `INSUFFICIENT`).
4. It stops at the first `SUFFICIENT` and sends the final answer.
5. Safety limits stop the search at `CONTEXT_MAX_MESSAGES`,
   `CONTEXT_MAX_CHARS`, or `CONTEXT_MAX_CHECK_ROUNDS`.

Set `CONTEXT_CHECK_WITH_AI=false` to skip the extra checks and simply use the
newest messages.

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

## Authorization

By default the bot **denies everyone**: nobody can use the context mode or `/nc`
until you list their Telegram user IDs in `ALLOWED_USER_IDS`. This stops
strangers who find the bot from spending your AI tokens.

- `ALLOWED_USER_IDS` is a comma/space-separated list of numeric Telegram user
  IDs, e.g. `ALLOWED_USER_IDS=123456789,987654321`.
- If the variable is unset or empty, **no one** is authorized (fail-closed).
- Unauthorized triggers are silently ignored. Their ordinary chat messages are
  still recorded, so an authorized user's context mode can still see the full
  group conversation as context.
- The check is per user, not per chat, so the same allowlist covers both group
  chats and direct messages with the bot.
- To find a user's numeric ID, have them message [@userinfobot](https://t.me/userinfobot)
  (it replies with their ID).

## Configuration

All settings live in `.env` (see `.env.example` for comments).

| Variable | Default | Purpose |
| --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | *(empty)* | BotFather token. Required. |
| `AI_API_KEY` | *(empty)* | AI provider key. Required. |
| `AI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible endpoint. |
| `AI_MODEL` | `gpt-4o-mini` | Model name. |
| `AI_SYSTEM_PROMPT` | helpful group assistant | Base system prompt. |
| `AI_MAX_TOKENS` | `1024` | Max tokens per answer. |
| `AI_TEMPERATURE` | `0.7` | Sampling temperature. |
| `CONTEXT_CHECK_WITH_AI` | `true` | Ask the model whether context is sufficient. |
| `CONTEXT_MAX_MESSAGES` | `60` | Max previous messages considered by the context mode. |
| `CONTEXT_CHUNK_SIZE` | `12` | Messages added per sufficiency check. |
| `CONTEXT_MAX_CHECK_ROUNDS` | `6` | Max sufficiency checks per request. |
| `CONTEXT_MAX_CHARS` | `12000` | Character budget for context. |
| `HISTORY_MAX_MESSAGES` | `300` | Messages kept in memory per chat. |
| `RESET_CHAT_TYPES` | `private` | Comma/space-separated chat types (`private`, `group`, `supergroup`, `channel`) where `/reset` is allowed. |
| `REJECT_WHILE_BUSY` | `true` | Reject new prompts while a chat is busy. |
| `BUSY_NOTICE_COOLDOWN` | `15` | Seconds between busy notices per chat. |
| `USER_COOLDOWN_SECONDS` | `5` | Per-user cooldown after a request finishes. |
| `MAX_CONCURRENT_REQUESTS` | `4` | Max chats using the AI API at once. |
| `ALLOWED_USER_IDS` | *(empty)* | Comma/space-separated user IDs allowed to use the bot. Empty denies everyone. |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`. |

## Notes and limitations

- History is **in memory**. Restarting the bot clears it. This keeps the project
  dependency-free from a database; add SQLite/Redis if you need persistence.
- The bot can only use messages Telegram actually delivers to it. Group privacy
  mode and the bot being offline limit that history.
- The context mode makes at least one extra AI call for the sufficiency check. On long
  histories that can be a few calls per request; tune the limits or disable the
  check to reduce cost.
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
