# User Guide for Admins to Share

Copy the appropriate block below and send it to your group or private chat.

---

## For Groups

```
This group has an AI assistant bot. Here's how to use it:

TRIGGERS (in groups, you must @-mention the bot):
@BotName <question>      → Answer using recent chat context (iterative, stops when enough)
/ac <question>           → Answer using ALL available chat history (no iterative checks)
/nc <question>           → Answer without any context (single prompt only)
/reset                   → Clear this chat's recorded history (if enabled)
/image <prompt>          → Generate an image (if enabled)
/video <prompt>          → Generate a video (if enabled)
/file <name.ext> <text>  → Generate a document (if enabled)
/search <query>          → Web search with sources (if enabled)
/audio <text>            → Generate speech audio (if enabled)

REPLIES:
Reply to any message with a trigger above to include that message as context.

ATTACHMENTS:
Send a photo/document/voice with a caption or question — the bot will analyze it when triggered.
Reply to an attachment with a question to ask about it.

NOTES:
- The bot only reads messages that @-mention it (or replies to its triggers).
- Plain group chatter is recorded for context but the bot stays silent.
- Forwarded messages work normally.
- You must be allowlisted by the admin to use the bot.
```

---

## For Private Chats

```
This private chat has an AI assistant bot. Here's how to use it:

TRIGGERS (in private chat, just type):
<your message>           → Answer using recent chat context (iterative, stops when enough)
/ac <question>           → Answer using ALL available chat history (no iterative checks)
/nc <question>           → Answer without any context (single prompt only)
/reset                   → Clear this chat's recorded history
/image <prompt>          → Generate an image (if enabled)
/video <prompt>          → Generate a video (if enabled)
/file <name.ext> <text>  → Generate a document (if enabled)
/search <query>          → Web search with sources (if enabled)
/audio <text>            → Generate speech audio (if enabled)

REPLIES:
Reply to any message with a trigger above to include that message as context.

ATTACHMENTS:
Send a photo/document/voice with a caption/question — the bot will analyze it.
Send a file with no caption and the bot will ask what you want to know.
Reply to an attachment with a question to ask about it.

FORWARDED MESSAGES:
Forward a message to the bot, then send a follow-up like "summarize this" or "translate this".
The bot won't auto-reply to forwards — it waits for your instruction.

NOTES:
- Every message you send is answered (no @-mention needed).
- You must be allowlisted by the admin to use the bot.
```