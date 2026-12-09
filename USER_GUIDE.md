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

Replies to any message with a trigger above to include that message as context.

ATTACHMENTS:
Send a photo/document/voice — the bot will analyze it when triggered.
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

Replies to any message whether with a trigger above or not. 

ATTACHMENTS:
Send a photo/document/voice with a caption/question — the bot will analyze it.
Send a file with no caption and the bot will ask what you want to know.
Reply to an attachment with an agent call to ask about it.

FORWARDED MESSAGES:
Forward a message to the bot, then send a follow-up like "summarize this" or "translate this".
The bot won't auto-reply to forwards — it waits for your instruction.

NOTES:
- Every message you send is answered (no @-mention needed).
- You must be allowlisted by the admin to use the bot.
```

---

## Для групп (Russian)

```
В этой группе есть ИИ-ассистент бот. Как пользоваться:

ТРИГГЕРЫ (в группах нужно @-упоминать бота):
@BotName <вопрос>        → Ответ с учётом недавнего контекста чата (итеративно, останавливается когда достаточно)
/ac <вопрос>             → Ответ с учётом ВСЕЙ доступной истории чата (без итеративных проверок)
/nc <вопрос>             → Ответ без контекста (только текущий промпт)
/reset                   → Очистить историю этого чата (если включено)
/image <промпт>          → Сгенерировать изображение (если включено)
/video <промпт>          → Сгенерировать видео (если включено)
/file <имя.ext> <текст>  → Сгенерировать документ (если включено)
/search <запрос>         → Веб-поиск с источниками (если включено)
/audio <текст>           → Сгенерировать речь (если включено)

Отвечает на любое сообщение с одним из триггеров выше.

ВЛОЖЕНИЯ:
Отправьте фото/документ/голосовое с подписью или вопросом — бот проанализирует его при срабатывании триггера.
Ответьте на сообщение вызовом агента, чтобы спросить о нём.

ПРИМЕЧАНИЯ:
- Бот читает только сообщения, где его @-упомянули (или ответы на его триггеры).
- Обычные сообщения в группе записываются для контекста, но бот молчит.
- Пересланные сообщения работают нормально.
- Вы должны быть в списке разрешённых (allowlist) администратора, чтобы пользоваться ботом.
```

---

## Для личных чатов (Russian)

```
В этом личном чате есть ИИ-ассистент бот. Как пользоваться:

ТРИГГЕРЫ (в личке просто пишите):
<ваше сообщение>         → Ответ с учётом недавнего контекста чата (итеративно, останавливается когда достаточно)
/ac <вопрос>             → Ответ с учётом ВСЕЙ доступной истории чата (без итеративных проверок)
/nc <вопрос>             → Ответ без контекста (только текущий промпт)
/reset                   → Очистить историю этого чата
/image <промпт>          → Сгенерировать изображение (если включено)
/video <промпт>          → Сгенерировать видео (если включено)
/file <имя.ext> <текст>  → Сгенерировать документ (если включено)
/search <запрос>         → Веб-поиск с источниками (если включено)
/audio <текст>           → Сгенерировать речь (если включено)

ОТВЕТЫ:
Ответьте на любое сообщение с триггером выше, чтобы включить его в контекст.

ВЛОЖЕНИЯ:
Отправьте фото/документ/голосовое с подписью/вопросом — бот проанализирует его.
Отправьте файл без подписи — бот спросит, что с ним делать.
Ответьте на вложение вопросом, чтобы спросить о нём.

ПЕРЕСЛАННЫЕ СООБЩЕНИЯ:
Перешлите сообщение боту, затем отправьте следом инструкцию вроде "саммаризируй это" или "переведи это".
Бот не отвечает на пересланные сообщения автоматически — он ждёт вашей инструкции.

ПРИМЕЧАНИЯ:
- Каждое ваше сообщение получает ответ (нет нужды @-упоминать бота).
- Вы должны быть в списке разрешённых (allowlist) администратора, чтобы пользоваться ботом.
```