"""Thin wrapper around an OpenAI-compatible chat completions API."""

from __future__ import annotations

import logging

from openai import AsyncOpenAI

from config import Settings

logger = logging.getLogger(__name__)

PLAIN_TEXT_INSTRUCTION = (
    "Write the answer as plain text suitable for Telegram. "
    "Do not use Markdown tables or complex formatting."
)


def _who(author: str, user_id: int | None) -> str:
    """Render the current message's author, including the numeric ID when known."""
    if user_id is not None:
        return f"{author} (id {user_id})"
    return author


def _parse_sufficiency(response: str) -> bool:
    """Strictly parse the model's SUFFICIENT/INSUFFICIENT answer.

    The context-sufficiency check is structured model output; per TS-02 we
    reject anything that does not match the schema instead of guessing from
    substrings. The first token must be exactly ``SUFFICIENT`` or
    ``INSUFFICIENT`` (case-insensitive, surrounding punctuation stripped).
    """
    tokens = response.strip().split()
    if not tokens:
        raise AIError("The AI returned an empty sufficiency response.")
    verdict = tokens[0].strip(".,;:!?()[]\"'").upper()
    if verdict == "SUFFICIENT":
        return True
    if verdict == "INSUFFICIENT":
        return False
    raise AIError(f"Invalid sufficiency response: {response.strip()[:80]!r}")


class AIError(RuntimeError):
    """Raised when the AI API cannot produce an answer."""


class AIClient:
    def __init__(self, settings: Settings) -> None:
        self._model = settings.ai_model
        self._system_prompt = settings.ai_system_prompt
        self._max_tokens = settings.ai_max_tokens
        self._temperature = settings.ai_temperature
        self._client = AsyncOpenAI(
            api_key=settings.ai_api_key,
            base_url=settings.ai_base_url,
            timeout=60.0,
            max_retries=2,
        )

    async def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> str:
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except Exception as exc:
            logger.exception("AI API request failed")
            raise AIError(str(exc)) from exc

        if not response.choices:
            raise AIError("The AI API returned no choices.")

        content = response.choices[0].message.content
        if not content:
            raise AIError("The AI API returned an empty answer.")
        return content.strip()

    async def answer(
        self,
        prompt: str,
        author: str,
        *,
        context: str | None,
        user_id: int | None = None,
    ) -> str:
        """Generate an answer.

        ``context=None`` means this is a no-context (``/nc``) request.
        A string (possibly empty) means this is a context-mode request.
        """
        who = _who(author, user_id)
        if context is None:
            user_content = (
                "Answer the current message directly. "
                "Do not assume any earlier conversation context.\n\n"
                f"Current message from {who}:\n{prompt}"
            )
        elif context.strip():
            user_content = (
                "Conversation context (oldest to newest):\n"
                f"{context}\n\n"
                f"Current message from {who}:\n{prompt}"
            )
        else:
            user_content = (
                "No earlier conversation messages were available.\n\n"
                f"Current message from {who}:\n{prompt}"
            )

        return await self._chat(
            [
                {
                    "role": "system",
                    "content": f"{self._system_prompt}\n\n{PLAIN_TEXT_INSTRUCTION}",
                },
                {"role": "user", "content": user_content},
            ],
            max_tokens=self._max_tokens,
            temperature=self._temperature,
        )

    async def is_context_sufficient(
        self,
        question: str,
        author: str,
        context: str,
        *,
        user_id: int | None = None,
    ) -> bool:
        """Ask the model whether the gathered context is enough for the context mode."""
        who = _who(author, user_id)
        response = await self._chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You decide whether a chat excerpt contains enough "
                        "information to answer a question. Reply with exactly "
                        "one word: SUFFICIENT or INSUFFICIENT."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question from {who}:\n{question}\n\n"
                        f"Excerpt (oldest to newest):\n{context}\n\n"
                        "Is this excerpt enough to answer the question?"
                    ),
                },
            ],
            max_tokens=8,
            temperature=0.0,
        )

        return _parse_sufficiency(response)
