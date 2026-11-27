"""Thin wrapper around an OpenAI-compatible chat completions API."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from openai import AsyncOpenAI

from config import Settings
from token_budget import TokenCounter, truncate_context_to_tokens

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TokenUsage:
    """Token counts for one generation, tracked separately per TS-06."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        if not isinstance(other, TokenUsage):
            return NotImplemented
        return TokenUsage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
        )


ZERO_USAGE = TokenUsage()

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
        self._system_content = f"{settings.ai_system_prompt}\n\n{PLAIN_TEXT_INSTRUCTION}"
        self._max_tokens = settings.ai_max_tokens
        self._max_input_tokens = settings.ai_max_input_tokens
        self._input_token_reserve = settings.input_token_reserve
        self._temperature = settings.ai_temperature
        self._counter = TokenCounter(
            backend=settings.token_counter_backend,
            chars_per_token=settings.estimate_chars_per_token,
        )
        self._client = AsyncOpenAI(
            api_key=settings.ai_api_key,
            base_url=settings.ai_base_url,
            timeout=settings.ai_max_generation_seconds,
            max_retries=2,
        )

    def count_input_tokens(self, messages: list[dict[str, str]]) -> int:
        """Count the complete input for a message list (TS-05 adapter interface)."""
        return self._counter.count_messages(messages)

    @staticmethod
    def _log_usage(response: object) -> None:
        """Record provider-reported usage without logging message content."""
        usage = getattr(response, "usage", None)
        if usage is None:
            logger.info("AI usage not reported by provider")
            return
        logger.info(
            "AI usage: prompt_tokens=%s completion_tokens=%s total_tokens=%s",
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
            getattr(usage, "total_tokens", None),
        )

    def _extract_usage(
        self, response: object, messages: list[dict[str, str]], content: str
    ) -> TokenUsage:
        """Return the provider-reported usage, or a conservative estimate.

        Providers vary in whether they report token counts, so when the numbers
        are absent we fall back to the :class:`TokenCounter` estimate rather than
        silently reporting zero (which would under-count daily quotas).
        """
        usage = getattr(response, "usage", None)
        if usage is not None:
            prompt = getattr(usage, "prompt_tokens", None)
            completion = getattr(usage, "completion_tokens", None)
            if isinstance(prompt, int) and isinstance(completion, int):
                return TokenUsage(input_tokens=prompt, output_tokens=completion)
        return TokenUsage(
            input_tokens=self._counter.count_messages(messages),
            output_tokens=self._counter.count_tokens(content),
        )

    def _build_user_content(self, prompt: str, who: str, context: str | None) -> str:
        """Render the single user message for a request.

        ``context=None`` means a no-context (``/nc``) request; a string means a
        context-mode request (possibly empty).
        """
        if context is None:
            return (
                "Answer the current message directly. "
                "Do not assume any earlier conversation context.\n\n"
                f"Current message from {who}:\n{prompt}"
            )
        if context.strip():
            return (
                "Conversation context (oldest to newest):\n"
                f"{context}\n\n"
                f"Current message from {who}:\n{prompt}"
            )
        return (
            "No earlier conversation messages were available.\n\n"
            f"Current message from {who}:\n{prompt}"
        )

    async def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, TokenUsage]:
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

        usage = self._extract_usage(response, messages, content)
        self._log_usage(response)
        return content.strip(), usage

    async def answer(
        self,
        prompt: str,
        author: str,
        *,
        context: str | None,
        user_id: int | None = None,
    ) -> tuple[str, TokenUsage]:
        """Generate an answer, returning ``(text, usage)``.

        ``context=None`` means this is a no-context (``/nc``) request.
        A string (possibly empty) means this is a context-mode request.

        The conversation context is bounded to the configured input token budget
        (TS-05): mandatory instructions and a fixed reserve are subtracted first,
        and the oldest context lines are dropped until the rest fits.
        """
        who = _who(author, user_id)

        if context is not None:
            # Reserve capacity for the mandatory system instruction, the fixed
            # user wrapper, and provider overhead, then bound the context to the
            # remainder. The "x" placeholder forces the context-mode wrapper so
            # the fixed part is measured at (or slightly above) its real size.
            mandatory = self._counter.count_messages(
                [
                    {"role": "system", "content": self._system_content},
                    {"role": "user", "content": self._build_user_content(prompt, who, "x")},
                ]
            )
            budget = self._max_input_tokens - self._input_token_reserve - mandatory
            if budget < 0:
                raise AIError(
                    "Input token budget is smaller than the mandatory instructions "
                    f"and overhead ({mandatory + self._input_token_reserve} "
                    f"> {self._max_input_tokens})."
                )
            context = truncate_context_to_tokens(context, budget, self._counter)

        messages = [
            {"role": "system", "content": self._system_content},
            {"role": "user", "content": self._build_user_content(prompt, who, context)},
        ]

        # Defensive backstop: never send more input than the configured budget.
        if self._counter.count_messages(messages) > self._max_input_tokens:
            raise AIError("Input exceeds the configured token budget after truncation.")

        return await self._chat(
            messages,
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
    ) -> tuple[bool, TokenUsage]:
        """Ask the model whether the gathered context is enough for the context mode.

        Returns ``(sufficient, usage)`` so callers can account the check's tokens
        against daily quotas (TS-06).
        """
        who = _who(author, user_id)
        response, usage = await self._chat(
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

        return _parse_sufficiency(response), usage
