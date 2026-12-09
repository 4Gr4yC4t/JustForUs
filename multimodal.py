"""Capability routing and multimodal provider adapters.

Implements the routing layer required by the multimodal specification:

- Each task category (``text``, ``vision``, ``document``, ``audio_transcription``,
  ``audio_understanding``, ``image_generation``, ``video_generation``) is bound
  to an explicit provider/model configured by the operator. Nothing about a
  model's capabilities is inferred from its name.
- A route that is not configured, or whose provider is unknown, is reported as
  *unavailable* rather than silently substituted.
- The core bot talks to :func:`resolve_route` and provider adapters only; it never
  assumes a particular provider's HTTP schema.

Adapters use the OpenAI-compatible client because every supported provider in
this project speaks that protocol. Provider-specific behaviour (endpoints,
payload shape, polling) is confined to this module.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI

from config import Settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Capability model
# ---------------------------------------------------------------------------


TASK_TEXT = "text"
TASK_VISION = "vision"
TASK_DOCUMENT = "document"
TASK_AUDIO_TRANSCRIPTION = "audio_transcription"
TASK_AUDIO_UNDERSTANDING = "audio_understanding"
TASK_IMAGE_GENERATION = "image_generation"
TASK_VIDEO_GENERATION = "video_generation"
TASK_AUDIO_GENERATION = "audio_generation"

IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
AUDIO_MIME_TYPES = {
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".wav": "audio/wav",
    ".webm": "audio/webm",
    ".flac": "audio/flac",
}


class RoutingError(RuntimeError):
    """A task cannot be routed (capability/provider not configured)."""


class ProviderError(RuntimeError):
    """A provider call failed or returned something unusable."""


@dataclass(frozen=True)
class TaskRoute:
    task: str
    provider: str
    model: str
    base_url: str
    api_key: str

    @property
    def configured(self) -> bool:
        return bool(self.model)


def _route(settings: Settings, task: str) -> TaskRoute:
    if task == TASK_TEXT:
        return TaskRoute(task, settings.text_provider, settings.text_model,
                         settings.text_base_url, settings.text_api_key)
    if task == TASK_VISION:
        return TaskRoute(task, settings.vision_provider, settings.vision_model,
                         settings.vision_base_url, settings.vision_api_key)
    if task == TASK_DOCUMENT:
        return TaskRoute(task, settings.document_provider, settings.document_model,
                         settings.document_base_url, settings.document_api_key)
    if task == TASK_AUDIO_TRANSCRIPTION:
        return TaskRoute(task, settings.audio_transcription_provider,
                         settings.audio_transcription_model,
                         settings.audio_transcription_base_url,
                         settings.audio_transcription_api_key)
    if task == TASK_AUDIO_UNDERSTANDING:
        return TaskRoute(task, settings.audio_understanding_provider,
                         settings.audio_understanding_model,
                         settings.audio_understanding_base_url,
                         settings.audio_understanding_api_key)
    if task == TASK_IMAGE_GENERATION:
        return TaskRoute(task, settings.image_generation_provider,
                         settings.image_generation_model,
                         settings.image_generation_base_url,
                         settings.image_generation_api_key)
    if task == TASK_VIDEO_GENERATION:
        return TaskRoute(task, settings.video_generation_provider,
                         settings.video_generation_model,
                         settings.video_generation_base_url,
                         settings.video_generation_api_key)
    if task == TASK_AUDIO_GENERATION:
        return TaskRoute(task, settings.audio_generation_provider,
                         settings.audio_generation_model,
                         settings.audio_generation_base_url,
                         settings.audio_generation_api_key)
    raise RoutingError(f"unknown task {task!r}")


def resolve_route(settings: Settings, task: str) -> TaskRoute:
    """Return the configured route for *task* or raise :class:`RoutingError`."""
    route = _route(settings, task)
    if not route.configured:
        raise RoutingError(
            f"No model configured for task {task!r}. "
            f"Set the corresponding *_MODEL environment variable to enable it."
        )
    return route


def configured_tasks(settings: Settings) -> dict[str, bool]:
    return {
        task: _route(settings, task).configured
        for task in (
            TASK_TEXT,
            TASK_VISION,
            TASK_DOCUMENT,
            TASK_AUDIO_TRANSCRIPTION,
            TASK_AUDIO_UNDERSTANDING,
            TASK_IMAGE_GENERATION,
            TASK_VIDEO_GENERATION,
            TASK_AUDIO_GENERATION,
        )
    }


def _make_client(route: TaskRoute, timeout: float) -> AsyncOpenAI:
    if not route.api_key:
        raise RoutingError(f"No API key configured for task {route.task!r}.")
    return AsyncOpenAI(api_key=route.api_key, base_url=route.base_url,
                       timeout=timeout, max_retries=1)


# ---------------------------------------------------------------------------
# Media description helpers
# ---------------------------------------------------------------------------

TEXT_LIKE_EXTENSIONS = frozenset({
    ".txt", ".md", ".markdown", ".rst",
    ".py", ".js", ".ts", ".java", ".go", ".rs", ".c", ".cpp", ".h",
    ".json", ".yaml", ".yml", ".toml", ".xml", ".html", ".css",
    ".sql", ".sh", ".diff",
})


def detect_format(filename: str | None, data: bytes, allowed_exts: set[str]) -> str | None:
    """Return the lower-cased extension to trust for *data*, or ``None``.

    Content inspection wins over the filename; the filename is only consulted
    when the content is not recognised. ``allowed_exts`` is the operator-managed
    allowlist of extensions.
    """
    ext = os.path.splitext(filename or "")[1].lower()
    detected = sniff_format(data)
    if detected is not None:
        return detected if (not allowed_exts or detected in allowed_exts) else None
    if ext and (not allowed_exts or ext in allowed_exts):
        # Text-like formats have no magic bytes; accept the claimed extension
        # only if the payload decodes as text. Binary payloads with an
        # allowlisted-looking filename are rejected here.
        if ext in TEXT_LIKE_EXTENSIONS:
            if _looks_like_text(data):
                return ext
            return None
        # Anything else with an allowlisted extension and no magic bytes is
        # accepted only when it plausibly decodes as text; otherwise we cannot
        # verify it and must refuse.
        if _looks_like_text(data):
            return ext
        return None
    return None


def sniff_format(data: bytes) -> str | None:
    """Identify a file format from magic bytes; ``None`` if unknown."""
    if len(data) < 4:
        if _looks_like_text(data):
            return None
        return None
    if data[:5] == b"%PDF-":
        return ".pdf"
    if data[:4] == b"PK\x03\x04":
        # ZIP container. A real DOCX stores its local file headers near the
        # start and its central directory (which lists every entry, including
        # word/document.xml) at the end. Scan both windows so a minimal-but-
        # valid DOCX is recognised, but cap the scan so hostile archives
        # cannot force unbounded work.
        window = 65536
        markers = (b"word/document.xml", b"[Content_Types].xml")
        if any(m in data[:window] for m in markers):
            return ".docx"
        if len(data) > window and any(m in data[-window:] for m in markers):
            return ".docx"
        return None
    if data[:4] == b"PK\x05\x06" or data[:4] == b"PK\x07\x08":
        return ".zip"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:4] == b"OggS":
        return ".ogg"
    if data[:4] == b"fLaC":
        return ".flac"
    if data[4:8] == b"ftyp":
        brand = data[8:12]
        if brand in (b"M4A ", b"M4B ", b"mp42", b"isom", b"mp41"):
            return ".m4a"
        return ".mp4"
    if data[:3] == b"ID3" or (data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return ".mp3"
    if _looks_like_text(data):
        return None  # let the filename/extension decide among text formats
    return None


def _looks_like_text(data: bytes) -> bool:
    if not data:
        return True
    sample = data[:4096]
    if b"\x00" in sample:
        return False
    try:
        sample.decode("utf-8")
        return True
    except UnicodeDecodeError:
        try:
            sample.decode("latin-1")
            return True
        except UnicodeDecodeError:
            return False


def sniff_image_size(data: bytes) -> tuple[int, int] | None:
    """Return ``(width, height)`` for PNG/JPEG/GIF/WebP, else ``None``."""
    try:
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
        if data[:6] in (b"GIF87a", b"GIF89a"):
            return int.from_bytes(data[6:8], "little"), int.from_bytes(data[8:10], "little")
        if data[:3] == b"\xff\xd8\xff":
            i = 2
            while i + 9 < len(data):
                if data[i] != 0xFF:
                    i += 1
                    continue
                marker = data[i + 1]
                if marker in (0xC0, 0xC1, 0xC2, 0xC3):
                    height = int.from_bytes(data[i + 5:i + 7], "big")
                    width = int.from_bytes(data[i + 7:i + 9], "big")
                    return width, height
                seg_len = int.from_bytes(data[i + 2:i + 4], "big")
                if seg_len < 2:
                    return None
                i += 2 + seg_len
            return None
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            fmt = data[12:16]
            if fmt == b"VP8 ":
                return (
                    int.from_bytes(data[26:28], "little") & 0x3FFF,
                    int.from_bytes(data[28:30], "little") & 0x3FFF,
                )
            if fmt == b"VP8L":
                b0, b1, b2, b3 = data[21], data[22], data[23], data[24]
                width = 1 + (((b1 & 0x3F) << 8) | b0)
                height = 1 + (((b3 & 0x0F) << 10) | (b2 << 2) | ((b1 & 0xC0) >> 6))
                return width, height
            if fmt == b"VP8X":
                width = int.from_bytes(data[24:27], "little") + 1
                height = int.from_bytes(data[27:30], "little") + 1
                return width, height
    except Exception:
        return None
    return None


def data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


# -----------------------------------------------------------------------------
# Adapters
# -----------------------------------------------------------------------------


class ImageGenerationAdapter:
    """Text-to-image via the provider's images endpoint."""

    def __init__(self, settings: Settings, timeout: float = 180.0) -> None:
        self.route = resolve_route(settings, TASK_IMAGE_GENERATION)
        self._client = _make_client(self.route, timeout)

    async def generate(self, prompt: str, *, size: str = "1024x1024") -> tuple[bytes | None, str | None]:
        """Return ``(image_bytes, url)``; exactly one of the two is set."""
        try:
            response = await self._client.images.generate(
                model=self.route.model,
                prompt=prompt,
                n=1,
                size=size,
                response_format="b64_json",
            )
        except Exception as exc:  # noqa: BLE001 - provider SDKs raise many types
            logger.warning(
                "image generation failed provider=%s error=%s",
                self.route.provider,
                type(exc).__name__,
            )
            raise ProviderError("image generation failed") from exc
        data = getattr(response, "data", None) or []
        if not data:
            raise ProviderError("image generation returned no data")
        first = data[0]
        b64 = getattr(first, "b64_json", None)
        if b64:
            try:
                return base64.b64decode(b64), None
            except Exception as exc:  # noqa: BLE001
                raise ProviderError("image provider returned undecodable image data") from exc
        url = getattr(first, "url", None)
        if url:
            return None, url
        raise ProviderError("image generation returned neither b64_json nor a url")


class VideoGenerationAdapter:
    """Text-to-video via an asynchronous job-style provider."""

    def __init__(self, settings: Settings, *, poll_seconds: float = 5.0,
                 max_seconds: float = 600.0, timeout: float = 60.0) -> None:
        self.route = resolve_route(settings, TASK_VIDEO_GENERATION)
        self._client = _make_client(self.route, timeout)
        self.poll_seconds = poll_seconds
        self.max_seconds = max_seconds

    async def create_job(self, prompt: str, *, seconds: int, size: str) -> str:
        try:
            job = await self._client.videos.create(
                model=self.route.model, prompt=prompt, seconds=str(seconds), size=size,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "video job creation failed provider=%s error=%s",
                self.route.provider,
                type(exc).__name__,
            )
            raise ProviderError("video generation could not be started") from exc
        job_id = getattr(job, "id", None)
        if not job_id:
            raise ProviderError("video provider returned no job id")
        return str(job_id)

    async def wait_for_completion(self, job_id: str) -> str:
        import time

        deadline = time.monotonic() + self.max_seconds
        while True:
            try:
                job = await self._client.videos.retrieve(job_id)
            except Exception as exc:  # noqa: BLE001
                raise ProviderError("video status check failed") from exc
            status = getattr(job, "status", "unknown")
            if status == "completed":
                return job_id
            if status in {"failed", "cancelled", "expired"}:
                raise ProviderError(f"video generation {status}")
            if time.monotonic() >= deadline:
                raise ProviderError("video generation timed out")
            await asyncio.sleep(self.poll_seconds)

    async def download(self, job_id: str) -> bytes:
        try:
            response = await self._client.videos.download_content(job_id)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError("video download failed") from exc
        read = getattr(response, "read", None)
        if callable(read):
            data = read()
            if asyncio.iscoroutine(data):
                data = await data
            if data:
                return bytes(data)
        content = getattr(response, "content", None)
        if callable(content):
            content = content()
        if asyncio.iscoroutine(content):
            content = await content
        if isinstance(content, bytes):
            return content
        if hasattr(content, "read"):
            data = content.read()
            return data if isinstance(data, bytes) else bytes(data)
        if isinstance(response, (bytes, bytearray)):
            return bytes(response)
        raise ProviderError("video download produced no bytes")


class SpeechGenerationAdapter:
    """Optional text-to-speech route, independent of audio understanding."""

    def __init__(self, settings: Settings, timeout: float = 180.0) -> None:
        self.route = resolve_route(settings, TASK_AUDIO_GENERATION)
        self._client = _make_client(self.route, timeout)

    async def generate(self, text: str, *, voice: str, response_format: str = "mp3") -> tuple[bytes, str]:
        try:
            response = await self._client.audio.speech.create(
                model=self.route.model,
                voice=voice,
                input=text,
                response_format=response_format,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "speech generation failed provider=%s error=%s",
                self.route.provider, type(exc).__name__,
            )
            raise ProviderError("speech generation failed") from exc
        try:
            data = bytes(response.read())
        except Exception as exc:  # noqa: BLE001
            raise ProviderError("speech provider returned no audio") from exc
        if not data:
            raise ProviderError("speech provider returned empty audio")
        mimes = {"mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac",
                 "flac": "audio/flac", "wav": "audio/wav", "pcm": "application/octet-stream"}
        return data, mimes.get(response_format, "application/octet-stream")


class TranscriptionAdapter:
    """Audio transcription route (OpenAI-compatible /audio/transcriptions).

    Charged against the shared budget at the configured per-attachment flat
    rate when one is set; the AIClient path is not used here because
    transcription is not a chat-completion.
    """

    def __init__(self, settings: Settings, timeout: float = 300.0) -> None:
        self.route = resolve_route(settings, TASK_AUDIO_TRANSCRIPTION)
        self._client = _make_client(self.route, timeout)

    async def transcribe(self, audio_bytes: bytes, *, filename: str = "audio.ogg") -> str:
        import io

        try:
            result = await self._client.audio.transcriptions.create(
                model=self.route.model,
                file=(filename, io.BytesIO(audio_bytes)),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "transcription failed provider=%s error=%s",
                self.route.provider,
                type(exc).__name__,
            )
            raise ProviderError("audio transcription failed") from exc
        text = getattr(result, "text", None)
        if not text:
            raise ProviderError("transcription returned empty text")
        return text.strip()


def build_adapters(settings: Settings) -> dict[str, Any]:
    """Construct adapters for every configured route. Missing routes are absent."""
    adapters: dict[str, Any] = {}
    try:
        adapters[TASK_IMAGE_GENERATION] = ImageGenerationAdapter(
            settings, timeout=settings.image_generation_timeout_seconds
        )
    except RoutingError:
        pass
    try:
        adapters[TASK_VIDEO_GENERATION] = VideoGenerationAdapter(
            settings,
            poll_seconds=settings.video_generation_poll_seconds,
            max_seconds=float(settings.video_generation_timeout_seconds),
            timeout=60.0,
        )
    except RoutingError:
        pass
    try:
        adapters[TASK_AUDIO_TRANSCRIPTION] = TranscriptionAdapter(settings)
    except RoutingError:
        pass
    if settings.audio_generation_enabled:
        try:
            adapters[TASK_AUDIO_GENERATION] = SpeechGenerationAdapter(settings)
        except RoutingError:
            pass
    return adapters
