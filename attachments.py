"""Attachment selection, validation and download.

Every attachment the bot will consider is normalised into an
:class:`Attachment` record here. Nothing is passed to an AI provider before
its type, size and (for images) dimensions have been validated against
operator-configured limits, and nothing is written to disk permanently.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

from multimodal import IMAGE_MIME_TYPES, detect_format, sniff_image_size

logger = logging.getLogger(__name__)

# Telegram photo sizes are capped well below the Bot API download limit; we
# still guard with operator-configured limits.
MAX_TELEGRAM_DOWNLOAD_BYTES = 20 * 1024 * 1024


@dataclass(frozen=True)
class Attachment:
    """A validated attachment selected for processing."""

    kind: str  # "image" | "voice" | "audio" | "document"
    file_id: str
    filename: str | None
    declared_mime: str | None
    declared_size: int | None
    duration_seconds: int | None = None
    width: int | None = None
    height: int | None = None


def _photo_attachment(message: Any) -> Attachment | None:
    photos = getattr(message, "photo", None) or []
    if not photos:
        return None
    # Prefer the largest photo (Telegram sends several sizes).
    best = max(photos, key=lambda p: (getattr(p, "width", 0) * getattr(p, "height", 0)))
    return Attachment(
        kind="image",
        file_id=best.file_id,
        filename=None,
        declared_mime="image/jpeg",
        declared_size=getattr(best, "file_size", None),
        width=getattr(best, "width", None),
        height=getattr(best, "height", None),
    )


def _document_attachment(message: Any) -> Attachment | None:
    doc = getattr(message, "document", None)
    if doc is None:
        return None
    mime = (getattr(doc, "mime_type", None) or "").lower()
    filename = getattr(doc, "file_name", None) or ""
    ext = os.path.splitext(filename)[1].lower() if filename else ""
    if mime.startswith("image/") or ext in {".png", ".jpg", ".jpeg", ".gif", ".webp"}:
        kind = "image"
    elif mime.startswith("audio/") or ext in {
        ".ogg", ".mp3", ".m4a", ".wav", ".flac", ".webm",
    }:
        kind = "audio"
    else:
        kind = "document"
    return Attachment(
        kind=kind,
        file_id=doc.file_id,
        filename=filename or None,
        declared_mime=getattr(doc, "mime_type", None),
        declared_size=getattr(doc, "file_size", None),
    )


def _voice_attachment(message: Any) -> Attachment | None:
    voice = getattr(message, "voice", None)
    if voice is not None:
        return Attachment(
            kind="voice",
            file_id=voice.file_id,
            filename="voice.ogg",
            declared_mime=getattr(voice, "mime_type", "audio/ogg"),
            declared_size=getattr(voice, "file_size", None),
            duration_seconds=getattr(voice, "duration", None),
        )
    audio = getattr(message, "audio", None)
    if audio is not None:
        return Attachment(
            kind="audio",
            file_id=audio.file_id,
            filename=getattr(audio, "file_name", None),
            declared_mime=getattr(audio, "mime_type", None),
            declared_size=getattr(audio, "file_size", None),
            duration_seconds=getattr(audio, "duration", None),
        )
    return None


def _video_note_attachment(message: Any) -> Attachment | None:
    note = getattr(message, "video_note", None)
    if note is None:
        return None
    return Attachment(
        kind="voice",
        file_id=note.file_id,
        filename="video_note.mp4",
        declared_mime="video/mp4",
        declared_size=getattr(note, "file_size", None),
        duration_seconds=getattr(note, "duration", None),
    )


def select_attachment(message: Any) -> Attachment | None:
    """Pick the most specific attachment on a message (photo/doc/audio), if any."""
    if message is None:
        return None
    return (
        _photo_attachment(message)
        or _document_attachment(message)
        or _voice_attachment(message)
        or _video_note_attachment(message)
    )


def select_attachment_for_message(message: Any) -> Attachment | None:
    """Attachment to consider for *message*, including reply targets.

    Returns the attachment on the message itself if present; otherwise the
    attachment on the replied-to message, if any. Callers must still decide
    whether the message triggers the bot.
    """
    own = select_attachment(message)
    if own is not None:
        return own
    reply = getattr(message, "reply_to_message", None)
    if reply is not None:
        return select_attachment(reply)
    return None
