"""Document and attachment handling.

Two responsibilities:

1. Extract text from user-supplied documents (text/code files, DOCX, PDF)
   without executing anything in them.
2. Produce downloadable files (Markdown, text, code, DOCX, PDF) from
   model-supplied content, with filename sanitisation and a controlled
   output directory.
"""

from __future__ import annotations

import io
import logging
import os
import re
import unicodedata
from pathlib import Path

logger = logging.getLogger(__name__)

MAX_LINE_LENGTH = 4000

try:  # optional dependency, imported lazily so a missing wheel degrades gracefully
    import docx  # type: ignore
except Exception:  # pragma: no cover - import guard
    docx = None  # type: ignore

try:
    from pypdf import PdfReader  # type: ignore
    from pypdf.errors import PdfReadError  # type: ignore
except Exception:  # pragma: no cover - import guard
    PdfReader = None  # type: ignore
    PdfReadError = Exception  # type: ignore


class ExtractionError(RuntimeError):
    """A document could not be decoded or parsed."""


# -- decoding helpers --------------------------------------------------------

def decode_text(data: bytes) -> tuple[str, str]:
    """Decode bytes to text using a documented fallback chain."""
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace"), "utf-8-replace"


def _normalise(text: str, max_chars: int) -> tuple[str, bool]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    truncated = False
    if len(text) > max_chars:
        text = text[:max_chars]
        truncated = True
    lines = [line[:MAX_LINE_LENGTH] for line in text.split("\n")]
    return "\n".join(lines), truncated


def _extract_text_file(data: bytes, max_chars: int) -> tuple[str, dict]:
    text, encoding = decode_text(data)
    text, truncated = _normalise(text, max_chars)
    return text, {"encoding": encoding, "truncated": truncated, "pages": None}


def _extract_docx(data: bytes, max_chars: int) -> tuple[str, dict]:
    if docx is None:
        raise ExtractionError("DOCX support is not available (python-docx is not installed).")
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise ExtractionError(f"Could not read the DOCX file: {exc}") from exc

    parts: list[str] = []
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text)
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))

    text = "\n".join(parts)
    if not text.strip():
        raise ExtractionError("The DOCX file contains no extractable text.")
    text, truncated = _normalise(text, max_chars)
    return text, {"encoding": "docx", "truncated": truncated, "pages": None}


def _extract_pdf(data: bytes, max_chars: int, max_pages: int) -> tuple[str, dict]:
    if PdfReader is None:
        raise ExtractionError("PDF support is not available (pypdf is not installed).")
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:
        raise ExtractionError(f"Could not read the PDF file: {exc}") from exc

    if reader.is_encrypted:
        try:
            result = reader.decrypt("")
        except Exception as exc:
            raise ExtractionError("The PDF is encrypted and cannot be read.") from exc
        if result == 0:
            raise ExtractionError("The PDF is encrypted and cannot be read.")

    total_pages = len(reader.pages)
    parts: list[str] = []
    pages_read = 0
    for index, page in enumerate(reader.pages):
        if index >= max_pages:
            break
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001 - a broken page must not abort the rest
            logger.warning("PDF page %d extraction failed: %s", index + 1, exc)
            page_text = ""
        if page_text.strip():
            parts.append(f"[page {index + 1}]\n{page_text.strip()}")
        pages_read += 1

    text = "\n\n".join(parts)
    if not text.strip():
        raise ExtractionError(
            "The PDF contains no extractable text (it may be scanned images). "
            "OCR is not enabled."
        )
    text, truncated = _normalise(text, max_chars)
    return text, {
        "encoding": "pdf",
        "truncated": truncated,
        "pages": pages_read,
        "total_pages": total_pages,
        "page_limit_reached": total_pages > pages_read,
    }


def extract_text(
    data: bytes,
    ext: str,
    *,
    max_chars: int = 20_000,
    max_pages: int = 50,
) -> tuple[str, dict]:
    """Extract text from a supported document.

    Returns ``(text, meta)``. Raises :class:`ExtractionError` when nothing
    usable can be recovered.
    """
    ext = ext.lower()
    if ext in {".pdf"}:
        return _extract_pdf(data, max_chars, max_pages)
    if ext == ".docx":
        return _extract_docx(data, max_chars)
    if ext in _TEXT_LIKE_EXTENSIONS:
        return _extract_text_file(data, max_chars)
    raise ExtractionError(f"Unsupported document type: {ext or 'unknown'}")


_TEXT_LIKE_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".rst",
    ".py", ".js", ".ts", ".java", ".go", ".rs", ".c", ".cpp", ".h",
    ".json", ".yaml", ".yml", ".toml", ".xml", ".html", ".css", ".sql",
    ".sh", ".diff",
}
DEFAULT_TEXT_EXTENSIONS = frozenset(_TEXT_LIKE_EXTENSIONS)


# -- filename sanitisation ----------------------------------------------------

_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def sanitise_filename(name: str, default: str = "generated") -> str:
    """Return a safe file name: no path components, no control characters."""
    name = unicodedata.normalize("NFKC", name or "")
    name = name.replace("\\", "/").split("/")[-1]
    name = name.strip().strip(".")
    name = _SAFE_CHARS.sub("_", name)
    name = name.strip("._") or default
    if len(name) > 100:
        stem, dot, suffix = name.rpartition(".")
        name = (stem[:90] + (dot + suffix if dot else "")) if dot else name[:100]
    return name


def unique_path(directory: str | Path, filename: str) -> Path:
    """Create a unique path inside ``directory`` without overwriting anything."""
    base = Path(directory)
    base.mkdir(parents=True, exist_ok=True)
    candidate = base / filename
    stem, suffix = candidate.stem, candidate.suffix
    counter = 1
    while candidate.exists():
        candidate = base / f"{stem}-{counter}{suffix}"
        counter += 1
    return candidate


# -- file generation ----------------------------------------------------------


def build_generated_file(
    extension: str,
    content: str,
    *,
    title: str | None = None,
) -> tuple[bytes, str]:
    """Build a file of ``extension`` from model-supplied text ``content``.

    Only deterministic, library-generated formats are produced; the model never
    supplies raw binary. Returns ``(bytes, mimetype)``.
    """
    ext = extension.lower()
    if not ext.startswith("."):
        ext = f".{ext}"

    if ext in {".txt", ".md", ".markdown", ".py", ".js", ".ts", ".java", ".go",
               ".rs", ".c", ".cpp", ".h", ".json", ".yaml", ".yml", ".toml",
               ".xml", ".html", ".css", ".sql", ".sh", ".diff", ".csv"}:
        return content.encode("utf-8"), _mime_for(ext)

    if ext == ".docx":
        if docx is None:
            raise ExtractionError("DOCX generation is not available (python-docx missing).")
        document = docx.Document()
        if title:
            document.add_heading(title, level=1)
        for block in content.split("\n\n"):
            block = block.rstrip("\n")
            if block.strip():
                document.add_paragraph(block)
        buffer = io.BytesIO()
        document.save(buffer)
        return buffer.getvalue(), (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )

    if ext == ".pdf":
        return _build_pdf(content, title), "application/pdf"

    raise ExtractionError(f"Unsupported generated file type: {ext}")


def _mime_for(ext: str) -> str:
    return {
        ".md": "text/markdown",
        ".markdown": "text/markdown",
        ".json": "application/json",
        ".html": "text/html",
        ".xml": "application/xml",
        ".csv": "text/csv",
        ".yaml": "text/yaml",
        ".yml": "text/yaml",
    }.get(ext, "text/plain")


def _build_pdf(content: str, title: str | None) -> bytes:
    try:
        from reportlab.lib.pagesizes import A4  # type: ignore
        from reportlab.lib.units import mm  # type: ignore
        from reportlab.pdfbase import pdfmetrics  # type: ignore
        from reportlab.pdfgen import canvas  # type: ignore
    except Exception as exc:  # pragma: no cover - dependency present in requirements
        raise ExtractionError("PDF generation is not available (reportlab missing).") from exc

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    margin = 20 * mm
    y = height - margin
    pdf.setTitle(title or "Generated document")

    def new_page() -> None:
        nonlocal y
        pdf.showPage()
        pdf.setFont("Helvetica", 10)
        y = height - margin

    if title:
        pdf.setFont("Helvetica-Bold", 16)
        pdf.drawString(margin, y, title[:120])
        y -= 28
    pdf.setFont("Helvetica", 10)
    for raw_line in content.split("\n"):
        for line in _wrap(raw_line, 95) or [""]:
            if y < margin:
                new_page()
            pdf.drawString(margin, y, line)
            y -= 14
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def _wrap(text: str, width: int) -> list[str]:
    if not text:
        return [""]
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        if len(word) > width:
            if current:
                lines.append(current)
                current = ""
            for i in range(0, len(word), width):
                lines.append(word[i:i + width])
            continue
        candidate = f"{current} {word}".strip()
        if len(candidate) > width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines
