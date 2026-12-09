"""Tests for document extraction and file generation."""

import io
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from documents import (
    ExtractionError,
    build_generated_file,
    extract_text,
    sanitise_filename,
)


class ExtractTextTests(unittest.TestCase):
    def test_utf8_text(self):
        text, meta = extract_text("héllo\nworld".encode("utf-8"), ".txt", max_chars=1000)
        self.assertEqual(text, "héllo\nworld")
        self.assertFalse(meta["truncated"])

    def test_latin1_fallback(self):
        text, meta = extract_text("café".encode("cp1252"), ".txt", max_chars=1000)
        self.assertEqual(text, "café")

    def test_truncation(self):
        text, meta = extract_text(b"a" * 10000, ".md", max_chars=100)
        self.assertEqual(len(text), 100)
        self.assertTrue(meta["truncated"])

    def test_unsupported_extension(self):
        with self.assertRaises(ExtractionError):
            extract_text(b"data", ".exe", max_chars=100)

    def test_docx_roundtrip(self):
        data, _ = build_generated_file(".docx", "hello docx body", title="T")
        text, meta = extract_text(data, ".docx", max_chars=1000)
        self.assertIn("hello docx body", text)

    def test_pdf_roundtrip(self):
        data, _ = build_generated_file(".pdf", "hello pdf body", title="T")
        text, meta = extract_text(data, ".pdf", max_chars=1000)
        self.assertIn("hello pdf body", text)

    def test_bad_docx_raises(self):
        with self.assertRaises(ExtractionError):
            extract_text(b"not a docx", ".docx", max_chars=100)

    def test_bad_pdf_raises(self):
        with self.assertRaises(ExtractionError):
            extract_text(b"not a pdf", ".pdf", max_chars=100)


class SanitiseFilenameTests(unittest.TestCase):
    def test_path_traversal_removed(self):
        self.assertEqual(sanitise_filename("../../etc/passwd"), "passwd")

    def test_backslash_removed(self):
        self.assertEqual(sanitise_filename("..\\..\\win.ini"), "win.ini")

    def test_unsafe_chars_replaced(self):
        self.assertEqual(sanitise_filename("a b*c?.txt"), "a_b_c_.txt")

    def test_leading_dots_stripped(self):
        self.assertEqual(sanitise_filename(".hidden"), "hidden")

    def test_empty_falls_back(self):
        self.assertEqual(sanitise_filename("...", "fallback"), "fallback")


class BuildFileTests(unittest.TestCase):
    def test_markdown(self):
        data, mime = build_generated_file(".md", "# Title\n\nbody")
        self.assertEqual(mime, "text/markdown")
        self.assertIn(b"# Title", data)

    def test_code_file(self):
        data, mime = build_generated_file(".py", "print('hi')\n")
        self.assertEqual(mime, "text/plain")
        self.assertEqual(data, b"print('hi')\n")

    def test_unsupported_extension(self):
        with self.assertRaises(ExtractionError):
            build_generated_file(".exe", "nope")

    def test_pdf_is_pdf(self):
        data, mime = build_generated_file(".pdf", "hello")
        self.assertEqual(mime, "application/pdf")
        self.assertTrue(data.startswith(b"%PDF"))

    def test_docx_is_zip(self):
        data, mime = build_generated_file(".docx", "hello")
        self.assertTrue(data.startswith(b"PK\x03\x04"))
        self.assertIn("wordprocessingml", mime)


if __name__ == "__main__":
    unittest.main()
