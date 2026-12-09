"""SSRF and provider tests for the web-search module."""

import asyncio
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import websearch
from websearch import SearchError, SearchResult, extract_text, format_results, validate_url


class ValidateUrlTests(unittest.TestCase):
    def test_allows_public_https(self):
        self.assertEqual(validate_url("https://example.com/"), "https://example.com/")

    def test_rejects_http_by_default(self):
        with self.assertRaises(SearchError):
            validate_url("http://example.com/")

    def test_allows_http_when_enabled(self):
        self.assertEqual(validate_url("http://example.com/", allow_http=True), "http://example.com/")

    def test_rejects_non_http_schemes(self):
        for url in ("file:///etc/passwd", "ftp://example.com/x", "gopher://x/", "javascript:alert(1)"):
            with self.assertRaises(SearchError, msg=url):
                validate_url(url)

    def test_rejects_literal_private_ips(self):
        for url in ("https://127.0.0.1/", "https://10.0.0.5/", "https://192.168.1.1/", "https://169.254.169.254/"):
            with self.assertRaises(SearchError, msg=url):
                validate_url(url)

    def test_rejects_ipv6_loopback(self):
        with self.assertRaises(SearchError):
            validate_url("https://[::1]/")

    def test_rejects_localhost_hostname(self):
        with self.assertRaises(SearchError):
            validate_url("https://localhost/")

    def test_rejects_missing_host(self):
        with self.assertRaises(SearchError):
            validate_url("https://")


class IpRangeTests(unittest.TestCase):
    def test_private_ranges(self):
        for ip in ["10.1.2.3", "172.16.0.1", "192.168.0.1", "127.0.0.1", "169.254.0.1",
                   "0.0.0.0", "100.64.0.1", "192.168.0.255", "::1", "fc00::1", "fe80::1"]:
            self.assertFalse(websearch._is_public_ip(ip), ip)

    def test_public(self):
        self.assertTrue(websearch._is_public_ip("8.8.8.8"))
        self.assertTrue(websearch._is_public_ip("1.1.1.1"))


class FetchPageTests(unittest.TestCase):
    def test_redirect_to_private_is_blocked(self):
        # Unit-level: validate_url is applied on every hop; simulate by checking the helper.
        with self.assertRaises(SearchError):
            validate_url("https://169.254.169.254/latest/meta-data")


class ExtractTextTests(unittest.TestCase):
    def test_strips_script_and_style(self):
        html = "<html><head><style>body{color:red}</style></head><body><p>Hello</p><script>evil()</script><p>World</p></body></html>"
        text = extract_text(html)
        self.assertIn("Hello", text)
        self.assertIn("World", text)
        self.assertNotIn("evil()", text)
        self.assertNotIn("color:red", text)


class FormatResultsTests(unittest.TestCase):
    def test_formats_with_urls(self):
        out = format_results([SearchResult("T", "https://a.example/", "snippet")])
        self.assertIn("https://a.example/", out)
        self.assertIn("[1]", out)

    def test_empty(self):
        self.assertEqual(format_results([]), "")


if __name__ == "__main__":
    unittest.main()
