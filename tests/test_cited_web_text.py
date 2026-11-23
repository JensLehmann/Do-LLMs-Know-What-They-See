import unittest

from natural.cited_web_text import extract


class CitedWebTextTests(unittest.TestCase):
    def test_script_style_and_vector_text_do_not_enter_reference_prose(self):
        raw = b"""<title>Source &amp; title</title><script>invented relation</script>
        <style>not prose</style><svg><text>vector label</text></svg>
        <article><h1>A heading</h1><p>First <b>real</b> sentence.</p>
        <p>Car<span>acas</span> &amp; Paris</p></article>"""
        result = extract(raw, "text/html; charset=utf-8")
        self.assertEqual(result["title"], "Source & title")
        self.assertIn("First real sentence.\nCaracas & Paris", result["text"])
        for excluded in ("invented relation", "not prose", "vector label"):
            self.assertNotIn(excluded, result["text"])

    def test_declared_encoding_is_used_and_invalid_bytes_are_not_silently_replaced(self):
        result = extract('<p>École d’art</p>'.encode("cp1252"), "text/html; charset=ISO-8859-1")
        self.assertEqual(result["text"], "École d’art")
        with self.assertRaises(UnicodeDecodeError):
            extract(b"<p>\xff</p>", "text/html; charset=utf-8")

    def test_json_is_literal_data_and_access_titles_remain_explicit(self):
        result = extract(b'{"publisher":"A Press","year":1990}', "application/json")
        self.assertIn('"publisher": "A Press"', result["text"])
        access = extract(b"<title>Just a moment...</title><p>Challenge</p>", "text/html")
        self.assertTrue(access["possible_access_page"])
        with self.assertRaises(ValueError):
            extract(b"binary", "image/png")


if __name__ == "__main__":
    unittest.main()
