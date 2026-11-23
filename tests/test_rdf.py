import unittest

from natural.rdf import parse_line, unescape


class RDFTest(unittest.TestCase):
    def test_preserves_unicode_and_decodes_escapes_once(self):
        row = parse_line(r'<http://x/é> <http://p> "München \u00e9 \U0001f600 \\u0041 \"x\""@en .')
        self.assertEqual(row["subject"], "http://x/é")
        self.assertEqual(row["value"], 'München é 😀 \\u0041 "x"')
        self.assertEqual(row["language"], "en")
        row = parse_line('<s> <p> "123"^^<http://www.w3.org/2001/XMLSchema#integer> .')
        self.assertEqual(row["value"], "123")
        self.assertEqual(row["kind"], "literal")

    def test_invalid_escapes_and_partial_lines_fail(self):
        for line in (r'<s> <p> "\q" .', r'<s> <p> "\uD800" .',
                     r'<s> <p> "\U00110000" .', '<s> <p> "partial"@en',
                     r'<s> <p> <http://x/\n> .'):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_line(line)
        self.assertEqual(unescape(r"a\\u0041"), r"a\u0041")
        self.assertIsNone(parse_line("# comment"))
