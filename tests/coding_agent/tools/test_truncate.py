import unittest

from water_agent.coding_agent.tools.truncate import HeadResult, truncate_head


class TruncateHeadTests(unittest.TestCase):
    def test_empty_input_and_empty_items_are_distinct(self):
        self.assertEqual(truncate_head([], limit=1), HeadResult("", 0, None))
        self.assertEqual(truncate_head([""], limit=1), HeadResult("", 1, None))
        self.assertEqual(truncate_head(["", ""], limit=2, max_bytes=1), HeadResult("\n", 2, None))

    def test_exact_count_and_utf8_bytes_do_not_trigger_a_notice(self):
        result = truncate_head(iter(["甲", "乙"]), limit=2, max_bytes=7)
        self.assertEqual(result, HeadResult("甲\n乙", 2, None))

    def test_separator_is_counted_only_between_items(self):
        for size, expected in ((4, HeadResult("a", 1, "bytes")), (5, HeadResult("a中b", 2, None))):
            with self.subTest(size=size):
                result = truncate_head(["a", "b"], limit=3, separator="中", max_bytes=size)
                self.assertEqual(result, expected)

    def test_preserves_file_line_endings_and_rejects_oversized_first_item(self):
        lines = ["甲\n", "乙\n", "丙"]
        result = truncate_head(lines, limit=3, separator="", max_bytes=7)
        self.assertEqual(result, HeadResult("甲\n", 1, "bytes"))
        self.assertEqual(truncate_head(["🙂"], limit=1, max_bytes=3), HeadResult("", 0, "bytes"))

    def test_never_consumes_past_the_first_omitted_item(self):
        def items():
            yield "x"
            yield "y"
            self.fail("Read beyond the first omitted item")

        self.assertEqual(truncate_head(items(), limit=1, max_bytes=1), HeadResult("x", 1, "limit"))
        self.assertEqual(truncate_head(items(), limit=3, max_bytes=2), HeadResult("x", 1, "bytes"))

    def test_limits_must_be_positive_integers(self):
        for name in ("limit", "max_bytes"):
            for value in (0, -1, True, 1.5, "3", None):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    truncate_head([], **{"limit": 2, name: value})
