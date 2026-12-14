import unittest

from water_agent.coding_agent.tools.output_tail import OutputTail


class OutputTailTests(unittest.TestCase):
    def test_empty_output_and_split_utf8_and_crlf(self):
        tail = OutputTail()
        self.assertEqual(tail.snapshot(), ("", False))
        for byte in "开始\r\n完成🙂\r\n".encode("utf-8"):
            tail.append(bytes([byte]))
        self.assertEqual(tail.snapshot(), ("开始\n完成🙂", False))

    def test_line_limit_keeps_latest_lines_across_chunks(self):
        tail = OutputTail(max_lines=2, max_bytes=32)
        tail.append("开始\n测".encode())
        tail.append("试\n失败".encode())
        self.assertEqual(tail.snapshot(), ("测试\n失败", True))
        self.assertEqual(tail.snapshot(), ("测试\n失败", True))

    def test_exact_limits_and_cut_on_line_boundary(self):
        tail = OutputTail(max_lines=2, max_bytes=4)
        tail.append(b"a\nb\n")
        self.assertEqual(tail.snapshot(), ("a\nb", False))
        tail.append(b"c\n")
        self.assertEqual(tail.snapshot(), ("b\nc", True))

    def test_byte_limit_drops_partial_line_before_complete_lines(self):
        tail = OutputTail(max_bytes=8)
        tail.append(b"long-prefix\nok\nend")
        self.assertEqual(tail.snapshot(), ("ok\nend", True))

    def test_oversized_line_keeps_complete_utf8_characters(self):
        tail = OutputTail(max_bytes=8)
        tail.append(("旧" * 100000 + "完成🙂").encode())
        self.assertEqual(tail.snapshot(), ("成🙂", True))
        tail.append(b"\nok")
        self.assertEqual(tail.snapshot(), ("ok", True))

    def test_defaults_bound_both_lines_and_bytes(self):
        tail = OutputTail()
        tail.append(b"first\n" + b"x\n" * 2000)
        self.assertEqual(tail.snapshot(), ("\n".join(["x"] * 2000), True))
        tail.append(b"y" * 51201)
        self.assertEqual(tail.snapshot(), ("y" * 51200, True))

    def test_invalid_limits(self):
        for name in ("max_lines", "max_bytes"):
            for value in (0, -1, 1.5, True):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        OutputTail(**{name: value})
