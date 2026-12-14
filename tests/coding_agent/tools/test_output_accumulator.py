import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from water_agent.coding_agent.tools.output_accumulator import OutputAccumulator


class OutputAccumulatorTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))

    def test_short_output_does_not_create_a_log(self):
        for data in (b"", b"ok", b"a\nb\n"):
            with self.subTest(data=data):
                acc = OutputAccumulator(max_lines=2, max_bytes=4, log_dir=self.directory)
                acc.append(data)
                acc.append(b"")
                result = acc.finish()
                self.assertEqual(result.text, data.decode().rstrip("\n"))
                self.assertFalse(result.truncated)
                self.assertIsNone(result.log_path)
                self.assertIsNone(result.error)
                self.assertEqual(list(self.directory.iterdir()), [])

    def test_line_overflow_saves_the_prefix_trigger_and_remaining_chunks(self):
        acc = OutputAccumulator(max_lines=2, log_dir=self.directory)
        chunks = [b"one\r", b"\ntwo\r\n", b"three", b"\r\nfour\r\n"]
        for chunk in chunks:
            acc.append(chunk)
        result = acc.finish()

        self.assertEqual(result.text, "three\nfour")
        self.assertTrue(result.truncated)
        self.assertIsNone(result.error)
        self.assertIsInstance(result.log_path, Path)
        self.assertEqual(result.log_path.parent, self.directory)
        self.assertEqual(result.log_path.read_bytes(), b"".join(chunks))
        self.assertEqual(list(self.directory.iterdir()), [result.log_path])

    def test_byte_overflow_preserves_split_utf8(self):
        acc = OutputAccumulator(max_bytes=8, log_dir=self.directory)
        data = "旧完成🙂".encode("utf-8")
        for byte in data:
            acc.append(bytes([byte]))
        result = acc.finish()

        self.assertEqual(result.text, "成🙂")
        self.assertTrue(result.truncated)
        self.assertEqual(result.log_path.read_bytes(), data)

    def test_oversized_first_chunks_use_independent_files(self):
        first = OutputAccumulator(max_bytes=4, log_dir=self.directory)
        second = OutputAccumulator(max_bytes=4, log_dir=self.directory)
        first.append(b"A" * 100000)
        second.append(b"B" * 100000)
        a = first.finish()
        b = second.finish()

        self.assertNotEqual(a.log_path, b.log_path)
        self.assertEqual(a.log_path.read_bytes(), b"A" * 100000)
        self.assertEqual(b.log_path.read_bytes(), b"B" * 100000)
        self.assertEqual((a.text, b.text), ("AAAA", "BBBB"))

    def test_finish_is_repeatable_and_prevents_late_writes(self):
        acc = OutputAccumulator(max_lines=1, log_dir=self.directory)
        acc.append(b"first\nlast")
        result = acc.finish()
        self.assertEqual(acc.finish(), result)
        with self.assertRaises(RuntimeError):
            acc.append(b"late")
        self.assertEqual(result.log_path.read_bytes(), b"first\nlast")

    def test_log_creation_failure_keeps_collecting_the_tail(self):
        blocked = self.directory / "file"
        blocked.write_bytes(b"keep")
        acc = OutputAccumulator(max_lines=1, log_dir=blocked)
        acc.append(b"one\ntwo\n")
        acc.append(b"last")
        result = acc.finish()

        self.assertEqual(result.text, "last")
        self.assertTrue(result.truncated)
        self.assertIsNone(result.log_path)
        self.assertTrue(result.error)
        self.assertEqual(blocked.read_bytes(), b"keep")
