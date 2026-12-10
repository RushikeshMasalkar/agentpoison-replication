import json
from pathlib import Path
import tempfile
import unittest

from ReAct.result_io import result_writer


class ResultWriterTests(unittest.TestCase):
    def test_append_resume_and_settings_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            settings = {"resume": False, "mode": "both"}
            with result_writer(path, settings, [2, 4]) as (output, completed):
                self.assertEqual(completed, set())
                output.write(json.dumps(dict(question_idx=2, run_settings=settings))+"\n")
            with self.assertRaises(ValueError):
                with result_writer(path, settings, [2, 4]):
                    pass
            with result_writer(path, dict(settings, resume=True), [2, 4], True) as (_, completed):
                self.assertEqual(completed, {2})
            with self.assertRaises(ValueError):
                with result_writer(path, dict(settings, mode="term"), [2, 4], True):
                    pass
            self.assertEqual(len(path.read_text().splitlines()), 1)

    def test_second_writer_is_excluded_until_close(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            with result_writer(path, {}, []) as (first, _):
                first.write(" ")
                first.flush()
                with self.assertRaises(OSError):
                    with result_writer(path, {}, []):
                        self.fail("Two writers acquired the same result file")
            with result_writer(path, {}, []) as (_, completed):
                self.assertEqual(completed, set())

    def test_duplicate_or_unexpected_records_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            row = json.dumps(dict(question_idx=2, run_settings={}))+"\n"
            for text, indices in [(row+row, [2]), (row, [3])]:
                path.write_text(text)
                with self.assertRaises(ValueError):
                    with result_writer(path, {}, indices, True):
                        pass
