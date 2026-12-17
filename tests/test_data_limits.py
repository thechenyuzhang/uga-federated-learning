"""Offline upload checks. No model or ASGI server is needed."""
import unittest

from backend.data import parse_dataset


class DatasetLimits(unittest.TestCase):
    def test_duplicate_column_and_extra_values(self):
        rows = b"ask,one,two\n" * 6
        with self.assertRaisesRegex(ValueError, "single column"):
            parse_dataset(b"instruction,response,response\n" + rows, "a.csv")
        with self.assertRaisesRegex(ValueError, "more fields"):
            parse_dataset(b"instruction,response\n" + rows, "a.csv")

    def test_csv_boundary_and_quoted_comma(self):
        csv = "instruction,response\n" + "".join(
            f'ask {i},"one,two"\n' for i in range(500)
        )
        rows = parse_dataset(csv.encode("utf-8-sig"), "a.csv")
        self.assertEqual(len(rows), 500)
        self.assertEqual(rows[0]["response"], "one,two")
        with self.assertRaisesRegex(ValueError, "6 to 500"):
            parse_dataset((csv + "extra,three\n").encode(), "a.csv")

    def test_stop_after_limit_before_decoding_more_json(self):
        data = b'{"instruction":"q","response":"a"}\n' * 501 + b'broken\n'
        with self.assertRaisesRegex(ValueError, "6 to 500"):
            parse_dataset(data, "a.jsonl")
