"""A column with more than MAX_VALUES distinct values is recorded and warned about. Offline."""
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dbprobe import DBProbe  # noqa: E402
from dbprobe import index as index_module  # noqa: E402
from test_core import SCHEMA, letter_encoder, make_db  # noqa: E402


class TruncationTest(unittest.TestCase):
    def _build(self, values, max_values):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(index_module, "MAX_VALUES", max_values):
            db = make_db(tmp, values)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                index = DBProbe(encoder=letter_encoder).build_index(db, SCHEMA)
        return index, caught

    def test_cut_column_is_recorded_and_warned(self):
        index, caught = self._build([f"v{i}" for i in range(8)], 5)
        self.assertEqual(index.truncated, [("hero", "hair")])
        self.assertEqual(len(index), 5)
        self.assertEqual(len(caught), 1)
        self.assertIn("hero.hair", str(caught[0].message))

    def test_column_that_fits_is_not_reported(self):
        index, caught = self._build(["a", "b", "c"], 3)   # exactly MAX_VALUES values: nothing is lost
        self.assertEqual(index.truncated, [])
        self.assertEqual(caught, [])


if __name__ == "__main__":
    unittest.main()
