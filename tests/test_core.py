"""Runs without the embedding model: a stand-in encoder keeps the test offline."""
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dbprobe import DBProbe  # noqa: E402
from dbprobe.spans import question_spans  # noqa: E402

SCHEMA = {"db_id": "t", "table_names_original": ["hero"],
          "column_names_original": [[-1, "*"], [0, "id"], [0, "hair"]],
          "column_types": ["text", "number", "text"]}


def flat_encoder(texts):
    return np.ones((len(texts), 4), dtype=np.float32) / 2


class CoreTest(unittest.TestCase):
    def test_spans_skip_lone_stopwords(self):
        spans = question_spans("How many heroes with blonde hair?")
        self.assertIn("blonde hair", spans)
        self.assertNotIn("with", spans)

    def test_similar_value_is_kept_and_top_k_applies(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "t.sqlite"
            con = sqlite3.connect(db)
            con.execute("CREATE TABLE hero(id INTEGER, hair TEXT)")
            con.executemany("INSERT INTO hero VALUES(?, ?)",
                            enumerate(["Black"] * 3 + ["Brown"] * 2 + ["Blond", "Red", "Green", "Blue", " "]))
            con.commit()
            con.close()
            probe = DBProbe(encoder=flat_encoder, top_k=2)
            hint = probe.hint(probe.build_index(db, SCHEMA), "heroes with blonde hair")
        self.assertIn("Blond", hint)   # frequent "Black" may rank above it
        self.assertEqual(hint.count("|"), 1)


if __name__ == "__main__":
    unittest.main()
