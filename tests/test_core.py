"""Runs without the embedding model: a stand-in encoder keeps the test offline."""
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dbprobe import DBProbe  # noqa: E402
from dbprobe.index import ValueIndex  # noqa: E402
from dbprobe.spans import question_spans  # noqa: E402

SCHEMA = {"db_id": "t", "table_names_original": ["hero"],
          "column_names_original": [[-1, "*"], [0, "id"], [0, "hair"]],
          "column_types": ["text", "number", "text"]}


def flat_encoder(texts):
    return np.ones((len(texts), 4), dtype=np.float32) / 2


def letter_encoder(texts):
    """Offline stand-in that is not constant: unit-length letter counts, so similar spellings are close."""
    out = np.zeros((len(texts), 26), dtype=np.float32)
    for i, text in enumerate(texts):
        for ch in text.lower():
            if "a" <= ch <= "z":
                out[i, ord(ch) - 97] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def make_db(tmp, values, extra_column=False):
    db = Path(tmp) / "t.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE hero(id INTEGER, hair TEXT)")
    con.executemany("INSERT INTO hero VALUES(?, ?)", list(enumerate(values)))
    con.commit()
    con.close()
    return db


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

    def test_similarity_scores_pick_the_closest_value_over_a_frequent_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = make_db(tmp, ["Black"] * 5 + ["Brown"] * 4 + ["Blond"] + ["Red"] * 2)
            probe = DBProbe(encoder=letter_encoder, top_k=1)
            self.assertEqual(probe.hint(probe.build_index(db, SCHEMA), "heroes with blonde hair"),
                             "hero.hair: Blond")

    def test_empty_and_blank_columns_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = make_db(tmp, [None, None, "  "])
            probe = DBProbe(encoder=letter_encoder)
            index = probe.build_index(db, SCHEMA)
            self.assertEqual(len(index), 0)
            self.assertEqual(probe.hint(index, "heroes with blonde hair"), "")

    def test_values_differing_by_whitespace_become_one_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = make_db(tmp, ["Blond"] * 3 + ["Blond "] * 2 + ["Red"])
            index = ValueIndex(db, [("hero", "hair")], letter_encoder)
        self.assertEqual(sorted(index.values), ["Blond", "Red"])

    def test_values_are_cut_in_the_hint_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = make_db(tmp, ["x" * 100])
            probe = DBProbe(encoder=letter_encoder)
            hint = probe.hint(probe.build_index(db, SCHEMA), "heroes with xxx hair")
        self.assertEqual(hint, "hero.hair: " + "x" * 40)


class HintParsingTest(unittest.TestCase):
    def test_values_from_hint_with_pipe_free_values_and_line_breaks(self):
        from baselines.mschema import values_from_hint
        fields = [("hero", "hair"), ("hero", "note")]
        hint = "hero.hair: Blond | Black\nhero.note: first line\nsecond line | other"
        self.assertEqual(values_from_hint(hint, fields),
                         {0: ["Blond", "Black"], 1: ["first line second line", "other"]})

    def test_empty_hint(self):
        from baselines.mschema import values_from_hint
        self.assertEqual(values_from_hint("", [("hero", "hair")]), {})


if __name__ == "__main__":
    unittest.main()
