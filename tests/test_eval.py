"""SQL extraction, execution, EX comparison, retries and --resume. All offline."""
import importlib.util
import json
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.sql import extract_sql, run_query, same_result  # noqa: E402


class ExtractSqlTest(unittest.TestCase):
    def test_fenced_block(self):
        self.assertEqual(extract_sql("Here:\n```sql\nSELECT  a\nFROM t;\n```\nDone"), "SELECT a FROM t;")

    def test_plain_fence(self):
        self.assertEqual(extract_sql("```\nSELECT 1\n```"), "SELECT 1")

    def test_bare_select_drops_trailing_semicolon(self):
        self.assertEqual(extract_sql("Answer: SELECT a FROM t;"), "SELECT a FROM t")

    def test_no_sql(self):
        self.assertIsNone(extract_sql("I cannot answer that."))
        self.assertIsNone(extract_sql("```sql\n\n```"))


class SameResultTest(unittest.TestCase):
    def test_values_are_trimmed_and_lowercased_and_null_is_empty(self):
        self.assertTrue(same_result([(" Blond ", None)], [("blond", "")], "SELECT a, b FROM t"))

    def test_order_ignored_without_order_by(self):
        self.assertTrue(same_result([(1,), (2,)], [(2,), (1,)], "SELECT a FROM t"))

    def test_order_counts_with_order_by(self):
        self.assertFalse(same_result([(1,), (2,)], [(2,), (1,)], "SELECT a FROM t ORDER BY a"))

    def test_duplicates_count(self):
        self.assertFalse(same_result([(1,), (1,)], [(1,)], "SELECT a FROM t"))

    def test_one_and_one_point_zero_differ(self):   # documented difference from the official BIRD evaluation
        self.assertFalse(same_result([(1,)], [(1.0,)], "SELECT a FROM t"))


class RunQueryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "t.sqlite"
        con = sqlite3.connect(self.db)
        con.execute("CREATE TABLE t(a INTEGER)")
        con.executemany("INSERT INTO t VALUES(?)", [(1,), (2,)])
        con.commit()
        con.close()

    def tearDown(self):
        self.tmp.cleanup()

    def test_ok(self):
        self.assertEqual(run_query(self.db, "SELECT a FROM t ORDER BY a"), ("ok", [(1,), (2,)]))

    def test_error(self):
        self.assertEqual(run_query(self.db, "SELECT nope FROM t"), ("error", None))

    def test_missing_database_is_an_error_not_a_crash(self):
        self.assertEqual(run_query(Path(self.tmp.name) / "missing.sqlite", "SELECT 1"), ("error", None))

    def test_database_is_not_modified(self):
        self.assertEqual(run_query(self.db, "DELETE FROM t")[0], "error")
        self.assertEqual(run_query(self.db, "SELECT count(*) FROM t"), ("ok", [(2,)]))

    def test_timeout(self):
        sql = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c"
        self.assertEqual(run_query(self.db, sql, timeout=1.0), ("timeout", None))


class RetryTest(unittest.TestCase):
    def test_transient_error_is_retried_then_succeeds(self):
        from openai import APIConnectionError
        from evaluation import llm
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise APIConnectionError(request=types.SimpleNamespace(headers={}))
            return "ok"
        with mock.patch.object(llm.time, "sleep") as sleep:
            self.assertEqual(llm._with_retries(flaky), "ok")
        self.assertEqual(len(calls), 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [2, 4])

    def test_other_errors_are_not_retried(self):
        from evaluation import llm
        calls = []

        def broken():
            calls.append(1)
            raise ValueError("bad request")
        with self.assertRaises(ValueError):
            llm._with_retries(broken)
        self.assertEqual(len(calls), 1)


class ResumeTest(unittest.TestCase):
    def _load_script(self):
        spec = importlib.util.spec_from_file_location("generate_script", ROOT / "scripts" / "generate.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_resume_skips_finished_questions_and_appends(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db_dir = tmp / "dbs" / "d"
            db_dir.mkdir(parents=True)
            con = sqlite3.connect(db_dir / "d.sqlite")
            con.execute("CREATE TABLE t(a INTEGER)")
            con.execute("INSERT INTO t VALUES(1)")
            con.commit()
            con.close()
            questions = [{"question_id": i, "db_id": "d", "question": "q", "SQL": "SELECT a FROM t"} for i in range(3)]
            (tmp / "q.json").write_text(json.dumps(questions))
            (tmp / "tables.json").write_text(json.dumps([{"db_id": "d"}]))
            out = tmp / "out.jsonl"
            out.write_text(json.dumps({"qid": 0, "db_id": "d", "sql": "SELECT a FROM t", "ex": 1}) + "\n")
            module = self._load_script()
            argv = ["generate.py", "--model", "qwen", "--condition", "ddl", "--questions", str(tmp / "q.json"),
                    "--tables", str(tmp / "tables.json"), "--db-dir", str(tmp / "dbs"), "--out", str(out)]
            with mock.patch.object(module, "generate", return_value="SELECT a FROM t") as gen, \
                    mock.patch.object(module, "build_messages", return_value=[]):
                with mock.patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
                    module.main()                            # exists, no --resume: refuses
                self.assertEqual(gen.call_count, 0)
                with mock.patch.object(sys, "argv", argv + ["--resume"]):
                    module.main()
            self.assertEqual(gen.call_count, 2)               # questions 1 and 2 only
            qids = [json.loads(line)["qid"] for line in out.read_text().splitlines()]
            self.assertEqual(qids, [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
