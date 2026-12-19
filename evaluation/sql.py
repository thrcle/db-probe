"""Execution accuracy (EX).

Predicted and gold SQL are both executed read-only. Result rows are compared after trimming and
lower-casing every value (NULL becomes ""). Row order matters only when the gold SQL has ORDER BY;
otherwise rows are compared as a multiset. A missing SQL, an execution error, a timeout or a failing
gold query counts as wrong.
"""
import re
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path

TIMEOUT = 30.0


def extract_sql(reply: str) -> str | None:
    """SQL from a fenced block, else from the first SELECT onwards; None if there is neither."""
    for pattern in (r"```sql\s*(.*?)\s*```", r"```\s*(.*?)\s*```"):
        m = re.search(pattern, reply, re.S | re.I)
        if m:
            return " ".join(m.group(1).split()) or None
    m = re.search(r"\bSELECT\b.*", reply, re.S | re.I)
    return " ".join(m.group(0).split()).rstrip(";") if m else None


def run_query(db_path, sql: str, timeout: float = TIMEOUT):
    """Returns (status, rows) with status "ok", "error" or "timeout"."""
    try:
        con = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro&immutable=1", uri=True)
    except sqlite3.Error:
        return "error", None
    con.text_factory = lambda b: b.decode(errors="ignore")
    timer = threading.Timer(timeout, con.interrupt)
    timer.start()
    started = time.time()
    try:
        return "ok", con.execute(sql).fetchall()
    except sqlite3.OperationalError as e:
        timed_out = time.time() - started >= timeout - 0.5 and "interrupted" in str(e)
        return ("timeout" if timed_out else "error"), None
    except Exception:
        return "error", None
    finally:
        timer.cancel()
        con.close()


def normalise(rows):
    return [tuple(str(v).strip().lower() if v is not None else "" for v in row) for row in rows]


def same_result(predicted_rows, gold_rows, gold_sql: str) -> bool:
    p, g = normalise(predicted_rows), normalise(gold_rows)
    return p == g if "order by" in gold_sql.lower() else Counter(p) == Counter(g)
