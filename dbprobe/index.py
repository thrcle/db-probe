"""Value index over the text columns of a SQLite database."""
import sqlite3
import threading
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .score import trigrams

MAX_VALUES = 10_000       # per column, most frequent first
QUERY_TIMEOUT = 120.0     # seconds; a column whose query fails or times out is skipped
ENCODE_CHUNK = 4096


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def open_readonly(path) -> sqlite3.Connection:
    """Open without creating journal or shared-memory files next to the database."""
    con = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro&immutable=1", uri=True)
    con.text_factory = lambda b: b.decode(errors="ignore")
    return con


def text_columns(schema: dict) -> list[tuple[str, str]]:
    """Text columns, in schema order, from one entry of a Spider/BIRD style tables.json."""
    tables = schema["table_names_original"]
    return [(tables[t], c)
            for (t, c), kind in zip(schema["column_names_original"], schema["column_types"])
            if t >= 0 and kind == "text"]


def _column_values(con, table, column):
    sql = (f"SELECT {quote(column)}, COUNT(*) n FROM {quote(table)} "
           f"WHERE {quote(column)} IS NOT NULL GROUP BY {quote(column)} ORDER BY n DESC LIMIT {MAX_VALUES + 1}")
    timer = threading.Timer(QUERY_TIMEOUT, con.interrupt)
    timer.start()
    try:
        rows = con.execute(sql).fetchall()[:MAX_VALUES]
    except sqlite3.OperationalError:
        return []
    finally:
        timer.cancel()
    seen, out = set(), []
    for value, count in sorted(rows, key=lambda r: (-r[1], str(r[0]))):
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            out.append((text, count))
    return out


class ValueIndex:
    """Distinct values, frequencies, character trigrams and embeddings for one database."""

    def __init__(self, db_path, columns, encoder):
        values, owner, freq, used = [], [], [], []
        con = open_readonly(db_path)
        try:
            for table, column in columns:
                rows = _column_values(con, table, column)
                if not rows:
                    continue
                for text, count in rows:
                    values.append(text)
                    owner.append(len(used))
                    freq.append(count)
                used.append((table, column))
        finally:
            con.close()

        self.columns = used
        self.values = values
        self.freq = np.array(freq, dtype=np.float64)
        self.start = np.searchsorted(np.array(owner, dtype=np.int32), np.arange(len(used) + 1))
        # Lexicographic rank of every value, used as the last tie-breaker.
        self.lex_rank = np.argsort(np.argsort(np.array(values, dtype=object)))

        vocab, rows_i, cols_i = {}, [], []
        for i, value in enumerate(values):
            for gram in trigrams(value):
                rows_i.append(i)
                cols_i.append(vocab.setdefault(gram, len(vocab)))
        self.vocab = vocab
        self.gram_count = np.bincount(rows_i, minlength=len(values)).astype(np.float32)
        self.gram_matrix = sp.csr_matrix((np.ones(len(rows_i), dtype=np.float32), (rows_i, cols_i)),
                                         shape=(len(values), max(1, len(vocab))))

        chunks = [encoder(values[i:i + ENCODE_CHUNK]) for i in range(0, len(values), ENCODE_CHUNK)]
        self.embeddings = np.concatenate(chunks).astype(np.float16) if chunks else np.zeros((0, 1), np.float16)

    def __len__(self):
        return len(self.values)
