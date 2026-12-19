"""CodeS value retrieval (RUCKBReasoning/codes): BM25 coarse search, then fuzzy fine matching.

The indexing and matching steps follow build_contents_index.py and prepare_sft_datasets.py of that
repository. Differences: only the question is used as the query (no evidence) and the database is
opened read-only. Needs pyserini 0.21.0 and Java; see baselines/README.md.
"""
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from .common import db_path, load, parser, use_upstream, write_new

COMMIT = "11a9f1ceb292d6e9887990e7b108204d94c82cb0"


def _build_index(path, index_dir, work):
    from utils.db_utils import execute_sql_long_time_limitation as run
    con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True, check_same_thread=False)
    con.text_factory = lambda b: b.decode(errors="ignore")
    cursor, documents = con.cursor(), []
    for (table,) in run(cursor, "SELECT name FROM sqlite_master WHERE type='table';"):
        if table == "sqlite_sequence":
            continue
        for (column,) in run(cursor, "SELECT name FROM PRAGMA_TABLE_INFO('{}')".format(table)):
            try:
                rows = run(cursor, "SELECT DISTINCT `{}` FROM `{}` WHERE `{}` IS NOT NULL;".format(column, table, column))
                for i, value in enumerate(str(r[0]).strip() for r in rows):
                    if value and len(value) <= 25:
                        documents.append({"id": "{}-**-{}-**-{}".format(table, column, i).lower(), "contents": value})
            except Exception as e:
                print("index error", table, column, e, file=sys.stderr)
    con.close()
    source = work / "contents"
    source.mkdir(parents=True)
    (source / "contents.json").write_text(json.dumps(documents, indent=2, ensure_ascii=True))
    done = subprocess.run([sys.executable, "-m", "pyserini.index.lucene", "--collection", "JsonCollection",
                           "--input", str(source), "--index", str(index_dir), "--generator", "DefaultLuceneDocumentGenerator",
                           "--threads", "16", "--storePositions", "--storeDocvectors", "--storeRaw"],
                          capture_output=True, text=True)
    if done.returncode:
        raise SystemExit("pyserini indexing failed:\n" + done.stderr[-2000:])
    shutil.rmtree(source)


def _retrieve(searcher, question):
    from nltk import ngrams
    from nltk.tokenize import word_tokenize
    from utils.bridge_content_encoder import get_matched_entries
    words = word_tokenize(question)
    hits = []
    for n in range(1, 5):
        for gram in ngrams(words, n):
            hits.extend(searcher.search(" ".join(gram), k=10))
    coarse = {}
    for hit in hits:
        found = json.loads(hit.raw)
        values = coarse.setdefault(".".join(found["id"].split("-**-")[:2]), [])
        if found["contents"] not in values:
            values.append(found["contents"])
    fine = {}
    for column, contents in coarse.items():
        matches = get_matched_entries(question, contents)
        if matches is None:
            continue
        for _, (value, _, score, _, _) in matches:
            if score < 0.9:
                continue
            if column not in fine:
                fine[column] = [value.strip()]
            elif len(fine[column]) < 25:
                fine[column].append(value.strip())
    return fine


def _format(path, tables, found):
    """`table.column: 'v', 'v'` lines in schema order."""
    con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    columns = [(t, row[1]) for t in tables
               for row in con.execute('PRAGMA table_info("%s")' % t.replace('"', '""'))]
    con.close()
    lines = []
    for table, column in columns:
        values = found.get(f"{table}.{column}".lower())
        if values:
            lines.append(f"{table}.{column}: " + ", ".join("'" + v.replace("'", "''") + "'" for v in values))
    return "\n".join(lines)


def main():
    ap = parser(__doc__)
    ap.add_argument("--upstream", required=True, help="checkout of RUCKBReasoning/codes")
    args = ap.parse_args()
    use_upstream(args.upstream, COMMIT)
    from pyserini.search.lucene import LuceneSearcher
    by_db, schemas = load(args)
    out = {}
    for db, questions in by_db.items():
        path = db_path(args, db)
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = Path(tmp) / "index"
            _build_index(path, index_dir, Path(tmp))
            searcher = LuceneSearcher(str(index_dir))
            for q in questions:
                found = _retrieve(searcher, q["question"])
                out[str(q["qid"])] = _format(path, schemas[db]["table_names_original"], found)
            del searcher
        print(db, len(questions), flush=True)
    write_new(args.out, out)


if __name__ == "__main__":
    main()
