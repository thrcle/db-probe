"""ROWS3: the first three rows of every table.

The paper's two datasets differ in one detail of cell cleaning: KaggleDBQA collapses any run of line
breaks and tabs (including \\r) to one space, BIRD dev replaces only \\n and \\t, one by one.
"""
import re
import sqlite3

from .common import db_path, load, parser, write_new


def _cell(value, collapse):
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        value = value.decode(errors="ignore")
    text = str(value)
    text = re.sub(r"[\r\n\t]+", " ", text) if collapse else text.replace("\n", " ").replace("\t", " ")
    return text[:50]


def hint(path, tables, collapse=False) -> str:
    con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    con.text_factory = lambda b: b.decode(errors="ignore")
    blocks = []
    for table in tables:
        cur = con.execute('SELECT * FROM "%s" LIMIT 3' % table.replace('"', '""'))
        columns = [d[0] for d in cur.description]
        rows = [" | ".join(_cell(v, collapse) for v in row) for row in cur.fetchall()] or ["(no rows)"]
        blocks.append(f"{table}: first 3 rows\n" + " | ".join(columns) + "\n" + "\n".join(rows))
    con.close()
    return "\n\n".join(blocks)


def main():
    ap = parser(__doc__)
    ap.add_argument("--dataset", required=True, choices=["bird_dev", "kaggledbqa"])
    args = ap.parse_args()
    by_db, schemas = load(args)
    out = {}
    for db, questions in by_db.items():
        text = hint(db_path(args, db), schemas[db]["table_names_original"], args.dataset == "kaggledbqa")
        out.update({str(q["qid"]): text for q in questions})
    write_new(args.out, out)


if __name__ == "__main__":
    main()
