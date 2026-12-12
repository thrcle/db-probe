"""Build the tables.json used for KaggleDBQA: names and keys from KaggleDBQA_tables.json,
column types from the declared types in the SQLite files. Human-written documentation is not copied."""
import argparse
import json
import re
import sqlite3
from pathlib import Path


def label(declared):
    d = re.sub(r"\(.*?\)", "", declared or "").strip().upper()
    if "INT" in d:
        return "integer"
    if any(k in d for k in ("CHAR", "CLOB", "TEXT")):
        return "text"
    if any(k in d for k in ("REAL", "FLOA", "DOUB")):
        return "real"
    if "TIMESTAMP" in d or "DATETIME" in d:
        return "datetime"
    if "DATE" in d:
        return "date"
    return "text"


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def column_types(db_path):
    con = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro&immutable=1", uri=True)
    tables = [n for (n,) in con.execute(
        "select name from sqlite_master where type='table' and name not like 'sqlite_%' order by rowid")]
    columns, types = [[-1, "*"]], ["text"]
    for t, table in enumerate(tables):
        for _, name, declared, *_ in con.execute(f"PRAGMA table_info({quote(table)})"):
            columns.append([t, name])
            types.append(label(declared))
    con.close()
    return tables, columns, types


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle-tables", required=True, help="KaggleDBQA_tables.json")
    ap.add_argument("--db-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = {t["db_id"]: t for t in json.loads(Path(a.kaggle_tables).read_text())}
    out = []
    for folder in sorted(p for p in Path(a.db_dir).iterdir() if p.is_dir()):
        db, t = folder.name, meta[folder.name]
        tables, columns, types = column_types(folder / f"{db}.sqlite")
        if tables != t["table_names_original"] or columns != [list(c) for c in t["column_names_original"]]:
            raise SystemExit(f"{db}: names differ between KaggleDBQA_tables.json and the database")
        out.append({"db_id": db, "table_names_original": tables, "column_names_original": columns,
                    "column_types": types, "primary_keys": t["primary_keys"], "foreign_keys": t["foreign_keys"]})
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"{len(out)} databases -> {a.out}")


if __name__ == "__main__":
    main()
