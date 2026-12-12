"""M-Schema (XGenerationLab/XiYan-DBDescGen), alone or with DB-Probe values as its examples.

The schema text replaces the DDL in the prompt. No LLM is involved. The upstream code iterates tables
and foreign keys from sets, so their order changes between processes; mschema_order.json fixes the
order used in the paper.
"""
import json
import re
from pathlib import Path

from .common import db_path, load, parser, use_upstream, write_new

COMMIT = "c38fb5e3d0a72b8ca7718d9e73ae0ae69bd085fb"
ORDER = Path(__file__).with_name("mschema_order.json")


def build(path, db, order=None):
    """Upstream MSchema object for one database, in a fixed order."""
    from schema_engine import SchemaEngine
    from sqlalchemy import create_engine
    engine = create_engine(f"sqlite:///file:{path}?mode=ro&immutable=1&uri=true")
    ms = SchemaEngine(engine, db_name=db).mschema

    def key(fk):
        return f"{fk[0]}.{fk[1]}={fk[3]}.{fk[4]}"
    tables = order["tables"] if order else sorted(ms.tables)
    ms.tables = {t: ms.tables[t] for t in tables}
    rank = order["foreign_keys"] if order else sorted(map(key, ms.foreign_keys))
    ms.foreign_keys = sorted(ms.foreign_keys, key=lambda fk: rank.index(key(fk)))
    return ms


def values_from_hint(text, fields):
    """{field number: values} parsed from a DB-Probe hint block."""
    prefixes = sorted(((f"{t}.{c}: ", i) for i, (t, c) in enumerate(fields)), key=lambda p: -len(p[0]))
    raw, current = {}, None
    for line in text.split("\n") if text else []:
        for prefix, i in prefixes:
            if line.startswith(prefix):
                current, raw[i] = i, line[len(prefix):]
                break
        else:                      # a value containing a line break continues the previous column
            if current is not None:
                raw[current] += "\n" + line
    return {i: [re.sub(r"[\r\n\t]+", " ", v) for v in r.split(" | ") if v != ""] for i, r in raw.items()}


def template(ms):
    """(text with a placeholder per column's examples, [(table, column)]). Modifies `ms`."""
    fields = []
    for table, info in ms.tables.items():
        for column, field in info["fields"].items():
            field["examples"] = [f"\x01{len(fields)}\x02"]
            fields.append((table, column))
    return ms.to_mschema(), fields


def fill(text, fields, hint):
    """Replace every column's examples with the values of the DB-Probe hint (none if it has no line)."""
    values = values_from_hint(hint, fields)
    return re.sub(r", Examples: \[\x01(\d+)\x02\]",
                  lambda m: f", Examples: [{', '.join(values[int(m[1])])}]" if values.get(int(m[1])) else "", text)


def main():
    ap = parser(__doc__)
    ap.add_argument("--upstream", required=True, help="checkout of XGenerationLab/XiYan-DBDescGen")
    ap.add_argument("--dataset", choices=["bird_dev", "kaggledbqa"], help="use the paper's table order")
    ap.add_argument("--probe-hints", help="output of scripts/build_hints.py; builds M-Schema+DB-Probe")
    args = ap.parse_args()
    use_upstream(args.upstream, COMMIT)
    orders = json.loads(ORDER.read_text())[args.dataset] if args.dataset else {}
    hints = json.loads(Path(args.probe_hints).read_text()) if args.probe_hints else None
    by_db, _ = load(args)
    out = {}
    for db, questions in by_db.items():
        ms = build(db_path(args, db), db, orders.get(db))
        if hints is None:
            text = ms.to_mschema()
            out.update({str(q["qid"]): text for q in questions})
        else:
            text, fields = template(ms)
            out.update({str(q["qid"]): fill(text, fields, hints[str(q["qid"])]) for q in questions})
        print(db, len(questions), flush=True)
    write_new(args.out, out)


if __name__ == "__main__":
    main()
