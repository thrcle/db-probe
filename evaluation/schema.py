"""Serialise one Spider/BIRD style tables.json entry into the DDL text of the prompt."""
from collections import defaultdict


def quote(name: str) -> str:
    return "`" + name.replace("`", "``") + "`"


def serialize(schema: dict) -> str:
    tables = schema["table_names_original"]
    columns, types = schema["column_names_original"], schema["column_types"]
    by_table = defaultdict(list)
    for i, (t, c) in enumerate(columns):
        if t >= 0:
            by_table[t].append(f"{quote(c)}({types[i]})")
    lines = [f"{quote(tables[t])}: {', '.join(cols)}" for t, cols in sorted(by_table.items())]

    primary = defaultdict(list)
    for key in schema.get("primary_keys", []):
        for i in key if isinstance(key, list) else [key]:
            primary[columns[i][0]].append(quote(columns[i][1]))
    if primary:
        lines.append("PK: " + ", ".join(f"{quote(tables[t])}({', '.join(cols)})"
                                        for t, cols in sorted(primary.items())))
    foreign = [(tables[columns[a][0]], columns[a][1], tables[columns[b][0]], columns[b][1])
               for a, b in schema.get("foreign_keys", [])]
    if foreign:
        lines.append("FK: " + ", ".join(f"{quote(a)}.{quote(b)}={quote(c)}.{quote(d)}" for a, b, c, d in foreign))
    return "\n".join(lines)
