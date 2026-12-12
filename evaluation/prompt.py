"""The single prompt template shared by every condition; only the hint block differs."""
from .schema import serialize

SYSTEM = ("You are an expert SQLite analyst. Write one SQLite query that answers the question. "
          "Return only the SQL in a ```sql block.")


def build_messages(schema: dict | str, question: str, hint: str = "") -> list[dict]:
    """`schema` is a tables.json entry, or ready schema text such as M-Schema."""
    schema_text = schema if isinstance(schema, str) else serialize(schema)
    block = f"Hints:\n{hint}\n\n" if hint else ""
    user = f"Database schema:\n{schema_text}\n\n{block}Question: {question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
