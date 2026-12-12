"""DBDescGen: turn the generated descriptions into a hint block.

One line per table (first sentence, at most 40 Qwen tokens) and per column (at most 25 words).
Descriptions that only repeat the names, and duplicates, are dropped. A database whose generation hit
the context limit, or left half of the columns empty, gets no hint.
"""
import json
import re
from pathlib import Path

from .common import load, parser, write_new
from .text import name_tokens, tokens


def qwen_token_counter():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(hf_hub_download("Qwen/Qwen3-14B-AWQ", "tokenizer.json"))
    return lambda s: len(tok.encode(s, add_special_tokens=False).ids) if s else 0


def _first_sentence(text, count, limit=40):
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return ""
    words = []
    for word in re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0].split(" "):
        if count(" ".join(words + [word])) > limit:
            break
        words.append(word)
    return " ".join(words)


def _clip(text, limit=25):
    text = re.sub(r"\s+", " ", text or "").strip()
    return " ".join(text.split(" ")[:limit]) if text else ""


def usable(summary):
    if summary.get("ctx_error_attempts", 0) > 0:
        return False
    return not (summary["n_cols"] and summary["empty_cols"] / summary["n_cols"] >= 0.5)


def hint(mschema, tables, count) -> str:
    seen, lines = set(), []
    for table in tables:
        info = mschema["tables"].get(table)
        if info is None:
            continue
        summary = _first_sentence(info.get("comment", ""), count)
        if summary:
            lines.append(f"{table}: {summary}")
        for column, field in info["fields"].items():
            text = _clip(field.get("comment", ""))
            if not text or {t for t in tokens(text) if len(t) > 1} <= name_tokens(column) | name_tokens(table):
                continue
            if text.lower() not in seen:
                seen.add(text.lower())
                lines.append(f"{table}.{column}: {text}")
    return "\n".join(lines)


def main():
    ap = parser(__doc__)
    ap.add_argument("--generated-dir", required=True, help="output of baselines.dbdescgen_generate")
    args = ap.parse_args()
    by_db, schemas = load(args)
    count, out = qwen_token_counter(), {}
    for db, questions in by_db.items():
        folder = Path(args.generated_dir)
        ok = usable(json.loads((folder / f"{db}.stats.json").read_text())["summary"])
        text = hint(json.loads((folder / f"{db}.mschema.json").read_text()),
                    schemas[db]["table_names_original"], count) if ok else ""
        out.update({str(q["qid"]): text for q in questions})
    write_new(args.out, out)


if __name__ == "__main__":
    main()
