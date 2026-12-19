"""Generate table and column descriptions with XiYan-DBDescGen (LLM calls; one database per run).

The upstream code is not modified. Around it:
- retry waits are removed (the number of retries is unchanged);
- an upstream O(n^2) check over enum values is bypassed without changing its result;
- for gpt-6-luna, a reply that is bare JSON is wrapped in a ```json block, which the upstream parser expects.
"""
import argparse
import contextlib
import io
import json
import os
import time
import types
from pathlib import Path

from .common import use_upstream

COMMIT = "c38fb5e3d0a72b8ca7718d9e73ae0ae69bd085fb"
MAX_OUTPUT = 2048


def make_llm(model, stats, base_url):
    from llama_index.core.base.llms.types import ChatMessage, ChatResponse
    from llama_index.llms.openai_like import OpenAILike

    class Counting(OpenAILike):
        def chat(self, messages, **kwargs):
            stats["attempts"] += 1
            try:
                reply = super().chat(messages, **kwargs)
            except Exception as e:
                msg = repr(e)
                if "context" in msg.lower() or "max_model_len" in msg or "too long" in msg.lower():
                    stats["ctx_error_attempts"] += 1
                raise
            text = reply.message.content or ""
            if model == "luna" and text.lstrip().startswith("{"):
                text = "```json\n" + text.strip() + "\n```"
                return ChatResponse(message=ChatMessage(role="assistant", content=text), raw=reply.raw)
            return reply

    common = dict(is_chat_model=True, temperature=0.0, max_retries=0)
    if model == "qwen":
        return Counting(model="Qwen/Qwen3-14B-AWQ", api_base=base_url, api_key="EMPTY", context_window=8192,
                        max_tokens=MAX_OUTPUT, timeout=300.0,
                        additional_kwargs={"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}, **common)
    return Counting(model="gpt-6-luna", api_base="https://api.openai.com/v1", api_key=os.environ["OPENAI_API_KEY"],
                    context_window=128000, max_tokens=None, timeout=120.0,
                    additional_kwargs={"max_completion_tokens": MAX_OUTPUT, "reasoning_effort": "none",
                                       "seed": 20261024}, **common)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--model", required=True, choices=["qwen", "luna"])
    ap.add_argument("--base-url", default="http://localhost:8000/v1", help="vLLM server for qwen")
    ap.add_argument("--db", required=True, help="SQLite file")
    ap.add_argument("--db-id", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{args.db_id}.mschema.json"
    if target.exists():
        raise SystemExit(f"{target} exists; results are never overwritten")

    use_upstream(args.upstream, COMMIT)
    import call_llamaindex_llm
    import schema_engine
    from sqlalchemy import create_engine
    # Skip only the upstream's retry sleeps; every other `time` function keeps working.
    no_sleep = {name: getattr(time, name) for name in dir(time) if not name.startswith("__")}
    no_sleep["sleep"] = lambda s: None
    call_llamaindex_llm.time = types.SimpleNamespace(**no_sleep)

    class QuietList(list):
        def __str__(self):
            return "x"
    original = schema_engine.SchemaEngine.get_column_value_examples

    def patched(self, table, field, max_rows=None, max_str_len=30):
        values = original(self, table, field, max_rows, max_str_len)
        return QuietList(values) if max_rows is None else values
    schema_engine.SchemaEngine.get_column_value_examples = patched

    stats = {"attempts": 0, "ctx_error_attempts": 0}
    engine = create_engine(f"sqlite:///file:{Path(args.db).resolve()}?mode=ro&immutable=1&uri=true")
    with contextlib.redirect_stdout(io.StringIO()):
        se = schema_engine.SchemaEngine(engine, llm=make_llm(args.model, stats, args.base_url),
                                        db_name=args.db_id, comment_mode="generation")
        se.fields_category()
        se.table_and_column_desc_generation(language="EN")
    se.mschema.save(str(target))
    comments = [f.get("comment", "") for t in se.mschema.tables.values() for f in t["fields"].values()]
    summary = dict(stats, n_cols=len(comments), empty_cols=sum(not (c or "").strip() for c in comments))
    (out / f"{args.db_id}.stats.json").write_text(json.dumps({"summary": summary}, indent=1))
    print(summary)


if __name__ == "__main__":
    main()
