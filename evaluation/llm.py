"""The two SQL generators. Both return the raw model text."""
import os

QWEN_MODEL = "Qwen/Qwen3-14B-AWQ"
LUNA_MODEL = "gpt-6-luna"


def generate(messages: list[dict], model: str, base_url: str = "http://localhost:8000/v1") -> str:
    """`model` is "qwen" (a local vLLM server) or "luna" (OpenAI API, key from OPENAI_API_KEY)."""
    from openai import OpenAI
    if model == "qwen":
        client = OpenAI(base_url=base_url, api_key="EMPTY")
        reply = client.chat.completions.create(
            model=QWEN_MODEL, messages=messages, temperature=0, max_tokens=512,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    elif model == "luna":
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        reply = client.chat.completions.create(
            model=LUNA_MODEL, messages=messages, temperature=0, seed=20261024,
            reasoning_effort="none", max_completion_tokens=1024)
    else:
        raise ValueError(f"unknown model: {model}")
    return reply.choices[0].message.content or ""
