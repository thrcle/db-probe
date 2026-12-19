"""The two SQL generators. Both return the raw model text."""
import functools
import os
import time

QWEN_MODEL = "Qwen/Qwen3-14B-AWQ"
LUNA_MODEL = "gpt-6-luna"
ATTEMPTS = 5          # per call; transient errors wait 2, 4, 8, 16 seconds between attempts


@functools.lru_cache(maxsize=None)
def _client(base_url: str | None):
    from openai import OpenAI
    if base_url is not None:
        return OpenAI(base_url=base_url, api_key="EMPTY")
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def _with_retries(call):
    """Retry connection errors, rate limits and server errors; anything else is raised at once."""
    from openai import APIConnectionError, InternalServerError, RateLimitError
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return call()
        except (APIConnectionError, RateLimitError, InternalServerError):
            if attempt == ATTEMPTS:
                raise
            time.sleep(2 ** attempt)


def generate(messages: list[dict], model: str, base_url: str = "http://localhost:8000/v1") -> str:
    """`model` is "qwen" (a local vLLM server) or "luna" (OpenAI API, key from OPENAI_API_KEY)."""
    if model == "qwen":
        client = _client(base_url)
        reply = _with_retries(lambda: client.chat.completions.create(
            model=QWEN_MODEL, messages=messages, temperature=0, max_tokens=512,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}}))
    elif model == "luna":
        client = _client(None)
        reply = _with_retries(lambda: client.chat.completions.create(
            model=LUNA_MODEL, messages=messages, temperature=0, seed=20261024,
            reasoning_effort="none", max_completion_tokens=1024))
    else:
        raise ValueError(f"unknown model: {model}")
    return reply.choices[0].message.content or ""
