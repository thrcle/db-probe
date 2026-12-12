"""Token helpers used to decide which generated descriptions are redundant."""
import re


def _stem(word):
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def tokens(text):
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower())]


def name_tokens(name):
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return {_stem(t) for t in re.findall(r"[A-Za-z0-9]+", spaced.lower()) if len(t) > 1}
