"""Question spans: contiguous 1-6 word phrases."""

EDGE = ".,;:?!()[]{}\"'“”‘’`"
# Single words that are never used as a span on their own.
STOPWORDS = set("""a an the of in on at to for from by with and or but not is are was were be been being
do does did has have had how what which who whom whose when where why that this these those than then
there their its it as into over under per each every all any some most more less least many much number
total average sum count list name give provide state tell show find calculate indicate mention identify
describe write down among between both either also only same other another about after before during up
out off if so such can could would should will may might""".split())
MAX_WORDS = 6


def question_spans(question: str) -> list[str]:
    """Each phrase as written and with edge punctuation stripped, deduplicated ignoring case."""
    words = question.split()
    seen: dict[str, str] = {}
    for i in range(len(words)):
        for j in range(i, min(i + MAX_WORDS, len(words))):
            raw = " ".join(words[i:j + 1])
            for span in (raw, raw.strip(EDGE)):
                if len(span) < 2:
                    continue
                low = span.lower()
                if i == j and low in STOPWORDS:
                    continue
                seen.setdefault(low, span)
    return list(seen.values())
