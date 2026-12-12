"""Per column, fuse the two rankings and format the top values as a hint block."""
import numpy as np

from .index import ValueIndex, text_columns
from .score import RRF_K, Encoder, max_cosine, max_jaccard
from .spans import question_spans

TOP_K = 5
MAX_CHARS = 40   # per value in the hint text


class DBProbe:
    def __init__(self, encoder=None, top_k: int = TOP_K):
        self.encoder = encoder or Encoder()
        self.top_k = top_k

    def build_index(self, db_path, schema: dict) -> ValueIndex:
        """`schema` is one entry of a Spider/BIRD style tables.json."""
        return ValueIndex(db_path, text_columns(schema), self.encoder)

    def candidates(self, index: ValueIndex, question: str) -> dict[tuple[str, str], list[str]]:
        spans = question_spans(question)
        if not spans or not len(index):
            return {}
        jaccard = max_jaccard(index, spans)
        cosine = max_cosine(index, self.encoder(spans), getattr(self.encoder, "device", None))
        out = {}
        for k, column in enumerate(index.columns):
            a, b = index.start[k], index.start[k + 1]
            freq, lex = index.freq[a:b], index.lex_rank[a:b]

            def ranks(score):
                order = np.lexsort((lex, -freq, -score))
                r = np.empty(len(order), dtype=np.int64)
                r[order] = np.arange(1, len(order) + 1)
                return r

            fused = 1.0 / (RRF_K + ranks(jaccard[a:b])) + 1.0 / (RRF_K + ranks(cosine[a:b]))
            top = np.lexsort((lex, -freq, -fused))[: self.top_k]
            out[column] = [index.values[a + int(i)] for i in top]
        return out

    def hint(self, index: ValueIndex, question: str) -> str:
        """One `table.column: v1 | v2` line per column, in schema order."""
        return "\n".join(f"{t}.{c}: " + " | ".join(v[:MAX_CHARS] for v in values)
                         for (t, c), values in self.candidates(index, question).items())
