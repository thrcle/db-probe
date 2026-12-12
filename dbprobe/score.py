"""Scoring: character trigram Jaccard, embedding cosine, reciprocal rank fusion."""
import re

import numpy as np
import scipy.sparse as sp

MODEL_NAME = "BAAI/bge-large-en-v1.5"
MODEL_REVISION = "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
RRF_K = 60


def trigrams(text: str) -> set[str]:
    norm = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    if len(norm) >= 3:
        return {norm[i:i + 3] for i in range(len(norm) - 2)}
    return {norm} if norm else set()


class Encoder:
    """bge-large-en-v1.5, L2-normalised. Loaded on first use; fp16 on GPU, fp32 on CPU."""

    def __init__(self, device: str | None = None):
        self.device = device
        self._model = None

    def __call__(self, texts) -> np.ndarray:
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer
            self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
            self._model = SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION, device=self.device,
                                              model_kwargs={"torch_dtype": dtype})
            self._model.max_seq_length = 32
        return self._model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def max_jaccard(index, spans) -> np.ndarray:
    """Per value, the highest trigram Jaccard similarity to any span."""
    sets = [trigrams(s) for s in spans]
    rows, cols = [], []
    for j, grams in enumerate(sets):
        for gram in grams:
            if gram in index.vocab:
                rows.append(index.vocab[gram])
                cols.append(j)
    span_matrix = sp.csc_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                                shape=(max(1, len(index.vocab)), len(spans)))
    inter = np.asarray((index.gram_matrix @ span_matrix).todense(), dtype=np.float32)
    sizes = np.array([len(g) for g in sets], dtype=np.float32)[None, :]
    union = index.gram_count[:, None] + sizes - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0).max(axis=1)


def max_cosine(index, span_vectors, device: str | None) -> np.ndarray:
    """Per value, the highest cosine similarity to any span."""
    out = np.zeros(len(index), dtype=np.float32)
    if device and device.startswith("cuda"):
        import torch
        spans = torch.from_numpy(span_vectors.astype(np.float16)).to(device).T
        for i in range(0, len(index), 50_000):
            block = torch.from_numpy(index.embeddings[i:i + 50_000]).to(device)
            out[i:i + 50_000] = (block @ spans).max(dim=1).values.float().cpu().numpy()
    else:
        for i in range(0, len(index), 20_000):
            out[i:i + 20_000] = (index.embeddings[i:i + 20_000].astype(np.float32) @ span_vectors.T).max(axis=1)
    return out
