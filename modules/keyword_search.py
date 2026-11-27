"""BM25 keyword retrieval over document chunks (rank-bm25)."""

from __future__ import annotations

import re
from typing import Iterable, Optional

from rank_bm25 import BM25Plus

from modules.text_chunker import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")

STOPWORDS = frozenset(
    """a an and are as at be but by for from has have how i if in into is it its of on or
    so than that the their them then there these they this to was were what when where which
    who whom why will with you your do does did can could should would about tell me please""".split()
)


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall((text or "").lower())
    return [t for t in tokens if t not in STOPWORDS]


class BM25Index:
    """Keyword index for a fixed list of chunks."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = list(chunks)
        corpus = [tokenize(c.text) for c in self.chunks]
        self._token_sets = [set(tokens) for tokens in corpus]
        # BM25+ keeps IDF positive even for terms found in half the chunks, which matters for
        # small collections (BM25Okapi scores such terms as 0). Because BM25+ gives every chunk a
        # small baseline score, relevance is decided by explicit term overlap below.
        self._bm25 = BM25Plus(corpus) if any(corpus) else None

    def search(self, query: str, k: int,
               document_ids: Optional[Iterable[str]] = None) -> list[tuple[Chunk, float]]:
        if self._bm25 is None or k <= 0:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        allowed = set(document_ids) if document_ids is not None else None
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        results: list[tuple[Chunk, float]] = []
        query_set = set(query_tokens)
        for i in ranked:
            if not (query_set & self._token_sets[i]):
                continue  # chunk contains none of the query terms
            chunk = self.chunks[i]
            if allowed is not None and chunk.document_id not in allowed:
                continue
            results.append((chunk, float(scores[i])))
            if len(results) >= k:
                break
        return results
