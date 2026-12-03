"""Validate and apply model reranking without task-specific selection."""

import math


def rerank_hits(question, hits, serving):
    """Score each candidate once and retain all metadata and candidates."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be nonempty text")
    if not isinstance(hits, list):
        raise TypeError("Candidates must be a list")
    for hit in hits:
        if not isinstance(hit, dict) or any(
            not isinstance(hit.get(k), str) or not hit[k].strip()
            for k in ("document_id", "text")
        ):
            raise ValueError("Candidates require document_id and text")
        if "rerank_score" in hit:
            raise ValueError("Candidates have already been reranked")
    if not hits:
        return []
    scores = serving.rerank(question, [h["text"] for h in hits])
    if (
        not isinstance(scores, (list, tuple))
        or len(scores) != len(hits)
        or any(
            isinstance(s, bool)
            or not isinstance(s, (int, float))
            or not math.isfinite(s)
            for s in scores
        )
    ):
        raise RuntimeError("Invalid rerank scores")
    return sorted(
        [dict(h, rerank_score=s) for h, s in zip(hits, scores)],
        key=lambda h: (-h["rerank_score"], h["document_id"]),
    )
