"""Adapt recording documents to common operators and select speech evidence."""

from dataclasses import dataclass

import pandas as pd

from dataflow.utils.retrieval.vectors import validate_vectors
from dataflow.utils.speech.rag import deduplicate_hits, validate_document


@dataclass
class DocumentEmbeddingBatch:
    """Text rows and their target documents in a private recording copy."""

    frame: pd.DataFrame
    documents: list


def prepare_embedding_batches(frame, batch_size=32, input_record_key="speech_result"):
    """Prepare batches in original recording/document order, before any requests."""
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer")
    if input_record_key not in frame:
        raise KeyError(input_record_key)
    batches = []
    for record in frame[input_record_key]:
        documents = record["chunks"]
        if any("embedding" in document for document in documents):
            raise ValueError("Document embeddings already exist")
        for document in documents:
            validate_document(document)
        for start in range(0, len(documents), batch_size):
            targets = documents[start : start + batch_size]
            batches.append(
                DocumentEmbeddingBatch(
                    pd.DataFrame({"text": [d["text"] for d in targets]}),
                    targets,
                )
            )
    return batches


def apply_document_embeddings(batch, vectors):
    """Validate the whole batch before assigning vectors to its target documents."""
    vectors = validate_vectors(vectors, len(batch.documents)).tolist()
    for document, vector in zip(batch.documents, vectors):
        document["embedding"] = vector


def prepare_index_frame(frame, input_record_key="speech_result"):
    """Keep whole documents in cells, avoiding NaN from optional metadata columns."""
    if input_record_key not in frame:
        raise KeyError(input_record_key)
    documents, vectors = [], []
    for record in frame[input_record_key]:
        for document in record["chunks"]:
            validate_document(document)
            documents.append({k: v for k, v in document.items() if k != "embedding"})
            vectors.append(document["embedding"])
    return pd.DataFrame({"document": documents, "embedding": vectors})


def validate_query_frame(frame, input_key="question", output_key="candidates"):
    """Preserve speech query validation before the common operator skips blanks."""
    if output_key in frame:
        raise ValueError("Output already exists")
    if input_key not in frame:
        raise KeyError(input_key)
    if any(not isinstance(q, str) or not q.strip() for q in frame[input_key]):
        raise ValueError("Question must be nonempty text")


def select_speech_evidence(frame, top_k=5, input_key="candidates", output_key="hits"):
    """Deduplicate after optional reranking, then select final evidence once."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if output_key in frame:
        raise ValueError("Output already exists")
    if input_key not in frame:
        raise KeyError(input_key)
    frame = frame.copy()
    selected = []
    for hits in frame[input_key]:
        if not isinstance(hits, list):
            raise TypeError("Candidates must be a list")
        for hit in hits:
            validate_document(hit)
        selected.append(deduplicate_hits(hits)[:top_k])
    frame[output_key] = pd.Series(selected, index=frame.index, dtype=object)
    return frame
