"""Validate numeric embeddings independently of their model/service."""

import numpy as np


def validate_vectors(vectors, count):
    try:
        array = np.asarray(vectors)
        if array.dtype.kind not in "iuf":
            raise ValueError("Non-numeric embedding values")
        array = array.astype(float)
    except (ValueError, TypeError):
        raise RuntimeError("Embedding response must contain numeric vectors") from None
    if (
        array.ndim != 2
        or array.shape[0] != count
        or array.shape[1] == 0
        or not np.isfinite(array).all()
        or not np.isfinite(np.linalg.norm(array, axis=1)).all()
        or (np.linalg.norm(array, axis=1) == 0).any()
    ):
        raise RuntimeError(
            "Embedding vectors must be finite, nonzero and have matching counts/dimensions"
        )
    return array
