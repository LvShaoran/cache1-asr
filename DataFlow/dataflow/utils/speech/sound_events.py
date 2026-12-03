"""Validation shared by sound-event operators and HTTP adapters."""

import math
from numbers import Real


def validate_options(threshold, labels, min_duration_seconds, merge_gap_seconds):
    for name, value, lower, upper in (
        ('threshold', threshold, 0, 1),
        ('min_duration_seconds', min_duration_seconds, 0, 120),
        ('merge_gap_seconds', merge_gap_seconds, 0, 5),
    ):
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not math.isfinite(value) or not lower <= value <= upper
                or (name == 'threshold' and value == 0)):
            raise ValueError(f'Invalid {name}')
    if labels is not None and (
        not isinstance(labels, (list, tuple)) or not labels
        or any(not isinstance(label, str) or not label.strip() for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError('labels must be a nonempty list of distinct labels or None')


def validate_labels(labels):
    if (not isinstance(labels, (list, tuple)) or not labels
            or any(not isinstance(label, str) or not label.strip() for label in labels)
            or len(set(labels)) != len(labels)):
        raise RuntimeError('SED service must provide a nonempty list of distinct labels')
    return list(labels)
