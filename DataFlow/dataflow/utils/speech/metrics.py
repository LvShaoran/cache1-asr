"""Canonical S/D/I counts, including undefined rates for empty references."""
from rapidfuzz.distance import Levenshtein


def token_counts(reference, prediction):
    counts = dict(
        substitutions=0, deletions=0, insertions=0, reference_units=len(reference)
    )
    if reference != prediction:  # Exact matches need no edit-distance calculation.
        for tag, _, _ in Levenshtein.editops(reference, prediction):
            counts[
                {
                    "replace": "substitutions",
                    "delete": "deletions",
                    "insert": "insertions",
                }[tag]
            ] += 1
    counts["errors"] = sum(
        counts[k] for k in ("substitutions", "deletions", "insertions")
    )
    counts["rate"] = counts["errors"] / len(reference) if reference else (0.0 if not prediction else None)
    return counts


def aggregate_counts(items):
    """Sum error counts without dropping blocks whose individual rate is undefined."""
    totals = dict(substitutions=0, deletions=0, insertions=0, reference_units=0, errors=0)
    for counts in items:
        for key in totals:
            totals[key] += counts[key]
    units = totals["reference_units"]
    totals["rate"] = (
        totals["errors"] / units if units else (0.0 if totals["errors"] == 0 else None)
    )
    return totals
