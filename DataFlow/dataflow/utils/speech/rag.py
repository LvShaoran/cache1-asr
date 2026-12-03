"""Validate speech document metadata and select non-overlapping duplicate evidence."""
import math


def validate_document(document):
    if not isinstance(document, dict):
        raise ValueError('Index document must be an object')
    for key in ('document_id', 'text', 'audio_path'):
        if not isinstance(document.get(key), str) or not document[key].strip():
            raise ValueError(f'Document requires {key}')
    source = document.get('source_audio_id')
    if isinstance(source, bool) or not isinstance(source, (int, str)) or (isinstance(source, str) and not source.strip()):
        raise ValueError('Document requires a source ID')
    if document.get('kind') not in {'transcript', 'sound_event'}:
        raise ValueError('Unknown document kind')
    start, end = document.get('start_seconds'), document.get('end_seconds')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (start, end)) or not 0 <= start <= end:
        raise ValueError('Invalid document time bounds')


def deduplicate_hits(hits):
    """Conservative: same source/kind/text and genuinely overlapping time only."""
    result = []
    for hit in hits:
        duplicate = any(hit['source_audio_id'] == old['source_audio_id'] and hit['kind'] == old['kind']
                        and hit['text'].strip().casefold() == old['text'].strip().casefold()
                        and min(hit['end_seconds'], old['end_seconds']) > max(hit['start_seconds'], old['start_seconds'])
                        for old in result)
        if not duplicate:
            result.append(hit)
    return result
