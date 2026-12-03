"""Stable recording identity independent of artifact paths."""
import hashlib
import json


def recording_source_id(result):
    value = [result['dataset'], result['recording_id'], result['normalized_audio']['sha256']]
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
