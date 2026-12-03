"""Pure scheduling helpers; retain every frozen service endpoint on resume."""
import hashlib
import json


def endpoint_hash(url):
    return hashlib.sha256(json.dumps(url, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def manifest_lane(manifest, lanes):
    pairs = [('asr', 'asr_url'), ('retry', 'asr_url'), ('aligner', 'aligner_url'), ('sed', 'sed_url')]
    matches = [i for i, lane in enumerate(lanes)
               if all(manifest['config'][service]['endpoint_sha256'] == endpoint_hash(lane[url])
                      for service, url in pairs)]
    if len(matches) != 1:
        raise ValueError('Frozen manifest must match exactly one full ASR/retry/aligner/SED lane')
    return matches[0]


def select_job(queue, lane, bindings, ready_at, now):
    eligible = [i for i in queue if ready_at.get(i, 0) <= now and bindings.get(i, lane) == lane]
    pinned = [i for i in eligible if i in bindings]
    return next(iter(pinned or eligible), None)


def transient_failure(log_tail):
    """Only retry a known transport error at the end of a fresh attempt log."""
    last = log_tail.strip().splitlines()[-1:] or ['']
    return last[0] in {
        'RuntimeError: SED service connection error or timeout',
        'RuntimeError: SED label service connection error or timeout',
    }
