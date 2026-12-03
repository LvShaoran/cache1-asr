"""Inspect subthreshold events on the user-confirmed short spoken response."""
import hashlib
import json
from pathlib import Path
import requests

ROOT = Path('/data/lsr/dataflow')
BASE = ROOT / 'evidence/capacity/duplexconv_bulk/sed_routing_validation'
OUT = BASE / 'short_speech_probe'
SID = 'Edu--000002_ch01_u0002'


def main():
    plan = json.loads((BASE / 'plan.json').read_text())
    row = next(x for x in plan['records'] if x['recording_id'] == SID)
    audio = Path(row['normalized_audio_path'])
    sha = hashlib.sha256(audio.read_bytes()).hexdigest()
    assert sha == plan['protected'][str(audio)]
    OUT.mkdir(exist_ok=True)
    session = requests.Session()
    session.trust_env = False
    results = []
    try:
        for threshold in (.3, .1, .05):
            dest = OUT / f'raw_{threshold}.json'
            if dest.exists():
                result = json.loads(dest.read_text())
            else:
                with audio.open('rb') as stream:
                    response = session.post('http://127.0.0.1:8015/v1/audio/events',
                        files={'file': (audio.name, stream, 'audio/wav')},
                        data={'threshold': threshold, 'min_duration_seconds': 0, 'merge_gap_seconds': 0},
                        timeout=120)
                response.raise_for_status()
                result = response.json()
                dest.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
            results.append(result)
    finally:
        session.close()
    result = dict(recording_id=SID, audio_sha256=sha, user_observation='用户清晰听到“好”',
                  production_threshold_changed=False, results=results)
    (OUT/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    for r in results:
        print(json.dumps(dict(threshold=r['threshold'], events=r['events']),ensure_ascii=False))


if __name__ == '__main__':
    main()
