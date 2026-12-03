"""Build one portable HTML page; no server, inference or external assets."""
import base64
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path('/data/lsr/dataflow/evidence/capacity/asr_audio_evidence_feasibility')


def main():
    source = OUT / 'annotation_candidates.jsonl'
    raw = source.read_bytes()
    rows = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
    assert len({r['candidate_id'] for r in rows}) == len(rows)
    cases = []
    for row in rows:
        audio = Path(row['audio_path']).read_bytes()
        assert audio[:4] == b'RIFF' and audio[8:12] == b'WAVE'
        item = {k: row[k] for k in ('candidate_id', 'recording_id', 'audio_path', 'reference',
                                    'hypothesis', 'duration_sec', 'span', 'number_of_differences_in_recording')}
        for side in ('reference', 'hypothesis'):
            a, b = item['span'][side + '_char_range']
            assert item[side][a:b] == item['span'][side + '_span']
        item['audio_sha256'] = hashlib.sha256(audio).hexdigest()
        item['audio_data'] = 'data:audio/wav;base64,' + base64.b64encode(audio).decode('ascii')
        item['a_side'] = ('reference', 'hypothesis')[int(hashlib.sha256(
            ('annotation-order-v1:' + row['candidate_id']).encode()).hexdigest()[-1], 16) % 2]
        cases.append(item)
    source_digest = hashlib.sha256(raw).hexdigest()
    dataset_id = hashlib.sha256(json.dumps({'source_sha256': source_digest,
        'audio_sha256': [c['audio_sha256'] for c in cases], 'order': 'annotation-order-v1',
        'scope': 'highlighted_difference'}, sort_keys=True).encode()).hexdigest()
    data = dict(dataset_id=dataset_id, source_sha256=source_digest,
                description='idea1 音频证据：120 条待人工标注预选', cases=cases)
    encoded = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    template = (HERE / 'page.html').read_text()
    # Replace each template marker once; source data is never interpreted as a template.
    pieces = template.split('__DATASET__')
    assert len(pieces) == 2
    page = pieces[0] + encoded + pieces[1].replace('__CORE__', (HERE / 'core.js').read_text(), 1).replace(
        '__APP__', (HERE / 'app.js').read_text(), 1)
    dest = OUT / 'human_annotation.html'
    dest.write_text(page, encoding='utf-8')
    print(json.dumps(dict(path=str(dest),bytes=dest.stat().st_size,cases=len(cases),
                         dataset_id=dataset_id,embedded_audio=True),ensure_ascii=False))


if __name__ == '__main__':
    main()
