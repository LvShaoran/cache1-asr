"""Static, selection, original PCM and Node integration checks; never launch a browser."""
import base64
import hashlib
import json
import re
import subprocess
import wave
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from build_page import HERE, ROOT, OUT, MEETING, ATTR, read, sha, save


def main():
    build=read(OUT/'build_verification.json'); protocol=read(OUT/'selection_protocol.json')
    for name,digest in build['output_sha256'].items(): assert sha(OUT/name)==digest,name
    for name,digest in build['asset_sha256'].items(): assert sha(OUT/name)==digest,name
    for name,digest in protocol['source_sha256'].items(): assert sha(ROOT/name)==digest,name
    for name,digest in protocol['script_sha256'].items(): assert sha(HERE/name)==digest,name
    data=read(OUT/'dataset.metadata.json'); manifest=read(OUT/'review_manifest.json')
    cases=data['cases']; assert len(cases)==len({c['candidate_id'] for c in cases})==446
    assert Counter(c['dataset'] for c in cases)=={'aishell4':186,'alimeeting':260}
    selected={r['case_key'].split(':',1)[1]:r for r in read(ATTR/'prediction_comparison/per_case.json') if r['source']!='original120'}
    assert {c['candidate_id'] for c in cases}==set(selected)
    for m in manifest:
        assert m['prediction']==selected[m['candidate_id']]['prediction']
        assert m['text_direction']==selected[m['candidate_id']]['text_direction']
        assert m['q0_direction']==selected[m['candidate_id']]['q0_direction']
    assert Counter(m['prediction'] for m in manifest)=={'CORRECT':251,'ERROR':195}
    forbidden={'prediction','text_delta','q0_delta','score_reference','score_hypothesis','reference_nll','hypothesis_nll','text_reason','decision_origin'}
    def walk(value):
        if isinstance(value,dict):
            assert not forbidden.intersection(value), forbidden.intersection(value)
            for v in value.values():walk(v)
        elif isinstance(value,list):
            for v in value:walk(v)
    walk(data)
    html=(OUT/'human_annotation_v2.html').read_text()
    assert read(OUT/'dataset.metadata.json')==json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>',html,re.S)[1])
    ids=re.findall(r'\bid="([^"]+)"',html.split('<script id="dataset"')[0]);assert len(ids)==len(set(ids))
    assert '<select' not in html and 'XMLHttpRequest' not in html and 'fetch(' not in html
    assert '<section class="card" id="stage2" hidden>' in html
    audio_sources={a['recording_id']:a for a in read(MEETING/'review_audio.json')}
    track_by_id={t['recording_id']:t for t in data['audio_tracks']}
    byte_checks=0
    for t in data['audio_tracks']:
        with wave.open(str(MEETING/audio_sources[t['recording_id']]['path']),'rb') as wf:
            for chunk in t['chunks']:
                raw=(OUT/chunk['path']).read_text();match=re.fullmatch(r'MeetingAudio.register\("([a-f0-9]+)","([A-Za-z0-9+/=]+)"\);\n',raw)
                assert match and match[1]==chunk['id'];pcm=base64.b64decode(match[2],validate=True)
                wf.setpos(chunk['start_sample']);expected=wf.readframes(chunk['end_sample']-chunk['start_sample'])
                assert expected==pcm and hashlib.sha256(pcm).hexdigest()==chunk['pcm_sha256'];byte_checks+=1
    def range_covered(rid,bounds):
        track=track_by_id[rid];lo,hi=[round(x*16000) for x in bounds]
        assert 0<=lo<hi<=track['frames']
        count=sum(max(0,min(hi,c['end_sample'])-max(lo,c['start_sample'])) for c in track['chunks'])
        assert count==hi-lo,(rid,bounds)
    for c in cases:
        for s in ('reference','hypothesis'):
            assert c[s][slice(*c['span'][s+'_char_range'])]==c['span'][s+'_span']
        range_covered(c['recording_id'],c['full_audio']['seconds'])
        if c['local_audio']['available']:range_covered(c['recording_id'],c['local_audio']['seconds'])
        for v in c['context_views']:range_covered(v['recording_id'],[v['start_sec'],v['end_sec']])
    for name in ('core.js','app.js','audio.js','test_review.js','validate_export.js'):
        subprocess.run(['node','--check',str(HERE/name)],check=True,capture_output=True,text=True)
    result=subprocess.run(['node',str(HERE/'test_review.js')],check=True,capture_output=True,text=True)
    (OUT/'logic_tests.json').write_text(result.stdout)
    tests=json.loads(result.stdout);assert tests['checks']==15 and not tests['real_browser_test']
    with zipfile.ZipFile(OUT/'meeting_equal_review_v2.zip') as z:
        assert z.testzip() is None
        assert set(z.namelist())=={'human_annotation_v2.html','README.md',*build['asset_sha256']}
    save('delivery_verification.json',dict(verified_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        selected=446,method='equal',correct=251,error=195,exact_frozen_subset=True,
        node_logic_and_dom_harness_checks=15,pcm_chunks_byte_identical=byte_checks,
        all_local_full_and_neighbor_audio_ranges_packaged=True,model_scores_and_predictions_not_in_page=True,
        javascript_syntax_checks=5,zip_integrity_verified=True,source_files_unchanged=len(protocol['source_sha256']),
        local_windows_available=build['local_windows_available'],browser_interaction_test='PAUSED_BY_USER',
        limitations=['No real browser rendering/playback/download/file:// test in this delivery; Node DOM/media-event harness only',
                     'Local windows reuse forced alignment estimates; user must verify target coverage',
                     'Cross-track physical synchronization not newly measured'],
        no_new_model_calls=True,no_test_annotations_in_page=True,
        source_test_sha256={n:sha(HERE/n) for n in ('verify.py','test_review.js','validate_export.js')},
        output_sha256={n:sha(OUT/n) for n in ('human_annotation_v2.html','dataset.metadata.json','review_manifest.json',
                    'selection_protocol.json','build_verification.json','logic_tests.json','meeting_equal_review_v2.zip','README.md')}))
    print(json.dumps({'cases':446,'logic_checks':tests['checks'],'pcm_chunks':byte_checks,'browser':'paused'},ensure_ascii=False))


if __name__=='__main__':main()
