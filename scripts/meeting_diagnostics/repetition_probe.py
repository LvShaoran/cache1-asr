"""Small, frozen ASR repetition ablation; never replace primary batch results."""
import collections
import html
import json
import os
from pathlib import Path
import re
import time

import resegment as r

RID = '20200620_M_R002S04C01'
SID = RID + '_0088'
SOURCE = r.ROOT / 'evidence/capacity/aishell4_pause_validation/meetings' / RID
OUT = r.ROOT / 'evidence/capacity/aishell4_pause_validation/repetition_probe'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    row_path = SOURCE / 'rows' / (SID + '.json')
    raw_path = SOURCE / 'responses' / SID / 'asr.json'
    row = json.loads(row_path.read_text())
    rec_path = r.BASE / 'recordings/aishell4' / (RID + '.json')
    rec = json.loads(rec_path.read_text())
    protected = {str(p): r.sha(p) for p in [row_path, raw_path, rec_path, Path(row['audio_path'])]}
    a, b = row['start_sample'], row['end_sample']
    experiments = [
        ('baseline_repeat', a, b, {}),
        ('limit_only', a, b, {'max_completion_tokens': 512}),
        ('penalty_only', a, b, {'repetition_penalty': 1.1}),
        ('penalty_and_limit', a, b, {'repetition_penalty': 1.1, 'max_completion_tokens': 512}),
        ('extend_left_1s', a-16000, b, {}),
        ('extend_right_1s', a, b+16000, {}),
        ('extend_both_1s', a-16000, b+16000, {}),
    ]
    protocol = {'created_at': r.now(), 'source_segment': SID, 'protected_hashes': protected,
                'experiments': experiments, 'model': '/data/lsr/models/Qwen3-ASR-1.7B',
                'policy': 'One response per condition, no score-based retries; retain all original results. Boundary extensions preserve the entire original interval. No corpus CER/WER replacement; changing context changes reference scope. Reference never supplied to ASR. No new SED or diarization.',
                'parameter_support': 'Local vLLM TranscriptionRequest and speech_to_text forward repetition_penalty and max_completion_tokens to sampling params.',
                'reference_for_listening_only': row['reference_for_alignment']}
    if not (OUT/'protocol.json').exists(): r.save(OUT/'protocol.json', protocol)
    else:
        previous = json.loads((OUT/'protocol.json').read_text())
        assert previous['protected_hashes'] == protected
        assert previous['experiments'] == json.loads(json.dumps(experiments))
    session = r.requests.Session(); session.trust_env = False
    results = []

    def collect(name, text, ap, start, end, params, response_path):
        text = re.sub(r'^\s*(?:language\s+[^<\r\n]+)?<asr_text>', '', text, count=1).strip()
        compact = r.chars(text)
        item = {'name': name, 'audio_path': str(ap), 'start_seconds': start/16000,
                'end_seconds': end/16000, 'parameters': params, 'response_path': str(response_path),
                'transcript': text, 'characters': len(compact), 'ranhou_count': text.count('然后'),
                'en_count': text.count('嗯'), 'repetition_screen': len(compact)>max(100,20*(end-start)/16000)}
        results.append(item)
        print(json.dumps({k:v for k,v in item.items() if k not in {'transcript','audio_path','response_path'}},ensure_ascii=False),flush=True)

    collect('original_cached', json.loads(raw_path.read_text())['text'], row['audio_path'], a,b,{}, raw_path)
    for name, start, end, params in experiments:
        response_path = OUT/(name+'.json')
        if (start,end)==(a,b): ap=Path(row['audio_path'])
        else:
            ap=OUT/(name+'.wav')
            with r.sf.SoundFile(rec['normalized_audio_path']) as f:
                assert 0<=start<end<=len(f)
                f.seek(start); pcm=f.read(end-start,dtype='int16')
            if not ap.exists(): r.sf.write(ap,pcm,16000,subtype='PCM_16')
            actual,sr=r.sf.read(ap,dtype='int16'); assert sr==16000 and r.np.array_equal(pcm,actual)
            original,sr=r.sf.read(row['audio_path'],dtype='int16')
            assert r.np.array_equal(actual[a-start:b-start],original)
        if not response_path.exists():
            data={'model':protocol['model'],'language':'zh','response_format':'json',**params}
            t=time.monotonic()
            with ap.open('rb') as f:
                response=session.post('http://127.0.0.1:8002/v1/audio/transcriptions',files={'file':('audio.wav',f,'audio/wav')},data=data,timeout=(10,240))
            response.raise_for_status(); body=response.json(); assert isinstance(body.get('text'),str)
            r.save(response_path,body)
            r.save(OUT/(name+'.request.json'),{'data':data,'audio_sha256':r.sha(ap),'elapsed_seconds':time.monotonic()-t,'at':r.now()})
        collect(name,json.loads(response_path.read_text())['text'],ap,start,end,params,response_path)
        r.save(OUT/'status.json',{'stage':'running','completed':len(results)-1,'total':len(experiments),'updated_at':r.now()})
    assert all(r.sha(p)==h for p,h in protected.items())
    r.save(OUT/'summary.json',{'updated_at':r.now(),'results':results,'protected_files_unchanged':True,'original_audio_fully_retained_in_all_variants':True})
    H=html.escape
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>重复输出小范围对照</title><style>body{font:16px system-ui;max-width:1100px;margin:30px auto;line-height:1.6}pre{white-space:pre-wrap}section{border-top:1px solid #aaa;padding:15px}</style><h1>“然后”重复输出对照</h1>',
          '<p>仅诊断一个异常片段；原始总分和转写不修改。边界组只扩展、不删除原音频。参考仅供试听，不传给ASR。重复消失不等于识别正确；不同音频范围不直接比较CER/WER。</p>',
          '<details><summary>原区间投影参考（可能含多人交叠）</summary><p>'+H(row['reference_for_alignment'])+'</p></details>']
    for x in results:
        transcript=x['transcript'];display=transcript if len(transcript)<1800 else transcript[:1200]+'\n……页面折叠展示，完整响应见链接……\n'+transcript[-200:]
        audio=os.path.relpath(x['audio_path'],OUT);raw=os.path.relpath(x['response_path'],OUT)
        page.append(f'<section><h2>{H(x["name"])}</h2><p>{x["start_seconds"]:.3f}–{x["end_seconds"]:.3f}s；字符{x["characters"]}；“然后”{x["ranhou_count"]}次；参数{H(str(x["parameters"]))}</p><audio controls preload="none" src="{H(audio)}"></audio><pre>{H(display)}</pre><a href="{H(raw)}">完整原始响应</a></section>')
    (OUT/'review.html').write_text('\n'.join(page)+'</html>')
    r.save(OUT/'status.json',{'stage':'complete','completed':len(experiments),'total':len(experiments),'updated_at':r.now()})


if __name__ == '__main__': main()
