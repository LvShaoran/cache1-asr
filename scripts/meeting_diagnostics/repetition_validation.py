"""Frozen 1.1 repetition-penalty check: four remaining anomalies and ten controls."""
import collections
import html
import json
import os
from pathlib import Path
import re
import time

import resegment as r

BASE = r.ROOT / 'evidence/capacity/aishell4_pause_validation'
OUT = BASE / 'repetition_validation'
PILOT = '20200620_M_R002S04C01_0088'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source_summary = json.loads((BASE/'summary.json').read_text())
    selected = []; inputs = [BASE/'summary.json']; allrows = {}; allblocks = {}
    for rid, summary in sorted(source_summary['meetings'].items()):
        dest = BASE/'meetings'/rid
        rows = {p.stem: json.loads(p.read_text()) for p in sorted((dest/'rows').glob('*.json'))}
        blocks = [json.loads(x) for x in (dest/'comparison.jsonl').read_text().splitlines()]
        allrows[rid] = rows; allblocks[rid] = blocks
        inputs.append(dest/'comparison.jsonl')
        anomalies = {x['segment_id'] for x in summary['asr_repetition_screen']}
        for sid in sorted(anomalies-{PILOT}):
            selected.append({'recording_id':rid,'segment_id':sid,'group':'remaining_anomalies'})
        forbidden = {sid for b in blocks if anomalies.intersection(b['new_segment_ids']) for sid in b['new_segment_ids']}
        eligible = [x for sid,x in rows.items() if sid not in forbidden and x['duration_seconds']>=8 and x['transcript'].strip()]
        assert eligible, rid
        # Selection does not use reference text or error rates; normal means no long-output screen flag.
        control = min(eligible,key=lambda x:(abs((x['start_seconds']+x['end_seconds'])/2-summary['audio_seconds']/2),x['segment_id']))
        selected.append({'recording_id':rid,'segment_id':control['segment_id'],'group':'controls'})
    assert collections.Counter(x['group'] for x in selected)=={'remaining_anomalies':4,'controls':10}
    for x in selected:
        row = allrows[x['recording_id']][x['segment_id']]
        inputs += [BASE/'meetings'/x['recording_id']/'rows'/(x['segment_id']+'.json'),Path(row['audio_path'])]
    protected = {str(p):r.sha(p) for p in inputs}
    protocol = {'created_at':r.now(),'selected':selected,'parameters':{'repetition_penalty':1.1},
                'protected_hashes':protected,'model':'/data/lsr/models/Qwen3-ASR-1.7B',
                'selection':'All four remaining screened anomalies; one control per meeting >=8s and nonempty, nearest meeting midpoint, outside all anomaly-containing evaluation blocks. Controls mean not screened for extreme output, not manually confirmed accurate.',
                'comparison':'Same audio, model, language and default generation settings; only repetition_penalty=1.1 changes. Original baseline cached. One new request per selected clip; no tuning/retry on scores. No new SED/diarization/forced alignment. Same frozen common blocks and reference for paired CER/WER; replace only selected transcripts, retain all other cached transcripts in affected blocks. Separate anomaly and control groups; no revised full-benchmark score.'}
    if (OUT/'protocol.json').exists():
        prior=json.loads((OUT/'protocol.json').read_text());assert prior['selected']==selected and prior['protected_hashes']==protected
    else:r.save(OUT/'protocol.json',protocol)
    session=r.requests.Session();session.trust_env=False;results=[]
    for i,x in enumerate(selected):
        sid=x['segment_id'];row=allrows[x['recording_id']][sid];ap=Path(row['audio_path']);response_path=OUT/'responses'/(sid+'.json')
        data={'model':protocol['model'],'language':'zh','response_format':'json','repetition_penalty':1.1}
        r.save(OUT/'status.json',{'updated_at':r.now(),'stage':'ASR','completed':i,'total':14,'current_segment':sid})
        if response_path.exists():body=json.loads(response_path.read_text())
        else:
            start=time.monotonic()
            with ap.open('rb') as f:
                response=session.post('http://127.0.0.1:8002/v1/audio/transcriptions',files={'file':('audio.wav',f,'audio/wav')},data=data,timeout=(10,240))
            response.raise_for_status();body=response.json();assert isinstance(body.get('text'),str)
            r.save(response_path,body)
            r.save(OUT/'requests'/(sid+'.json'),{'data':data,'audio_sha256':r.sha(ap),'elapsed_seconds':time.monotonic()-start,'updated_at':r.now()})
        text=re.sub(r'^\s*(?:language\s+[^<\r\n]+)?<asr_text>','',body['text'],count=1).strip()
        n=len(r.chars(text));oldn=len(r.chars(row['transcript']))
        result={**x,'audio_path':str(ap),'start_seconds':row['start_seconds'],'end_seconds':row['end_seconds'],
                'old_transcript':row['transcript'],'new_transcript':text,'old_characters':oldn,'new_characters':n,
                'new_repetition_screen':n>max(100,20*row['duration_seconds']),'text_changed':text!=row['transcript']}
        results.append(result);r.save(OUT/'rows'/(sid+'.json'),result)
        print(json.dumps({k:v for k,v in result.items() if k not in {'old_transcript','new_transcript','audio_path'}},ensure_ascii=False),flush=True)
    result_map={x['segment_id']:x for x in results};comparisons=[];groups={}
    for group in ['remaining_anomalies','controls']:
        chosen={x['segment_id'] for x in selected if x['group']==group};totals={k:{m:collections.Counter() for m in ['cer','wer']} for k in ['original','penalty_1_1']}
        for rid,blocks in allblocks.items():
            rows=allrows[rid]
            for block in blocks:
                affected=chosen.intersection(block['new_segment_ids'])
                if not affected:continue
                baseline=' '.join(rows[sid]['transcript'] for sid in block['new_segment_ids'])
                assert baseline==block['hypotheses']['pause']
                new=' '.join(result_map[sid]['new_transcript'] if sid in chosen else rows[sid]['transcript'] for sid in block['new_segment_ids'])
                metrics={k:r.metric(block['reference'],t,True) for k,t in [('original',baseline),('penalty_1_1',new)]}
                assert metrics['original']==block['scores']['rules']['pause']
                for m in ['cer','wer']:
                    assert metrics['original'][m]['reference_units']==metrics['penalty_1_1'][m]['reference_units']
                    for k in totals:totals[k][m].update({f:metrics[k][m][f] for f in ['errors','reference_units']})
                comparisons.append({'group':group,'recording_id':rid,'block_id':block['block_id'],'start_seconds':block['start_seconds'],'end_seconds':block['end_seconds'],
                                    'selected_ids':sorted(affected),'reference':block['reference'],'old_hypothesis':baseline,'new_hypothesis':new,'metrics':metrics})
        subset=[x for x in comparisons if x['group']==group]
        for metrics in totals.values():
            for value in metrics.values():value['rate']=value['errors']/value['reference_units'] if value['reference_units'] else None
        groups[group]={'selected_segments':len(chosen),'affected_blocks':len(subset),'metrics':totals,
                       'blocks_improved_cer':sum(x['metrics']['penalty_1_1']['cer']['errors']<x['metrics']['original']['cer']['errors'] for x in subset),
                       'blocks_worse_cer':sum(x['metrics']['penalty_1_1']['cer']['errors']>x['metrics']['original']['cer']['errors'] for x in subset),
                       'remaining_long_output_flags':sum(x['new_repetition_screen'] for x in results if x['group']==group)}
    assert all(r.sha(p)==h for p,h in protected.items())
    r.save(OUT/'comparison.json',comparisons)
    r.save(OUT/'summary.json',{'updated_at':r.now(),'groups':groups,'results':results,'source_hashes_unchanged':True,'same_reference_denominators':True})
    H=html.escape
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>重复惩罚1.1验证</title><style>body{font:16px system-ui;max-width:1150px;margin:30px auto;line-height:1.6}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:8px}pre{white-space:pre-wrap}section{border-top:1px solid #aaa;padding:15px}</style><h1>重复惩罚1.1：4个异常＋10个正常长度对照</h1>',
          '<p>保持原音频，只有repetition_penalty=1.1变化；baseline使用原缓存。正常对照只表示没有异常长输出，不表示原转写无误。本轮未运行SED、说话人分离或新对齐。完整主指标保留。以下CER/WER仅为所选片段涉及的固定共同时间块，块内其他转写不变；原/新使用相同参考及分母，不是单段或整个benchmark的错误率。</p><table><tr><th>组</th><th>片段/块</th><th>CER原→新</th><th>WER原→新</th></tr>']
    for group,v in groups.items():
        m=v['metrics'];page.append(f'<tr><td>{H(group)}</td><td>{v["selected_segments"]}/{v["affected_blocks"]}</td>'+''.join(f'<td>{m["original"][k]["rate"]:.3%}→{m["penalty_1_1"][k]["rate"]:.3%}</td>' for k in ['cer','wer'])+'</tr>')
    page.append('</table><p><a href="protocol.json">冻结方案</a> · <a href="summary.json">完整结果</a> · <a href="comparison.json">计分时间块</a></p>')
    for x in results:
        def display(t):return t if len(t)<1800 else t[:1200]+'\n……页面折叠，完整文字见JSON……\n'+t[-150:]
        page.append(f'<section><h2>{H(x["segment_id"])} — {H(x["group"])}</h2><p>字符{x["old_characters"]}→{x["new_characters"]}；{x["start_seconds"]:.3f}–{x["end_seconds"]:.3f}s</p><audio controls preload="none" src="{H(os.path.relpath(x["audio_path"],OUT))}"></audio><h3>原转写</h3><pre>{H(display(x["old_transcript"]))}</pre><h3>惩罚1.1转写</h3><pre>{H(display(x["new_transcript"]))}</pre><a href="rows/{H(x["segment_id"])}.json">完整对照</a></section>')
    (OUT/'review.html').write_text('\n'.join(page)+'</html>')
    r.save(OUT/'status.json',{'stage':'complete','completed':14,'total':14,'updated_at':r.now()})
    print(json.dumps(groups,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
