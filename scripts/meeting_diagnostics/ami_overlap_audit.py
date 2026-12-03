"""Offline AMI target-reference overlap audit; no inference or source changes."""
import collections
import hashlib
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path

from english_pause import SOURCE,OUT as PARENT,metric,r

OUT=PARENT/'ami_overlap_audit'


def aggregate(rows):
    out={'segments':len(rows),'word_errors':0,'reference_words':0,'character_errors':0,'reference_characters':0,
         'clip_seconds':sum(x['duration_seconds'] for x in rows),'annotation_overlap_seconds':sum(x['other_speaker_overlap_seconds'] for x in rows)}
    for x in rows:
        for m,ef,nf in [('wer','word_errors','reference_words'),('cer','character_errors','reference_characters')]:
            out[ef]+=x['current_scores'][m]['errors'];out[nf]+=x['current_scores'][m]['reference_units']
    out['wer']=out['word_errors']/out['reference_words'] if out['reference_words'] else None
    out['cer']=out['character_errors']/out['reference_characters'] if out['reference_characters'] else None
    return out


def bin_name(ratio):
    if ratio==0:return '0'
    if ratio<=.25:return '(0,25%]'
    if ratio<=.5:return '(25%,50%]'
    if ratio<=.75:return '(50%,75%]'
    return '(75%,100%]'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert json.loads((PARENT/'status.json').read_text())['stage']=='paused_by_user'
    paths=sorted((SOURCE/'rows/ami').glob('*.json'));hashes={str(p):r.sha(p) for p in paths}
    records=[json.loads(p.read_text()) for p in paths]
    assert len(records)==5059 and all(x['collection_role']=='development' and not x['redacted'] for x in records)
    lexical=[x for x in records if x['reference_applicability']=='lexical'];events=[x for x in records if x['reference_applicability']=='event_only']
    assert len(lexical)==4629 and len(events)==430
    meetings=collections.defaultdict(list)
    for x in lexical:meetings[x['session_id']].append(x)
    # Independently reconstruct union of other-speaker annotation overlaps.
    for sid,rows in meetings.items():
        for x in rows:
            spans=[(max(x['start_seconds'],y['start_seconds']),min(x['end_seconds'],y['end_seconds'])) for y in rows
                   if x['speaker_id']!=y['speaker_id'] and y['start_seconds']<x['end_seconds'] and y['end_seconds']>x['start_seconds']]
            overlaps=r.union(spans);seconds=sum(b-a for a,b in overlaps)
            assert abs(seconds-x['other_speaker_overlap_seconds'])<1e-6,x['sample_id']
            x['overlap_ratio']=seconds/x['duration_seconds'];assert 0<=x['overlap_ratio']<=1+1e-6
            x['overlap_ratio']=min(1.,x['overlap_ratio']);x['ratio_bin']=bin_name(x['overlap_ratio'])
            x['current_scores']=metric(x['reference_lexical'],x['transcript'])
    mismatches=[]
    for x in lexical:
        old=x['source_scores'];new=x['current_scores']
        if any(old[k]!=new[m][f] for k,m,f in [('word_errors','wer','errors'),('reference_words','wer','reference_units'),('character_errors','cer','errors'),('reference_characters','cer','reference_units')]):
            mismatches.append({'sample_id':x['sample_id'],'old':old,'current':new})
    groups={'all_lexical':aggregate(lexical),'no_overlap':aggregate([x for x in lexical if x['overlap_ratio']==0]),'any_overlap':aggregate([x for x in lexical if x['overlap_ratio']>0])}
    bins={name:aggregate([x for x in lexical if x['ratio_bin']==name]) for name in ['0','(0,25%]','(25%,50%]','(50%,75%]','(75%,100%]']}
    per_meeting={sid:{'no_overlap':aggregate([x for x in rows if x['overlap_ratio']==0]),'any_overlap':aggregate([x for x in rows if x['overlap_ratio']>0])} for sid,rows in sorted(meetings.items())}
    non=groups['no_overlap'];ov=groups['any_overlap'];allrows=groups['all_lexical']
    # Selected review examples deliberately include several exposure levels, not only errors.
    selected=[]
    for name in bins:
        candidates=[x for x in lexical if x['ratio_bin']==name and x['current_scores']['wer']['reference_units']>=5]
        ranked=sorted(candidates,key=lambda x:(-x['current_scores']['wer']['errors'],x['sample_id']))
        selected+=ranked[:3]
        controls=sorted([x for x in candidates if x['current_scores']['wer']['errors']==0],key=lambda x:x['sample_id'])
        selected+=controls[:2]
    assert len({x['sample_id'] for x in selected})==len(selected)
    for x in selected:assert r.sha(x['normalized_audio_path'])==x['normalized_audio_sha256']
    summary={'updated_at':r.now(),'scope':'AMI all 10 development meetings /39 headsets, original official target intervals and cached ASR; lexical rows scored, pure event rows separate.',
             'model_calls':0,'original_rows':len(records),'lexical_rows':len(lexical),'event_only_rows_not_in_lexical_metrics':len(events),'groups':groups,'ratio_bins':bins,'per_meeting':per_meeting,
             'overlap_reference_word_share':ov['reference_words']/allrows['reference_words'],'overlap_word_error_share':ov['word_errors']/allrows['word_errors'],
             'overlap_minus_nonoverlap_wer_pp':100*(ov['wer']-non['wer']),
             'meetings_overlap_wer_higher':sum(d['any_overlap']['wer']>d['no_overlap']['wer'] for d in per_meeting.values() if d['any_overlap']['wer'] is not None and d['no_overlap']['wer'] is not None),
             'source_score_mismatches':mismatches,'selected_review_rows':len(selected),
             'limitations':['Overlap is union of different speakers official lexical annotation intervals, not frame-level confirmed simultaneous speech. Pauses within annotations may overestimate overlap.',
                            'Clip metrics apply to whole utterances, not just overlapped words; no causal attribution of individual errors.',
                            'Different clip lengths, speakers, content and recording conditions confound group differences; no statistical significance claim.',
                            'Errors in old headset clips are not the failed full-track recutting experiment. No target extraction or new ASR tested.']}
    r.save(OUT/'summary.json',summary);r.save(OUT/'selected_review.json',selected)
    (OUT/'rows.jsonl').write_text(''.join(json.dumps({k:x[k] for k in ['sample_id','session_id','recording_id','speaker_id','start_seconds','end_seconds','duration_seconds','other_speaker_overlap_seconds','overlap_ratio','ratio_bin','reference_lexical','transcript','current_scores','normalized_audio_path']},ensure_ascii=False)+'\n' for x in lexical))
    r.save(OUT/'protocol.json',{'updated_at':r.now(),'protected_hashes':hashes,'row_selection':'All lexical AMI development rows; 430 event-only rows retained in sources and excluded from lexical error rates consistently.',
        'grouping':'Official lexical time-interval intersection across speakers in same meeting, union lengths; ratio bins fixed before inspection.',
        'scoring':'Current shared English numeric/glyph normalization, whitespace WER and whitespace-free CER. Same per-source-clip scope as original target-headset evaluation.',
        'review_selection':'Per ratio bin: up to3 highest absolute word errors and up to2 zero-word-error controls, min5 reference words, deterministic sample-id ties. Selected examples are not prevalence estimates.',
        'accepted_routing':'AMI personal headset: preserve official target-speaker time scope. AISHELL-4/ICSI mixed speech: reliable pauses and conditional1.1 retry. Rules recorded, no generic operator/pipeline defaults changed.'})
    H=html.escape
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>AMI目标范围内重叠审计</title><style>body{font:16px system-ui;max-width:1100px;margin:30px auto;line-height:1.7}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px}details{margin:10px;padding:10px;border:1px solid #ccc}</style><h1>AMI：目标人官方范围内，重叠与错误分布</h1>',
          '<p>复用全部10场39耳麦的旧官方切片和ASR，无新推理；4629词汇片段计分，430纯事件行不混入词汇指标。“重叠”是不同人官方词汇标注区间相交，不是逐帧声学确认。整段CER/WER不能直接归因于重叠位置。</p>',
          '<table><tr><th>组别</th><th>片段数</th><th>参考词</th><th>词错误</th><th>WER</th><th>CER</th></tr>']
    for label,key in [('全部词汇片段','all_lexical'),('无标注重叠','no_overlap'),('有标注重叠','any_overlap')]:
        x=groups[key];page.append(f'<tr><td>{label}</td><td>{x["segments"]}</td><td>{x["reference_words"]}</td><td>{x["word_errors"]}</td><td>{x["wer"]:.4%}</td><td>{x["cer"]:.4%}</td></tr>')
    page+=['</table><h2>重叠时长占片段时长</h2><table><tr><th>占比</th><th>片段数</th><th>WER</th><th>CER</th></tr>']
    for name,x in bins.items():page.append(f'<tr><td>{H(name)}</td><td>{x["segments"]}</td><td>{x["wer"]:.4%}</td><td>{x["cer"]:.4%}</td></tr>')
    page+=['</table><p>试听示例为每组高错误及零错误对照，故不是随机样本，不用于估计错误发生率。现有流程保持，分离模型未接入。</p><p><a href="summary.json">完整分组与逐会议统计</a> · <a href="validation.json">核验</a></p>']
    for x in selected:
        url=os.path.relpath(x['normalized_audio_path'],OUT);w=x['current_scores']['wer']
        page.append(f'<details><summary>{H(x["sample_id"])}；重叠占比{x["overlap_ratio"]:.1%}；WER{w["rate"]:.1%}</summary><audio controls preload="none" src="{H(url)}"></audio><p>参考：{H(x["reference_lexical"])}</p><p>ASR：{H(x["transcript"])}</p></details>')
    (OUT/'review.html').write_text('\n'.join(page)+'</html>')
    assert non['segments']+ov['segments']==len(lexical)
    for field in ['segments','word_errors','reference_words','character_errors','reference_characters']:
        assert sum(x[field] for x in bins.values())==allrows[field]
        assert sum(g[field] for d in per_meeting.values() for g in d.values())==allrows[field]
    assert all(r.sha(p)==h for p,h in hashes.items())
    r.save(OUT/'validation.json',{'updated_at':r.now(),'input_rows_unchanged':len(hashes),'overlap_seconds_independently_reconstructed_all_lexical_rows':True,
       'all_groups_and_per_meeting_counts_verified':True,'source_score_mismatch_count':len(mismatches),'review_audio_hashes_verified':len(selected),'batch_still_paused':json.loads((PARENT/'status.json').read_text())['stage']=='paused_by_user'})
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in {'href','src'}:assert (OUT/v).resolve().is_file(),v
    Links().feed((OUT/'review.html').read_text())
    print(json.dumps({**{k:summary[k] for k in ['groups','ratio_bins','overlap_reference_word_share','overlap_word_error_share','overlap_minus_nonoverlap_wer_pp','meetings_overlap_wer_higher']},'source_score_mismatch_count':len(mismatches)},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
