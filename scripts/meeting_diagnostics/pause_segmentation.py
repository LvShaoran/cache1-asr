"""Single-stream meeting experiment: only verified pauses propose ordinary cuts."""
import collections
import fcntl
import html
import json
import math
import os
from pathlib import Path
import re
import traceback

import resegment as r

ROOT=r.ROOT
OUT=ROOT/'evidence/capacity/aishell4_pause_segmentation'
LEGACY=ROOT/'evidence/capacity/aishell4_resegmentation'
RULES={'target_min_seconds':15,'max_seconds':25,'minimum_early_cut_seconds':5,
       'vad_gap_seconds':.4,'long_pause_seconds':1.5,'gap_center_energy_window_seconds':.2,
       'speech_context_seconds':2,'max_gap_to_speech_energy_db':-6,
       'fallback':'lowest-energy 80ms window on 40ms grid between 20 and 25s; flag possible word cut',
       'speaker_overlap_sed_changes':'annotations only, never boundary proposals','full_waveform':'partition exactly once'}


def pause_candidates(wave,vad,sr=16000):
    candidates=[]
    for left,right in zip(vad,vad[1:]):
        a,b=left[1],right[0]
        if b-a<.4:continue
        mid=(a+b)/2
        center=wave[max(0,round((mid-.1)*sr)):min(len(wave),round((mid+.1)*sr))]
        speech=r.np.concatenate([wave[round(max(left[0],a-2)*sr):round(a*sr)],
                                 wave[round(b*sr):round(min(right[1],b+2)*sr)]])
        if len(center)==0 or len(speech)<round(.1*sr):continue
        frame=round(.02*sr);count=len(speech)//frame
        powers=r.np.mean(speech[:count*frame].reshape(count,frame).astype('float64')**2,axis=1)
        speech_power=float(r.np.median(powers));gap_power=float(r.np.mean(center.astype('float64')**2))
        ratio_db=10*math.log10(max(gap_power,1e-15)/max(speech_power,1e-15))
        candidates.append({'sample':round(mid*sr),'gap_start_seconds':a,'gap_end_seconds':b,
                           'gap_seconds':b-a,'energy_ratio_db':ratio_db,
                           'reliable':speech_power>1e-12 and ratio_db<=-6})
    return candidates


def select_cuts(wave,candidates,sr=16000):
    valid=[c for c in candidates if c['reliable']]
    cuts=[0];reasons={0:['recording_start']}
    while cuts[-1]<len(wave):
        start=cuts[-1];remaining=len(wave)-start
        options=[c for c in valid if start+5*sr<=c['sample']<=min(start+25*sr,len(wave)-sr)]
        long=[c for c in options if c['gap_seconds']>=1.5]
        if long:
            choice=long[0];cut=choice['sample'];reason='verified_long_pause'
        elif remaining<=25*sr:
            cut=len(wave);reason='recording_end'
        else:
            target=[c for c in options if c['sample']>=start+15*sr]
            if target:
                cut=target[-1]['sample'];reason='verified_pause_15_to_25s'
            elif options:
                cut=options[-1]['sample'];reason='verified_earlier_pause_avoids_hard_cut'
            else:
                choices=range(start+20*sr,start+25*sr+1,round(.04*sr))
                cut=min(choices,key=lambda x:float(r.np.mean(wave[max(start,x-640):min(len(wave),x+640)]**2)))
                reason='length_limit_low_energy_possible_word_cut'
        cuts.append(cut);reasons[cut]=[reason]
    assert all(0<b-a<=25*sr for a,b in zip(cuts,cuts[1:]))
    return cuts,reasons


def boundaries(wave,vad,ann,sr=16000):
    candidates=pause_candidates(wave,vad,sr)
    r.freeze(OUT/'pause_candidates.json',candidates)
    return select_cuts(wave,candidates,sr)


def comparison_blocks(cuts,old,legacy):
    # A common boundary may not split ANY input text/audio segment.
    intervals=[(x['start_sample'],x['end_sample']) for x in old+legacy]
    safe=[0]+[c for c in cuts[1:-1] if not any(a<c<b for a,b in intervals)]+[cuts[-1]]
    return list(zip(safe,safe[1:]))


def evaluate(old,new,cuts):
    legacy=sorted([json.loads(p.read_text()) for p in (LEGACY/'rows').glob('*.json')],key=lambda x:x['start_sample'])
    assert len(legacy)==348
    groups=comparison_blocks(cuts,old,legacy)
    totals=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(collections.Counter))))
    results=[];seen=collections.defaultdict(list)
    for index,(a,b) in enumerate(groups):
        members={name:[x for x in rows if a<=x['start_sample'] and x['end_sample']<=b]
                 for name,rows in [('official',old),('legacy348',legacy),('pause',new)]}
        ref=' '.join(x['reference_lexical'] for x in members['official'])
        hyps={name:' '.join(x['transcript'] for x in xs) for name,xs in members.items()}
        ids={name:[x['sample_id'] if name=='official' else x['segment_id'] for x in xs] for name,xs in members.items()}
        for name,values in ids.items():seen[name]+=values
        overlap=any(x['other_speaker_overlap_seconds']>0 for x in members['official'])
        scores={stage:{name:r.metric(ref,hyp,rules) for name,hyp in hyps.items()}
                for stage,rules in [('baseline',False),('rules',True)]}
        for group in ['all','source_overlap' if overlap else 'source_nonoverlap']:
            for stage,versions in scores.items():
                for name,metrics in versions.items():
                    for metric,v in metrics.items():totals[group][stage][name][metric].update(errors=v['errors'],reference_units=v['reference_units'],blocks=1)
        results.append({'block_id':index,'start_seconds':a/16000,'end_seconds':b/16000,'source_overlap':overlap,
                        'reference':ref,'hypotheses':hyps,'member_ids':ids,'scores':scores})
    for name,xs in [('official',old),('legacy348',legacy),('pause',new)]:
        assert collections.Counter(seen[name])==collections.Counter(x['sample_id'] if name=='official' else x['segment_id'] for x in xs)
    for stages in totals.values():
        for versions in stages.values():
            for metrics in versions.values():
                for v in metrics.values():v['rate']=v['errors']/v['reference_units'] if v['reference_units'] else None
            for m in ['cer','wer']:assert len({v[m]['reference_units'] for v in versions.values()})==1
    with (OUT/'comparison.jsonl').open('w') as f:
        for x in results:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
    return {'updated_at':r.now(),'status':'complete','recording_id':r.RID,'blocks':len(groups),
        'original_rows':len(old),'legacy_segments':len(legacy),'new_segments':len(new),'metrics':totals,
        'reference_alignment_status':dict(collections.Counter(x['reference_alignment']['status'] for x in new)),
        'asr_alignment_status':dict(collections.Counter(x['asr_alignment']['status'] for x in new)),
        'boundary_reasons':dict(collections.Counter(t for x in new for t in x['start_reasons'])),
        'empty_asr_segments':sum(not x['transcript'] for x in new),
        'asr_repetition_screen':[{'segment_id':x['segment_id'],'duration_seconds':x['duration_seconds'],'characters':len(r.chars(x['transcript']))}
            for x in new if len(r.chars(x['transcript']))>max(100,20*x['duration_seconds'])],
        'all_audio_partitioned_once':True,'all_reference_rows_counted_once':True,
        'same_reference_denominators':True,'new_qualified_hours':0,
        'limitations':['Global chronological mixed-speech reference, not speaker-attributed or official meeting metric.',
            'Common blocks differ from historical 71 blocks: compare columns in this result only.',
            'A block is overlap-positive if any source row overlaps; it can also include nonoverlap speech.',
            'Pause strategy changes context length; individual module causality is not isolated.']}


def publish(stage,done=0,total=0,error=None,summary=None):
    r.save(OUT/'status.json',{'updated_at':r.now(),'stage':stage,'processed_segments':done,'total_segments':total,'pid':os.getpid(),'error':error})
    begin,end='<!-- aishell4-pause-segmentation -->','<!-- /aishell4-pause-segmentation -->'
    body=f'''{begin}
## AISHELL-4 第一场可靠停顿切分试验

更新时间：{r.now()}；状态 `{stage}`；新片段 {done}/{total}。
仅 `{r.RID}`：复用整场标准化、VAD/信号诊断和SED/说话人标注；说话人、重叠和SED变化只作标记，不触发切分。
固定规则：VAD间隔≥0.4秒，间隔中心0.2秒平均能量较两侧各最多2秒语音的20ms帧能量中位数低≥6dB，才是可靠停顿；优先15–25秒内最后一个可靠停顿，≥1.5秒长停顿可在满5秒后提前切。缺少目标区停顿时优先5–15秒停顿，再无候选才在20–25秒低能量点兜底并标记可能截词。保留整场音频一次，不删除、无重复上下文。
新片段调用原Qwen ASR并做双路对齐。评价回到单流混合语音：原355条参考按时间排列；与原官方切片及之前348段方案用共同边界重算，三列同参考同分母。未重跑旧ASR，未做语义豁免或人声分离。

[状态](../evidence/capacity/aishell4_pause_segmentation/status.json) · [统计](../evidence/capacity/aishell4_pause_segmentation/summary.json) · [逐块比较](../evidence/capacity/aishell4_pause_segmentation/comparison.jsonl) · [切点依据](../evidence/capacity/aishell4_pause_segmentation/pause_candidates.json) · [日志](../evidence/capacity/aishell4_pause_segmentation/processing.log)
'''
    if summary:
        body+='\n| 本轮共同时间块，当前规则 | CER | WER |\n|---|---:|---:|\n'
        for name,label in [('official','官方切片'),('legacy348','此前348段方案'),('pause','可靠停顿新方案')]:
            v=summary['metrics']['all']['rules'][name]
            body+=f"| {label} | {v['cer']['rate']:.4%}（{v['cer']['errors']}/{v['cer']['reference_units']}） | {v['wer']['rate']:.4%}（{v['wer']['errors']}/{v['wer']['reference_units']}） |\n"
        body+=f"\n共同时间块 {summary['blocks']} 个。未必等于历史71块，不能直接与之前20.12%的CER横向比较；只能比较本表各列。\n"
    if error:body+='\n错误：'+error+'\n'
    body+=end
    p=ROOT/'data_registry/CAPACITY.md'
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);text=p.read_text()
        if begin in text:text=text[:text.index(begin)]+body+text[text.index(end)+len(end):]
        else:
            i=text.index('<!-- aishell4-moss-native -->');text=text[:i]+body+'\n\n'+text[i:]
        text=re.sub(r'^最后修改：.*$',f'最后修改：{r.now()}（北京时间）。',text,count=1,flags=re.M)
        lines=text.splitlines()
        for i,line in enumerate(lines):
            if line.startswith('| zh07 |'):
                cols=line.split('|');cols[4]=cols[4].split(' 第一场停顿切分：')[0].rstrip()+f' 第一场停顿切分：{stage}（{done}/{total}），见最新章节。 '
                lines[i]='|'.join(cols);break
        tmp=p.with_suffix('.md.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(p)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    hashes={str(p):r.sha(p) for p in LEGACY.rglob('*') if p.is_file() and p.suffix in ['.json','.jsonl','.html']}
    r.freeze(OUT/'legacy_hashes.json',hashes)
    r.freeze(OUT/'pause_protocol.json',{'parameters':RULES,'code_sha256':r.sha(__file__),
        'base_runner_sha256':r.sha(Path(r.__file__)),'legacy_hashes_sha256':r.sha(OUT/'legacy_hashes.json')})
    original_freeze=r.freeze
    def freeze(path,value):
        if path.name=='protocol.json':
            value=dict(value,segmentation=RULES,segmentation_wrapper_sha256=r.sha(__file__),
                       comparison='Common global blocks cut neither official, legacy348 nor new clips; all source rows counted once')
        original_freeze(path,value)
    r.OUT=OUT;r.AUDIO=ROOT/'datasets/aishell4/pause_segmentation'/r.RID
    r.freeze=freeze;r.boundaries=boundaries;r.evaluate=evaluate;r.publish=publish
    r.main()
    assert all(r.sha(p)==h for p,h in hashes.items()),'Legacy experiment modified'


if __name__=='__main__':
    try:main()
    except Exception as exc:
        publish('failed',error=f'{type(exc).__name__}: {exc}');traceback.print_exc();raise
