"""Offline native MOSS scoring on the exact frozen three-way evaluation blocks."""
import collections
import fcntl
import html
import importlib.metadata
import json
import os
from pathlib import Path
import re

from resegment import ROOT, RID, metric, sha, save, freeze, now, jieba, scoring_normalization_protocol

OUT=ROOT/'evidence/capacity/aishell4_moss'


def main():
    protected=[OUT/n for n in ['moss_raw.json','moss_raw.txt','moss_parsed.json','speaker_mapping.json',
        'three_way_comparison.jsonl','three_way_summary.json','summary.json','moss_protocol.json','asr_anomaly_audit.json']]
    hashes={str(p):sha(p) for p in protected}
    blocks=[json.loads(line) for line in (OUT/'three_way_comparison.jsonl').read_text().splitlines()]
    segments=json.loads((OUT/'moss_parsed.json').read_text())
    mapping=json.loads((OUT/'speaker_mapping.json').read_text())['mapping']
    prior=json.loads((OUT/'three_way_summary.json').read_text())
    assigned=collections.defaultdict(list)
    for index,s in enumerate(segments):
        speaker=mapping.get(s['speaker'],'moss:unmapped:'+s['speaker'])
        hit=[b['block_id'] for b in blocks if b['speaker']==speaker and b['start_seconds']-1/16000<=s['start'] and s['end']<=b['end_seconds']+1/16000]
        if len(hit)!=1:raise ValueError(f'Native segment {index} has {len(hit)} containing blocks; do not drop or split its text')
        assigned[hit[0]].append((index,s))
    freeze(OUT/'native_scoring_protocol.json',{'updated_scope':'one meeting, existing native MOSS text, offline only',
        'input_sha256':hashes,'code_sha256':sha(__file__),
        'metric_helper_sha256':sha(Path(__file__).with_name('resegment.py')),
        'scoring_code_sha256':sha(ROOT/'DataFlow/dataflow/utils/speech/error_rates.py'),
        'glyph_code_sha256':sha(ROOT/'DataFlow/dataflow/utils/speech/glyphs.py'),
        'scoring':scoring_normalization_protocol(),
        'jieba':{'version':importlib.metadata.version('jieba'),'HMM':False,'dictionary_sha256':sha(Path(jieba.__file__).parent/'dict.txt')},
        'blocks':'Reuse all 369 frozen three-way speaker/time blocks, unchanged reference text and mapping.',
        'native_assignment':'Each complete native segment contained in exactly one same-speaker block; never split text using approximate timestamps.',
        'empty_reference':'Predicted text in empty-reference blocks counts as insertion errors in corpus total.',
        'excluded_blocks':[],'semantic_exemptions':False,'model_calls':0})
    totals=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(collections.Counter)))
    speaker_totals=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
    results=[];seen=[]
    for b in blocks:
        items=sorted(assigned[b['block_id']],key=lambda x:(x[1]['start'],x[0]))
        seen += [index for index,s in items]
        text=' '.join(s['text'] for index,s in items)
        native={stage:metric(b['reference'],text,rules) for stage,rules in [('baseline',False),('rules',True)]}
        for stage in native:
            for m,v in native[stage].items():
                assert v['reference_units']==b['scores'][stage]['official'][m]['reference_units']
            combined=dict(b['scores'][stage],moss_native=native[stage])
            for system,metrics in combined.items():
                for m,v in metrics.items():totals[stage][system][m].update(errors=v['errors'],reference_units=v['reference_units'],blocks=1)
        for m,v in native['rules'].items():speaker_totals[b['speaker']][m].update(errors=v['errors'],reference_units=v['reference_units'])
        results.append(dict(b,native_segment_indices=[i for i,s in items],moss_native_transcript=text,moss_native_scores=native))
    assert sorted(seen)==list(range(len(segments)))
    for stage,systems in totals.items():
        for system,metrics in systems.items():
            for m,v in metrics.items():
                v['rate']=v['errors']/v['reference_units'] if v['reference_units'] else None
                if system!='moss_native':assert dict(v)==prior['metrics'][stage][system][m]
        for m in ['cer','wer']:assert len({v[m]['reference_units'] for v in systems.values()})==1
    for metrics in speaker_totals.values():
        for v in metrics.values():v['rate']=v['errors']/v['reference_units'] if v['reference_units'] else None
    with (OUT/'native_comparison.jsonl').open('w') as f:
        for b in results:f.write(json.dumps(b,ensure_ascii=False,allow_nan=False)+'\n')
    summary={'updated_at':now(),'status':'complete','recording_id':RID,'native_segments':len(segments),
        'blocks':len(blocks),'reference_rows':prior['official_reference_rows'],'metrics':totals,
        'native_per_speaker_current_rules':speaker_totals,'model_calls':0,'excluded_blocks':[],
        'source_inputs_unchanged':all(sha(p)==h for p,h in hashes.items()),
        'all_native_segments_counted_once':True,'previous_three_system_totals_identical':True,
        'all_four_reference_denominators_identical':True,
        'note':'Native MOSS joint transcription+diarization, scored with fixed temporal identity mapping; not a diarization-independent ASR metric or official cpWER.'}
    assert summary['source_inputs_unchanged']
    save(OUT/'native_summary.json',summary)
    H=html.escape
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>MOSS 原生转写评测</title>',
        '<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 20px;line-height:1.6}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px}details{border:1px solid #ccc;padding:12px;margin:12px 0}</style>',
        '<h1>MOSS 原生转写：同参考同分母对照</h1><p>直接使用已有 MOSS 的430段原生转写，沿用369个共同说话人时间块。完整355条参考；无模型调用、无删样本、无语义豁免。MOSS原生转写和MOSS切片后Qwen转写是不同结果。</p>',
        '<p>MOSS＋Qwen组合包含一条Qwen重复输出异常，完整分数仍原样保留。MOSS原生列没有使用该Qwen输出。</p><table><tr><th>当前规则</th><th>CER</th><th>WER</th></tr>']
    table='| 同参考、同分母（当前规则） | CER（错误/参考字符） | WER（错误/参考词） |\n|---|---:|---:|\n'
    labels=[('official','官方切片＋Qwen'),('pyannote','pyannote切片＋Qwen'),('moss','MOSS切片＋Qwen（含重复输出异常）'),('moss_native','MOSS原生联合转写')]
    for name,label in labels:
        v=totals['rules'][name];cells=[f"{v[m]['rate']:.4%}（{v[m]['errors']}/{v[m]['reference_units']}）" for m in ['cer','wer']]
        table+='| '+label+' | '+' | '.join(cells)+' |\n'
        page.append('<tr><td>'+label+'</td>'+''.join('<td>'+x+'</td>' for x in cells)+'</tr>')
    page.append('</table><p>下列按MOSS原生相对官方切片Qwen增加的字符错误排序。</p>')
    audio=ROOT/'datasets/aishell4/remaining_processing/recordings'/f'{RID}.wav'
    for b in sorted(results,key=lambda b:b['moss_native_scores']['rules']['cer']['errors']-b['scores']['rules']['official']['cer']['errors'],reverse=True):
        source=os.path.relpath(audio,OUT)+f"#t={b['start_seconds']},{b['end_seconds']}"
        page.append(f"<details><summary>块 {b['block_id']} / {H(b['speaker'])} / {b['start_seconds']:.2f}–{b['end_seconds']:.2f}s / MOSS原生字符错误 {b['moss_native_scores']['rules']['cer']['errors']}</summary><audio controls preload='none' src='{H(source,quote=True)}'></audio><table>")
        for label,text in [('参考',b['reference']),('MOSS原生',b['moss_native_transcript'])]+[(label,b['hypotheses'][name]) for name,label in labels[:-1]]:
            page.append(f'<tr><th>{label}</th><td>{H(text)}</td></tr>')
        page.append('</table></details>')
    page.append('</html>');(OUT/'native_review.html').write_text('\n'.join(page))
    begin,end='<!-- aishell4-moss-native -->','<!-- /aishell4-moss-native -->'
    baseline=totals['baseline']['moss_native'];current=totals['rules']['moss_native']
    block=f'''{begin}
## AISHELL-4 第一场 MOSS 原生转写计分

更新时间：{now()}。仅使用现有 MOSS 原生联合转写/说话人/时间戳，430条原生文本全部唯一分配到此前369个同说话人共同时间块；355条来源参考、身份时间映射和其他三列计数不变。无需再次调用 MOSS、Qwen、Aligner 或语义模型。

{table}
MOSS原生字面口径 CER {baseline['cer']['rate']:.4%}、WER {baseline['wer']['rate']:.4%}；上表当前规则包含数字/字形归一化，WER固定jieba 0.42.1/HMM=False。原文本不改写。完整数据均计入，未排除之前Qwen重复异常的时间块；MOSS原生该块使用自身已保存的文字，因此不包含Qwen的重复输出。

原生模型同时识别文字和身份，本结果包含说话人归属及时间块匹配误差，不等于忽略说话人的纯ASR指标，也不是官方cpWER。单场对照不代表全部会议。

[原生对照试听页](../evidence/capacity/aishell4_moss/native_review.html) · [统计与分母](../evidence/capacity/aishell4_moss/native_summary.json) · [逐块文字和计数](../evidence/capacity/aishell4_moss/native_comparison.jsonl) · [协议](../evidence/capacity/aishell4_moss/native_scoring_protocol.json)。校验全部430段唯一覆盖、四列分母一致、原三列计数完全复现、原始输入哈希不变。
{end}'''
    path=ROOT/'data_registry/CAPACITY.md'
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);text=path.read_text()
        if begin in text:text=text[:text.index(begin)]+block+text[text.index(end)+len(end):]
        else:
            pos=text.index('<!-- aishell4-moss -->');text=text[:pos]+block+'\n\n'+text[pos:]
        text=re.sub(r'^最后修改：.*$',f'最后修改：{now()}（北京时间）。',text,count=1,flags=re.M)
        lines=text.splitlines()
        for i,line in enumerate(lines):
            if line.startswith('| zh07 |'):
                cols=line.split('|');cols[4]=cols[4].split(' 第一场 MOSS原生：')[0].rstrip()+f" 第一场 MOSS原生：CER {current['cer']['rate']:.2%}、WER {current['wer']['rate']:.2%}，计分完成，见最新章节。 "
                lines[i]='|'.join(cols);break
        temp=path.with_suffix('.md.tmp');temp.write_text('\n'.join(lines)+'\n');temp.replace(path)
    context=ROOT/'RECOVERED_CONTEXT.md';text=context.read_text();begin,end='<!-- aishell4-moss-native-current -->','<!-- /aishell4-moss-native-current -->'
    block=f'''{begin}
**MOSS原生转写计分完成（{now()}）**：用户要求直接用已有MOSS转写算WER/CER；没有再次运行模型。430条原生转写完整落入已有369个共同说话人时间块，原355条参考和固定时间身份映射保留，四方案分母完全一致；此前三列计数复现。当前规则MOSS原生CER **{current['cer']['rate']:.4%}（{current['cer']['errors']}/{current['cer']['reference_units']}）**，固定jieba WER **{current['wer']['rate']:.4%}（{current['wer']['errors']}/{current['wer']['reference_units']}）**。字面CER {baseline['cer']['rate']:.4%}、WER {baseline['wer']['rate']:.4%}。无删块、无语义豁免，之前Qwen重复异常块照常用MOSS自己的文字计入。

这才是MOSS原生联合转写+说话人结果，历史76.33%是MOSS切片后再用Qwen的组合；不能混称。证据 `evidence/capacity/aishell4_moss/native_summary.json`、native_comparison.jsonl、native_review.html、native_scoring_protocol.json，CAPACITY已更新。结果包含身份归属/时间块匹配误差，不是忽略说话人的ASR或官方cpWER。仍只第一场；下文历史“原生尚未计分”已被本段取代。
{end}'''
    if begin in text:text=text[:text.index(begin)]+block+text[text.index(end)+len(end):]
    else:
        first,rest=text.split('\n',1);text=first+'\n\n'+block+'\n\n'+rest
    context.write_text(text)
    print(json.dumps({'native_metrics':totals['rules']['moss_native'],'baseline':baseline,'source_inputs_unchanged':True,'model_calls':0},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
