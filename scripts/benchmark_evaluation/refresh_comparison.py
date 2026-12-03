"""Publish paired benchmark table; wait for AISHELL-1 independent baseline if asked."""
import argparse
from datetime import datetime
import fcntl
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path('/data/lsr/dataflow')
EVIDENCE=ROOT/'evidence/capacity'
OUT=EVIDENCE/'benchmark_comparison'
BASELINE=EVIDENCE/'official_benchmarks/aishell1_test/legacy_comparison'


def read(p):return json.loads(p.read_text())
def pair(metrics,prefix):return [metrics[prefix+m]['rate'] for m in ['cer','wer']]
def fmt(v):return '待独立复跑完成' if v is None else ' / '.join(f'{x:.4%}' for x in v)


def publish():
    local=read(EVIDENCE/'local_senior_libri_validation/summary.json');assert local['stage']=='complete'
    english=read(EVIDENCE/'english_pause_validation/completion/summary.json');assert english['status']=='complete'
    aishell4=read(EVIDENCE/'aishell4_pause_validation/repetition_full/summary.json');assert aishell4['stage']=='complete'
    aishell1=read(EVIDENCE/'official_benchmarks/aishell1_test/evaluation/summary.json')
    baseline=read(BASELINE/'status.json') if (BASELINE/'status.json').exists() else {'stage':'preparing','completed':0}
    previous=None
    if baseline['stage']=='complete':
        assert read(BASELINE/'verification.json')['status']=='passed' and baseline['completed']==7176
        previous=pair(baseline['metrics'],'old/normalized/')
    # Reconstruct original AISHELL-4 common383-block counts from both source runs.
    first=read(EVIDENCE/'aishell4_pause_segmentation/summary.json')['metrics']['all']['rules']['official']
    rest=read(EVIDENCE/'aishell4_pause_validation/summary.json')['total_metrics']['rules']['official']
    official4=[]
    for m in ['cer','wer']:
        units=first[m]['reference_units']+rest[m]['reference_units']
        assert units==aishell4['aggregates']['all_11']['conditional'][m]['reference_units']
        official4.append((first[m]['errors']+rest[m]['errors'])/units)
    columns=[dict(dataset='AISHELL-1',scope='完整test 7176条',old=previous,
        new=pair(aishell1['groups']['aishell1/zh/provided_segments/test']['metrics'],'selected/normalized/')),
        dict(dataset='AISHELL-4',scope='11场开发会议',old=official4,
             new=pair(aishell4['aggregates']['all_11']['conditional'],''))]
    for ds,scope in [('ami','10场39耳麦'),('icsi','6场混合会议')]:
        stats=english['datasets'][ds]['metrics'];columns.append(dict(dataset=ds.upper(),scope=scope,old=pair(stats['official'],''),new=pair(stats['conditional'],'')))
    for ds,label in [('seniortalk','SeniorTalk'),('librispeech','LibriSpeech')]:
        stats=local['datasets'][ds];columns.append(dict(dataset=label,scope=f'{stats["completed"]}条开发片段',old=pair(stats['metrics'],'legacy/normalized/'),new=pair(stats['metrics'],'selected/normalized/')))
    now=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    table='| 方案 | '+' | '.join(x['dataset']+'（'+x['scope']+'）' for x in columns)+' |\n|---|'+'---:|'*len(columns)+'\n'
    for key,label in [('old','旧转写 / 旧流程独立复跑'),('new','新流程＋条件重试')]:table+='| '+label+' | '+' | '.join(fmt(x[key]) for x in columns)+' |\n'
    note='每格 CER / WER；同列同参考、同规则、同分母。AISHELL-1旧列为当前服务上按原算子链独立复跑，不是历史缓存；未完成不填入部分结果。其他来源为本地开发子集；SeniorTalk仅plain参考，非整场对话。ICSI旧重复输出放大总体降幅，6场分别均改善。'
    senior='SeniorTalk差异审计：全部4031条实际ASR输入PCM与旧片段逐样本相同，切分/参考/分母不变，0次重试。CER29条改善少39错、29条退步多40错，3790→3791/33974，净多1错（+0.002943个百分点）；WER28条改善少37错、28条退步多37错，3834/23470不变。59条至少一种指标变化，115条原文变化。短应答存在“嗯。”→“hum.”（0.186秒，+3字符错）及“嗯。”→“うん。”（0.565秒，+2字符错）；也有“拔断脊”→“八段锦”（-3字符错）。这是相同输入的ASR输出差异；未隔离历史后端/解码环境原因，不能认定是切分或重复惩罚导致。LibriSpeech4282条新旧转写逐条完全相同。'
    markdown=f'# Benchmark 新旧流程对照\n\n更新：{now}。AISHELL-1旧链路：{baseline["stage"]}，{baseline.get("completed",0)}/7176。\n\n{table}\n{note}\n\n{senior}\n'
    (OUT/'comparison.md').write_text(markdown)
    (OUT/'summary.json').write_text(json.dumps(dict(updated_at=now,aishell1_stage=baseline['stage'],aishell1_completed=baseline.get('completed',0),columns=columns),ensure_ascii=False,indent=2)+'\n')
    page=['<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;margin:30px;line-height:1.7}table{border-collapse:collapse}td,th{padding:10px;border:1px solid #ccc}</style><h1>Benchmark 新旧流程对照</h1>',f'<p>{now}；AISHELL-1旧链路 {baseline["stage"]}，{baseline.get("completed",0)}/7176</p>',
        '<table><tr><th>方案</th>'+''.join('<th>'+x['dataset']+'<br>'+x['scope']+'</th>' for x in columns)+'</tr>']
    for key,label in [('old','旧转写 / 旧流程独立复跑'),('new','新流程＋条件重试')]:page.append('<tr><td>'+label+'</td>'+''.join('<td>'+fmt(x[key])+'</td>' for x in columns)+'</tr>')
    page+=['</table><p>'+note+'</p><h2>SeniorTalk差异原因</h2><p>'+senior+'</p>',
        '<p><a href="../local_senior_libri_validation/difference_audit/review.html">SeniorTalk全部分数变化试听</a> · <a href="../official_benchmarks/aishell1_test/legacy_comparison/review.html">AISHELL-1独立复跑</a> · <a href="comparison.md">Markdown表格</a></p>']
    (OUT/'review.html').write_text('\n'.join(page))
    start,end='<!-- benchmark-paired-overview -->','<!-- /benchmark-paired-overview -->'
    block=start+'\n'+markdown.replace('# Benchmark','## Benchmark',1)+'\n[统一对比表](../evidence/capacity/benchmark_comparison/review.html) · [SeniorTalk差异试听](../evidence/capacity/local_senior_libri_validation/difference_audit/review.html)。\n'+end
    with (EVIDENCE/'processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);p=ROOT/'data_registry/CAPACITY.md';text=p.read_text()
        if start in text:text=text[:text.index(start)]+block+text[text.index(end)+len(end):]
        else:text=block+'\n\n'+text
        temp=p.with_suffix('.md.overview.tmp');temp.write_text(text);temp.replace(p)
        p=ROOT/'RECOVERED_CONTEXT.md';text=p.read_text();a,b='<!-- aishell1-old-rerun-current -->','<!-- /aishell1-old-rerun-current -->'
        context=f'{a}\n更新：{now}。用户要求查SeniorTalk升高及补AISHELL1旧流程同test。Senior审计已完成：59计分变化条、CER+1/WER0，4031实际输入PCM相同；差异页local_senior_libri_validation/difference_audit/review.html。AISHELL1旧链路独立推理任务scripts/benchmark_evaluation/run_aishell1_legacy.py，证据official_benchmarks/aishell1_test/legacy_comparison/；状态{baseline["stage"]}，{baseline.get("completed",0)}/7176。4执行lane、原ASRGenerator空prompt/无重试/原边界/双路对齐，原输出不覆盖。scripts/benchmark_evaluation/refresh_comparison.py后台观察，完成后自动写benchmark_comparison/review.html和CAPACITY两行表。不得把尚未完整结果当最终对比。\n{b}'
        if a in text:text=text[:text.index(a)]+context+text[text.index(b)+len(b):]
        else:text=context+'\n\n'+text
        p.write_text(text)
    return baseline['stage']


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--background',action='store_true');parser.add_argument('--watch',action='store_true');args=parser.parse_args();OUT.mkdir(exist_ok=True)
    if args.background:
        with (OUT/'watch.log').open('a') as log:
            p=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--watch'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        print(json.dumps({'watch_pid':p.pid}));return
    with (OUT/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            stage=publish()
            if not args.watch or stage in ['complete','failed']:break
            time.sleep(30)


if __name__=='__main__':main()
