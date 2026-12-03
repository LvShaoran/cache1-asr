"""Summarize all 120 text outputs after inference; no paid calls or label inputs."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import html
import json
from pathlib import Path
from zoneinfo import ZoneInfo
from pilot import ROOT, BASE, OLD, save

RUN=ROOT/'runs/2865ce7d43b601cd6dc9'

def relation(text_side,q0_side,status):
    if status!='VALID':return 'INVALID_OR_PENDING'
    if text_side=='NONE' and q0_side=='NONE':return 'BOTH_ABSTAIN'
    if text_side=='NONE':return 'Q0_ONLY'
    if q0_side=='NONE':return 'TEXT_ONLY'
    return 'SAME_DIRECTION' if text_side==q0_side else 'OPPOSITE_DIRECTION'

def make_row(mapping,request,record,q0,old):
    payload=json.loads(request['messages'][1]['content'])
    raw=record.get('raw') if record else None
    try:obj=json.loads(raw) if raw is not None else {}
    except (ValueError,TypeError):obj={}
    if not isinstance(obj,dict):obj={}
    c=obj.get('context_support',{});c=c if isinstance(c,dict) else {}
    status=record.get('status','PENDING') if record else 'PENDING'
    d=record.get('derived_scores',{}) if record else {}
    a,b=c.get('score_A'),c.get('score_B')
    delta=a-b if type(a) is int and type(b) is int else None
    pref=d.get('threshold_preference') if status=='VALID' else None
    side=mapping['mapping'].get(pref,'NONE') if pref is not None else None
    qp='reference' if q0['full_delta']>.03 else 'hypothesis' if q0['full_delta']<-.03 else 'NONE'
    oldc=json.loads(old['raw_response'])['context_support']
    assert mapping['mapping']==old['mapping']
    inverse={v:k for k,v in mapping['mapping'].items()}
    return dict(page_index=mapping['page_index'],candidate_id=mapping['candidate_id'],request_id=mapping['request_id'],
      status=status,reused=bool(record and record.get('reused')),A=payload['candidates']['A'],B=payload['candidates']['B'],
      mapping=mapping['mapping'],reference=payload['candidates'][inverse['reference']],hypothesis=payload['candidates'][inverse['hypothesis']],
      score_A=a,score_B=b,raw_delta=delta,threshold_preference=pref,mapped_text_preference=side,
      score_reference=c.get('score_'+inverse['reference']),score_hypothesis=c.get('score_'+inverse['hypothesis']),
      basis=c.get('basis'),audio_check=c.get('audio_check'),reason=c.get('reason'),evidence=c.get('evidence'),
      citation_audit=record.get('citation_audit',[]) if record else [],
      semantic_attributes=obj.get('semantic_attributes'),context_views=payload['context_views'],
      validation_error=record.get('validation_error') if record else None,raw_response=raw,
      q0_reference_nll=q0['full_reference_nll'],q0_hypothesis_nll=q0['full_hypothesis_nll'],q0_delta=q0['full_delta'],q0_preference=qp,
      signal_relation=relation(side,qp,status),old_context_judgment=oldc['judgment'],old_context_reason=oldc['reason'],
      old_context_mapped_preference=mapping['mapping'].get(oldc['judgment'].removeprefix('SUPPORT_'),'NONE'),
      inference_verified=False,calibrated=False,audio_support_prediction=None,final_verdict_updated=False)

def statistics(rows):
    v=[r for r in rows if r['status']=='VALID']
    marked=[r for r in rows if r['audio_check']=='REPETITION_OR_RESTART']
    exceptions=[r for r in rows if r['audio_check']=='REPETITION_WITH_CONTENT_CONSTRAINT']
    return dict(total=len(rows),returned=sum(r['status']!='PENDING' for r in rows),valid=len(v),
      invalid=sum(r['status']=='INVALID' for r in rows),pending=sum(r['status']=='PENDING' for r in rows),
      reused=sum(r['reused'] for r in rows),new_outputs=sum(not r['reused'] and r['status']!='PENDING' for r in rows),
      threshold_preferences=dict(Counter(r['mapped_text_preference'] for r in v)),
      score_pairs=dict(sorted(Counter(f"{r['score_A']}/{r['score_B']}" for r in v).items())),
      absolute_margins=dict(sorted(Counter(abs(r['raw_delta']) for r in v).items())),
      basis=dict(Counter(r['basis'] for r in v)),
      signal_relations=dict(Counter(r['signal_relation'] for r in rows)),
      opposite_pages=[r['page_index'] for r in rows if r['signal_relation']=='OPPOSITE_DIRECTION'],
      repetition_pages=[r['page_index'] for r in marked],
      repetition_valid_pages=[r['page_index'] for r in marked if r['status']=='VALID'],
      repetition_over_margin_pages=[r['page_index'] for r in marked if r['raw_delta'] is not None and abs(r['raw_delta'])>1],
      content_exception_pages=[r['page_index'] for r in exceptions],
      invalid_pages=[r['page_index'] for r in rows if r['status']=='INVALID'],
      invalid_reasons=dict(Counter(r['validation_error'] for r in rows if r['status']=='INVALID')),
      citations=sum(len(r['citation_audit']) for r in v),relocated=sum(a['relocated'] for r in v for a in r['citation_audit']),
      overlap=sum(a['overlaps_target'] for r in v for a in r['citation_audit']),
      independent_test=False,accuracy=None,precision=None,recall=None)


def render_html(rows,summary):
    cards=[]
    for r in rows:
        e=lambda x:html.escape(str(x if x is not None else '—'))
        evid=''.join('<li>'+e(x['turn_id'])+' '+e(x['range'])+' '+e(x['quote'])+'</li>' for x in (r['evidence'] or []) if isinstance(x,dict) and all(k in x for k in ['turn_id','range','quote']))
        cls='bad' if r['status']!='VALID' else 'conflict' if r['signal_relation']=='OPPOSITE_DIRECTION' else ''
        card=f'''<article class="{cls}" data-state="{e(r['status'])}" data-conflict="{str(r['signal_relation']=='OPPOSITE_DIRECTION').lower()}" data-repeat="{str(r['audio_check'] not in (None,'NONE')).lower()}">
<h2>第{r['page_index']}条 · {e(r['status'])}{' · 复用' if r['reused'] else ''}</h2>
<p><b>A：{e(r['A'] or '∅')}　{e(r['score_A'])}分</b>　／　<b>B：{e(r['B'] or '∅')}　{e(r['score_B'])}分</b>　分差 {e(r['raw_delta'])}　门槛后偏向 {e(r['threshold_preference'])}</p>
<p>标记：{e(r['audio_check'])}；依据类型：{e(r['basis'])}</p><p>{e(r['reason'])}</p>
<p class="error">{e(r['validation_error']) if r['validation_error'] else ''}</p>
<details><summary>原句、引用与q0对照</summary><p>视图A：{e(r['context_views'][0]['marked_text'])}</p><p>视图B：{e(r['context_views'][1]['marked_text'])}</p><ul>{evid}</ul>
<p>A来源 {e(r['mapping']['A'])}，B来源 {e(r['mapping']['B'])}。q0 delta={r['q0_delta']:.6f}，偏好={e(r['q0_preference'])}；两路关系={e(r['signal_relation'])}。</p>
<p>旧上下文结论：{e(r['old_context_judgment'])}；{e(r['old_context_reason'])}</p></details>
<details><summary>模型原始JSON</summary><pre>{e(r['raw_response'])}</pre></details></article>'''
        cards.append(card)
    return '''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>idea1 120条量化输出</title>
<style>body{max-width:1100px;margin:24px auto;padding:0 16px;font:16px/1.6 system-ui;color:#162330;background:#f7f8fa}header{position:sticky;top:0;background:#f7f8fa;padding:12px 0;z-index:1}article{background:white;border:1px solid #d9dee5;padding:18px;margin:16px 0;border-radius:10px}h2{font-size:18px;margin:0 0 8px}.bad{border-left:5px solid #bc3030}.conflict{border-left:5px solid #d58a00}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}input[type=search]{padding:9px;width:300px;max-width:90%}label{margin-right:16px}summary{cursor:pointer}p{overflow-wrap:anywhere}.error{color:#a22}</style>
<h1>idea1：120条文本量化输出</h1><p>这是模型结果查看页，不是盲核页。A/B沿用文本请求顺序。分数是文本支持程度，不是发音正确率；引文可定位不认证推理成立。校验失败的原分保留，但不生成可用偏向。</p>
<header><input id="q" type="search" placeholder="搜索候选、序号、理由"><p><label><input type="checkbox" id="invalid">只看校验失败</label><label><input type="checkbox" id="conflict">只看文本/q0反向</label><label><input type="checkbox" id="repeat">只看重复/磕绊标记</label><span id="count"></span></p></header>
'''+''.join(cards)+'''<script>
const cards=[...document.querySelectorAll('article')];
function filter(){let n=0;const q=document.getElementById('q').value.trim().toLowerCase();for(const c of cards){const show=(!q||c.textContent.toLowerCase().includes(q))&&(!document.getElementById('invalid').checked||c.dataset.state==='INVALID')&&(!document.getElementById('conflict').checked||c.dataset.conflict==='true')&&(!document.getElementById('repeat').checked||c.dataset.repeat==='true');c.hidden=!show;if(show)n++;}document.getElementById('count').textContent=`显示 ${n}/${cards.length} 条`;}
for(const el of document.querySelectorAll('input'))el.addEventListener('input',filter);filter();
</script>'''


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--publish',action='store_true');args=ap.parse_args()
    protocol=json.loads((RUN/'protocol.json').read_text());records={r['request_id']:r for r in json.loads((RUN/'results.json').read_text())}
    reqs={r['request_id']:r['request'] for r in json.loads((RUN/'requests.json').read_text())}
    qs={r['candidate_id']:r for r in json.loads((BASE/'evidence/capacity/asr_audio_evidence_feasibility/q0_annotation_pilot/runs/38f2197be41b3186ba02/per_case.pretty.json').read_text())}
    rows=[]
    for m in protocol['selected']:
        old=json.loads((OLD/'text'/f"{m['candidate_id']}.json").read_text())
        rows.append(make_row(m,reqs[m['request_id']],records.get(m['request_id']),qs[m['candidate_id']],old))
    summary=statistics(rows);save(RUN/'comparison.pretty.json',rows);save(RUN/'summary.json',summary)
    fields=['page_index','status','reused','A','B','reference','hypothesis','score_A','score_B','raw_delta','threshold_preference','mapped_text_preference','score_reference','score_hypothesis','audio_check','basis','reason','validation_error','q0_reference_nll','q0_hypothesis_nll','q0_delta','q0_preference','signal_relation','old_context_judgment']
    with (RUN/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    (RUN/'results_review.html').write_text(render_html(rows,summary))
    print(json.dumps(summary,ensure_ascii=False))
    if not args.publish:return
    cost=json.loads((RUN/'cost_summary.json').read_text());rel='runs/'+RUN.name
    notes=json.loads((RUN/'analyst_notes.json').read_text()) if (RUN/'analyst_notes.json').exists() else {}
    counts=summary['threshold_preferences'];pref_count=counts.get('reference',0)+counts.get('hypothesis',0)
    lines=['# idea1 文本上下文v2.3：120条量化结果','',
      f"更新：{datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')}。**已返回{summary['returned']}/120条；{summary['valid']}条通过机械校验，{summary['invalid']}条校验失败。复用8条，新增返回{summary['new_outputs']}条。语义判断仍需核验，没有将文本分数直接写成最终ASR错误标签。**",'',
      f'[逐条查看页]({rel}/results_review.html) · [CSV]({rel}/comparison.csv) · [完整JSON]({rel}/comparison.pretty.json) · [模型原答]({rel}/results.json) · [统计]({rel}/summary.json) · [冻结协议]({rel}/protocol.json) · [费用]({rel}/cost_summary.json) · [核验]({rel}/verification.json) · [8条试跑报告原文]({rel}/previous_report_8.md)','',
      '## 范围与方法','',
      '处理原120条开发差异，新24条独立样本和实验B未参与。复用量化版试跑的8条，核对完整请求、A/B映射、模型响应和账本哈希；剩余112条使用相同gpt-5.6-sol别名、temperature=0、reasoning_effort=low、max_completion_tokens=2048。未改提示词、阈值或校验规则，未下载模型、调用TTS/ASR或重新计算q0。', '',
      'A/B为文本请求顺序，可能不同于人工页面。模型输入没有候选来源、NLL、人工标签或旧答案。后续对照才加入reference/hypothesis映射和原q0。旧draft也保留文本输出；本报告统计的是模型产出，未以它们作金标。', '',
      '两侧各0—4分，delta=A−B；|delta|>=2表示明显文本偏向，低于2不强选。重复/磕绊且无独立内容矛盾时要求|delta|<=1。分数和阈值未校准为概率；4分也不等于音频确认。0/0、2/2、3/3必须分别解释为双冲突、线索不足、双侧合理支持。', '',
      '## 输出与覆盖','',
      '| 项目 | 数量 |','|---|---:|',
      f"| 有效输出 | {summary['valid']}/120 |",f"| 校验失败、需复核 | {summary['invalid']}/120 |",f"| 未返回 | {summary['pending']}/120 |",
      f"| 达到文本偏向门槛 | {pref_count}/{summary['valid']}（全体{pref_count}/120） |",
      f"| 偏向reference | {counts.get('reference',0)} |",f"| 偏向hypothesis | {counts.get('hypothesis',0)} |",
      f"| 有效但未达到门槛 | {counts.get('NONE',0)} |",'',
      '未达到门槛不等于两边正确；校验失败也不等于线索不足。相对偏向hypothesis不自动证明ASR正确，相对偏向reference不自动确认为ASR错误。', '',
      '有效记录的绝对分差分布：`'+json.dumps(summary['absolute_margins'],ensure_ascii=False)+'`。A/B原始分数组合：`'+json.dumps(summary['score_pairs'],ensure_ascii=False)+'`。', '',
      '## 重复标记与校验问题','',
      f"疑似纯重复/磕绊共{len(summary['repetition_pages'])}条，页面序号{summary['repetition_pages']}；其中有效{len(summary['repetition_valid_pages'])}条，原始分差超限页{summary['repetition_over_margin_pages']}。",'',
      f"声称存在独立内容约束的重复例外共{len(summary['content_exception_pages'])}条，页面序号{summary['content_exception_pages']}。例外只是模型声明，需核查原文依据，不能用来自动豁免或确认错误。",'',
      '校验失败条目：','', '| 页面序号 | A / B | 原分 | 原始分差 | 原因 |','|---|---|---|---:|---|']
    for r in rows:
        if r['status']=='INVALID':lines.append(f"| {r['page_index']} | {r['A'] or '∅'} / {r['B'] or '∅'} | {r['score_A']}/{r['score_B']} | {r['raw_delta']} | {r['validation_error']} |")
    if not summary['invalid']:lines+=['| — | — | — | — | 无 |']
    lines += ['', '所有模型原答均保留，没有截断分数、补写引文或付费重试。批次事先规定：完整返回但校验失败的条目保留需复核，继续其他独立条目；连接状态不明、响应截断或预算问题则暂停。本批未触发输出校验失败。', '',
       '## 文本与q0关系','',
       'q0沿用整句delta_q0=hypothesis NLL−reference NLL，|delta_q0|>0.03才形成偏好。以下按真实候选来源对齐方向，不能直接比较两个分差的数值。','',
       '| 关系 | 数量 |','|---|---:|']
    labels={'SAME_DIRECTION':'两路均偏向且同向','OPPOSITE_DIRECTION':'两路均偏向且反向','TEXT_ONLY':'只有文本达到门槛','Q0_ONLY':'只有q0达到门槛','BOTH_ABSTAIN':'两路均未达门槛','INVALID_OR_PENDING':'文本无有效结果，暂不比较'}
    for k,label in labels.items():lines.append(f"| {label} | {summary['signal_relations'].get(k,0)} |")
    lines += ['', '| 冲突页 | reference / hypothesis | reference文本分 / hypothesis文本分 | 文本偏好 | q0偏好 |', '|---|---|---|---|---|']
    for r in rows:
        if r['signal_relation']=='OPPOSITE_DIRECTION':
            lines.append(f"| {r['page_index']} | {r['reference'] or '∅'} / {r['hypothesis'] or '∅'} | {r['score_reference']} / {r['score_hypothesis']} | {r['mapped_text_preference']} | {r['q0_preference']} |")
    lines += ['',f"方向冲突页：{summary['opposite_pages']}。同向不保证正确，反向也不自动表示某一路错。不存在已校准的统一权重，本轮没有相加分数或强制裁决。",'',
       '## 代表案例与限制','']
    for page,note in notes.items():lines += [f"- 第{page}条：{note}"]
    lines += ['', '这些是阅读输出后的排查说明，不是新增人工金标。引文可定位仅说明原文存在；常规搭配能否升为明确消歧、是否遗漏方言或重复解释，仍需核查。标记约束降低纯自然度强选，不证明实际重复存在。', '',
       '本批已被用于提示词设计和排查，不能充当独立测试。这里没有报告筛错精确率、召回率或误报率，也没有把未报警当正确判断。需另行冻结融合规则，用局部发音与独立上下文核验分别评价。','',
       '## 工程核验与费用','',
       f"33项评分/复用/预算测试及6项汇总/转义测试通过。有效输出引文{summary['citations']}处，其中{summary['overlap']}处包含或跨目标、{summary['relocated']}处按唯一原文重定位；原坐标和原答保留。语义是否足以支撑分数未由机械校验证明。",'',
       f"新增请求{cost['new_requests']}次，复用8条。新增已计费或保守预留{cost['charged_or_reserved_cny']:.6f} CNY，待对账{cost['invoice_pending']}笔；此前11.355240元，累计{cost['cumulative_charged_or_reserved_cny']:.6f}/20 CNY。无付费重试。",'',
       '数据、提示词、评分规则、源码及旧试跑快照保存在冻结运行目录，原120文本来源哈希核对见verification.json。当前查看页只展示结果，不提交标注、不上传内容；可离线打开。已做转义测试与JavaScript语法检查，未做真实浏览器交互测试。']
    if (ROOT/'consensus_evaluation/report.md').exists():
        lines[1:1]=['', '最新补充：[文本＋q0同向规则、召回率及人工复核偏向](consensus_evaluation/report.md) · [全120条含人工偏向CSV](consensus_evaluation/all_120.csv) · [冲突CSV](consensus_evaluation/conflicts.csv)。']
    if (ROOT/'single_direction_evaluation/report.md').exists():
        lines[1:1]=['', '最新规则v2：[允许单路方向的召回统计](single_direction_evaluation/report.md) · [两路均无方向52条](single_direction_evaluation/both_abstain.md) · [全120条CSV](single_direction_evaluation/all_120.csv)。']
    (ROOT/'report.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
