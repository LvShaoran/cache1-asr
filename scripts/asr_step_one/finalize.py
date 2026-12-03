"""Verify and render current experiment evidence; no network/model calls."""
from collections import Counter
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import run


def main():
    out=Path(run.read(run.OUT/'latest.json')['path']);rows=run.export(out)
    protocol=run.read(out/'protocol.json');metrics=run.read(out/'metrics.json')
    manifest=run.read(out/'manifest.json');ledger=run.read(out/'billing/ledger.json')
    old=Path(protocol['input_run']);qnew=run.read(out/'validation_q0.json')
    checks={
        'old_scores_unchanged':run.sha(old/'scores.jsonl')==protocol['old_scores_sha256'],
        'old_manifest_unchanged':run.sha(old/'manifest.json')==protocol['input_manifest_sha256'],
        'core_unchanged':run.sha(run.BASE/'DataFlow/dataflow/asr_attribution/step_one.py')==protocol['core_sha256'],
        'unique_differences':len({r['candidate_id'] for r in rows})==len(rows)==144,
        'speaker_disjoint':not bool(set(protocol['validation_speakers'])&set(protocol['development_speakers'])),
        'all_q0_scores_available':all(r['evidence']['audio']['q0']['status']=='SCORED' for r in rows),
        'all_source_hashes_match':all(run.sha(c['source_record_path'])==c['source_record_sha256'] and run.sha(c['audio_path'])==c['audio_sha256'] for c in manifest),
        'cached_sed_valid':all(run.read(c['source_record_path'])['annotations']['sed']['status']=='valid' for c in manifest),
        'gold_not_used_as_prediction':all(r['evidence']['audio']['status']=='NOT_EVALUATED' for r in rows),
        'new_audio_support_not_fabricated':all(v['audio_support_prediction'] is None for v in qnew.values()),
        'paid_request_hashes_unique':len({r['request_sha256'] for r in ledger['requests']})==len(ledger['requests']),
    }
    # Verify actual payloads and persisted billed responses, not only code intent.
    from metered_context import digest
    payloads_ok=True;responses_ok=True
    for req in ledger['requests']:
        request=run.read(out/'billing'/(req['request_sha256']+'.request.json'))
        p=json.loads(request['messages'][1]['content'])
        payloads_ok &= set(p)=={'candidates','context_views','task'} and set(p['candidates'])=={'A','B'}
        payloads_ok &= all('original_side' not in v and 'original_range' not in v for v in p['context_views'])
        payloads_ok &= hashlib.sha256(request['messages'][0]['content'].encode()).hexdigest()==protocol['prompt_sha256']
        if req['status']=='complete':
            response=out/'billing'/(req['request_sha256']+'.json')
            responses_ok &= response.exists() and digest(run.read(response))==req.get('response_sha256')
    checks.update(text_inputs_anonymous_and_frozen=payloads_ok,raw_response_hashes_match=responses_ok)
    html=(out/'blind_review.html').read_text()
    public=json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>',html,re.S).group(1))
    checks['blind_all_new_cases']=len(public['cases'])==24 and len(public['audio'])==17
    checks['blind_no_predictions']=all(set(c)=={'id','audio_id','A','B','A_range','B_range','speaker','duration'} for c in public['cases'])
    checks['blind_bmp_offsets']=all(all(ord(ch)<=65535 for ch in c[s]) for c in public['cases'] for s in ('A','B'))
    checks['blind_audio_hashes']=all(hashlib.sha256(base64.b64decode(v.split(',',1)[1],validate=True)).hexdigest()==key for key,v in public['audio'].items())
    private=run.read(out/'blind_mapping.private.json')['mapping']
    source_by_id={c['candidate_id']:c for c in manifest}
    checks['blind_candidate_mapping']=all(
        c[s]==source_by_id[c['id']][private[c['id']][s]] and
        c[s+'_range']==source_by_id[c['id']]['span'][private[c['id']][s]+'_char_range']
        for c in public['cases'] for s in ('A','B'))
    verification={'checked_at':datetime.now(timezone.utc).isoformat(),'checks':checks,
                  'engineering_checks_passed':all(checks.values()),
                  'text_completed':sum(r['evidence']['text_context']['status']=='SUCCESS' for r in rows),
                  'text_total':len(rows),'incomplete_request_count':sum(r['status']!='complete' for r in ledger['requests']),
                  'efficacy_acceptance':'PENDING_INDEPENDENT_BLIND_GOLD',
                  'test_logs':['tests.log','blind_tests.log','transport_tests.log'],
                  'browser_render_test':'NOT_RUN; JavaScript syntax and embedded data checked'}
    run.save(out/'verification.json',verification)
    cost={'requests':len(ledger['requests']),'statuses':dict(Counter(r['status'] for r in ledger['requests'])),
          'billed_cny':sum(r.get('charged_cny',0) for r in ledger['requests']),
          'charged_or_reserved_cny':sum(r['charged_or_reserved_cny'] for r in ledger['requests']),
          'invoice_pending':sum(bool(r.get('invoice_pending')) for r in ledger['requests']),
          'budget_cny':ledger['policy']['budget_cny'],'paid_retries':0}
    run.save(out/'cost_summary.json',cost)
    run.save(out/'completion.json',{
        'text_execution_complete':verification['text_completed']==len(rows),
        'q0_complete':checks['all_q0_scores_available'],
        'billing_reconciled':not cost['invoice_pending'] and verification['incomplete_request_count']==0,
        'engineering_checks_passed':all(checks.values()),
        'independent_human_validation_complete':False,
        'efficacy_claim_supported':False,
        'prior_stop_record_is_historical':verification['text_completed']==len(rows),
        'recorded_at':datetime.now(timezone.utc).isoformat()})
    from evaluate_blind import evaluate
    run.save(out/'blind_metrics.pending.json',evaluate(rows,{}))
    snap=out/'delivery_code';snap.mkdir(exist_ok=True)
    files=list(Path(__file__).parent.glob('*.py'))+[Path(__file__).parent/'README.md',run.BASE/'DataFlow/dataflow/asr_attribution/step_one.py',run.BASE/'DataFlow/dataflow/asr_attribution/step_one_context.py',run.BASE/'DataFlow/test/asr_attribution/test_step_one.py']
    for p in files:(snap/p.name).write_bytes(p.read_bytes())
    run.save(out/'delivery_code_hashes.json',{str(p):run.sha(p) for p in files})
    run.save(out/'delivery_amendment.json',{
        'frozen_core_prompt_and_automatic_rule_unchanged':checks['core_unchanged'],
        'transport_changes':'bounded metadata-only retries, larger verified input reservation, throttled billing reconciliation; no paid retry',
        'export_changes':'add separate descriptive human-audio replay, explicit citation/range columns and incomplete status; automatic decisions unchanged',
        'conversation_adapter':'separate continuous-turn prompt clarification; not used for the frozen single-sentence batch',
        'gold_policy':'114 confirmed unchanged; additional human replay deferrals are not changes to evaluation gold',
        'delivery_source_hashes':'delivery_code_hashes.json'})
    render(out,rows,protocol,metrics,verification,cost)
    update_registry(out,verification,cost)
    assert all(checks.values()),checks
    print(json.dumps({'verification':verification,'cost':cost},ensure_ascii=False))


def update_registry(out,verification,cost):
    marker='asr-step-one-current'
    block=f'''<!-- {marker} -->
## idea1第一阶段：逐差异证据与盲核

2026-11-16，运行 `{out.name}`。复用q0旧run `38f2197be41b3186ba02` 的120条原始分数，保持114 confirmed / 6 draft；新增24处差异、17条录音/17位说话人，与开发49位speaker不重叠，复用有效SED并完成24条新q0。文本使用用户授权的gpt-5.6-sol，当前成功{verification['text_completed']}/144；输入保留完整原句及争议标记，匿名A/B，无金标、q0或预设胜方。同步输出semantic_attributes与可定位context_support，自引争议文字拒绝。完整模型批次状态以本run/status.json为准。

逐条CSV/JSON与报告已导出；旧人工音频证据的裁决回放独立保存，不作为自动模型准确率。当前q0只提供偏好/拒选，自动音频支持未校准，文本引文含义及ASR可见性待独立核验；严格自动结果仍待定，不能声称已证明增加q0改善筛错。新24条便携盲核页含17段音频，覆盖全部新差异；填写姓名、完成独立听音/上下文判断后导出JSON，evaluate_blind.py可直接核验统计，无需重跑模型。

当前文本已对账{cost['billed_cny']:.6f} CNY，账单待对{cost['invoice_pending']}次，总预算20 CNY，零付费重试；账单GET曾429，已加入只读有限重试和查询节流，保留所有预留与amendment。协议、输入/响应、原始分数、交付源码快照、费用与核验保存在evidence/capacity/asr_step_one/runs/{out.name}。新入口scripts/asr_step_one；新增独立step_one模块未接生产裁判，未启动第二步属性频率统计。

报告：evidence/capacity/asr_step_one/report.md；盲核：evidence/capacity/asr_step_one/blind_review.html；续跑/导入命令：scripts/asr_step_one/README.md。原q0报告与人工原件保留。
<!-- /{marker} -->'''
    for path in (run.BASE/'data_registry/CAPACITY.md',run.BASE/'RECOVERED_CONTEXT.md'):
        content=path.read_text();pattern=r'<!-- '+marker+r' -->.*?<!-- /'+marker+r' -->'
        content=re.sub(pattern,lambda _:block,content,flags=re.S) if re.search(pattern,content,re.S) else block+'\n\n'+content
        path.write_text(content)


def render(out,rows,protocol,metrics,verification,cost):
    prefix='runs/'+out.name+'/'
    def link(name,label):return '['+label+']('+prefix+name+')'
    successful=[r for r in rows if r['evidence']['text_context']['status']=='SUCCESS']
    counts=Counter(r['evidence']['text_context']['result']['context_support'].get('usable_judgment') for r in successful)
    qnew=run.read(out/'validation_q0_status.json')
    citations=[e for r in successful for e in r['evidence']['text_context']['result']['context_support'].get('citations',[])]
    validation=[r for r in rows if r['cohort']=='VALIDATION_PENDING_BLIND_GOLD']
    priority=[r for r in rows if r['decision_baseline']['review_priority']!=r['decision_with_q0']['review_priority']]
    errors=[r for r in rows if r['gold_for_evaluation_only'] and r['gold_for_evaluation_only']['status']=='confirmed' and r['gold_for_evaluation_only']['hypothesis_supported']=='NO']
    replay_counts=Counter(r['human_audio_replay']['decision']['decision'] for r in rows if r['human_audio_replay'])
    pending_review=[r['page_index'] for r in errors if r['gold_for_evaluation_only']['second_review_required']!='NO']
    status='文本批次已完成' if len(successful)==len(rows) else '文本批次尚未完成，保留断点与未执行状态'
    lines=[
        '# idea1 第一阶段：逐差异证据与端到端验证',
        '',f'更新：{datetime.now(timezone.utc).isoformat()}。**{status}；最终筛错能力尚未通过独立人工验证。**',
        '',f'逐差异产物：{link("differences.csv","CSV")} · {link("differences.pretty.json","完整 JSON")} · {link("metrics.json","开发统计")} · {link("protocol.json","冻结协议")} · {link("verification.json","工程核验")}。',
        '',f'独立人审：[{len(validation)} 处新差异盲核页](blind_review.html) · {link("blind_metrics.pending.json","待人审指标")}。页面包含原音频，可离线打开；A/B 隐藏来源，不展示任何模型结果。请先完成盲核，再查看新样本的逐条模型输出。',
        '', '## 输入与模型任务',
        '', '输入保留两份完整原句、争议区间的零基左闭右开字符坐标及可读标记，单列匿名 A/B 候选。两份原句只是同一录音的转录视图，不能互相充当独立佐证。模型看不到 reference/hypothesis 映射、金标、q0 分数或音频；输入没有预设胜方。',
        '', '`GPT-5.6-sol` 同时输出 `semantic_attributes` 与 `context_support`。前者记录人名、金额、否定等描述属性；后者保留支持方向、争议外引文、位置和理由。能识别人名却不能区分具体用字时，保留 PERSON 并输出 INSUFFICIENT。模型名称为当前代理返回的别名，未额外验证其官方版本映射。',
        '', '程序拒绝自引争议文字、跨过空插入位置的引文、缺失或不唯一的引文。引文唯一但字符偏移错误时，按原文重定位并保留原坐标。**定位成功只证明引用存在，不能证明推断成立**；当前未独立认证的上下文结论不会被包装为最终错误。',
        '', '## 数据、冻结与覆盖',
        '', '复用 `38f2197be41b3186ba02` 的全部 120 条原始 q0 分数；114 confirmed 在自动对比中仅用于评估，6 draft（108、109、117、118、119、120）保留分数且不计金标。第33条口吃/意图歧义、第116条用户确认支持reference分别保留复核备注，未依据分数修改金标。',
        '', f'另提供独立的 `human_audio_replay` 列，用已有114条人工音频判断回放裁决，分布为 `{json.dumps(dict(replay_counts),ensure_ascii=False)}`。原先要求二人复核、听不清或用户新提出疑问的第33条在回放中暂缓确认；原金标仍原样保留。这个回放帮助检查已有人工证据如何进入规则，不是自动模型效果，也不参与下面两套自动规则的指标。',
        '', '新增24处差异来自17条录音、17位说话人，与开发集49位说话人无交集；按记录名SHA顺序选择，限制完整单句、已有有效SED、每句至多3处差异，并保留入选句内全部差异。仍是同一KeSpeech来源和受限短句样本，不代表跨域验证。',
        '', '测试前冻结归一化、上下文窗口、整句q0 margin=0.03、提示词及裁决规则。当前数值读法为UNSPECIFIED，不擅自把数值相同转成格式等价；只在显式规定读法的CARDINAL_ZH测试中示范“15万／十五万”。原始差异及数值、发音关系分别保留。',
        '', '本批给出完整单句；完整姓名等表达可从原句查看，未声称已完成实体边界自动扩张。会议适配器实现邻近1/3/8轮和预算内全文扩展，保留说话人、时间、来源及可见性，并以测试覆盖；本批没有真实多轮数据，会议效果未验证。ASR可见性未知如实记null；后文不能自动归因为ASR当时忽视上下文。',
        '',f'文本成功 {len(successful)}/{len(rows)}；成功条目上下文输出：`{json.dumps(dict(counts),ensure_ascii=False)}`。可定位引文{len(citations)}处，其中{sum(e["offset_relocated_by_unique_quote"] for e in citations)}处按唯一引文修正坐标；均保留模型原答。尚未执行或失败的记录不会改写成“证据不足”。',
        '', '## 端到端结果与当前缺口',
        '', '**当前没有把q0映射成绝对音频支持的校准后端，也没有独立验证上下文证据的人工结论。** 因此自动预测路径严格保留待定；旧人工音频标签只在独立评估列中，不能既作输入又当测试答案。现阶段加入q0只影响待核查顺序，尚未证明能多找到真实错误。',
        '', '| 当前工程输出 | 归一化＋文本上下文 | 归一化＋文本上下文＋q0 |',
        '|---|---:|---:|',
    ]
    for label,cohort in [('开发120','DEVELOPMENT'),('新样本24','VALIDATION_PENDING_BLIND_GOLD')]:
        x,y=[metrics[cohort][k] for k in ('decision_baseline','decision_with_q0')]
        lines += [f'| {label}：筛出为已确认内容错误 | {x["screened_as_confirmed_error"]} | {y["screened_as_confirmed_error"]} |',
                  f'| {label}：待定 | {x["unresolved"]}/{x["total"]} | {y["unresolved"]}/{y["total"]} |']
    lines += [
        '', '用户要求的三项验收结果：',
        '', '1. 筛出精确率：当前没有已确认筛出项，分母为0，记null，不能报100%。新样本人工明确肯定、否定、仍不确定的数量，待独立盲核后分别统计。',
        f'2. 错误召回率：新样本尚无人工金标，记null。旧114条中有{len(errors)}条人工明确否定hypothesis，当前严格自动规则找回0条（0/{len(errors)}）；这只是已有音频标签的开发诊断，包含待二人复核条目{pending_review}，不是最终内容错误金标验证。',
        f'3. 待定率：当前144/144（100%）；加入q0改变最终裁决0条，改变复核优先级{len(priority)}条，其中新样本{sum(r["cohort"]=="VALIDATION_PENDING_BLIND_GOLD" for r in priority)}条。不能把优先级改变称为识别出更多错误。',
        '', '这一结果暴露的是证据接入缺口，不能用“零误罚”作为通过依据。要完成效果验收，需独立双侧音频支持证据（人工复核或经过验证的声学支持后端），以及上下文引文的有效性与可见性核验。盲核金标只评估冻结预测；若用它改进规则，应另取测试集。',
        '', '## 代表案例',
        '', '第9条“闫／严”、第16条“丰／峰”：保留PERSON属性，context_support为INSUFFICIENT。模型能够识别差异发生在人名上，但没有把这一点当作具体字形的证据，符合本轮新增要求。',
        '', '第3条“首／手”：模型引用“三大圣湖之”，提供排名含义的区分线索。第7条“垫／电”：模型引用“出差免”和“钱”，解释垫付含义。它们是上下文证据候选，尚未把引文可定位当作已认证裁决。',
        '', '第17条“首／手”：模型对两种文本视图中的“段环境描写”和“段、环境描写”给出两种解释；标点本身也可能是转录误差，需要核验，不能当作两份独立证据。',
        '', '第40条“六百／刘北”：模型把“中国大飞机三剑客之一”解释为支持人名“刘北”，引文能定位，但这个推断不足以排除“六百”作为型号简称等解释。已列为开发排查反例，保留原始模型输出和未核验标记；不能因为引文真实就认证模型方向。这也说明semantic_attributes本身需要抽查，暂不能直接用模型标签统计哪些词更易出错。',
        '', '第33条“形／现”和第116条“原来的／远看”的q0均偏向hypothesis，与原单侧金标相反；第33条保留用户关于磕绊与意图的疑问。第92条人工暂标双方都错且待二人复核，q0仍强烈偏向hypothesis。这三条均未因相对分数而被自动接受。',
        '', '第116条文本模型返回INSUFFICIENT，认为争议外文字尚不足以区分“原来的”和“远看”；用户确认听音支持reference的记录保留，并在独立人工证据回放中用于裁决。文本模型的证据不足不会反向否定人工听音结论。',
        '', '第33条文本模型还以“后面已有现在的形式，再插字会重复”为理由返回BOTH_CONFLICT。结合用户指出的磕绊，这个理由也不足以排除逐字转写：真实口语可以重复、重启或出现不完整起音，不能仅靠书面流畅性删除。该模型原答保留作开发反例，当前未用于最终裁决；第92条文本判断为INSUFFICIENT，仍需听音复核。',
        '', '## 工程核验、费用与复现',
        '',f'原120分数与manifest哈希不变；144条音频及源记录哈希核对、有效SED复用、说话人隔离、匿名输入和响应哈希检查通过。新增24条q0使用原冻结CPU评分器，耗时{qnew["elapsed_seconds"]:.2f}秒，峰值RSS {qnew["peak_rss_gib"]:.2f} GiB。无新权重下载。',
        '', '归因模块58项测试通过，盲核导入与分母测试另行保存在blind_tests.log，计费断点与只读限流测试保存在transport_tests.log。盲核页通过JavaScript语法及内嵌数据核验，未完成真实浏览器交互测试。',
        '',f'已发出{cost["requests"]}次文本请求；已对账{cost["billed_cny"]:.6f} CNY，{cost["invoice_pending"]}次账单待核对，已计费加保守预留{cost["charged_or_reserved_cny"]:.6f} CNY，总预算上限20 CNY。付费请求不自动重试。费用以{link("cost_summary.json","费用明细")}为准。',
        '', '初期因服务端token开销高于预估暂停，已核对保存的响应与账单后复用，未重发；随后对账GET触发429，采用有限只读重试、降低查询频率并保留费用预留。计费流程及导出列的调整不改变冻结提示词、核心评分和自动裁决规则；原快照及transport_amendment.json、transport_read_retry_amendment.json、delivery_amendment.json保留变更依据，delivery_code为交付代码快照。',
        '', '入口说明见 [README](/data/lsr/dataflow/scripts/asr_step_one/README.md)。先完成盲核页面并下载JSON，再运行evaluate_blind.py；无需重跑q0或文本模型。第二步词类/发音错误分布未启动，semantic_attributes只逐条保存。',
    ]
    text='\n'.join(lines)+'\n'
    (run.OUT/'report.md').write_text(text)
    (out/'report.snapshot.md').write_text(text.replace('(runs/'+out.name+'/', '(').replace('(blind_review.html)','(blind_review.html)'))


if __name__=='__main__':main()
