"""Export scored differences, threshold sweeps and context evidence for review."""
import csv
from collections import Counter
import json
from pathlib import Path
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
from prepare import BASE,ROOT,TEXT,read,save,sha
sys.path.insert(0,str(BASE/'scripts/asr_text_context_v2'))
from evaluate_fusion import directions,fuse
from semantic_analysis import summarize

def csv_out(path,rows,fields):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items() if k in fields})
def text_score(c,scope):
    p=ROOT/'text'/scope/(c['candidate_id']+'.json')
    if not p.exists():return dict(status='PENDING')
    r=read(p)
    if r['status']!='VALID':return dict(status=r['status'],error=r.get('validation_error'),result_path=str(p))
    s=r['parsed']['context_support'];mapping=c['mapping'];scores={mapping[k]:s['score_'+k] for k in ('A','B')}
    evidence=[]
    for e,audit in zip(s['evidence'],r['citation_audit']):
        source=c[scope+'_context_provenance'][e['turn_id']]
        start=source.get('start_sec',c['block_start']);end=source.get('end_sec',c['block_end'])
        boundary=c.get('audio_end',c['block_end'])
        later=True if start>=boundary else False if end<=boundary else None
        evidence.append({**e,'source':source,'audit':audit,'outside_target_block':not source['is_target'],
                         'later_than_asr_clip':later,'quote_time_basis':'source unit bounds only; no word-level quote alignment',
                         'asr_visible':source['asr_visibility']})
    return dict(status='VALID',score_reference=scores['reference'],score_hypothesis=scores['hypothesis'],delta=scores['reference']-scores['hypothesis'],
                reason=s['reason'],basis=s['basis'],audio_check=s['audio_check'],semantic_attributes=r['parsed']['semantic_attributes'],
                evidence=evidence,raw_result_path=str(p),request_id=r['request_id'])
def markdown_table(headers,rows):
    escape=lambda x:str(x).replace('|','／').replace('\n',' ')
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(escape,r))+' |' for r in rows]
def pretty(p):return {'ERROR':'疑似错误','CORRECT':'预测正确','EMPTY':'空','NOT_EVALUATED':'证据缺失/待处理'}.get(p,p)

def export():
    protocol=read(ROOT/'protocol.json');cases=read(ROOT/'cases.json');rows=[];grids=[];changes=[]
    threshold_plan=protocol['methods'];primary={};qcounts=Counter();tcounts=Counter()
    for c in cases:
        t=text_score(c,'meeting');s=text_score(c,'single') if c['single_context_control'] else None
        p=ROOT/'q0/cases'/(c['candidate_id']+'.json')
        q=read(p) if p.exists() else dict(status='PENDING' if c['q0_available'] else 'UNAVAILABLE',reason=c['q0_unavailable_reason'])
        qcounts[q['status']]+=1;tcounts[t['status']]+=1
        r={k:v for k,v in c.items() if not k.endswith('_context_provenance')}
        r.update(text_meeting=t,text_target_only=s,q0=q,predictions={},threshold_alarm_counts={'equal':0,'q0_first':0})
        for tt in threshold_plan['text_thresholds']:
            for qt in threshold_plan['q0_thresholds']:
                valid=t['status']=='VALID' and q['status']=='VALID'
                td=directions(t['delta'],0,tt,qt)[0] if t['status']=='VALID' else 'MISSING'
                qd=directions(0,q['delta'],tt,qt)[1] if q['status']=='VALID' else 'MISSING'
                for method in ('equal','q0_first'):
                    pred,origin=fuse(td,qd,method) if valid else ('NOT_EVALUATED','MISSING_EVIDENCE')
                    key=f'{method}_t{tt}_q{qt:g}'
                    item=dict(candidate_id=c['candidate_id'],page_index=c['page_index'],meeting_id=c['meeting_id'],method=method,
                              text_threshold=tt,q0_threshold=qt,text_direction=td,q0_direction=qd,prediction=pred,origin=origin,
                              text_status=t['status'],q0_status=q['status'])
                    grids.append(item)
                    if tt in (1,2) and qt==.03:r['predictions'][key]=item
                    r['threshold_alarm_counts'][method]+=pred=='ERROR'
        if s and s['status']==t['status']=='VALID':
            change=dict(page_index=c['page_index'],candidate_id=c['candidate_id'],meeting_id=c['meeting_id'],reference=c['reference'],hypothesis=c['hypothesis'],
                        target_only_scores=[s['score_reference'],s['score_hypothesis']],meeting_scores=[t['score_reference'],t['score_hypothesis']],
                        target_only_reason=s['reason'],meeting_reason=t['reason'],meeting_evidence=t['evidence'],
                        cites_added_context=any(e['outside_target_block'] for e in t['evidence']),
                        input_target_range=[c['block_start'],c['block_end']],input_expanded_range=c['meeting_context_range'])
            for tt in (1,2):
                before=directions(s['delta'],0,tt,.03)[0];after=directions(t['delta'],0,tt,.03)[0]
                change['direction_t'+str(tt)+'_before']=before;change['direction_t'+str(tt)+'_after']=after
                change['changed_t'+str(tt)]=before!=after
            changes.append(change)
        rows.append(r)
    save(ROOT/'per_difference.json',rows)
    grid_fields=list(grids[0]);csv_out(ROOT/'grid_predictions.csv',grids,grid_fields)
    summaries=[]
    for meeting in ['ALL']+[m['session_id'] for m in read(ROOT/'meetings.json')]:
        for method in ('equal','q0_first'):
            for tt in threshold_plan['text_thresholds']:
                for qt in threshold_plan['q0_thresholds']:
                    subset=[r for r in grids if (meeting=='ALL' or r['meeting_id']==meeting) and r['method']==method and r['text_threshold']==tt and r['q0_threshold']==qt]
                    counts=Counter(r['prediction'] for r in subset)
                    summaries.append(dict(meeting_id=meeting,method=method,text_threshold=tt,q0_threshold=qt,total=len(subset),
                                          predicted_error=counts['ERROR'],predicted_correct=counts['CORRECT'],empty=counts['EMPTY'],not_evaluated=counts['NOT_EVALUATED'],
                                          conflicts=sum(r['text_direction'] in ('R','H') and r['q0_direction'] in ('R','H') and r['text_direction']!=r['q0_direction'] for r in subset),
                                          TP=None,FP=None,FN=None,TN=None,precision=None,recall=None,f1=None,accuracy=None))
    csv_out(ROOT/'threshold_summary.csv',summaries,list(summaries[0]));save(ROOT/'threshold_summary.json',summaries)
    flat=[]
    for r in rows:
        t,q=r['text_meeting'],r['q0'];p1=r['predictions']['equal_t1_q0.03'];p2=r['predictions']['q0_first_t1_q0.03']
        flat.append(dict(page_index=r['page_index'],meeting_id=r['meeting_id'],reference=r['reference'],hypothesis=r['hypothesis'],
                         method1=pretty(p1['prediction']),method2=pretty(p2['prediction']),text_direction=p1['text_direction'],q0_direction=p1['q0_direction'],
                         text_reference_score=t.get('score_reference'),text_hypothesis_score=t.get('score_hypothesis'),text_delta=t.get('delta'),
                         q0_reference_nll=q.get('reference_nll'),q0_hypothesis_nll=q.get('hypothesis_nll'),q0_delta=q.get('delta'),
                         text_reason=t.get('reason'),text_evidence=t.get('evidence',[]),text_status=t['status'],q0_status=q['status'],
                         q0_unavailable_reason=r['q0_unavailable_reason'],overlap_group=r['overlap_group'],speakers=r['speakers'],
                         method1_alarms_over_36=r['threshold_alarm_counts']['equal'],method2_alarms_over_36=r['threshold_alarm_counts']['q0_first'],
                         start_seconds=r.get('audio_start',r['block_start']),end_seconds=r.get('audio_end',r['block_end']),
                         audio_path=r.get('audio_path'),reference_full=r['reference_full'],hypothesis_full=r['hypothesis_full'],candidate_id=r['candidate_id']))
    fields=list(flat[0]);csv_out(ROOT/'differences.csv',flat,fields)
    for method,col in [('method1','method1'),('method2','method2')]:csv_out(ROOT/(method+'_suspected_errors.csv'),[r for r in flat if r[col]=='疑似错误'],fields)
    csv_out(ROOT/'conflicts.csv',[r for r in flat if r['text_direction'] in ('R','H') and r['q0_direction'] in ('R','H') and r['text_direction']!=r['q0_direction']],fields)
    csv_out(ROOT/'empty_both_methods.csv',[r for r in flat if r['method1']==r['method2']=='空'],fields)
    if changes:csv_out(ROOT/'semantic_context_comparison.csv',changes,list(changes[0]))
    save(ROOT/'semantic_context_comparison.json',changes)
    citations=[e for r in rows if r['text_meeting']['status']=='VALID' for e in r['text_meeting']['evidence']]
    semantic=dict(paired_valid=len(changes),paired_planned=160,changed_t1=sum(r['changed_t1'] for r in changes),changed_t2=sum(r['changed_t2'] for r in changes),
                  paired_citing_added_context=sum(r['cites_added_context'] for r in changes),
                  evidence_count=len(citations),external_evidence_count=sum(e['outside_target_block'] for e in citations),
                  external_source_counts=dict(Counter(e['source']['kind'] for e in citations if e['outside_target_block'])),
                  future_evidence_count=sum(e['later_than_asr_clip'] is True for e in citations),
                  quote_time_uncertain_count=sum(e['later_than_asr_clip'] is None for e in citations),
                  semantic_accuracy=None,reason='Independent human review has not been imported; more direction or changed prediction is not proof of improvement')
    save(ROOT/'semantic_summary.json',semantic)
    profile=summarize(rows,changes)
    save(ROOT/'semantic_profile.json',profile)
    invalid=[]
    for scope in ('meeting','single'):
        for p in sorted((ROOT/'text'/scope).glob('*.json')):
            result=read(p)
            if result['status']!='VALID':
                invalid.append(dict(scope=scope,page_index=result['page_index'],candidate_id=result['candidate_id'],
                                    status=result['status'],validation_error=result.get('validation_error'),result_path=str(p)))
    csv_out(ROOT/'invalid_text_outputs.csv',invalid,['scope','page_index','candidate_id','status','validation_error','result_path'])
    ledger=read(ROOT/'billing/ledger.json')['requests']
    costs=dict(requests=len(ledger),responses=sum(r['status']=='complete' for r in ledger),
               invoices_settled=sum(not r.get('invoice_pending',True) for r in ledger),
               invoice_pending=sum(r.get('invoice_pending',True) for r in ledger),
               charged_cny=round(sum(r.get('charged_cny',0) or 0 for r in ledger),6),
               charged_or_reserved_cny=round(sum(r['charged_or_reserved_cny'] for r in ledger),6),
               prior_spend_cny=protocol['prior_spend_cny'],cumulative_cap_cny=70,paid_retries=0)
    costs['cumulative_charged_cny']=round(costs['charged_cny']+costs['prior_spend_cny'],6)
    costs['cumulative_charged_or_reserved_cny']=round(costs['charged_or_reserved_cny']+costs['prior_spend_cny'],6)
    save(ROOT/'cost_summary.json',costs)
    status=dict(updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),cases=len(rows),text_counts=dict(tcounts),q0_counts=dict(qcounts),semantic=semantic,
                complete=tcounts['PENDING']==0 and qcounts['PENDING']==0 and len(list((ROOT/'text/single').glob('*.json')))==160,
                old120_unchanged=sha(TEXT/'fusion_evaluation/verification.json')==protocol['old_120_results_sha256'])
    save(ROOT/'export_status.json',status)
    report(ROOT,protocol,status,summaries,rows,changes,flat,profile,costs)
    print(json.dumps(status,ensure_ascii=False,indent=2))

def report(out,protocol,status,summaries,rows,changes,flat,profile,costs):
    finished=status['complete'];stage='已完成模型处理，等待人工审核' if finished else '模型处理中，以下为当前已返回结果'
    lines=['# 两场中文会议：语义上下文与q0筛错试验','',f"更新：{status['updated_at']}。**{stage}。模型报警均为疑似，不是已确认错误。**",'',
           '[逐条CSV](differences.csv) · [完整证据JSON](per_difference.json) · [方法一疑似错误](method1_suspected_errors.csv) · [方法二疑似错误](method2_suspected_errors.csv) · [冲突](conflicts.csv) · [全部阈值](threshold_summary.csv) · [人工盲核页](review.html) · [离线审核压缩包](meeting_blind_review.zip) · [模型结果查看页](results.html)','',
           '## 数据与范围','',
           '原120条开发实验及其报告保留。本轮复用已有Qwen3-ASR-1.7B生产转写，不重新运行ASR、不下载模型或改变原始转写。按原生产计划的会议时长，各选AISHELL-4和AliMeeting中最短的一场，保留入选会议的全部说话人轨；选择不依据CER、NLL或模型报警。','']
    lines+=markdown_table(['来源','会议','时长（分钟）','音轨数','差异数'],[(m['dataset'],m['session_id'],f"{m['seconds']/60:.2f}",len(m['recordings']),sum(r['meeting_id']==m['session_id'] for r in rows)) for m in read(out/'meetings.json')])
    lines+=['','共1167处局部文字差异：AISHELL-4 706，AliMeeting 461。原始转写去Unicode标点和空白后，在既有共同计分块内用固定Levenshtein对齐提取全部非equal操作。原句、字符范围、归一化结果和对齐操作保留；数字或同音关系不直接当作等价。没有按疑似程度抽掉差异。','',
            'AISHELL-4为混合音轨，参考发言可能重叠，线性排列对齐本身也可能产生可疑配对。AliMeeting按目标说话人的近讲轨分别比较，场次时长不把4轨相加。说话人标签来自原人工时间轴；ASR片段跨说话人时只保存重叠说话人集合，不伪造逐字归属。两者与KeSpeech短句实验存在域和切分差异。','',
            '## 模型证据与会议语义','',
            '文本模型仍为gpt-5.6-sol、A/B各0–4分的既有评分任务。主输入保留当前计分块两种完整转录和目标范围，另给前后各最多8条完整发言及对应附近Qwen片段；额外文字预算5000字符，超出时整条舍去并记录实际范围。引用保存原文、位置、来源、说话人和时间。多份转录来自相同录音，不是独立佐证。','',
            '在每场按候选ID的SHA顺序固定选80处，共160处，额外请求“只给当前片段”的对照。当前计分块可能包含多句话，因此这里不是严格单句对照。两路采用同一匿名候选顺序和目标视图，差异仅在是否提供额外会议语境；未根据模型输出挑选对照样本。','',
            '上下文原文可定位不等于推理正确。额外参考转录和Qwen转录可能各自有错，来源逐条保留；ASR当时是否获得这些线索仍记UNKNOWN，不据此断言ASR忽略了上下文。只有整个引文来源单元起于ASR片段之后时，才明确标为后文；若来源单元跨过片段结束，因没有逐字时间对齐，引文具体时刻记未知。跨轨使用同场标注的名义时钟，未新增物理同步校验。','',
            f"文本处理状态：`{status['text_counts']}`。160处对照当前有效配对{status['semantic']['paired_valid']}处；分差阈值1时方向改变{status['semantic']['changed_t1']}处，阈值2时改变{status['semantic']['changed_t2']}处。其中{status['semantic']['paired_citing_added_context']}处配对结果引用新增上下文。全量有效引文{status['semantic']['evidence_count']}条，新增语境引文{status['semantic']['external_evidence_count']}条。**变化数量不等于语义判断改善；须由人工核对证据与结论。**",'',
            '[上下文对照逐条CSV](semantic_context_comparison.csv) · [语义变化可读表](semantic_cases.md) · [语义汇总](semantic_summary.json) · [人工复核提醒](semantic_review_notes.json)','',
            '已返回的代表例中，“系统／写的”得到安卓系统与CPU话题的支持，“寸／层”得到屏幕尺寸提问的支持，属于可定位的语境线索候选；另一方面，“凸屏”在相邻转录重复出现可能只是写法一致，“瀑布型”也可能是口语省略，不能只凭术语更常见或字面与提问不同就确认错误。这些只是事后挑出的排查例，没有作为人工金标或修改预测规则。两模式各执行一次，分数改变也不能单独证明新增线索有效。','',
            '## q0范围与缺失','',
            '新会议没有现成的双候选q0分数，使用旧运行冻结的CPU评分器、本地原权重重新前向，无合成音频。每个已有ASR片段编码一次；以该片段完整Qwen转写为共同上下文，只替换当前差异，比较两个候选的整片段q0 NLL。原120条主分析用reference共同上下文，本轮切换为hypothesis共同上下文，且片段可较长，因此阈值仅作探索，不能声称已校准迁移。','',
            f"q0状态：`{status['q0_counts']}`。1153处可构造候选对；另14处跨ASR片段或空候选位于不明确边界，保留为UNAVAILABLE。评分缺失或文本响应校验失败不会伪装成无方向，也不会补零NLL；两方法正式组合列记“证据缺失/待处理”，文本单路证据仍可人工核对。","", 
            '## 两种方法与阈值','',
            '方法一：同向取该方向；仅一路有方向取该路；明确冲突留空。方法二：q0有方向优先采用，q0无方向才看文本。两路都无方向均留空；R→疑似错误，H→预测正确。空不等于确认正确，H偏好也不能排除双方都错。','',
            '沿用开发期冻结网格：文本绝对分差≥1/2/3/4；q0绝对分差>0/0.01/0.02/0.03/0.05/0.08/0.10/0.15/0.20。每方法36组。主查看点采用开发集已选的(1,0.03)，同时展示旧点(2,0.03)及邻近阈值。会议还没有人工金标，不能根据报警多少挑“最优”，TP/FP/FN/TN、精确率、召回率、F1均留空。','']
    chosen=[s for s in summaries if s['meeting_id']=='ALL' and s['text_threshold'] in (1,2) and s['q0_threshold'] in (.01,.03,.05)]
    lines+=markdown_table(['方法','文本阈值','q0阈值','疑似错误','预测正确','空','证据缺失/待处理','两路冲突'],[(s['method'],s['text_threshold'],s['q0_threshold'],s['predicted_error'],s['predicted_correct'],s['empty'],s['not_evaluated'],s['conflicts']) for s in chosen])
    lines+=['','### 主查看点按会议拆分','']
    main=[s for s in summaries if s['meeting_id']!='ALL' and s['text_threshold']==1 and s['q0_threshold']==.03]
    lines+=markdown_table(['会议','方法','总差异','疑似错误','预测正确','空','证据缺失','报警占全部差异'],[
        (s['meeting_id'],s['method'],s['total'],s['predicted_error'],s['predicted_correct'],s['empty'],s['not_evaluated'],f"{s['predicted_error']/s['total']:.1%}") for s in main])
    lines+=['','### 语义方向、证据类型与冲突','',
            '以下按有效文本响应统计，校验失败和未返回项不算“无方向”。证据类型、磕绊标签均由文本模型给出，尚待人工核验。文本阈值1允许一分的自然度偏好进入方向判断；这会影响报警数，不能据此认为多出的报警都是真错。','']
    lines+=markdown_table(['范围','文本阈值','有效文本','偏R','偏H','无方向','仅自然度偏R/偏H','引用新增语境的条目'],[
        (p['meeting_id'],t['text_threshold'],p['text_valid'],*[t['text_directions'][k] for k in ('R','H','NONE')],
         f"{t['basis_directions']['NATURALNESS_ONLY']['R']}/{t['basis_directions']['NATURALNESS_ONLY']['H']}",p['cases_citing_added_context'])
        for p in profile['profiles'] for t in p['thresholds'] if t['text_threshold'] in (1,2)])
    lines+=['','固定160处对照仅在两种输入的结果均有效时比较；每种输入各调用一次，变化可能同时包含生成波动。新增方向、收回方向和反向相互排斥：','']
    lines+=markdown_table(['范围','文本阈值','有效配对/计划','无方向→有方向','有方向→无方向','R↔H','方向不变'],[
        (p['meeting_id'],t['text_threshold'],f"{p['paired_valid']}/{p['paired_planned']}",t['added_direction'],t['removed_direction'],t['reversed_direction'],t['unchanged_direction'])
        for p in profile['profiles'] for t in p['thresholds'] if t['text_threshold'] in (1,2)])
    overall=profile['profiles'][0]
    joint=overall['thresholds'][0]['joint_text_q0']
    lines+=['','主查看点(文本1，q0 0.03)下，两路均有效的方向交叉表：','']
    lines+=markdown_table(['文本方向 \\ q0方向','R','H','无方向'],[
        (td,*[joint.get(td+'/'+qd,0) for qd in ('R','H','NONE')]) for td in ('R','H','NONE')])
    conflict_flags=overall['thresholds'][0]
    lines+=['',f"其中明确冲突{joint.get('R/H',0)+joint.get('H/R',0)}处；模型标记需复听重复/磕绊的有{conflict_flags['conflict_repetition_flag']}处，仅自然度偏好的有{conflict_flags['conflict_naturalness_basis']}处，两种标记可以重叠。方法二相对方法一新增的疑似错误恰为“文本H、q0 R”这{joint.get('H/R',0)}处，其余“文本R、q0 H”转为预测正确。哪种处置更合适，需逐条人工复核。",'',
            '[完整语义计数及方向迁移矩阵](semantic_profile.json) · [无效文本响应清单](invalid_text_outputs.csv)。无效响应保留原答及校验原因，不自动重发、不改写成证据不足。']
    lines+=['','每场的72组结果见threshold_summary.csv；grid_predictions.csv保存每处差异在每组阈值下的方向和预测。不同阈值的报警次数只是敏感性描述，不是正确概率。','',
            '## 人工审核与后续评价','',
            'review.html默认隐藏真实reference/hypothesis身份、NLL、文本分数和报警；按固定SHA顺序覆盖全部差异。支持局部原ASR片段与连续上下文听音、发音A/B独立判断、上下文五类判断、证据原文与综合A/B判断。选项直接显示。保存可保留部分进度，完成度单独显示；浏览器自动保存不会上传，需点击导出JSON交回。若先看results.html，需在复核页勾选“已看过模型结果”，该状态随导出保留。','',
            '人工审核不能只看报警项：未报警和空项中的真实错误也要纳入，才能估计召回。页面包含全部1167处，可断点续标；未审条目不当正确，部分审核只报告已审核子集。此试验只扫描文字差异，双方文字一致处的共同错误不在覆盖范围，不能把它们并入正确分母。','',
            '综合判断用于内容错误对照，发音判断单独用于音频层诊断；上下文推断的有效性须独立核验。收到导出后，可用evaluate_review.py在冻结预测上计算两方法的四格、F1和阈值对照；不会自动改已有模型分数。','',
            '## 资源、费用与可追溯性','',
            'q0使用两个CPU工作进程，每个2线程，约每进程11.6GiB峰值内存；具体耗时和进度见q0/status_0.json、status_1.json。文本最多4个并发请求，付费请求不自动重试，响应与账本持久化；不完整或传输状态不明时停止。用户已明确批准累计70元，历史13.628024元计入，新会议实际费用与保守预留见text_status.json及billing/ledger.json。','',
            f"本快照已发{costs['requests']}次请求，已对账{costs['invoices_settled']}笔，待对账{costs['invoice_pending']}笔；新增已对账费用{costs['charged_cny']:.6f}元，加历史累计{costs['cumulative_charged_cny']:.6f}元，已计费加保守预留累计{costs['cumulative_charged_or_reserved_cny']:.6f}元。详情见[cost_summary.json](cost_summary.json)。",'',
            '执行中第1167条会议语境请求的服务端回报completion_tokens=2785，超过请求中的2048，触发自动停止。其finish_reason为stop、完整JSON及引文校验通过，账单已对上0.081124元，因此直接复用原缓存；没有重发该请求。初始账本、响应及审计保存在transport_recovery/和cached_response_recovery.json。后续只发送原计划中尚未发送的272份请求。实际并发由4降为2以减少保守预留造成的等待，模型请求、预算函数、校验函数和阈值保持一致；原/新调度代码及协议哈希见transport_dispatch_amendment.json。','',
            '原始会议结果及原120条证据未修改，原有效SED记录保留。盲核播放使用逐字节一致的完整单声道WAV副本，q0仍使用原ASR片段；离线使用须保留review.html旁的audio目录。音频预加载关闭，打开页面不会自动解码全部录音。', '',
            '**浏览器测试按用户要求暂停。** 已做JavaScript语法、页面数据和离线逻辑检查，真实浏览器交互流程没有完成核验；不将这些静态检查称为已通过播放、刷新或导出再导入测试。状态见browser_verification.json，引用定位、输入哈希与规则核验见verification.json。']
    if finished:
        primary={s['method']:s for s in summaries if s['meeting_id']=='ALL' and s['text_threshold']==1 and s['q0_threshold']==.03}
        one,two=primary['equal'],primary['q0_first']
        summary=['## 本轮得到什么','',
            f"两场会议共1167处文字差异。主查看点（文本分差1、q0分差0.03）下，方法一筛出{one['predicted_error']}处疑似错误，方法二筛出{two['predicted_error']}处；两路冲突{one['conflicts']}处。方法二新增的{two['predicted_error']-one['predicted_error']}处报警全部来自文本偏H、q0偏R的冲突。其余输出及全部36组阈值结果均保留。",'',
            f"文本主任务有效{status['text_counts']['VALID']}/1167、无效{status['text_counts']['INVALID']}/1167；q0有效1153/1167、不可用14/1167，合并后{one['not_evaluated']}处缺少完整两路证据。另有160次当前片段对照；合计1327次文本请求全部处理并结账，1299份通过校验、28份未通过。",'',
            f"会议语境对照有效{status['semantic']['paired_valid']}/160：文本阈值1时改变方向{status['semantic']['changed_t1']}处，其中16处无方向→有方向、9处有方向→无方向，没有R/H直接反转；阈值2时改变{status['semantic']['changed_t2']}处。这表明追加语境会改变一部分判断，还不能证明改得更准确。",'',
            '目前尚无这两场会议的独立人工金标，因此四格、精确率、召回率与F1全部留空。建议下一步审核两方法疑似错误、51处冲突及上下文变化，并覆盖未报警/空项；只审核疑似错误不能评价全体召回率。','']
        at=lines.index('## 数据与范围');lines[at:at]=summary
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    detail=['# 追加会议语境后发生变化的案例','', '[返回报告](report.md)。这些是模型方向变化，是否改对仍需人工审核。当前片段可能含多句。','']
    selected=sorted([r for r in changes if r['changed_t1'] or r['changed_t2']],key=lambda r:(not r['changed_t2'],not r['cites_added_context'],r['page_index']))
    detail+=markdown_table(['页','会议','reference／hypothesis','当前片段R/H分','扩展语境R/H分','t=1前→后','t=2前→后','引用额外语境','扩展判断理由'],[
        (f"[{r['page_index']}](results.html#case={r['page_index']})",r['meeting_id'],(r['reference'] or '∅')+'／'+(r['hypothesis'] or '∅'),r['target_only_scores'],r['meeting_scores'],
         r['direction_t1_before']+'→'+r['direction_t1_after'],r['direction_t2_before']+'→'+r['direction_t2_after'],r['cites_added_context'],r['meeting_reason']) for r in selected])
    for r in selected:
        if not r['cites_added_context']:continue
        detail+=['',f"### 第{r['page_index']}条引文",'']
        for e in r['meeting_evidence']:
            source=e['source'];detail.append(f"- `{e['turn_id']}` 字符{e['range']}：{e['quote']}；来源{source['kind']}，说话人{source.get('speaker','见当前片段')}，时间{source.get('start_sec','当前片段')}–{source.get('end_sec','当前片段')}秒，ASR可见性{e['asr_visible']}。")
    (out/'semantic_cases.md').write_text('\n'.join(detail)+'\n')

if __name__=='__main__':export()
