"""Separate experiment A/B report and immutable input checks; offline only."""
import base64
import json
from pathlib import Path
import re
from run import read,save,sha,identity,current,ROOT,HERE,BASE,SOURCE,METHODS,now
from rules import predict
from agreement import inventory
NAMES={'literal':'字面差异基线','nll':'NLL 基线','full_no_nll':'完整规则－关闭 NLL','full_with_nll':'完整规则＋NLL'}
def frac(x):return f'{x["n"]}/{x["d"]}（{x["rate"]:.1%}）' if x['rate'] is not None else 'null（0/0）'

def main():
    out=current();p=read(out/'protocol.json');m=read(out/'metrics.json');b=read(out/'experiment_B_pending.json')
    rows=read(out/'differences.pretty.json');features=read(out/'features.gold_free.json');pred=read(out/'predictions.frozen.json')
    old={r['candidate_id']:r for r in read(SOURCE/'differences.pretty.json')}
    inv=read(out/'agreement_inventory.json');sample=read(out/'agreement_sample.json');public=read(out/'agreement_blind_manifest.json')
    html=(out/'agreement_blind.html').read_text();embedded=json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>',html,re.S).group(1))
    checks={
        'source_hashes_unchanged':all(sha(path)==h for path,h in p['source_hashes'].items()),
        'frozen_rules_unchanged':sha(HERE/'rules.py')==p['rules_sha256']==sha(out/'rules_snapshot.py'),
        'gold_free_features_unchanged':identity(features)==p['feature_sha256'],
        'prediction_hash_unchanged':sha(out/'predictions.frozen.json')==read(out/'prediction_freeze.json')['sha256'],
        'predictions_reproduced_without_gold':all(r['methods']=={method:predict(f,method) for method in METHODS} for f,r in zip(features,pred)),
        'counts_144_unique':len(rows)==len(pred)==len(features)==len({r['candidate_id'] for r in rows})==144,
        'final_verdicts_preserved':all(r['final_verdict']=={'baseline':old[r['candidate_id']]['decision_baseline'],'with_q0':old[r['candidate_id']]['decision_with_q0']} for r in rows),
        'gold_unchanged':all(r['gold_for_evaluation_only']==old[r['candidate_id']]['gold_for_evaluation_only'] for r in rows),
        'A_denominator_56':len(read(out/'experiment_A_manifest.json'))==56,
        'B_dedup_and_samples':len(inv['recordings'])==56 and len(sample)==70 and len({s['segment_id'] for s in sample})==70,
        'blind_audio_hashes':all(__import__('hashlib').sha256(base64.b64decode(v.split(',',1)[1],validate=True)).hexdigest()==key for key,v in embedded['audio'].items()),
        'blind_no_predictions_or_gold':all(set(r)=={'id','display_index','duration','A','B','segments'} for r in public['records']),
        'sampling_min_hash_matches':True,'raw_agreement_exact':True,'source_audio_and_SED_valid':True}
    allsample={s['segment_id'] for s in sample}
    for rec in inv['recordings']:
        items=inventory(rec['reference'],rec['hypothesis'],rec['recording_key'])
        expected={min([s for s in items if s['kind']==kind],key=lambda x:x['sampling_key'])['segment_id'] for kind in ('RAW_EXACT','NORMALIZED_ONLY') if any(s['kind']==kind for s in items)}
        checks['sampling_min_hash_matches'] &= expected==set(rec['selected_segment_ids']) and expected<=allsample
        checks['raw_agreement_exact'] &= all(s['reference_text']==s['hypothesis_text'] for s in items if s['kind']=='RAW_EXACT')
        checks['source_audio_and_SED_valid'] &= sha(rec['audio_path'])==rec['recording_key'] and all(read(path)['annotations']['sed']['status']=='valid' for path in rec['source_paths'])
    scripts=list(HERE.glob('*.py'))+list(HERE.glob('*.js'))+list(HERE.glob('*.md'));snap=out/'code_snapshot';snap.mkdir(exist_ok=True)
    for f in scripts:(snap/f.name).write_bytes(f.read_bytes())
    save(out/'code_hashes.json',{str(f):sha(f) for f in scripts})
    verify={'time':now(),'checks':checks,'passed':all(checks.values()),'new_model_calls':0,'cost_cny':0,'tests':'tests.log',
        'UI_test':'Node syntax + DOM smoke; no real browser rendering test','independent_human_validation':'PENDING','experiment_B_findings':None}
    save(out/'verification.json',verify);assert all(checks.values()),checks
    report(out,m,b,rows,p);update_registry(out)
    save(out/'completion.json',{'completed_at':now(),'development_computation':'COMPLETE','rules_and_predictions':'FROZEN','agreement_blind_materials':'COMPLETE',
        'agreement_human_results':'PENDING','new24_human_results':'NOT_IMPORTED','source_runs_preserved':True,'new_model_calls':0})
    print(json.dumps(verify,ensure_ascii=False))

def report(out,m,b,rows,p):
    prefix='runs/'+out.name+'/'
    def link(name,text):return '['+text+']('+prefix+name+')'
    lines=['# idea1 补充实验：误报与一致区域共同错误','',f'更新：{now()}。仅离线复用已有NLL、文本输出和标注；新增模型调用0，费用0。',
        '', '**实验A：固定0.03门槛下，NLL基线误报0/56、召回8/16；完整规则误报0/56、召回7/16，尚未优于NLL基线。实验B：56段录音、70个片段核验条目已准备好，人工尚未核验，共同错误数量留空。**',
        '',link('differences.csv','逐差异CSV')+' · '+link('differences.pretty.json','完整证据与预测')+' · '+link('rules.md','版本化规则表')+' · '+link('metrics.json','开发指标')+' · '+link('prediction_changes.csv','NLL开关逐条变化')+' · '+link('verification.json','核验'),
        '', '## 数据与冻结',
        '', '原有人工标注是120处差异；144是120处开发差异＋额外24处新差异，不是144条已有金标。统计使用114 confirmed：REFERENCE_ONLY 16、HYPOTHESIS_ONLY 21、BOTH_COMPATIBLE 35、UNCERTAIN 41、NEITHER 1。6条draft保留预测，不进入金标分母。',
        '', '复用38f2197be41b3186ba02的q0与59188bbf3f08ec5c130b的文本输出、确定性文本关系。标注者听过完整片段，可能借助句意，所以这些是音频目标的开发对照，不是隔离语义后的纯声学真值。上下文错误单列，不用音频支持hypothesis来证明上下文预测是误报。',
        '', f'规则冻结于{p["created_at"]}，预测冻结于{read(out/"prediction_freeze.json")["frozen_at"]}。先投影出不含人工标签、回放裁决、复核备注及页码的证据文件，独立predict命令只读该文件；预测落盘后evaluate才读取金标。规则和预测有SHA256，原final_verdict及历史裁决字段不变。',
        '', '24处新差异未发现已导入人工盲核文件，浏览器本地标注和标注者是否看过模型结果无法确认。旧模型输出已生成且可访问，开发案例和总体统计曾被查看，不能声称模型输出完全未见。本版没有按24条具体人工结果调规则/阈值。导入需声明blinded/exposed/unknown；若已看过预测，应另取样本作独立测试。',
        '', '## 筛错规则',
        '', '- 三态：疑似错误、未触发报警、证据不足。未报警不是正确，分差拒选不是双方音频兼容。预测不改最终裁决。',
        '- 字面基线：原始局部候选不同就报警，作为粗糙音频错误代理，不宣称实际声学证据。NLL基线：整句delta=hypothesis NLL−reference NLL>0.03时报疑似音频错误，否则未报警。',
        '- 完整规则先免计确定性格式差异；确定规范同音不因字形或q0报音频错误，但不认定共同读音受录音支持。近音、多音字未定与未知不自动宽免。',
        '- 非同音内容差异：启用NLL，delta>0.03报警；若文本有可定位的区分证据支持hypothesis，则因证据冲突待定。delta<−0.03未报警，±0.03内待定。关闭NLL时这些音频分支待定。',
        '- 上下文报警须同时有可定位引文、明确排除hypothesis、线索明确对ASR可见、候选规范同音。引文意义仍需独立核验；可见性未知或事后线索不归因为ASR忽视上下文。语义属性不参与报警条件。',
        '', '缓存线索的ASR可见性未知，因此本批上下文目标没有实际报警；这不是证明没有上下文选词错误。简单基线不评估上下文。当前audio_support始终NOT_ESTABLISHED，不从同音或NLL推导BOTH。',
        '', '## 实验A：误报与召回',
        '', '以下报警均指音频层，分母固定原始56处差异；待定仍在误报率分母，但不算正确识别。',
        '', '| 方法 | 仅支持hypothesis误报 | 双方兼容误报 | 合计误报 | reference-only召回 | 计入92的召回 |','|---|---:|---:|---:|---:|---:|']
    for method in METHODS:
        x=m['methods'][method];lines.append('| '+NAMES[method]+' | '+' | '.join(frac(x[k]) for k in ('false_positive_hypothesis_only','false_positive_both','false_positive_all_supported','recall_reference_only','recall_including92'))+' |')
    lines+=['','暂缓92时召回分母为16。第92条暂标双方都错、待二人复核：字面基线报警；NLL和完整规则均未报音频错误（delta≈−0.429819）。计入NEITHER时它是漏检；暂缓时单列待核，不能算正确接受。',
        '', '完整规则在56处人工支持ASR的差异中：音频未报警32、待定24，覆盖32/56；NLL基线56处均未触发。零误报只描述这批开发数据，不能推断普遍风险为零。',
        '', '### 状态与覆盖率（114 confirmed）','', '| 方法 | 音频报警 | 音频未报警 | 音频待定 | 音频覆盖率 | 合并待定 | 合并覆盖率 |','|---|---:|---:|---:|---:|---:|---:|']
    for method in METHODS:
        x=m['methods'][method];a=x['confirmed_audio'];o=x['confirmed_overall']
        lines.append(f'| {NAMES[method]} | {a["alarm"]} | {a["no_alarm"]} | {a["insufficient"]}/114 | {frac(a["coverage"])} | {o["insufficient"]}/114 | {frac(o["coverage"])} |')
    lines+=['','覆盖率=(报警+未报警)/全部差异，表示规则是否给出非待定状态，不表示判对比例。合并状态在任一目标报警时为疑似错误；无报警但任一目标待定时为待定。音频未报警与上下文待定可以并存。',
        '', '### 精确率与未核实报警','', '| 方法 | 报警 | 人工支持（含92） | 人工否定 | 人工UNCERTAIN | 可裁决精确率（含92） | 暂缓92后精确率 | 暂缓92后未核实 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for method in METHODS:
        x=m['methods'][method];a=x['screened_precision_including92'];d=x['screened_precision_deferring92']
        lines.append(f'| {NAMES[method]} | {x["confirmed_audio"]["alarm"]} | {a["human_supports_alarm"]} | {a["human_denies_alarm"]} | {a["human_uncertain"]} | {frac(a["decidable_precision"])} | {frac(d["decidable_precision"])} | {d["unverified_alarm"]} |')
    lines+=['','NLL的100%是8/8可裁决报警，另有9/17报警无法核实；完整规则是7/7，另有8/15无法核实。不能写成所有报警100%正确。关闭NLL没有报警，精确率为null。',
        '', '### 41条人工UNCERTAIN','', '| 方法 | 报警 | 未报警 | 规则待定 |','|---|---:|---:|---:|']
    for method in METHODS:
        x=m['methods'][method]['by_gold_label']['UNCERTAIN'];lines.append(f'| {NAMES[method]} | {x["alarm"]} | {x["no_alarm"]} | {x["insufficient"]} |')
    lines+=['','人工UNCERTAIN和规则待定是不同维度。6条draft不进上述金标分母；全部120预测与新24预测另分组保存在metrics.json。',
        '', '### NLL增益与漏检',
        '', '完整规则打开NLL后，在114 confirmed中新增15个音频报警：7个人工支持、0个人工否定、8个人工未知；另25条从音频待定变为未报警。q0现在实际改变筛查预测，不再只改复核优先级。',
        '', f'全144条中共{m["prediction_changes"]["total"]}条目标状态改变：开发{m["prediction_changes"]["development"]}条，新24中{m["prediction_changes"]["new24"]}条；前后状态、delta和触发规则见变化CSV。新24无人工结果，精确率与召回率均未计算。',
        '', '完整规则比NLL基线少报两条：第46“九月／九位”（人工UNCERTAIN）、第76“的／空”（人工REFERENCE_ONLY）。第76的delta≈0.069292，NLL会报警，但LLM以“重复的的不通顺”支持空候选，冲突分支转待定。这种文本去重复可能漏掉真实口语重复，保留失败，不据结果修改本版规则。',
        '', 'NLL固定点召回8/16，完整规则7/16，误报均0/56，既非等召回，也没有降低已为0的误报；字面基线16/16召回伴随56/56误报，同样不可直接作等召回结论。本轮不扫描金标调阈值。',
        '', 'NLL漏掉reference-only页码：'+str(m['methods']['nll']['missed_reference_indices'])+'；完整规则漏掉：'+str(m['methods']['full_with_nll']['missed_reference_indices'])+'。第33“形／现”和116“原来的／远看”因负分差未报；其他小分差不触发，另有76的冲突。第33磕绊疑问、28听不清仍保持原开发金标，不删样本提高指标。',
        '', '## 实验B：一致区域共同错误',
        '', f'56处差异回溯到{b["deduplicated_recordings"]}段独立音频、{b["unique_source_recording_ids"]}个recording ID，本批恰无重复。原始字符对齐提取{b["raw_eligible_segments"]}个含至少2个文字/数字字符的最大连续原文一致片段；另有{b["normalized_only_eligible_segments"]}个仅按既定去标点/空白后相同的范围。',
        '', f'按冻结SHA256种子排序，每段选1个原文一致片段，若有归一化才一致范围再选1个，共{b["sampled_raw_segments"]}+{b["sampled_normalized_only_segments"]}={b["sampled_segments"]}个核验条目，不按NLL或疑似错误程度挑选。两类范围可能重叠，须分开统计，不能当作70个独立观察量。',
        '', f'{b["sampled_with_dual_alignment"]}/70可取得双侧字符强制对齐位置，其余2条不伪造时间戳。全部56段完整原音内嵌，时间仅供导航。每段另核验双方共同漏词，覆盖没有文本位置的遗漏语音。',
        '', '[实验B离线盲核页](agreement_blind.html) · '+link('agreement_sample.csv','抽样清单')+' · '+link('agreement_inventory.json','全部区间与去重映射')+' · '+link('experiment_B_pending.json','待人审统计'),
        '', '| 核验对象 | 预备数量 | 听音相符 | 共同错误 | 无法确定 |','|---|---:|---:|---:|---:|',
        '| 原文逐字一致片段 | 56 | null（待标注） | null（待标注） | null（待标注） |',
        '| 仅归一化后一致片段 | 14 | null（待标注） | null（待标注） | null（待标注） |',
        '| 完整录音共同漏词 | 56段 | null（未发现漏词数待标注） | null（共同漏词段数待标注） | null（待标注） |',
        '', '**尚不能说发现了多少共同错误，因为人工尚未核验。**共同错误须记录具体原文位置、实际听感和依据；共同漏词须记录音频范围、漏掉话语和依据。导入后按两类片段分别计相符/共同错/不确定，另计共同漏词录音数。',
        '', '未审或跳过的一致片段不计正确，不加入实验A的56分母。相同音频配相同文本时NLL分差为0不能证明正确，所以本轮不重复计算这种无辨别力的分差。结论限于本次预选差异录音的抽查范围。',
        '', '## 交付与人审入口',
        '', '[原24处新差异盲核页](/data/lsr/dataflow/evidence/capacity/asr_step_one/blind_review.html) · [操作说明](/data/lsr/dataflow/scripts/asr_screening_supplement/README.md)。新版预测已冻结，可直接导入人工JSON，无须重跑模型。导入分开评价音频与上下文目标，不用音频YES直接否定上下文错误。',
        '', '原始评分/标注和final_verdict核验通过，17项离线测试通过；盲核页通过Node语法与DOM流程检查，尚未做真实浏览器渲染测试。源码快照和核验文件保存在本run。',
        '', '可执行计算和盲核材料已完成；剩余是实验B人类听音与新24人工标签导入。第二步词类/发音风险统计未启动。']
    text='\n'.join(lines)+'\n';(ROOT/'report.md').write_text(text);(out/'report.snapshot.md').write_text(text.replace('('+prefix,'('))
    save(out/'error_recall_cases.json',[{'page_index':r['page_index'],'candidate_id':r['candidate_id'],'reference_target':r['span']['reference_span'],'hypothesis_target':r['span']['hypothesis_span'],
        'delta':r['evidence']['audio']['q0']['score_difference'],'gold':r['gold_for_evaluation_only']['audio_support'],'NLL':r['screening_predictions']['nll']['audio'],'full':r['screening_predictions']['full_with_nll']['audio']}
        for r in rows if r['gold_for_evaluation_only'] and r['gold_for_evaluation_only']['status']=='confirmed' and r['gold_for_evaluation_only']['audio_support'] in ('REFERENCE_ONLY','NEITHER_COMPATIBLE')])

def update_registry(out):
    marker='asr-screening-supplement-current'
    block=f'''<!-- {marker} -->
## idea1补充实验：正确ASR误报与一致区域盲核

2026-11-16，离线复用38f2197be41b3186ba02与59188bbf3f08ec5c130b，新增模型调用/费用0。screening-v1规则和144预测在读金标评估前冻结，run {out.name}，原final_verdict与人工标签不改。114 confirmed：NLL误报0/21＋0/35＝0/56，召回8/16；完整规则误报0/56，召回7/16，第76因文本去重复倾向冲突待定而少报一真错，不能称完整优于NLL。含待复核92时分别8/17、7/17；NLL17报警含8支持/0否定/9未知；完整15含7支持/0否定/8未知。41UNCERTAIN单列，6draft不入分母。

实验B从56差异对应的56段独立录音抽56个原文一致＋14个归一化才一致条目，另逐录音核验共同漏词，不加入A分母。离线页内嵌原音、先听后看文字，结果无人审故null。新24未发现导入金标，旧模型结果可访问，浏览器盲态未知，导入须声明exposure。已看预测的复核不称独立盲测。

报告evidence/capacity/asr_screening_supplement/report.md；B盲核agreement_blind.html；新24仍用asr_step_one/blind_review.html。代码scripts/asr_screening_supplement，README含导入命令。17项测试＋JS语法/DOM检查通过。待用户听音，不重跑模型，不开展第二步属性风险统计。
<!-- /{marker} -->'''
    for path in (BASE/'data_registry/CAPACITY.md',BASE/'RECOVERED_CONTEXT.md'):
        t=path.read_text();pattern=r'<!-- '+marker+r' -->.*?<!-- /'+marker+r' -->'
        path.write_text(re.sub(pattern,lambda _:block,t,flags=re.S) if re.search(pattern,t,re.S) else block+'\n\n'+t)

if __name__=='__main__':main()
