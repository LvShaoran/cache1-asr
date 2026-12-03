"""Render fixed-name review report from validated evaluation artifacts."""
from pathlib import Path
from collections import Counter
import json
from evaluate import OUT, V2, FROZEN, METHODS, NAMES, LABELS, write_csv, sha, save

def fmt(q):return f"{q['n']}/{q['d']}（{q['rate']*100:.1f}%）" if q['d'] else 'null（0/0）'
def esc(s):return str(s).replace('|','／').replace('\n',' ')
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(esc(x) for x in r)+' |' for r in rows])
def main():
    m=json.loads((OUT/'metrics.json').read_text());rows=json.loads((OUT/'per_difference.json').read_text());by={r['page']:r for r in rows};p=json.loads((OUT/'protocol.json').read_text())
    s=m['scopes'];raw=s['current120']['methods'];hold=s['current120_hold12']['methods'];ctx=m['context'];report=[]
    add=report.append
    add('# idea1 两阶段复标后的筛错规则开发评估\n')
    add('更新：'+p['evaluated_at']+'。本报告只评价原120处差异；另24处独立样本和实验B不混入分母。')
    add('**结论：加入q0确实使冻结规则筛出一批有发音标注支持的错误，但同时出现误报。文本上下文分支目前既减少了一次误报，也压掉了一次真错，尚未证明整体优于单独NLL。当前结果支持将规则用于人工复核候选筛选，不支持直接自动判错、改写转录或宽免CER/WER。**')
    add('[逐条CSV](per_difference.csv) · [完整证据JSON](per_difference.json) · [机器指标](metrics.json) · [NLL开关变化](prediction_changes.csv) · [上下文候选清单](context_review.csv) · [协议与来源哈希](protocol.json) · [核验](verification.json) · [用户澄清原文](../clarifications.json)。')
    add('## 1. 本轮回答什么问题\n')
    add('目标是检查“加入音频证据后，能否多找到真实的ASR内容错误，同时少误罚录音允许的转写”。必须分清两个比较：相对关闭NLL的完整规则，加入NLL能否增加有效报警；相对单独NLL，文本与形式规则能否改善取舍。两个比较都不能只看误报数而忽略召回和待定。')
    add('本报告将“音频层错误”（hypothesis与发音不相容）和“上下文选词错误”（发音相容，但与ASR可见语境冲突）分开。`reference`为来源参考，`hypothesis`为被测ASR输出；页面匿名A/B已按每条真实映射还原，绝不固定把A当reference。')
    add('## 2. 输入、冻结与可复现范围\n')
    add(table(['输入','本轮处理'],[
        ['原q0运行 38f2197be41b3186ba02','复用120条整句q0 NLL、delta、拒选状态；不重跑评分'],
        ['文本运行 59188bbf3f08ec5c130b','复用文本LLM输出、引文、语义描述属性；本轮取原120条'],
        ['冻结筛错运行 d8efeb6c5fb45f761367','screening-v1、margin=0.03；先前144条预测原样复用，完整重放144条均逐项一致'],
        ['idea1_reannotation_v2_1-120.json','120/120两阶段完成；首次答案、当前答案、修改和播放轨迹全部保留'],
        ['clarifications.json','12条用户后续原话，绑定复标文件SHA256；作为解释与敏感性分析，不自动覆盖人工原件']]))
    add('复标导出时间：'+p['annotation_export_time']+'。旧规则及预测冻结于2026-11-16，早于本次标注导出。预测进程只读取已冻结的无金标特征；新标注只在评估端使用。已复现旧114条指标作为一致性检查。未调门槛、未修改冻结规则、未请求任何TTS/LLM/ASR服务，新增模型费用为0。')
    add('这120条是开发与排查数据：说话人和句子并未重新抽样，标注者过去听过这些录音，且部分案例已讨论过模型表现。冻结预测能避免本轮直接按新答案改预测，但不使开发集变成独立盲测；“置信度高”也不自动等于方言判断或线索解释已经认证。')
    add('## 3. 标注分层与分母\n')
    label_counts={
        '旧114':s['original114_old']['label_counts'],'首次发音120':s['first120']['label_counts'],
        '当前发音120':s['current120']['label_counts'],'当前综合120':dict(Counter(r['integrated_current'] for r in rows))}
    add(table(['支持关系']+list(label_counts),[[l]+[v.get(l,0) for v in label_counts.values()] for l in LABELS]))
    add('主表使用**当前保存的第一阶段发音答案**，不使用综合判断作音频金标。这里的“人工支持/否定报警”仅表示与该列一致/不一致，不声称这些标注已通过第二人认证。当前发音支持hypothesis共90条=27条HYPOTHESIS_ONLY＋63条BOTH；明确排除hypothesis为24条REFERENCE_ONLY；6条UNCERTAIN（30、42、45、78、106、108）不进入精确率的可裁决分母，但留在总样本与待核实报警计数中。')
    add('原6条draft（108、109、117、118、119、120）现在均有完整v2作答：2条REFERENCE_ONLY、3条BOTH、1条UNCERTAIN。因此本轮主表分母是120，不能沿用旧“114/56/16”的分母。原文件的draft历史状态仍保留，不回写为confirmed。')
    add('第一阶段有9条发生过重新提交，第二阶段有5条；重新提交不必然表示标签变化。首次发音分布与当前发音分布不同，尤其74、113等条目的修订会影响指标，因此第7节单独报告首次答案。首次时满足页面`local_only`条件99条，其余21条存在历史/全文/整段听音暴露或定位质量限制；99条也不代表标注者首次听见这些录音。')
    add('## 4. 四套冻结规则及指标定义\n')
    add(table(['方法','音频报警条件与拒选','上下文处理'],[
      ['字面差异','原始高亮reference≠hypothesis就报警；粗糙代理，不是声学判断','不评估'],
      ['NLL基线','delta=hypothesis NLL−reference NLL；delta>0.03报警，其余不触发','不评估'],
      ['完整规则：关闭NLL','确定性格式等价、规范同音不报；其余音频证据不足','保留冻结上下文分支'],
      ['完整规则：启用NLL','先处理格式/同音；非同音delta>0.03报警，但文本证据支持hypothesis时转待定；delta<−0.03不报；其余待定','同一上下文分支，须明确排除hypothesis、引文可定位、对ASR可见且规范同音才报警']]))
    add('“规范同音”是候选读音关系，不证明录音支持共同读音；近音不自动宽免。q0只给相对偏好：小分差不等于双方兼容，大分差不等于较低NLL一侧正确。既有确定性归一化关系保持原样，不新增数值、方言或重复等价规则。完整条件见[原冻结规则表]('+str(FROZEN/'rules.md')+')。')
    add('指标定义：误报率=人工允许hypothesis的差异中音频报警数/该组总数；召回率=人工排除hypothesis的差异中报警数/该组总数（规则待定也算未找回）；可裁决精确率=支持报警/(支持＋否定报警)，未核实报警另列；覆盖率=(报警＋未报警)/全部差异。覆盖不是准确率，未报警不是确认正确。')
    add('## 5. 主结果：当前发音答案，全部120条\n')
    add('### 5.1 误报与召回\n')
    add(table(['方法','仅支持ASR误报','双方相容误报','合计误报','reference-only召回'],[[NAMES[k],fmt(v['false_positive_hypothesis_only']),fmt(v['false_positive_both']),fmt(v['false_positive_supported']),fmt(v['recall_reference_only'])] for k,v in raw.items()]))
    add('NLL报21条，当前发音标注支持12条、否定7条、不确定2条；完整规则报19条，支持11条、否定6条、不确定2条。关闭NLL零报警，也零召回，因此不能把0误报称为有效筛错。')
    add('### 5.2 筛出精确率与未核实报警\n')
    add(table(['方法','报警总数','标注支持','标注否定','未核实','可裁决精确率','以全部报警为分母的已支持比例'],[[NAMES[k],v['audio']['alarm'],v['alarm_audit']['supported'],v['alarm_audit']['denied'],v['alarm_audit']['unverified'],fmt(v['precision_decidable']),fmt(v['precision_all_alarm_bounds']['lower'])] for k,v in raw.items()]))
    add('NLL的63.2%是12/19，而不是12/21；完整规则的64.7%是11/17，而不是11/19。45、108两条报警尚无法用发音标注裁决。如果两条最终全部被支持/否定，NLL全报警精确率边界为12/21–14/21（57.1%–66.7%），完整规则为11/19–13/19（57.9%–68.4%）；这只是未核实项的算术边界，不是置信区间。')
    add('### 5.3 待定与覆盖\n')
    add(table(['方法','音频报警','音频未报警','音频待定率','音频覆盖率','合并目标待定率','合并目标覆盖率'],[[NAMES[k],v['audio']['alarm'],v['audio']['quiet'],fmt(v['audio']['pending_rate']),fmt(v['audio']['coverage']),fmt(v['overall']['pending_rate']),fmt(v['overall']['coverage'])] for k,v in raw.items()]))
    add('完整规则音频待定55/120，但音频＋上下文的合并待定100/120：任一目标报警则合并报警；无报警且任一目标待定则合并待定。字面与NLL基线根本不评估上下文，其合并列只代表已评估的音频目标，不能拿其“覆盖100%”与完整的双目标覆盖直接比较。原严格`final_verdict`未修改，这里都是可检验的筛查预测。')
    add(table(['人工发音UNCERTAIN的6条','报警','未报警','规则待定'],[[NAMES[k],v['by_label']['UNCERTAIN']['alarm'],v['by_label']['UNCERTAIN']['quiet'],v['by_label']['UNCERTAIN']['pending']] for k,v in raw.items()]))
    add('## 6. 纳入用户澄清：统一暂缓12条的保守敏感性分析\n')
    add('12条编号为26、27、31、33、34、37、39、57、60、66、77、92。这些不是12条已证实的错标：37的qi1与原发音结论一致，27也已明确语义改选原因。本节是刻意统一的保守分析——**不对这12条使用确定金标，仍保留全部120条预测与报警数**。它不是自动改写用户答案，也不是新的正式金标；不能择优只暂缓误报、保留真阳性。')
    add('在该口径下：19条明确发音错误、83条允许ASR、18条未用于确定裁决（原6条＋12条澄清记录）。当前主表仍完整保留，供判断结论对口径的敏感程度。')
    add(table(['方法','误报','召回','报警支持／否定／未核实','可裁决精确率'],[[NAMES[k],fmt(v['false_positive_supported']),fmt(v['recall_reference_only']),f"{v['alarm_audit']['supported']} / {v['alarm_audit']['denied']} / {v['alarm_audit']['unverified']}",fmt(v['precision_decidable'])] for k,v in hold.items()]))
    add('完整规则此时仍有5条被其余发音标注否定，10条被支持，4条报警未核实（37、45、60、108）。所以“出现误报”不只由已讨论的第60条决定；“能找到部分真错”也不只依赖争议样本。对37采用单独已澄清口径会保留其真阳性，本报告未以此择优重组主指标。')
    add(table(['页码','用户补充后的处理边界'],[[r['page'],r['clarification']['assistant_interpretation']] for r in rows if r['clarification']]))
    add('尤其第92：旧标注曾为NEITHER且待二人复核，v2当前发音为HYPOTHESIS_ONLY、综合为REFERENCE_ONLY，后续用户明确“发音听不出来，哪个都能解释过去”。旧NEITHER不能继续当新金标；新澄清按证据不足记录，不能升级成双方兼容。该条q0仍偏hypothesis，NLL/完整规则均未报，但现在既不能认定正确接受，也不能据旧标签断言本轮已证实漏检。当前第一阶段没有NEITHER样本，无法评价双错召回；综合判断中的两条NEITHER也不能挪作纯声学双错金标。')
    add('## 7. 首次答案、局部条件与同样本对照\n')
    add(table(['口径','允许ASR／reference-only／未裁决','NLL误报','NLL召回','完整规则误报','完整规则召回'],[[name, f"{s[key]['label_counts'].get('HYPOTHESIS_ONLY',0)+s[key]['label_counts'].get('BOTH_COMPATIBLE',0)} / {s[key]['label_counts'].get('REFERENCE_ONLY',0)} / {s[key]['label_counts'].get('UNCERTAIN',0)}",fmt(s[key]['methods']['nll']['false_positive_supported']),fmt(s[key]['methods']['nll']['recall_reference_only']),fmt(s[key]['methods']['full_with_nll']['false_positive_supported']),fmt(s[key]['methods']['full_with_nll']['recall_reference_only'])] for key,name in [('first120','首次答案120'),('current120','当前答案120'),('local_first99','首次局部条件99'),('local_first99_hold','首次局部99＋暂缓其中11条澄清')]]))
    add('99条子集只使用首次答案：55 BOTH、20 HYPOTHESIS_ONLY、20 REFERENCE_ONLY、4 UNCERTAIN。暂缓其内11条澄清后仍保留99个预测，真值可裁决为15条错误＋69条允许ASR，15条未裁决；第57不满足局部条件，故不在子集内。完整规则在后一个口径报警16条，支持8、否定4、未核实4，可裁决精确率8/12；这不是独立测试结果。')
    add('修订次数不等于标签变化。首次完整规则精确率9/17，当前为11/17；第74、113从首次其他关系改为当前REFERENCE_ONLY，使原预测得到更多支持。这些修订原样保留，但不能称模型在本轮变好了，也不把后见上下文后的修订冒充首次局部作答。')
    add('### 为什么旧报告是0/56，现在不是？\n')
    add(table(['同一规则、不同评价标注','NLL误报／召回','完整规则误报／召回'],[[name,fmt(s[key]['methods']['nll']['false_positive_supported'])+' / '+fmt(s[key]['methods']['nll']['recall_reference_only']),fmt(s[key]['methods']['full_with_nll']['false_positive_supported'])+' / '+fmt(s[key]['methods']['full_with_nll']['recall_reference_only'])] for key,name in [('original114_old','原114＋旧整段标注'),('original114_current','同样原114＋v2当前发音'),('current120','原120＋v2当前发音')]]))
    add('原114条中旧人工支持ASR的56条仍无NLL报警，但当前支持ASR的集合已扩展为87条；新出现的误报来自以前未能裁决或标签改变的记录，例如46、60、104、112原为UNCERTAIN，111原为REFERENCE_ONLY、现为BOTH。追加原6草稿的新版答案，再贡献2次误报（109、120）、1次真阳性（118）、1次未核实报警（108）。因此旧报告与新报告的差异同时来自标注变化和纳入范围变化，不能直接归因模型退化或算法升级。')
    add('## 8. NLL究竟改变了什么？\n')
    add('完整规则开启NLL后，120条中46条音频状态改变：19条由待定变为报警、27条由待定变为未报警。上下文分支0条变化；没有改动最终裁决。按当前发音对照，新增19次报警带来11个支持、6个否定、2个未知；按统一暂缓12条口径，带来10个支持、5个否定、4个未知。全部变化见[prediction_changes.csv](prediction_changes.csv)。')
    add('相对单独NLL，完整规则只压掉两次报警：46和76。46当前发音双方兼容，压掉它减少1次音频误报；76当前发音只支持reference，压掉它多漏1次真错。于是NLL召回12/24、完整规则11/24，同时误报7/90降至6/90。**这是取舍，不是相同召回下更低误报；本轮没有扫描门槛寻找等召回点。**')
    key_cases=[46,76,104,111,112,120,60,74,113,116,117,45,108]
    add(table(['页码','reference／hypothesis高亮','delta','当前发音标签','完整规则音频状态'],[[n,(by[n]['span']['reference_span'] or '∅')+' ／ '+(by[n]['span']['hypothesis_span'] or '∅'),f"{by[n]['q0']['score_difference']:+.6f}",by[n]['audio_current'],by[n]['predictions']['full_with_nll']['audio']['status']] for n in key_cases]))
    add('- **46“九月／九位”**：LLM引用量词语境支持hypothesis，触发F2待定。当前人工发音双方兼容，因此该冲突分支在本条避免了一次音频误报；不等于已经独立认证上下文推断。\n- **76“的／∅”**：人工记录真实重复“de”；文本模型偏向删除重复，F2使NLL的正确报警转待定。语法更流畅不能覆盖确实说出的重复。\n- **104人名片段**：当前人工只支持hypothesis，NLL仍正向报警；没有通过完整规则的文本冲突门控，是保留的音频误报反例。\n- **111、112**：发音双方相容，综合却倾向reference。规则实际报的是AUDIO_MISMATCH，所以按音频目标仍为误报，不能因为综合选reference就把错误类型改成“报对了”。可另列上下文候选，但需其自己的证据。\n- **120“发／化”**：人工发音双方相容且有口音；规范普通话不同音不能代替对实际口音的支持判断。近音不自动宽免，但保留报警就要接受其被人工否定的结果。\n- **60**：后续听感为两个音节zai4 nie2、“今年”的方言解释仍不确定，不能据主表误报直接定论；已进入澄清敏感性分析。\n- **74、113**：当前标注支持报警，但不满足首次局部条件或首次判断不同；单独显示，避免把修订后支持混入纯首次统计。\n- **116“原来的／远看”、117“锅底是椰／果子是叶”**：人工当前支持reference，delta却为负，冻结规则未报警。模型偏好不能用于推翻人工答案。\n- **45、108**：发音尚不确定，保持未核实报警，不按综合判断替它们补音频金标。')
    add('当前完整规则漏掉REFERENCE_ONLY页码：'+str(raw['full_with_nll']['missed_reference_pages'])+'。按触发机制单列于逐条CSV；待定与未报警都算筛错召回中的未找回。这些差异涵盖重复、发音相近、短词及较长片段，但本轮不据小样本做“哪类词更易出错”的频率排名。')
    add('### q0候选排序诊断\n')
    add(table(['口径','正确候选NLL较低','abs(delta)>0.03选择数','其中排序正确'],[[name,fmt(m['q0_ranking_diagnostic'][key]['argmin_correct']),m['q0_ranking_diagnostic'][key]['margin_selected'],m['q0_ranking_diagnostic'][key]['margin_selected_correct']] for key,name in [('current120','当前51条单侧'),('first120','首次49条单侧'),('current120_hold12','暂缓12条后39条单侧')]]))
    add('排序诊断使用正负两个方向；筛查报警只使用delta>0.03，分母不同，不混算。旧37条单侧33/37不能直接移用到新51条：新的标签定义、范围、标注和不确定性均不同。分数还是整句均值；局部归因与口音适配未校准。')
    add('## 9. 上下文选词：已有新人工证据，但尚不能给出已认证的识别率\n')
    add('本轮确实获得了人工上下文判断，不再是“没有上下文标注”：当前支持reference 45条、支持hypothesis 26条、双方各有解释43条、线索不足6条。依据来源为纯文字67、纯听音23、两者7、无区分线索23。音频来源的第二阶段不能当作文本LLM的等条件金标。')
    add(table(['当前发音双方相容的63条：综合判断','条数'],[[l,ctx['both_audio_integrated'].get(l,0)] for l in LABELS]))
    add('其中38条综合判断选定一侧=25条reference＋13条hypothesis；另外16条仍不确定、8条仍双方兼容、1条综合双方不允许。首次快照对应41条选边，当前为38条，来源是修订，不能混用计数。38条是**待核验的上下文/完整信息消歧候选**，不是38次已证明纠错，也不能把其中25条直接当作已确认ASR上下文错误。')
    add('上下文判断本身在这63条中是25条支持reference、14条支持hypothesis、19条双方各有解释、5条不足；与综合判断不完全一致是正常可记录现象，必须保持两列，而不是互相覆盖。每条理由、引文、听音来源、LLM方向及可见性在[context_review.csv](context_review.csv)。')
    add('冻结完整规则的上下文输出为：0报警、7未报警、113待定；开关NLL不改变此结果。120条ASR文字线索可见性元数据全为UNKNOWN：标注者现在能看见两份转录，不证明被测ASR识别时也能获得这些文字。引文坐标通过验证只保证原文中存在，并不认证推断成立或其他转录文字无误。')
    add('因此上下文报警精确率为null（无报警），**已认证上下文错误召回率也为null（缺少满足可见性和依据审查要求的金标分母）**，不能写“0%召回”或“100%不误报”。这不要求把整个上下文部分丢弃：人审已经把有价值的候选范围缩到可逐条核验的列表。')
    ctx_labels=['REFERENCE_ONLY','HYPOTHESIS_ONLY','BOTH_EXPLAINABLE','BOTH_CONFLICT','INSUFFICIENT']
    matrix=Counter((r['llm_context']['usable_judgment'],r['human_context_current']) for r in rows)
    add('### LLM与人工上下文的描述性对照（不是准确率）\n')
    add(table(['LLM\\人工']+ctx_labels,[[a]+[matrix[(a,b)] for b in ctx_labels] for a in ctx_labels]))
    add('LLM有102/120条返回INSUFFICIENT，人工多数愿意解释语境；这种差异可能来自LLM较保守、人工使用完整听音或将语义自然度视为区分线索。不能直接断言人工方向全部正确、模型全部漏检，也不能因模型不足就否定人工判断。27、39、92等澄清尤其说明，词义合理性、方言发音和证据充分性必须分开。')
    add('## 10. 实验B与独立24条的状态\n')
    add('本次只导入原120条v2文件。检查既有新24盲核导入目录及本次输入，未发现已导入的新24结果；浏览器本地或其他路径中的进度不可据此判定不存在。因此新24精确率、召回率仍留空，不能将开发成绩称作验证通过。若后续已看过预测再标注，应声明暴露状态；若据其结果调规则，需要另取未使用测试样本，尽量按说话人隔离。')
    add('实验B仍是原历史56处差异所对应的56段录音，56个原文一致片段＋14个仅归一化一致片段，另有逐录音共同漏词核验。原120条差异复标不等于已经核验这些一致区域；听音相符数、共同错误数与无法确定数均为null。不能把新90处“允许ASR”的差异自动扩成B抽样，也不能将跳过的一致片段计入A的正确数。')
    add('入口：[新24盲核](/data/lsr/dataflow/evidence/capacity/asr_step_one/blind_review.html)；[实验B一致区域核验](/data/lsr/dataflow/evidence/capacity/asr_screening_supplement/agreement_blind.html)。两者与当前120复标入口保持独立。')
    add('## 11. 接下来按什么顺序推进\n')
    add('1. **先固定转写口径**：完整重复、填充音、未完成起音和背景说话人分别如何计入。以33/57、76/79/118、77作已有例子，避免让“更通顺”代替实际发音；无需整批重标。\n2. **以本报告为开发基线修订规则**：优先排查F2用文本去重复压掉真实口语的问题，以及方言/人名时q0相对偏好导致的误报。任何新方案另存新版本；本轮冻结结果永久保留。\n3. **核验上下文候选**：先检查38条选边记录中的具体引文含义、是否仅语义偏好、是否来自整段听音及ASR可见性。可见性未知者保留候选或待定，不归因为ASR忽略上下文。不能用这些开发标注一边调规则一边报独立成绩。\n4. **冻结后再验收独立样本**：导入新24盲核结果并记录是否揭盲，按同样定义比较有/无q0；若已用其调整，另取测试集。实验B单独报告共同错误。\n5. **通过筛错验收后才做属性统计**：现阶段仅保留semantic_attributes，不用未经核验的标签宣布某词类/发音风险更高；风险率还需全部受评语音中的出现次数作为分母。')
    add('当前可以明确回答：相对只看字面差异，q0减少了大量误罚，也漏掉不少发音错误；相对关闭NLL的完整规则，q0增加了可用报警与误报；相对单独NLL，完整规则尚未显示更好的整体取舍。最终“多找真错且少误罚”的独立验收仍未完成。')
    add('## 12. 产物与核验\n')
    add('所有120条均保存原候选、A/B映射、原始NLL/delta/拒选状态、冻结规则触发原因、旧/首次/当前音频标签、上下文及综合判断、澄清原话和原final_verdict。新增输出在本evaluation目录，不覆盖用户标注或旧实验。')
    add('核验包括：120条完整v2结构、音频哈希与差异范围/A-B映射；澄清绑定源文件哈希；144条冻结预测逐字段重放一致；旧114误报/召回重现；各分母、未核实报警及状态计数一致；原输入及三个既有运行目录所有文件哈希不变。新代码是离线统计与报告生成，不进行模型推理。')
    add('复现命令（在`/data/lsr`）：\n\n```bash\npython -B dataflow/scripts/asr_reannotation_evaluation/evaluate.py\npython -B dataflow/scripts/asr_reannotation_evaluation/report.py\npython -B -m unittest discover -s dataflow/scripts/asr_reannotation_evaluation -p "test_*.py"\n```')
    # Per-case follow-up files keep all evidence, no synthetic human labels.
    context_candidates=[]
    for r in rows:
        if r['audio_current']!='BOTH_COMPATIBLE':continue
        t=r['reannotation']['stage2']['draft']
        context_candidates.append({'page':r['page'],'candidate_id':r['candidate_id'],'reference':r['reference'],'hypothesis':r['hypothesis'],'reference_target':r['span']['reference_span'],'hypothesis_target':r['span']['hypothesis_span'],'audio_current':r['audio_current'],'human_context':r['human_context_current'],'human_integrated':r['integrated_current'],'source':t['evidence_source'],'reason':t['reason'],'citations':t['text_evidence'],'audio_evidence':t['audio_evidence'],'asr_visible':r['context_metadata']['asr_visibility'],'llm_context':r['llm_context']['usable_judgment'],'context_prediction':r['predictions']['full_with_nll']['context'],'status':'CANDIDATE_REQUIRES_ENTAILMENT_AND_VISIBILITY_REVIEW','is_context_gold':False})
    write_csv(OUT/'context_review.csv',context_candidates)
    (OUT/'report.md').write_text('\n\n'.join(report)+'\n')
    verification=json.loads((OUT/'verification.json').read_text());verification['generated_hashes'].update({p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='verification.json'});save(OUT/'verification.json',verification)
    print(OUT/'report.md')
if __name__=='__main__':main()
