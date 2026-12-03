"""Render measured quality/capacity options; never freeze an accepted selection."""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT/'evidence/capacity/production_1000h/composition'
grid = json.loads((OUT/'quality_comparison.json').read_text())
rows = list(csv.DictReader((OUT/'quality_units.csv').open()))


def threshold(row):
    if row['language'] == 'en':
        return .25 if row['scene'] == 'meeting' else .10
    if row['scene'] != 'single':
        return .15
    return .10 if row['dataset'] in ['ChildMandarin', 'KeSpeech'] else .05


capacity = defaultdict(float)
dataset_hours = defaultdict(float)
for r in rows:
    metric = 'cer' if r['language'] == 'zh' else 'wer'
    n = int(r[metric+'_units'])
    if r['note'] == 'invalid_reference_timing' or not n:
        continue
    if int(r[metric+'_errors'])/n <= threshold(r):
        capacity[r['language']+'_'+r['scene']] += float(r['seconds'])/3600
        dataset_hours[r['dataset']] += float(r['seconds'])/3600
proposal = {k: min(capacity[k], cap) for k, cap in
            [('en_single', 180), ('en_meeting', 58.0742150173611),
             ('zh_dialogue', 125), ('zh_meeting', 125)]}
proposal['zh_single'] = 1000-sum(proposal.values())
assert proposal['zh_single'] <= capacity['zh_single']
assert abs(sum(proposal.values())-1000) < 1e-9
hybrid = dict(status='proposal_not_selected', thresholds=dict(
    emilia_cer=.05, child_kespeech_cer=.10, zh_dialogue_meeting_cer=.15,
    english_single_wer=.10, english_meeting_wer=.25),
    capacity=dict(capacity), by_dataset_hours=dict(dataset_hours),
    approximate_1000h_mix=proposal,
    caveat='Whole-unit rounding and speaker/age/dialect balance pending; no 1000h manifest frozen.')
(OUT/'stratified_proposal.json').write_text(json.dumps(hybrid, ensure_ascii=False, indent=2)+'\n')

columns = ['zh_single', 'zh_dialogue', 'zh_meeting', 'en_single', 'en_meeting']
headings = ['中文单人', '中文对话', '中文会议', '英文单人', '英文会议']
table = '| 单位错误率门槛 | 剩余总小时 | '+' | '.join(headings)+' |\n'
table += '|---|---:|'+'---:|'*5+'\n'
for g in grid['thresholds']:
    table += f"| {g['threshold']:.0%} | {g['total_retained_hours']:.2f} | "
    table += ' | '.join(f"{g['capacity'].get(k, 0):.2f}" for k in columns)+' |\n'
mix = '| 场景 | 建议小时 | 比例 |\n|---|---:|---:|\n'
for k, label in zip(columns, headings):
    mix += f"| {label} | {proposal[k]:.2f} | {proposal[k]/10:.2f}% |\n"
attributes = '| 统一门槛 | 儿童小时 | 方言小时 | 老人小时 |\n|---|---:|---:|---:|\n'
for g in grid['thresholds']:
    attributes += f"| {g['threshold']:.0%} | "+' | '.join(
        f"{g['by_dataset'].get(k, {}).get('hours', 0):.2f}"
        for k in ['ChildMandarin', 'KeSpeech', 'SeniorTalk'])+' |\n'
network = json.loads((OUT/'huggingface_network_probe.json').read_text())
mirror = next(r for r in network['results'] if r['name'] == 'mirror_file')
text = f"""更新：{grid['updated_at']}

AISHELL-1、WenetSpeech已按用户要求退出本次候选池，文件保留。英文会议原可用58.0742小时已接受，不再补至60小时。本次只做质量阈值容量试算，未确定最终阈值或1000小时成员。

按完整短句、完整对话、完整会议筛选。每个单位中文用CER、英文用WER；多耳麦的错误计数合并，时间线仅计一次；完整源参考计分，SED跳过不隐去分母。SeniorTalk六条时间标注异常录音不进入质量候选。Emilia/GLOBE历史无SED及计分差异保留说明。所有源逐单位时长及CER/WER分子分母均已与current_pool.json对账，无未解释差额。

{table}

3%总量不足1000小时。5%/10%虽有足够总量，但英文完整会议保留0小时；达到1000小时不等于满足原场景/年龄/方言覆盖。统一20%英文会议仅30.42小时。英文会议单独25%时保留48.08小时，保留部分微平均WER18.01%；30%保留55.47小时；40%才保留当前全部58.07小时。硬门槛和整体微平均不是同一个量。

{attributes}

供选择的分场景折中：Emilia CER≤5%，儿童/方言CER≤10%，中文对话/会议CER≤15%，英文单人WER≤10%，英文会议WER≤25%。这不是已批准的门槛，也不声称25%的会议误差是高质量人工金标；它表达了保留会议覆盖的实际代价。

{mix}

上述配比合计1000小时，整条选取时允许轻微取整。中文单人内可包含儿童{dataset_hours['ChildMandarin']:.2f}小时、方言{dataset_hours['KeSpeech']:.2f}小时；中文对话内老人约{dataset_hours['SeniorTalk']:.2f}小时。它们占用各自场景配额，不额外累加。若坚持原覆盖，须放宽部分门槛或人工修订高差异参考后重新计分；不能用ASR替换参考来制造低错误率。按片段重新组织会议可另做实验，但当前表不是这种口径。

这是来源参考一致性筛选，机器参考可能和ASR共同出错；低CER/WER不替代听音、说话人/近重复隔离或训练/测试划分。数据集比例、方言和speaker覆盖需在选择方案后进一步固定。原benchmark和封存样本继续排除。

Hugging Face网络：{network['checked_at']}直连官网/API/文件请求均失败；镜像8MiB下载返回206，{mirror['elapsed_seconds']:.2f}秒、含握手{mirror['download_MiB_per_second_including_handshake']:.2f}MiB/s，最终文件主机为cas-bridge.xethub.hf.co。这只能证明该文件下载路径可用，不能证明官网上传API可用或推算上传速度。没有上传、创建仓库或发送凭据。

1000小时16kHz/16bit单声道PCM基准体积约115.2GB，不含元数据；每会话保留多个耳麦时实际音轨小时和体积会增大。FLAC无损压缩比例待最终音频实测。仅作规划：若真实上传速度为1/5/10MiB/s，115.2GB分别约30.5/6.1/3.1小时，另计断点重试与服务器提交。当前未获得真实上传速度。

本地upload_plan.json已准备字段、按来源分片、断点续传和远端校验方案。仓库/可见性待确定，先解决官网API链路，再小文件测上传。KeSpeech许可第3条明确禁止第三方分发；ChildMandarin的gated条款4/6限制原始及派生数据再分发。不得将当前本地可用池直接当成允许整包公开上传的1000小时；需取得额外授权或将受限部分保留本地，并审查可发布索引字段。私有仓库也不自动改变来源许可。

证据：quality_comparison.json、quality_units.csv、stratified_proposal.json、huggingface_network_probe.json、upload_plan.json。未拷贝大音频、未改变原始参考或生产结果。
"""
(OUT/'comparison.md').write_text(text)
cap = ROOT/'data_registry/CAPACITY.md'
start, end = '<!-- production-quality-options -->', '<!-- /production-quality-options -->'
section = start+'\n## 1000小时质量门槛与配比待选\n\n'+text+'\n'+end+'\n'
old = cap.read_text()
if start in old:
    before, rest = old.split(start, 1)
    _, after = rest.split(end, 1)
    old = before+section+after
else:
    old = section+'\n'+old
cap.write_text(old)
print(table)
print(mix)
print('attributes', {k: dataset_hours[k] for k in ['ChildMandarin', 'KeSpeech', 'SeniorTalk']})
