"""Audit existing DuplexConv source metadata; no inference or audio acquisition."""
import collections
import csv
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
from pathlib import Path

ROOT=Path('/data/lsr/dataflow')
CAP=ROOT/'evidence/capacity'
OUT=CAP/'production_1000h/duplexconv_audit'
MANIFEST=CAP/'duplexconv_bulk/manifest.jsonl'
SCENES={'Edu':'tutoring_dialogue','none_Edu':'social_chat'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    card=OUT/'README.upstream.md'
    text=card.read_text()
    assert 'Chinese' in text and 'Tutoring' in text and 'Social Chat' in text
    benchmark=CAP/'benchmark_composition/reproduction/recordings.jsonl'
    b_ids=set();b_hashes=set()
    with benchmark.open() as f:
        for r in map(json.loads,f):
            if r.get('recording_id'):b_ids.add(r['recording_id'])
            if r.get('audio_sha256_recorded'):b_hashes.add(r['audio_sha256_recorded'])
    domains={};languages=collections.Counter();seconds=collections.Counter()
    rec_languages={};channels=collections.Counter();annotations={};rows=[]
    overlap_ids=[];overlap_hashes=[];pcm=set();no_chinese=[]
    with MANIFEST.open() as f:
        for r in map(json.loads,f):
            path=Path(r['annotation_path']);h=sha(path)
            assert h==r['annotation_sha256']
            annotations[r['sample_id']]=h
            raw=json.loads(path.read_text());info=raw.get('wavInfo',raw)
            assert len(info['asr'])==info['nTrack']==r['channels']
            assert info['fs']==r['sample_rate']
            duration=r['decoded_frames']/r['sample_rate']
            assert abs(duration-r['duration_seconds'])<1e-8
            assert r['pcm_sha256'] not in pcm;pcm.add(r['pcm_sha256'])
            d=domains.setdefault(r['domain'],dict(records=0,seconds=0.,utterances=0,
                scene=SCENES[r['domain']],source_language='zh'))
            d['records']+=1;d['seconds']+=duration;channels[r['channels']]+=1
            counts=collections.Counter();interval_seconds=collections.Counter();utterances=0
            for track in info['asr']:
                for u in track:
                    lid=str(u.get('LID','missing'))
                    assert 0<=u['startInMs']<u['endInMs']<=duration*1000+1
                    count_seconds=(u['endInMs']-u['startInMs'])/1000
                    counts[lid]+=1;interval_seconds[lid]+=count_seconds;utterances+=1
            assert utterances==r['source_utterances']
            languages.update(counts);seconds.update(interval_seconds);d['utterances']+=utterances
            key='+'.join(sorted(counts))
            g=rec_languages.setdefault(key,dict(records=0,seconds=0.))
            g['records']+=1;g['seconds']+=duration
            if not (set(counts)&{'cn','zh'}):no_chinese.append(r['sample_id'])
            if r['sample_id'] in b_ids:overlap_ids.append(r['sample_id'])
            if r['audio_sha256'] in b_hashes:overlap_hashes.append(r['sample_id'])
            rows.append(dict(sample_id=r['sample_id'],domain=r['domain'],scene=SCENES[r['domain']],
                source_dataset_language='zh',duration_seconds=duration,channels=r['channels'],
                source_utterances=utterances,cn_utterances=counts['cn'],zh_utterances=counts['zh'],
                en_utterances=counts['en'],unknown_utterances=counts['unknown'],
                lid_set=key,annotation_path=str(path),annotation_sha256=h,audio_sha256=r['audio_sha256']))
    summary_path=CAP/'duplexconv_bulk_sed_recovery/summary.json'
    verification_path=CAP/'duplexconv_bulk_sed_recovery/verification.json'
    summary=json.loads(summary_path.read_text());verification=json.loads(verification_path.read_text())
    total=sum(d['seconds'] for d in domains.values());n=sum(languages.values())
    assert len(rows)==summary['processed_samples']==verification['samples']==6565
    assert n==summary['processed_clips']==verification['clips']==111280
    assert summary['stage']=='complete' and not summary['failures'] and verification['status']=='passed'
    assert abs(total/3600-summary['processed_timeline_hours'])<1e-8
    assert abs(sum(seconds.values())/3600-summary['total_input_clip_hours'])<1e-8
    assert not overlap_ids and not overlap_hashes
    for d in domains.values():d['hours']=d['seconds']/3600
    for d in rec_languages.values():d['hours']=d['seconds']/3600
    save(OUT/'annotation_hashes.json',annotations)
    with (OUT/'recordings.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(stage='passed',updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        repo='qualialabsAI/DuplexConv',revision='0bb99da7ab7a2f6f86d6b23df92c9383e711d09a',
        dataset_card_url='https://huggingface.co/datasets/qualialabsAI/DuplexConv/blob/0bb99da7ab7a2f6f86d6b23df92c9383e711d09a/README.md',
        records=len(rows),timeline_hours=total/3600,source_utterances=n,domains=domains,
        source_dataset_language='zh',scene='dialogue',meeting_hours_confirmed=0,
        utterance_lid_counts=dict(languages),
        utterance_lid_percent={k:100*v/n for k,v in languages.items()},
        utterance_interval_hours={k:v/3600 for k,v in seconds.items()},
        utterance_interval_total_hours=sum(seconds.values())/3600,
        interval_counting='Sum of source utterance intervals across channels; overlaps count repeatedly. Not language timeline quotas.',
        recording_lid_sets=rec_languages,recordings_without_chinese_lid=no_chinese,channel_count_histogram=dict(channels),
        prior_sed_processing_complete=True,sed_processing_scope='All source annotated utterance intervals, per channel; unannotated gaps not rerun.',
        annotation_hashes_verified=len(annotations),duplicate_recorded_pcm=0,benchmark_id_overlap=0,benchmark_file_hash_overlap=0,
        identity_limits='Recorded audio/PCM hashes compared, no full audio rehash or new acoustic near-duplicate/speaker audit.',
        classification_basis='Pinned dataset card scene/language declarations plus all local annotation metadata; no new listening or language model.',
        pure_chinese_hours_verified=None,expert_annotation=False,source_license='CC-BY-NC-4.0',
        protected={str(p):sha(p) for p in [MANIFEST,summary_path,verification_path,benchmark,card,Path(__file__)]},
        outputs={str(p):sha(p) for p in [OUT/'recordings.csv',OUT/'annotation_hashes.json']})
    save(OUT/'summary.json',result)
    report=[
        '# DuplexConv 130小时：语言与场景核查', '',
        f'更新：{result["updated_at"]}。固定版本数据卡及全部6,565份本地标注核查通过；未启动新推理或下载音频。', '',
        '**结论：130.053674小时为中文多人对话来源，可计入中文对话候选容量。两个域是教学辅导和社交闲聊；没有依据把这批整体归作正式会议。**',
        '', '| 来源域 | 官方场景 | 录音条数 | 原录音小时 |', '|---|---|---:|---:|']
    for domain,d in domains.items():
        report.append(f'| {domain} | {d["scene"]} | {d["records"]} | {d["hours"]:.6f} |')
    report+=['', '官方固定版本数据卡声明Chinese、multi-party conversations；Edu=Tutoring，none_Edu=Social Chat。'
        '这支持“中文对话数据集”的来源分类，不等于逐秒纯中文。cn标签本身可包含英文教学词语，unknown也不能直接算非中文或无语音。',
        '', '| 来源LID | 句数 | 句数比例 |', '|---|---:|---:|']
    for lid,count in languages.items():report.append(f'| {lid} | {count} | {100*count/n:.4f}% |')
    report+=['', f'cn＋zh共{languages["cn"]+languages["zh"]:,}句。百分比按句数，不能套用到130小时算语言时长。'
        f'逐声道来源片段相加为{sum(seconds.values())/3600:.6f}小时，含重叠；容量仍按原录音时间线130.053674小时计一次。',
        '', '已完成SED恢复任务覆盖6,565份／111,280来源片段；原时间轴计130.053674小时。'
        '处理实际入口保留来源句子范围与声道，未覆盖未标注空隙；不把新旧重复处理计两次。标注为LLM-assisted，不能称为人工金标。',
        '', '核验：全部本地标注SHA256与原manifest一致，录音数、句数、时长与既有SED完成摘要及verification一致；'
        '与自建benchmark录音ID和已记录文件哈希无交集，原记录PCM无重复。没有重算音频哈希、重新试听或验证跨语料说话人／声学近重复。',
        '', '**规划更新：中文对话已有足量候选，无需再为对话125小时目标盲目补下载；SeniorTalk老人对话应占其中约49.37小时，'
        '剩余约75.63小时可从DuplexConv及已有MagicData-RAMC选取。正式会议125小时目标仍单列；已盘点AISHELL-4／AliMeeting约6.84小时，'
        '此前约118.16小时会议缺口不因把对话重命名而消失。**',
        '', '历史inventory.json／csv保留作为原盘点快照；本次派生summary.json与容量台账给出更新分类。',
        '', '[固定版本官方数据卡]('+result['dataset_card_url']+') · [本地数据卡](README.upstream.md) · [逐录音审计](recordings.csv) · [机器汇总](summary.json)']
    (OUT/'report.md').write_text('\n'.join(report)+'\n')
    print(json.dumps({k:result[k] for k in ['records','timeline_hours','domains','utterance_lid_counts','utterance_lid_percent','recording_lid_sets']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
