"""Remove GLOBE units missing either alignment from the active delivery only.

Offline metadata revision; source files, frozen versions and audio stay untouched.
"""
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from expand_coverage_delivery import OUT, BASE, ROOT, OLD, aggregate, grouped, rows, read, save, sha

ARCHIVE = OUT/'versions/coverage_v3_before_globe_exclusion'
SOURCE = ROOT/'data_registry/globe/processing_20261029/results.jsonl'
VERSION = 'coverage-delivery-v4-exclude-globe-missing-alignment'


def csv_save(path, records):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    assert read(OUT/'policy.json')['version'] != VERSION, 'Revision already applied'
    assert not ARCHIVE.exists(), 'Inspect existing archive before retry'
    ARCHIVE.mkdir()
    for path in OUT.iterdir():
        if path.is_file():
            shutil.copy2(path, ARCHIVE/path.name)
    shutil.copy2(BASE/'upload_plan.json', ARCHIVE/'upload_plan.json')
    save(ARCHIVE/'archive_hashes.json', {p.name: sha(p) for p in ARCHIVE.iterdir() if p.is_file()})

    source_sha = sha(SOURCE)
    missing = {}
    with SOURCE.open() as f:
        for line in f:
            r = json.loads(line)
            sides = [k for k in ['asr_alignment', 'reference_alignment'] if not r.get(k)]
            if sides:
                missing[r['sample_id']] = sides
    before = rows(OUT/'selected_units.csv')
    removed = [r for r in before if r['dataset'] == 'GLOBE' and r['id'] in missing]
    assert len(missing) == len(removed) == 55
    excluded_keys = {(r['dataset'], r['id']) for r in removed}
    selected = [r for r in before if (r['dataset'], r['id']) not in excluded_keys]
    core_keys = {(r['dataset'], r['id']) for r in rows(OLD/'selected_units.csv')}
    core = [r for r in selected if (r['dataset'], r['id']) in core_keys]
    extension = [r for r in selected if (r['dataset'], r['id']) not in core_keys]
    audit = [dict(r, missing_alignment=';'.join(missing[r['id']]),
                  exclusion_reason='missing_asr_or_reference_alignment',
                  source_results_sha256=source_sha) for r in removed]
    csv_save(OUT/'excluded_globe_missing_alignment.csv', audit)
    for name, records in [('selected_units', selected), ('core_selected_units', core)]:
        csv_save(OUT/(name+'.csv'), records)
        with (OUT/(name+'.jsonl')).open('w') as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False)+'\n')
    timestamp = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    policy = read(OUT/'policy.json')
    policy.update(version=VERSION, updated_at=timestamp,
                  expansion='Original Emilia extension retained; 55 GLOBE units excluded from core and combined selection',
                  exclusion_manifest=str(OUT/'excluded_globe_missing_alignment.csv'),
                  exclusion_manifest_sha256=sha(OUT/'excluded_globe_missing_alignment.csv'),
                  exclusion_source=str(SOURCE), exclusion_source_sha256=source_sha,
                  previous_version_directory=str(ARCHIVE),
                  target_hours_note='About 1200 hours; no replacement or new inference after completeness exclusion')
    save(OUT/'policy.json', policy)
    metrics = read(OUT/'metrics.json')
    metrics.update(computed_at=timestamp, all=aggregate(selected),
                   by_dataset=grouped(selected, lambda r:r['dataset']),
                   by_language=grouped(selected, lambda r:r['language']),
                   by_scene=grouped(selected, lambda r:r['language']+'_'+r['scene']),
                   by_package={'core': aggregate(core), 'extension': aggregate(extension)},
                   excluded_globe_missing_alignment=aggregate(removed),
                   selected_units_sha256=sha(OUT/'selected_units.csv'), policy_sha256=sha(OUT/'policy.json'))
    metrics['excluding_timing_invalid'] = metrics['all']
    metrics['by_language_excluding_timing_invalid'] = metrics['by_language']
    metrics['notes'].append('55 GLOBE units missing ASR or reference alignment excluded; original results preserved. Full-pool metrics remain historical before selection.')
    save(OUT/'metrics.json', metrics)
    csv_save(OUT/'dataset_metrics.csv', [{'数据集名称':k, '时长（小时）':f"{m['hours']:.6f}",
        'WER / CER':f"{m['wer']['rate']:.2%} / {m['cer']['rate']:.2%}"} for k,m in metrics['by_dataset'].items()])
    entries = [('all',metrics['all']), ('excluding_timing_invalid',metrics['all']), ('added_to_v2',metrics['added_to_v2']),
               ('excluded_globe_missing_alignment',aggregate(removed))]
    for group in ['by_language','by_dataset','by_scene','by_language_excluding_timing_invalid','by_package']:
        entries.extend((group+'/'+k,v) for k,v in metrics[group].items())
    csv_save(OUT/'all_metrics.csv', [dict(scope=k,units=m['units'],hours=m['hours'],
        cer_errors=m['cer']['errors'],cer_reference_units=m['cer']['reference_units'],CER=m['cer']['rate'],
        wer_errors=m['wer']['errors'],wer_reference_units=m['wer']['reference_units'],WER=m['wer']['rate']) for k,m in entries])
    with (OUT/'processing_status.csv').open(encoding='utf-8-sig') as f:
        status = list(csv.DictReader(f))
    core_metrics = grouped(core, lambda r:r['dataset'])
    for r in status:
        m,c = metrics['by_dataset'][r['dataset']],core_metrics[r['dataset']]
        r.update(hours=f"{m['hours']:.6f}",units=m['units'],core_hours=f"{c['hours']:.6f}",core_units=c['units'],
                 extension_hours=f"{max(0,m['hours']-c['hours']):.6f}",extension_units=m['units']-c['units'])
        if r['dataset'] == 'GLOBE':
            r.update(alignment_status='both_present_for_selected_units',
                     notes='historical no-SED batch; 55 units missing either alignment excluded; presence check only, not new alignment quality validation')
    csv_save(OUT/'processing_status.csv',status)
    with (OUT/'delivery_partition.csv').open(encoding='utf-8-sig') as f:
        partition = list(csv.DictReader(f))
    partition = [r for r in partition if (r['dataset'],r['source_unit_id_local_only']) not in excluded_keys]
    assert len(partition) == len(selected)
    csv_save(OUT/'delivery_partition.csv',partition)

    comparison = read(OUT/'expansion_comparison.json')
    delta = aggregate(removed)
    def subtract(m):
        m['units'] -= delta['units']; m['hours'] -= delta['hours']
        for u in ['cer','wer']:
            for k in ['errors','reference_units']:
                m[u][k] -= delta[u][k]
            m[u]['rate'] = m[u]['errors']/m[u]['reference_units']
    for option in comparison['options']:
        subtract(option['all']); subtract(option['by_language']['en'])
    comparison['post_selection_exclusion'] = dict(reason='55 GLOBE units missing either alignment', removed=delta)
    save(OUT/'expansion_comparison.json',comparison)
    plan = read(BASE/'upload_plan.json')
    plan.update(status='selection_updated_packaging_paused',candidate_version=VERSION,
                target_unique_audio_hours=metrics['all']['hours'],candidate_selected_sha256=sha(OUT/'selected_units.csv'))
    plan['user_decisions']['exclude_globe_missing_alignment'] = True
    plan['packaging']['status'] = 'paused; existing export/index predates GLOBE exclusion; rebuild from current selection before any resume'
    plan['acceptance_interpretation']['candidate_1200_cer'] = metrics['all']['cer']['rate']
    g = plan['delivery_groups']
    g.update(core_unique_hours=aggregate(core)['hours'],combined_unique_hours=metrics['all']['hours'],
             core_without_restricted_hours=aggregate(core)['hours']-g['restricted_sources_core_hours'],
             combined_without_restricted_hours=metrics['all']['hours']-g['restricted_sources_core_hours'],
             core_manifest_local=str(OUT/'core_selected_units.csv'),
             original_core_archive_local=str(OLD/'selected_units.csv'))
    save(BASE/'upload_plan.json',plan)

    # Rebuild numerical tables in the active README; frozen reports stay untouched.
    doc = (OUT/'README.md').read_text()
    lines = doc.splitlines()
    names = {'中文单人':'zh_single','中文对话':'zh_dialogue','中文会议':'zh_meeting','英文单人':'en_single','英文会议':'en_meeting'}
    lang = {'整体':metrics['all'],'中文':metrics['by_language']['zh'],'英文':metrics['by_language']['en']}
    for i,line in enumerate(lines):
        cells = [x.strip() for x in line.split('|')]
        if len(cells)<3: continue
        name = cells[1]
        if name in names:
            m=metrics['by_scene'][names[name]]
            lines[i]=f"| {name} | {m['hours']:.2f} | {m['hours']/metrics['all']['hours']:.2%} | {m['cer']['rate']:.4%} | {m['wer']['rate']:.4%} |"
        elif name in lang:
            m=lang[name]
            lines[i]=f"| {name} | {m['hours']:.2f} | {m['cer']['rate']:.4%}（{m['cer']['errors']:,} / {m['cer']['reference_units']:,}） | {m['wer']['rate']:.4%}（{m['wer']['errors']:,} / {m['wer']['reference_units']:,}） |"
        elif name=='GLOBE':
            m=metrics['by_dataset']['GLOBE']
            lines[i]=f"| GLOBE | {m['hours']:.2f} | {m['cer']['rate']:.4%} | {m['wer']['rate']:.4%} |"
        elif name in ['1017.03','1100.04','1150.04','1200.04']:
            o=comparison['options'][['1017.03','1100.04','1150.04','1200.04'].index(name)]
            lines[i]=f"| {o['all']['hours']:.2f} | {o['all']['cer']['rate']:.4%} | {o['all']['wer']['rate']:.4%} | {o['by_language']['zh']['cer']['rate']:.4%} | {o['by_language']['en']['wer']['rate']:.4%} |"
    doc='\n'.join(lines)+'\n'
    doc=doc.replace('原296,797个成员全部保留，其他来源成员和错误计数不变。','原核心成员中排除55条GLOBE缺失对齐记录，保留296,742个成员；其他来源成员和错误计数不变。')
    doc=doc.replace('更新时间：2026-11-17T15:36:49+08:00', '更新时间：'+timestamp)
    doc=doc.replace('、LibriSpeech、GLOBE、AMI', '、LibriSpeech、AMI')
    doc=doc.replace('## 文件\n','## GLOBE 对齐完整性排除\n\n已从核心及总选集排除55条缺少ASR或参考对齐的记录（两侧分别53/54条，重叠52条），共187.92秒／0.0522小时。保留5182条、7.477457小时；这里只核对对齐结果存在，不等于重新验证对齐质量。原始音频和历史结果不删除、不重跑。排除清单见 [excluded_globe_missing_alignment.csv](excluded_globe_missing_alignment.csv)，当前核心成员见 [core_selected_units.csv](core_selected_units.csv)。旧版本在versions目录保留。\n\n转码、整理和上传继续暂停；delivery_bundle的既有部分产物及旧索引不能视为本版本完整交付。下述历史打包格式提案待讨论，不代表恢复FLAC转码。\n\n## 文件\n')
    doc=doc.replace('v3扩容政策','v4对齐完整性排除政策')
    (OUT/'README.md').write_text(doc)
    replacements={'1200.044244':'1199.992044','1017.031870':'1016.979670',
                  '368,302':'368,247','200.044244':'199.992044',
                  '934.559846':'934.507646','1117.572220':'1117.520020'}
    for name in ['README.md','DELIVERY_LAYOUT.md','DELIVERY_SPEC.md','LICENSE_NOTES.md']:
        path=OUT/name; text=path.read_text()
        for a,b in replacements.items(): text=text.replace(a,b)
        if name in ['DELIVERY_LAYOUT.md','DELIVERY_SPEC.md']:
            text=text.replace('\n\n','\n\n当前状态：仅更新选集；已排除55条GLOBE缺失对齐记录。转码与打包暂停，以下目录/FLAC格式为此前提案，尚待调整；旧部分产物与索引不可作为当前完整交付。\n\n',1)
        path.write_text(text)
    capacity=ROOT/'data_registry/CAPACITY.md'
    text=capacity.read_text(); start=text.index('<!-- coverage-delivery-current -->'); end=text.index('<!-- /coverage-delivery-current -->')
    block=f'''<!-- coverage-delivery-current -->
## 当前交付选集：排除GLOBE缺失对齐记录

{timestamp}：按用户决定，从核心和合并选集排除55条GLOBE记录，共187.92秒（0.0522小时）；缺ASR对齐53条、缺参考对齐54条、重叠52条。原音频与历史结果保留，不重跑。GLOBE现5182条／7.477457小时。

核心 **1016.979670小时／296,742个单位**；可选Emilia扩展183.012374小时／71,505条不变；合计 **1199.992044小时／368,247个单位**。整体CER **3.8829%**、WER **7.2077%**；中文CER4.3222%、WER7.4228%；英文CER3.1084%、WER6.4058%。核心CER4.2379%、WER7.9365%。均为筛选后来源参考一致性，非独立验收结论。6条SeniorTalk异常录音继续排除；儿童32.463433小时、老人46.371169小时、KeSpeech50.008591小时（8类）不变。

不补跑历史SED，不上传官方说话人字段或Diarization。转码、整理和上传继续暂停；旧FLAC提案待调整，已有部分交付产物不完整，旧打包索引已过期。来源许可说明继续保留。

[当前说明](../evidence/capacity/production_1000h/composition/coverage_delivery/README.md) · [排除清单](../evidence/capacity/production_1000h/composition/coverage_delivery/excluded_globe_missing_alignment.csv) · [当前核心成员](../evidence/capacity/production_1000h/composition/coverage_delivery/core_selected_units.csv) · [合并成员](../evidence/capacity/production_1000h/composition/coverage_delivery/selected_units.csv) · [指标](../evidence/capacity/production_1000h/composition/coverage_delivery/metrics.json)

'''
    capacity.write_text(text[:start]+block+text[end:])
    state_path=BASE.parent/'delivery_packaging/status.json'
    state=read(state_path)
    state.update(stage='paused_selection_changed',updated_at=timestamp,
                 previous_progress_snapshot=read(state_path),
                 selection_sha256=sha(OUT/'selected_units.csv'),
                 index_stale=True,reason='User paused packaging; GLOBE exclusion changes selection. Do not resume from old jobs/index.')
    save(state_path,state)
    assert sha(SOURCE)==source_sha
    print(json.dumps(dict(removed=delta,core=aggregate(core),combined=metrics['all']),indent=2))


if __name__=='__main__':
    main()
