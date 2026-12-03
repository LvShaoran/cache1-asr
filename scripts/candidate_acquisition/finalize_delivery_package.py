"""Write the handoff receipt only after export and independent verification pass."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT=Path('/data/lsr/dataflow')
BASE=ROOT/'evidence/capacity/production_1000h'
OUT=BASE/'delivery_bundle'
WORK=BASE/'delivery_packaging'


def read(p):return json.loads(p.read_text())


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')


def main():
    assert read(OUT/'reports/verification.json')['status']=='passed'
    inventory=read(OUT/'reports/package_inventory.json');now=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    with (OUT/'reports/dataset_inventory.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['package','dataset','local_directory','units','unique_timeline_hours','audio_records','exported_track_hours','flac_bytes','shards','redistribution_status'])
        for g in inventory['groups']:
            part='restricted_local' if g['dataset'] in ['KeSpeech','ChildMandarin'] else 'packages'
            w.writerow([g['package'],g['dataset'],f"{part}/{g['package']}/{g['dataset']}",g['units'],g['unique_timeline_hours'],g['audio_records'],g['exported_track_hours'],g['flac_bytes'],g['shards'],'restricted_review_required' if part=='restricted_local' else 'review_license'])
    scripts=ROOT/'scripts/candidate_acquisition'
    save(OUT/'reports/reproducibility.json',dict(generated_at=now,
        operation='Offline export of existing processing results; no inference or upload',
        package_version='core-extension-v1',
        combined_selection_sha256=sha(BASE/'composition/coverage_delivery/selected_units.csv'),
        core_selection_sha256=sha(BASE/'composition/coverage_delivery/versions/coverage_v2_1017/selected_units.csv'),
        scripts_sha256={name:sha(scripts/name) for name in ['package_delivery.py','verify_delivery_package.py','finalize_delivery_package.py']},
        exporter_versions_used=sorted({g['script_sha256'] for g in inventory['groups']}),
        normalized_audio_policy='Keep existing 16kHz mono PCM16 signal exactly; lossless FLAC; every PCM roundtrip verified',
        annotation_time_base='Alignment items relative to cropped reference/ASR audio; offset_seconds maps to exported audio; SED relative to exported audio',
        restricted_sources=['ChildMandarin','KeSpeech'],sed_not_run_sources=['Emilia','GLOBE'],
        speaker_fields_exported=False,diarization_exported=False,
        unique_timeline_hours=inventory['combined']['hours'],
        exported_track_hours=sum(g['exported_track_hours'] for g in inventory['groups']),
        flac_bytes=sum(g['flac_bytes'] for g in inventory['groups'])))
    transfer_paths=[str(p.relative_to(OUT)) for p in sorted((OUT/'packages').rglob('*')) if p.is_file()]
    transfer_paths += ['README.md','LICENSE_NOTES.md','load_audio.py','reports/package_inventory.json',
                       'reports/core_metrics.json','reports/extension_metrics.json','reports/combined_metrics.json',
                       'reports/dataset_inventory.csv','reports/reproducibility.json','reports/verification.json']
    transfer_paths += [str(p.relative_to(OUT)) for p in sorted((OUT/'licenses').glob('*')) if p.is_file()]
    assert not any(p.startswith('restricted_local/') for p in transfer_paths)
    save(OUT/'TRANSFER_PATHS.json',dict(status='candidate_file_list_pending_source_license_review',
        excluded_prefixes=['restricted_local/'],paths=transfer_paths,
        instruction='Do not upload the bundle root recursively; this list excludes the two restricted source payloads. Review other source terms before transfer.'))
    # Reuse archive hashes produced after each tar was closed; independently
    # validated member tables/playback are recorded in verification.json.
    hashes={}
    for g in inventory['groups']:
        part='restricted_local' if g['dataset'] in ['KeSpeech','ChildMandarin'] else 'packages'
        prefix=f"{part}/{g['package']}/{g['dataset']}/"
        for name,h in g['files_sha256'].items():hashes[prefix+name]=h
    for p in sorted(OUT.rglob('*')):
        if p.is_file() and p.name!='SHA256SUMS' and '__pycache__' not in p.parts:
            relative=str(p.relative_to(OUT))
            if relative not in hashes:hashes[relative]=sha(p)
    (OUT/'SHA256SUMS').write_text(''.join(f'{h}  {p}\n' for p,h in sorted(hashes.items())))
    total_bytes=sum((OUT/p).stat().st_size for p in hashes)
    state=read(WORK/'status.json');state.update(updated_at=now,stage='complete',bundle=str(OUT),bundle_bytes=total_bytes,checksummed_files=len(hashes),uploaded=False,pending=None);save(WORK/'status.json',state)
    plan_path=BASE/'composition/upload_plan.json';plan=read(plan_path);plan['status']='local_core_extension_bundle_verified_pending_upload_destination_and_license_review';plan['packaging']['bundle_verification']=str(OUT/'reports/verification.json');plan['packaging']['bundle_bytes']=total_bytes;plan['packaging']['checksums']=str(OUT/'SHA256SUMS');plan['pending']=[x for x in plan['pending'] if not x.startswith('Package canonical FLAC')];save(plan_path,plan)
    cap=ROOT/'data_registry/CAPACITY.md';s=cap.read_text();marker='<!-- /coverage-delivery-current -->'
    update=f"{now}：本地交付包整理及独立核验完成，目录evidence/capacity/production_1000h/delivery_bundle；1017.031870小时核心＋183.012374小时扩展，实际{state['audio_records']:,}个规范音频文件，打包体积{total_bytes/1024**3:.2f}GiB。每份音频已验证源哈希和PCM无损往返；Parquet/JSONL、标注关联、计分分母和tar成员核验通过，逐分片读取通过；SHA256SUMS可用于交接校验。KeSpeech/ChildMandarin隔离restricted_local，不含在默认packages目录；未上传HF。\n\n"
    assert marker in s;cap.write_text(s.replace(marker,update+marker,1))
    print(json.dumps(state,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
