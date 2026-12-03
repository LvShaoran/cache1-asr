"""Freeze original Emilia/ZH at a pinned revision; no model calls."""
from pathlib import Path
import hashlib,json,shutil
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path('/data/lsr/dataflow');OUT=ROOT/'evidence/capacity/emilia_zh_acquisition';TMP=Path('/data/lsr/tmp/emilia_acquisition');DATA=ROOT/'datasets/emilia/zh'
def freeze(p,value):
 b=(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()
 if p.exists():
  if p.read_bytes()!=b:raise RuntimeError('Existing frozen plan differs')
 else:p.write_bytes(b)
def main():
 source=json.loads((TMP/'source.json').read_text());rows=json.loads((TMP/'zh_tree.json').read_text())
 assert len(rows)==len({r['path'] for r in rows})==920
 for r in rows:
  assert r['path'].startswith('Emilia/ZH/') and r['path'].endswith('.tar')
  assert r['size']==r['lfs']['size'] and len(r['lfs']['oid'])==64
 seed='emilia-zh-1300h-v1'
 rows.sort(key=lambda r:hashlib.sha256((seed+':'+r['path']).encode()).hexdigest())
 plan=dict(version='emilia-acquisition-1',repo='amphion/Emilia-Dataset',revision=source['sha'],
  subset='Emilia/ZH',language='zh',target_hours=1300,target_seconds=1300*3600,
  selection='SHA256(seed:shard_path) ordering; original member ordering inside shards; no transcript/quality-based selection',seed=seed,
  duration_policy='Full decode PCM frames/sample_rate; channels not multiplied; accept whole last clip when cumulative unique duration reaches target',
  deduplication='Global sample_id and SHA256(decoded PCM16 little-endian + sample_rate + channels); near duplicates/resampled equivalents not claimed',
  audio_decode='libsndfile via soundfile, int16 blocks; metadata duration retained separately',
  capacity_kind='Downloaded candidates only; no manual text acceptance, ASR, alignment or quality filtering',
  licensing='Original Emilia: CC BY-NC 4.0 per dataset card terms (not the Emilia-YODAS CC BY license)',
  archive_policy='Keep checksum-verified source tar archives plus extracted selected audio. Last archive may contain unselected extra audio; not counted toward selected hours.',
  endpoint='https://hf-mirror.com',data_dir=str(DATA),source_shards=rows)
 OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
 freeze(OUT/'plan.json',plan)
 for name in ['README.md','zh_tree.json']:
  dest=OUT/('source_'+name)
  if dest.exists():assert dest.read_bytes()==(TMP/name).read_bytes()
  else:shutil.copyfile(TMP/name,dest)
 # Probe bytes are a valid prefix of the first pinned shard; reuse them for resume.
 probe=TMP/'first_shard_head.tar.part';dest=DATA/'archives'/Path(rows[0]['path']).name
 dest.parent.mkdir(exist_ok=True);part=dest.with_suffix('.tar.part')
 if probe.exists() and not part.exists() and not dest.exists():shutil.copyfile(probe,part)
 print(json.dumps(dict(source_shards=len(rows),first=rows[0]['path'],target_hours=1300,revision=source['sha']),ensure_ascii=False))
if __name__=='__main__':main()
