"""Export existing ASR results only. No model calls, downloads, or raw-data edits."""
from pathlib import Path
import collections
import datetime
import hashlib
import html
import json
import math
import os
import random
import statistics
from urllib.parse import quote

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'data_registry/ASR_REVIEW.html'
AUDIT = ROOT / 'evidence/capacity/current/asr_review_sampling.json'
SEED = 20261102
NAMES = dict(aishell1='AISHELL-1', librispeech='LibriSpeech', magicdata_ramc='MagicData-RAMC',
    childmandarin='ChildMandarin', seniortalk='SeniorTalk', aishell4='AISHELL-4', alimeeting='AliMeeting',
    globe='GLOBE V3', ami='AMI', icsi='ICSI', japanese_duplex='MagicData Japanese Duplex',
    zeroth='Zeroth-Korean', mls_french='MLS French', summ_re='SUMM-RE')
MISSING_SOURCES = dict(wenetspeech='WenetSpeech', kespeech='KeSpeech', otospeech='otoSpeech',
                       myst='MyST', cv27_ja='Common Voice 27 日语')
LANG = dict(aishell1='zh', librispeech='en', magicdata_ramc='zh', childmandarin='zh', seniortalk='zh',
    aishell4='zh', alimeeting='zh', globe='en', ami='en', icsi='en', japanese_duplex='ja', zeroth='ko',
    mls_french='fr', summ_re='fr')
INPUTS = [(ROOT/'evidence/capacity'/p/'results.jsonl', None) for p in
          ('processing','remaining_processing','meeting_processing','english_meeting_processing')]
INPUTS += [(ROOT/'data_registry'/d/'processing_20261029/results.jsonl', d) for d in ('globe','seniortalk')]
THRESHOLD_EVIDENCE = {
    'aishell1':'scripts/candidate_processing/run.py', 'librispeech':'scripts/candidate_processing/run.py',
    'globe':'data_registry/globe/processing_20261029/run_processing.py',
    'seniortalk':'data_registry/seniortalk/processing_20261029/protocol.json',
    **{x:'scripts/candidate_processing/run_remaining.py' for x in
       ('magicdata_ramc','childmandarin','aishell4','japanese_duplex','zeroth','mls_french')},
    **{x:'scripts/candidate_processing/run_meetings.py' for x in ('alimeeting','summ_re')},
    **{x:'scripts/candidate_processing/run_english_meetings.py' for x in ('ami','icsi')},
}

def finite(v):
    return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)

def mapped(v):
    if not v:return None
    if v.startswith('/data/user/lsr/'):
        return str(ROOT / v[len('/data/user/lsr/'):])
    p=Path(v)
    return str(p if p.is_absolute() else ROOT/p)

def relative(v):
    return quote(os.path.relpath(v, OUT.parent), safe='/') if v else ''

def atomic(path, value):
    temp=path.with_name('.'+path.name+'.tmp')
    temp.write_text(value);temp.replace(path)

def iter_jsonl(path, errors, provenance):
    digest=hashlib.sha256();count=0
    with path.open('rb') as f:
        for number,line in enumerate(f,1):
            digest.update(line)
            if not line.strip():continue
            count+=1
            try:
                yield number,json.loads(line)
            except (ValueError,UnicodeDecodeError) as exc:
                errors.append(dict(path=str(path),line=number,error_type=type(exc).__name__))
    provenance.append(dict(path=str(path),sha256=digest.hexdigest(),nonblank_lines=count))

def slim(d, ds, locator, old_review=None):
    language=d.get('language') or LANG[ds]
    metric='cer' if language in ('zh','ja','ko') else 'wer'
    if ds=='seniortalk':
        source_field='source_cer';score=d.get(source_field)
        reference=d.get('source_reference');scored_reference=reference
        scores={k:d.get(k) for k in ('source_character_errors','source_reference_characters')}
        numerator=scores['source_character_errors'];denominator=scores['source_reference_characters']
        extra_scores={'cer':score}
    elif ds=='globe':
        source_field=metric;score=d.get(metric);reference=d.get('reference');scored_reference=reference
        numerator=d.get('word_errors');denominator=d.get('reference_words');extra_scores={m:d.get(m) for m in ('wer','cer')}
    else:
        source_field='source_scores.'+metric;scores=d.get('source_scores') or {};score=scores.get(metric)
        reference=d.get('reference_original');scored_reference=d.get('reference_lexical',reference)
        unit='character' if metric=='cer' else 'word'
        numerator=scores.get(unit+'_errors');denominator=scores.get('reference_'+unit+'s')
        extra_scores={m:scores.get(m) for m in ('wer','cer')}
    processing_errors=d.get('processing_errors') or []
    asr_failed=(d.get('asr_status') in ('error','failed','failure') or
                any(str(x).lower().startswith('asr:') for x in processing_errors))
    asr_not_run=str(d.get('asr_status','')).startswith('not_applicable')
    transcript=d.get('transcript')
    issue=None
    if asr_failed:issue='ASR失败'
    elif asr_not_run or d.get('reference_applicability')=='event_only' or d.get('sample_type')=='event_only':issue='不适用：纯事件/删节'
    elif d.get('sample_type')=='marked' and score is None:issue='不适用：带标记参考未计分'
    elif d.get('reference_applicability')=='placeholder_only':issue='不适用：占位符参考'
    elif denominator==0:issue='参考计分单位为零'
    elif score is None:issue='分数缺失'
    elif not finite(score) or score<0:issue='分数无效'
    elif transcript is None:issue='识别文本缺失'
    if not issue and finite(numerator) and finite(denominator) and denominator>0:
        if not math.isclose(score,numerator/denominator,rel_tol=1e-8,abs_tol=1e-10):issue='分数单位/计数不一致'
    duration=d.get('duration_seconds')
    if not finite(duration) or duration<0:duration=(d.get('audio_metadata') or {}).get('duration_seconds')
    if not finite(duration) or duration<0:duration=None
    audio_fields=['normalized_audio_path','audio_path']
    paths=[(k,mapped(d.get(k))) for k in audio_fields if d.get(k)]
    chosen=next(((k,p) for k,p in paths if Path(p).is_file()), paths[0] if paths else (None,None))
    audio_exists=bool(chosen[1] and Path(chosen[1]).is_file())
    session=d.get('session_id') or d.get('chapter_id') or ''
    speaker=d.get('speaker_id') or d.get('client_id') or ''
    if ds in ('aishell4','japanese_duplex') and speaker:diversity_speaker=f'{session}:{speaker}'
    else:diversity_speaker=str(speaker)
    provenance=d.get('transcript_provenance') or d.get('reference_provenance') or '来源提供（人工/自动方式未在该评测记录明确）'
    if ds=='summ_re':provenance='自动：来源 train 的 Whisper 转写/对齐，法语文本未人工核验'
    old=dict(d.get('manual_review') or {})
    human=d.get('reviewed_text')
    human_score=(d.get('reviewed_scores') or {}).get(metric)
    if ds=='seniortalk':
        if d.get('reference_correction_applied'):human=d.get('reviewed_reference');human_score=d.get('reviewed_cer')
        if old_review:
            old=old_review.get('manual_review') or old
            human=old_review.get('manual_reference',human)
            human_score=old_review.get('manual_reference_cer',human_score)
    review_status={k:d[k] for k in ('transcript_review_status','audio_review_status','manual_review_status') if k in d}
    prior=bool(old or human is not None or d.get('audio_review_status')=='accepted' or d.get('transcript_review_status') in ('user_corrected','accepted'))
    if ds=='seniortalk' and old_review:review_status['imported_review']=True
    return dict(dataset=ds,source_name=NAMES[ds],sample_id=str(d['sample_id']),language=language,metric=metric,
        key=ds+'::'+str(d['sample_id'])+'::'+language+'::'+metric,
        score=score if finite(score) else None,score_field=source_field,score_unit='ratio',scores=extra_scores,
        numerator=numerator,denominator=denominator,reference=reference,scored_reference=scored_reference,
        reference_source=provenance,transcript=transcript,human_reference=human,human_score=human_score,
        existing_review=old,existing_review_status=review_status,previously_reviewed=prior,
        speaker=str(speaker),diversity_speaker=diversity_speaker,session=str(session),
        view=d.get('view') or '',stratum=d.get('stratum') or '',duration_seconds=duration,
        audio_path=chosen[1],audio_field=chosen[0],audio=relative(chosen[1]) if audio_exists else '',audio_exists=audio_exists,
        result_path=locator['path'],result_line=locator['line'],detail=relative(locator['path']),
        flags=d.get('review_reasons') or [],asr_status=d.get('asr_status'),processing_errors=processing_errors,
        score_issue=issue,reference_applicability=d.get('reference_applicability',d.get('sample_type','lexical')),
        start_seconds=d.get('start_seconds',d.get('source_start_seconds')),collection_role=d.get('collection_role',d.get('pool')))

def sample_diverse(rows, key, limit=20):
    """Seeded random tie-breaking with balanced views, sessions, then speakers."""
    rng=random.Random(f'{SEED}|{key}')
    pool=sorted(rows,key=lambda r:r['key']);rng.shuffle(pool)
    selected=[];views=collections.Counter();sessions=collections.Counter();speakers=collections.Counter()
    while pool and len(selected)<limit:
        def rank(r):
            view=r['view'] or r['stratum'] or 'all'
            return (views[view], sessions[r['session']] if r['session'] else 0,
                    speakers[r['diversity_speaker']] if r['diversity_speaker'] else 0)
        pos=min(range(len(pool)),key=lambda i:rank(pool[i]))
        r=pool.pop(pos);selected.append(r)
        views[r['view'] or r['stratum'] or 'all']+=1
        if r['session']:sessions[r['session']]+=1
        if r['diversity_speaker']:speakers[r['diversity_speaker']]+=1
    return selected

def build():
    errors=[];inputs=[];allrows=[];excluded=collections.Counter();counts=collections.Counter();units=collections.Counter()
    overlay={}
    senior=ROOT/'data_registry/seniortalk/processing_20261029/reviewed_results.jsonl'
    for _,r in iter_jsonl(senior,errors,inputs):overlay[r['sample_id']]=r
    seen=set()
    for path,fixed_ds in INPUTS:
        for line,d in iter_jsonl(path,errors,inputs):
            ds=fixed_ds or d.get('dataset')
            if ds not in NAMES:
                errors.append(dict(path=str(path),line=line,error_type='UnknownDataset'));continue
            counts[ds]+=1
            role=str(d.get('collection_role',d.get('pool','')))
            if 'holdout' in role or 'sealed' in role:excluded[ds]+=1;continue
            row=slim(d,ds,dict(path=str(path),line=line),overlay.get(d['sample_id']) if ds=='seniortalk' else None)
            if row['key'] in seen:raise ValueError('duplicate sample key: '+row['key'])
            seen.add(row['key']);allrows.append(row)
            if row['score_issue']=='分数单位/计数不一致':units[ds]+=1
        print('Read',path.relative_to(ROOT),flush=True)
    groups=collections.defaultdict(list)
    for row in allrows:groups[(row['dataset'],row['language'],row['metric'])].append(row)
    selected=[];missing=[];summaries=[]
    for (ds,language,metric),rows in sorted(groups.items()):
        valid=[r for r in rows if not r['score_issue']]
        unavailable=[r for r in rows if r['score_issue']]
        # Existing pipelines expose one high-error threshold, not a full three-bin scheme.
        # Preserve it; fill in the missing lower boundary by a within-source quantile.
        low_scores=[r['score'] for r in valid if r['score']<=.2]
        low=statistics.median(low_scores) if low_scores else None
        bins={'low':[],'medium':[],'high':[]}
        for r in valid:
            band='high' if r['score']>.2 else 'low' if r['score']<=low else 'medium'
            r['band']=band;bins[band].append(r)
        chosen=[]
        for band,pool in bins.items():chosen+=sample_diverse(pool,f'{ds}|{language}|{metric}|{band}')
        for r in unavailable:r['band']='missing'
        selected+=chosen;missing+=unavailable
        def timing(rs):return dict(known_seconds=sum(r['duration_seconds'] or 0 for r in rs),unknown_count=sum(r['duration_seconds'] is None for r in rs))
        summaries.append(dict(dataset=ds,name=NAMES[ds],language=language,metric=metric,source_rows=counts[ds],
          eligible_rows=len(rows),excluded_holdout=excluded[ds],scored_rows=len(valid),
          available_by_band={k:len(v) for k,v in bins.items()},selected_by_band=dict(collections.Counter(r['band'] for r in chosen)),
          selected_count=len(chosen),selected_timing=timing(chosen),missing_count=len(unavailable),missing_timing=timing(unavailable),
          missing_reasons=dict(collections.Counter(r['score_issue'] for r in unavailable)),
          selected_speakers=len({r['diversity_speaker'] for r in chosen if r['diversity_speaker']}),
          selected_sessions=len({r['session'] for r in chosen if r['session']}),
          selected_prior_reviews=sum(r['previously_reviewed'] for r in chosen),
          audio_missing_selected=sum(not r['audio_exists'] for r in chosen),audio_missing_unscored=sum(not r['audio_exists'] for r in unavailable),
          low_boundary=low,high_boundary=.2,threshold_evidence=THRESHOLD_EVIDENCE[ds],
          rule='low: score <= median(score <= 0.20); medium: median < score <= 0.20; high: score > 0.20. Ties kept together; empty groups remain empty.',
          score_unit='ratio (0.20 = 20%)',score_field=rows[0]['score_field']))
    ordered=selected+sorted(missing,key=lambda r:(r['dataset'],r['score_issue'],r['sample_id']))
    data=dict(schema_version=1,seed=SEED,generated_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
       storage_key='dataflow_asr_review_v1',summaries=summaries,rows=ordered,
       missing_sources=MISSING_SOURCES,parse_errors=errors,inputs=inputs,excluded_holdout=dict(excluded),
       score_unit_mismatches=dict(units),input_row_count=sum(counts.values()),
       selection_method='Fixed-seed random ordering, greedily balanced view/stratum, session, speaker; <=20 per source/language/primary metric/band. Not simple random sampling; not an unbiased error estimate.',
       metric_policy='Existing protocol primary metric: zh/ja/ko CER; en/fr WER. Secondary computed metrics are displayed only, never pooled with the primary metric.',
       reference_policy='Sampling uses existing source/lexical scores, never substitutes a manual reference without its matching score. Manual corrections and prior decisions shown separately.',
       time_policy='Sum of selected clip listening durations, not deduplicated corpus hours. Missing-score queue timing is separate.',
       no_asr_rerun=True,no_original_modified=True,
       template_sources=['data_registry/magicdata_ramc/pilot_20261030/review.html','data_registry/seniortalk/processing_20261029/review.html'])
    assert all(sum(s['selected_by_band'].values())<=60 for s in summaries)
    assert all(v<=20 for s in summaries for v in s['selected_by_band'].values())
    assert len({r['key'] for r in ordered})==len(ordered)
    data['selection_sha256']=hashlib.sha256('\n'.join(r['key']+'|'+r['band'] for r in ordered).encode()).hexdigest()
    atomic(AUDIT,json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c').replace('\u2028','\\u2028').replace('\u2029','\\u2029')
    atomic(OUT,TEMPLATE.replace('__DATA__',payload))
    print(json.dumps({'html':str(OUT),'selected':len(selected),'unscored':len(missing),'sources':len(summaries),
                      'parse_errors':len(errors),'input_rows':data['input_row_count'],'selection_sha256':data['selection_sha256']},ensure_ascii=False))

TEMPLATE = r'''<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>语音质量与 ASR 人工听音复核</title><style>
body{max-width:1100px;margin:24px auto;padding:0 16px;font:16px/1.6 sans-serif;color:#222}article{border:1px solid #ddd;padding:16px;margin:16px 0}audio{width:100%}.meta{color:#555}textarea{width:96%;min-height:48px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #ddd;padding:6px;text-align:left}.warn{color:#8a4b00}.error{color:#b00020}button,select,input{font:inherit;margin:4px;padding:5px}h2{font-size:18px;overflow-wrap:anywhere}.text{white-space:pre-wrap;overflow-wrap:anywhere}.toolbar{background:#fafafa;border:1px solid #ddd;padding:10px}details{margin:12px 0}small{color:#555}#saved{font-weight:bold}summary{cursor:pointer}.success{color:#176329}
</style></head><body><h1>语音质量与 ASR 人工听音复核</h1>
<p>仅使用已有评测。高错误率表示需要检查，不自动判为坏数据；已有人工结论继续有效，无需重做整批复核。音频使用与旧页面相同的 HTML 播放器和相对路径，播放既有规范化片段。</p>
<details><summary>分组、抽样与分数说明</summary><p>按来源、语言和既有主指标分别分组：中/日/韩 CER，英/法 WER。保留原有高错误率界线：高组 &gt;20%；其余 ≤20% 的分数按该层中位数分为低组（≤中位数）和中组（&gt;中位数且≤20%）。同分不拆散，空组不补样；逐来源边界见下表。副指标只供查看，不与主指标混排。</p><p>固定随机种子 20261102，每组最多 20 条；随机顺序中尽量平衡视图/配额、会话和说话人。此为覆盖抽样，不能用于估计总体质量。缺分/失败/不适用计分记录全量单列，不当成 0%。原值是比率，页面转为百分数；分数可超过 100%。分组以来源计分参考为准，人工修订和对应人工分数另列。</p><p>听音时长为所选片段播放时长之和，可能有重叠/近远场，不是去重语料容量。封存集不进入本页。</p></details>
<details open><summary>各来源抽样数量与听音时长</summary><div id="summary"></div></details>
<details><summary>没有现成 ASR 评测的来源与读取范围</summary><div id="coverage"></div></details>
<div class="toolbar"><button id="export">导出全部复核记录 JSON</button><label>恢复备份 <input id="import" type="file" accept="application/json,.json"></label><p id="saved" role="status"></p><p>建议、修正文本和备注输入即保存到本浏览器 localStorage，刷新或同一浏览器同一地址重新打开后恢复。换浏览器、移动页面或清理浏览器数据时请用导出/导入备份；不会自动写回服务器原始文件。</p>
<label>来源 <select id="source"></select></label><label>组别 <select id="band"><option value="sampled">低/中/高抽样</option value="low">低</option><option value="medium">中</option><option value="high">高</option><option value="missing">缺分/失败/不适用（全量）</option><option value="all">全部</option></select></label>
<label>复核状态 <select id="reviewFilter"><option value="all">全部</option><option value="pending">本页未填写</option><option value="done">本页已填写</option><option value="prior">已有历史复核</option></select></label><input id="search" placeholder="搜索 ID、说话人、会话、文本或异常原因"><p id="rule"></p><button id="prev">上一页</button><button id="next">下一页</button><span id="count"></span></div>
<div id="cards"></div>
<script id="review-data" type="application/json">__DATA__</script>
<script>
'use strict';
const DATA=JSON.parse(document.getElementById('review-data').textContent);
const rows=DATA.rows,byKey=new Map(rows.map(r=>[r.key,r])),review=Object.create(null),storeKey=DATA.storage_key;
const $=id=>document.getElementById(id),esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=x=>typeof x==='number'&&Number.isFinite(x)?(x*100).toFixed(2)+'%':'未计分';
const mins=t=>(t.known_seconds/60).toFixed(2)+' 分钟'+(t.unknown_count?'；'+t.unknown_count+' 条时长缺失':'');
const bandNames={low:'低',medium:'中',high:'高',missing:'缺分/失败/不适用'};
let page=0;const pageSize=20;let storageOK=true,loadFailure=false;
function notify(text,error=false){$('saved').textContent=text;$('saved').className=error?'error':'success';}
function validRecord(v){return v&&typeof v==='object'&&byKey.has(v.key)&&['pending','accept','needs_correction','audio_issue','uncertain'].includes(v.decision)&&['suggestion','corrected_text','notes'].every(k=>typeof v[k]==='string')&&typeof v.updated_at==='string';}
function snapshot(){return {schema_version:1,run:'asr_quality_review',seed:DATA.seed,selection_sha256:DATA.selection_sha256,exported_at:new Date().toISOString(),reviews:Object.values(review)};}
function save(){
 if(loadFailure){notify('原有浏览器记录无法解析；未覆盖原缓存。请先导出当前填写并保留浏览器原记录。',true);return;}
 try{localStorage.setItem(storeKey,JSON.stringify(snapshot()));storageOK=true;notify('已在此浏览器保存 '+Object.keys(review).length+' 条；建议导出备份。');}
 catch(e){storageOK=false;notify('浏览器保存不可用或空间不足；当前填写仍在页面内，请立即导出 JSON。',true);}
}
function restore(){
 try{const raw=localStorage.getItem(storeKey);if(!raw){notify('尚无本页记录；填写后自动保存。');return;}
  const saved=JSON.parse(raw);if(saved.run!=='asr_quality_review'||saved.schema_version!==1||!Array.isArray(saved.reviews)||!saved.reviews.every(validRecord))throw new Error('Invalid saved records');
  for(const v of saved.reviews)review[v.key]=v;notify('已恢复 '+saved.reviews.length+' 条浏览器记录。');
 }catch(e){loadFailure=true;notify('浏览器记录读取失败，原缓存未覆盖；请保留备份。当前新填写可导出。',true);}
}
function collectArticle(a){const r=byKey.get(a.dataset.key);review[r.key]={key:r.key,dataset:r.dataset,sample_id:r.sample_id,language:r.language,metric:r.metric,band:r.band,source_score_ratio:r.score,source_reference:r.reference,
 decision:a.querySelector('.decision').value,suggestion:a.querySelector('.suggestion').value,corrected_text:a.querySelector('.corrected').value,notes:a.querySelector('.notes').value,updated_at:new Date().toISOString()};save();}
function render(){
 const source=$('source').value,band=$('band').value,rf=$('reviewFilter').value,q=$('search').value.trim().toLowerCase();
 const selected=rows.filter(r=>(source==='all'||r.dataset===source)&&(band==='all'||(band==='sampled'&&r.band!=='missing')||r.band===band)&&
  (rf==='all'||(rf==='pending'&&!review[r.key])||(rf==='done'&&!!review[r.key])||(rf==='prior'&&r.previously_reviewed))&&
  [r.sample_id,r.speaker,r.session,r.reference,r.transcript,r.score_issue,...r.flags].join(' ').toLowerCase().includes(q));
 const pages=Math.max(1,Math.ceil(selected.length/pageSize));page=Math.max(0,Math.min(page,pages-1));$('count').textContent=`${selected.length} 条，第 ${page+1}/${pages} 页`;
 $('prev').disabled=page===0;$('next').disabled=page===pages-1;
 const ss=DATA.summaries.filter(s=>source==='all'||s.dataset===source);
 $('rule').textContent=source==='all'?'各来源、语言和主指标独立分组；请选择来源查看具体边界。':ss.map(s=>`${s.language} / ${s.metric.toUpperCase()}：低 ≤ ${pct(s.low_boundary)}；中 > ${pct(s.low_boundary)} 且 ≤20%；高 >20%。抽样 ${s.selected_count} 条，另列未计分 ${s.missing_count} 条。`).join(' ');
 document.querySelectorAll('#cards audio').forEach(a=>a.pause());
 $('cards').innerHTML=selected.slice(page*pageSize,(page+1)*pageSize).map(r=>{
  const m=review[r.key]||{};
  return `<article data-key="${esc(r.key)}"><h2>${esc(r.source_name)} · ${esc(r.sample_id)}</h2><p class="meta">语言 ${esc(r.language)} · ${esc(r.metric.toUpperCase())} ${pct(r.score)} · ${bandNames[r.band]}组 · ${r.duration_seconds===null?'时长缺失':r.duration_seconds.toFixed(3)+' 秒'}<br>说话人 ${esc(r.speaker||'未提供')} · 会话 ${esc(r.session||'未提供')} · 视图/配额 ${esc(r.view||r.stratum||'—')}</p>
  ${r.audio_exists?`<audio controls preload="none" src="${esc(r.audio)}"></audio><p class="audio-error error" hidden></p>`:'<p class="error">音频路径缺失或文件未迁入，无法播放；记录保留。</p>'}
  <p class="text"><b>来源参考：</b>${esc(r.reference??'（缺失）')}</p><p class="meta">参考来源：${esc(r.reference_source)}</p>
  ${r.scored_reference!==r.reference?`<p class="text"><b>实际计分参考（派生词汇文本）：</b>${esc(r.scored_reference??'（不适用）')}</p>`:''}
  <p class="text"><b>识别文本：</b>${esc(r.transcript===null?'（未取得识别文本）':r.transcript===''?'（空转写）':r.transcript)}</p>
  <p>主指标 ${r.metric.toUpperCase()}：${pct(r.score)}${r.band==='missing'?'（不纳入错误率分组）':''}；原值 ${r.score===null?'缺失':esc(r.score)}（比率）<br>原字段 ${esc(r.score_field)}；错误数/参考单位数 ${esc(r.numerator??'未提供')}/${esc(r.denominator??'未提供')}<br>现有副指标：${Object.entries(r.scores).filter(([k])=>k!==r.metric).map(([k,v])=>k.toUpperCase()+' '+pct(v)).join('；')||'无'}</p>
  ${r.human_reference!==null?`<p class="text"><b>已有人工参考（不替换本次来源分组）：</b>${esc(r.human_reference)}</p><p>对应已有人工参考分数：${pct(r.human_score)}</p>`:''}
  ${r.previously_reviewed?`<details><summary>已有人工复核记录（保留，无需重复填写）</summary><pre class="text">${esc(JSON.stringify({review:r.existing_review,status:r.existing_review_status},null,2))}</pre></details>`:''}
  <p class="warn">${esc(r.score_issue||'')} ${esc(r.flags.join('；')||'无机器提示')}</p>
  <details><summary>结果与音频位置</summary><p class="text">${esc(r.result_path)}，第 ${r.result_line} 行<br>${esc(r.audio_path||'音频缺失')}<br>播放字段：${esc(r.audio_field)}；既有切片起点：${esc(r.start_seconds??'未提供')} 秒</p><a href="${esc(r.detail)}">原评测结果</a></details>
  <label>复核结论：<select class="decision">${[['pending','未复核'],['accept','音频和参考可用'],['needs_correction','参考需修正'],['audio_issue','音频有问题'],['uncertain','需进一步确认']].map(([v,t])=>`<option value="${v}"${(m.decision||'pending')===v?' selected':''}>${t}</option>`).join('')}</select></label>
  <p>复核建议：</p><textarea class="suggestion" aria-label="复核建议">${esc(m.suggestion||'')}</textarea><p>修正文本：</p><textarea class="corrected" aria-label="修正文本">${esc(m.corrected_text||'')}</textarea><p>备注：</p><textarea class="notes" aria-label="备注">${esc(m.notes||'')}</textarea></article>`;
 }).join('')||'<p>当前筛选下没有记录。</p>';
 for(const a of document.querySelectorAll('#cards article')){
  a.addEventListener('input',()=>collectArticle(a));a.addEventListener('change',()=>collectArticle(a));
  const audio=a.querySelector('audio');if(audio)audio.addEventListener('error',()=>{const e=a.querySelector('.audio-error');e.hidden=false;e.textContent='音频加载失败。请确认页面与 datasets 目录保持相对位置；若在远程机器，请通过能访问项目根目录的浏览器服务打开。';});
 }
}
function exportReview(){const payload=snapshot(),url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='asr_manual_review.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
async function importReview(file){
 if(!file)return;
 try{const payload=JSON.parse(await file.text());
  if(payload.run!=='asr_quality_review'||payload.schema_version!==1||!Array.isArray(payload.reviews))throw new Error('不是本页导出的备份格式');
  const good=payload.reviews.filter(validRecord),bad=payload.reviews.length-good.length;
  if(bad)throw new Error(`${bad} 条记录无法匹配本页或字段不完整，未导入`);
  const conflicts=good.filter(v=>review[v.key]&&JSON.stringify(review[v.key])!==JSON.stringify(v));
  if(conflicts.length&&!window.confirm(`有 ${conflicts.length} 条与本地记录不同。是否用备份覆盖这些记录？`))return;
  for(const v of good)review[v.key]=v;save();render();
 }catch(e){notify('导入失败：'+e.message+'；当前记录未清空。',true);}
 $('import').value='';
}
function init(){
 $('source').innerHTML='<option value="all">全部来源</option>'+DATA.summaries.map(s=>`<option value="${esc(s.dataset)}">${esc(s.name)} · ${s.metric.toUpperCase()}</option>`).join('');
 $('summary').innerHTML='<table><thead><tr><th>来源 / 主指标</th><th>低 / 中 / 高</th><th>抽样听音时长</th><th>单列未计分</th><th>低中界线</th><th>说话人 / 会话覆盖</th></tr></thead><tbody>'+DATA.summaries.map(s=>`<tr><td>${esc(s.name)} / ${s.metric.toUpperCase()}</td><td>${['low','medium','high'].map(k=>s.selected_by_band[k]||0).join(' / ')}</td><td>${mins(s.selected_timing)}</td><td>${s.missing_count} 条；${mins(s.missing_timing)}</td><td>${pct(s.low_boundary)}</td><td>${s.selected_speakers} / ${s.selected_sessions||'未提供'}</td></tr>`).join('')+'</tbody></table><p>低中界线是 ≤20% 有效分数的中位数，高组统一 &gt;20%。每组最多 20 条；缺分/失败/不适用队列全量列出，按需查看，不要求整批重做。</p>';
 $('coverage').innerHTML='<p>未发现本轮可用批量 ASR 结果：'+Object.values(DATA.missing_sources).map(esc).join('、')+'。未为这些来源运行模型。</p><p>排除已标记 holdout/sealed 的记录：'+esc(JSON.stringify(DATA.excluded_holdout))+'；解析问题 '+DATA.parse_errors.length+' 条。</p><p>来源结果：<br>'+DATA.inputs.map(x=>esc(x.path)+'（'+x.nonblank_lines+' 行）').join('<br>')+'</p>';
 restore();render();
 for(const id of ['source','band','reviewFilter','search'])$(id).addEventListener('input',()=>{page=0;render();});
 $('prev').onclick=()=>{page--;render();};$('next').onclick=()=>{page++;render();};$('export').onclick=exportReview;
 $('import').addEventListener('change',e=>importReview(e.target.files[0]));
 window.addEventListener('beforeunload',e=>{if((!storageOK||loadFailure)&&Object.keys(review).length){e.preventDefault();e.returnValue='';}});
}
init();
</script></body></html>'''

if __name__=='__main__':build()
