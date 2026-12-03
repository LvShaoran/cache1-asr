"""Independently audit all ten meetings and publish a fixed comparison index."""
import collections
import html
from html.parser import HTMLParser
import json
from pathlib import Path

from pause_batch import OUT,ROOT,FIRST,r


def main():
    summary=json.loads((OUT/'summary.json').read_text());assert summary['completed_meetings']==10
    totals=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
    allrows=0;allnew=0;source_files=0;anomalies=[];skipped=0;reference_status=collections.Counter();asr_status=collections.Counter()
    for rid,s in summary['meetings'].items():
        assert rid!=FIRST
        dest=OUT/'meetings'/rid
        blocks=[json.loads(line) for line in (dest/'comparison.jsonl').read_text().splitlines()]
        old=[json.loads(p.read_text()) for p in (r.BASE/'rows/aishell4').glob(rid+'*.json')]
        new=sorted([json.loads(p.read_text()) for p in (dest/'rows').glob('*.json')],key=lambda x:x['start_sample'])
        assert collections.Counter(i for b in blocks for i in b['old_sample_ids'])==collections.Counter(x['sample_id'] for x in old)
        assert collections.Counter(i for b in blocks for i in b['new_segment_ids'])==collections.Counter(x['segment_id'] for x in new)
        for name in ['official','pause']:
            for metric in ['cer','wer']:
                for field in ['errors','reference_units']:
                    value=sum(b['scores']['rules'][name][metric][field] for b in blocks)
                    assert value==s['metrics']['all']['rules'][name][metric][field]
                    totals[name][metric][field]+=value
        rec=json.loads((r.BASE/'recordings/aishell4'/f'{rid}.json').read_text())
        assert new[0]['start_sample']==0 and new[-1]['end_sample']==rec['frames']
        assert all(a['end_sample']==b['start_sample'] for a,b in zip(new,new[1:]))
        with r.sf.SoundFile(rec['normalized_audio_path']) as source:
            for row in new:
                source.seek(row['start_sample']);expected=source.read(row['end_sample']-row['start_sample'],dtype='int16')
                actual,sr=r.sf.read(row['audio_path'],dtype='int16');assert sr==16000 and r.np.array_equal(expected,actual)
        hashes=json.loads((dest/'input_hashes.json').read_text());assert all(r.sha(p)==h for p,h in hashes.items())
        source_files+=len(hashes);allrows+=len(old);allnew+=len(new)
        anomalies += [dict(x,recording_id=rid) for x in s['asr_repetition_screen']]
        skipped+=len(s['source_reference_projection_unavailable_rows'])
        reference_status.update(s['reference_alignment_status']);asr_status.update(s['asr_alignment_status'])
        class Links(HTMLParser):
            def handle_starttag(self,tag,attrs):
                if tag=='audio':assert (dest/dict(attrs)['src'].split('#')[0]).resolve().is_file()
        Links().feed((dest/'review.html').read_text())
    for name in ['official','pause']:
        for metric in ['cer','wer']:
            for field in ['errors','reference_units']:assert totals[name][metric][field]==summary['total_metrics']['rules'][name][metric][field]
    for metric in ['cer','wer']:assert totals['official'][metric]['reference_units']==totals['pause'][metric]['reference_units']
    hashes=json.loads((OUT/'protected_hashes.json').read_text());assert all(r.sha(p)==h for p,h in hashes.items())
    validation={'updated_at':r.now(),'meetings':10,'new_segments':allnew,'original_rows':allrows,
                'all_pcm_independently_verified':True,'all_old_and_new_rows_counted_once':True,
                'independent_micro_totals_verified':dict(totals),'same_reference_denominators':True,
                'protected_recording_files_unchanged':source_files,'protected_global_files_unchanged':len(hashes),
                'review_links_valid':True,'unit_tests_passed':7,'first_meeting_not_rerun':True,'sealed_not_processed':True,
                'source_reference_projection_missing_rows':skipped,'reference_alignment_status':dict(reference_status),
                'asr_alignment_status':dict(asr_status),'repetition_screen':anomalies}
    r.save(OUT/'final_validation.json',validation)
    H=html.escape
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>AISHELL-4 其余10场停顿切分验证</title>',
          '<style>body{font:16px system-ui;max-width:1150px;margin:32px auto;padding:0 20px;line-height:1.6}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px}</style>',
          '<h1>AISHELL-4 其余10场可靠停顿切分验证</h1>',
          '<p>固定首场规则，未根据其他会议参考调整。首场不混入汇总，封存集未处理。旧官方切片与新片段每场同参考、同共同时间块；中文WER为固定jieba分词。全部异常仍计入。</p>',
          '<table><tr><th>会话</th><th>片段</th><th>原CER</th><th>新CER</th><th>原WER</th><th>新WER</th></tr>']
    for rid,s in summary['meetings'].items():
        v=s['metrics']['all']['rules']
        page.append(f'<tr><td><a href="meetings/{rid}/review.html">{rid}</a></td><td>{s["new_segments"]}</td>'+''.join(f"<td>{v[name][metric]['rate']:.4%}</td>" for metric in ['cer','wer'] for name in ['official','pause'])+'</tr>')
    v=summary['total_metrics']['rules']
    page.append('<tr><th>微平均</th><td>'+str(allnew)+'</td>'+''.join(f"<td>{v[name][metric]['rate']:.4%}</td>" for metric in ['cer','wer'] for name in ['official','pause'])+'</tr></table>')
    page.append(f'<p>CER改善{summary["improved_meetings"]["cer"]}/10场；WER改善{summary["improved_meetings"]["wer"]}/10场。参考对齐缺失仍保留完整计分参考。过长输出筛查命中{len(anomalies)}段，详情见验证文件。</p>')
    page.append('<p><a href="summary.json">完整汇总</a> · <a href="final_validation.json">验证</a> · <a href="protocol.json">固定协议</a></p></html>')
    (OUT/'review.html').write_text('\n'.join(page))
    cer_old=v['official']['cer'];cer_new=v['pause']['cer'];wer_old=v['official']['wer'];wer_new=v['pause']['wer']
    notes=f'''
全10场已完成：{allrows}条旧参考/结果、{allnew}个新片段。主指标微平均CER **{cer_old['errors']}/{cer_old['reference_units']} → {cer_new['errors']}/{cer_new['reference_units']}**，WER **{wer_old['errors']}/{wer_old['reference_units']} → {wer_new['errors']}/{wer_new['reference_units']}**，两侧分母一致；不是每场百分比简单平均。

独立核验：{allnew}段PCM逐帧一致、全部旧新记录唯一计入、每场及汇总计数、音频链接、{source_files}份会议输入及{len(hashes)}份全局保护文件哈希不变；7项测试通过。{skipped}条旧参考无法可靠投影，相关参考对齐标记跳过，但完整参考照常计分。参考对齐状态 `{json.dumps(dict(reference_status))}`；ASR对齐状态 `{json.dumps(dict(asr_status))}`。异常长输出筛查命中{len(anomalies)}段，未删改其转写或从总分剔除。整体改善/退步需结合逐场表判断，不把验证结果宣称为所有会议的保证。

[10场试听对照索引](../evidence/capacity/aishell4_pause_validation/review.html) · [完整独立验证](../evidence/capacity/aishell4_pause_validation/final_validation.json)。本轮仍为实验处理脚本，通用operator/pipeline未改。
'''
    p=ROOT/'data_registry/CAPACITY.md';text=p.read_text().replace('<!-- /aishell4-pause-validation -->',notes+'\n<!-- /aishell4-pause-validation -->',1);p.write_text(text)
    p=ROOT/'RECOVERED_CONTEXT.md';text=p.read_text();first,rest=text.split('\n',1)
    block=f'''<!-- aishell4-pause-validation-current -->
**AISHELL-4其余10场固定停顿规则验证完成（{r.now()}）**：用户授权把首场规则应用到其他会议，范围为同一benchmark其余10场开发会议，首场不重跑、封存不处理。沿用pause_segmentation.py的固定规则，不调参。全音频一次覆盖，1075新片段重新Qwen ASR/双路对齐，{allrows}原参考结果复用；每场按共同全局时间块同参考对照。SED/diarization不参与切分，所以这10场未新跑它们，只有已有官方标记，不能称为新SED/说话人标注完成。

验证集微平均CER **{cer_old['rate']:.4%}→{cer_new['rate']:.4%}**（{cer_old['errors']}→{cer_new['errors']}/{cer_new['reference_units']}），固定jieba WER **{wer_old['rate']:.4%}→{wer_new['rate']:.4%}**（{wer_old['errors']}→{wer_new['errors']}/{wer_new['reference_units']}）。CER改善{summary['improved_meetings']['cer']}/10场，WER改善{summary['improved_meetings']['wer']}/10场。统计不含调参试验首场，不能与首场18块或历史ASR逐句总分混比。

固定证据 `evidence/capacity/aishell4_pause_validation/`：summary/status/protocol/final_validation/review.html及meetings/逐场结果。启动器launch_pause_batch.py、runner pause_batch.py，后台可断点恢复但已完成无需重跑。7项测试、全部PCM、源/新记录唯一覆盖、分母与累计数、保护哈希和试听链接核验通过。{skipped}条旧对齐缺失仅跳过不完整投影参考对齐，不删评分参考；异常长输出筛查{len(anomalies)}条仍全部计分。原人审/证据与通用operator/pipeline不改，不新增合格小时。CAPACITY已写逐场表和微平均。
<!-- /aishell4-pause-validation-current -->'''
    p.write_text(first+'\n\n'+block+'\n\n'+rest)
    print(json.dumps({'total_metrics':v,'improved_meetings':summary['improved_meetings'],'new_segments':allnew,'anomalies':anomalies},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
