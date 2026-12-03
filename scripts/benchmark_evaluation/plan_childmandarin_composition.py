"""Reproducible post-hoc composition with all ChildMandarin development clips."""
import collections
import hashlib
import json
from pathlib import Path

from plan_meeting_composition import ROOT, OUT, counts, total


def main():
    hashes = {}
    def load(path):
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())

    old = load(OUT / 'analysis.json')
    child = load(ROOT / 'evidence/capacity/childmandarin_sed_validation/summary.json')
    verified = load(ROOT / 'evidence/capacity/childmandarin_sed_validation/verification.json')
    assert child['stage'] == 'complete' and child['completed'] == 2712
    assert verified['status'] == 'passed' and verified['full_references_preserved']
    # Revalidate every existing candidate source; never recompute old inference.
    for name, digest in old['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    singles = old['fixed_single_tests']
    child_item = dict(dataset='childmandarin', language='zh', samples=2712,
                      counts=counts(child['metrics']))
    fixed = singles + [child_item]
    candidates = old['candidates']
    lookup = {(c['dataset'], c['session_id']): c for c in candidates}
    a = load(ROOT / 'evidence/capacity/official_benchmarks/aishell1_test/sed_evaluation/protocol.json')
    l = load(ROOT / 'evidence/capacity/official_benchmarks/librispeech_test/summary.json')
    single_seconds = a['audio_seconds'] + sum(x['coverage']['input_seconds'] for x in l['splits'].values())
    child_seconds = child['coverage']['input_seconds']

    def summarize(selected):
        assert len({tuple(c['identity']) for c in selected}) == len(selected)
        merged = total(fixed + selected)
        assert 25 * merged['cer']['errors'] < merged['cer']['reference_units']
        groups = collections.defaultdict(list)
        for c in selected:
            groups[c['dataset']].append(c)
        meeting_seconds = sum(c['timeline_seconds'] for c in selected)
        refs = merged['cer']['reference_units']
        seconds = single_seconds + child_seconds + meeting_seconds
        ratios = {}
        for key, items, duration in [('single_tests', singles, single_seconds),
                                     ('childmandarin', [child_item], child_seconds),
                                     ('meetings', selected, meeting_seconds)]:
            n = total(items)['cer']['reference_units']
            ratios[key] = dict(reference_characters=n, character_fraction=n/refs,
                               hours=duration/3600, duration_fraction=duration/seconds)
        return dict(meetings=len(selected), counts=merged, ratios=ratios,
                    total_hours=seconds/3600,
                    by_language={lang: total([x for x in fixed+selected if x['language']==lang]) for lang in ['zh','en']},
                    by_dataset={k: dict(meetings=len(v), tracks=sum(len(x['tracks']) for x in v),
                        hours=sum(x['timeline_seconds'] for x in v)/3600, counts=total(v)) for k,v in sorted(groups.items())},
                    selected=selected)

    def optimize(numerator, denominator):
        cost = lambda x: denominator*x['counts']['cer']['errors']-numerator*x['counts']['cer']['reference_units']
        rank = lambda c: (cost(c), c['counts']['cer']['rate'], c['dataset'], c['session_id'])
        choices = {}
        for c in candidates:
            key = tuple(c['identity'])
            if key not in choices or rank(c) < rank(choices[key]):
                choices[key] = c
        ordered = sorted(choices.values(), key=rank)
        budget = -sum(cost(x) for x in fixed)
        selected = []; spent = 0
        for c in ordered:
            if spent + cost(c) < budget:
                selected.append(c); spent += cost(c)
        n = len(selected)
        assert sum(cost(c) for c in ordered[:n]) < budget
        assert n == len(ordered) or sum(cost(c) for c in ordered[:n+1]) >= budget
        result = summarize(selected)
        assert denominator*result['counts']['cer']['errors'] < numerator*result['counts']['cer']['reference_units']
        result['optimality_check'] = dict(status='passed', threshold=f'{numerator}/{denominator}',
            fixed_budget=budget, cheapest_n_cost=sum(cost(c) for c in ordered[:n]),
            cheapest_n_plus_one_cost=sum(cost(c) for c in ordered[:n+1]))
        return result

    old45 = [lookup[(x['dataset'],x['session_id'])] for x in old['scenarios']['max_sessions_under_3_8']['selected']]
    scenarios = dict(keep_previous_45=summarize(old45), max_under_4=optimize(1,25), max_under_3_8=optimize(19,500))
    result = dict(description='Post-hoc development composition; not independent test or final selection.',
        scope='Keep all 12735 official single test clips and all 2712 local train-derived ChildMandarin clips, including SED skips and original references. Whole meetings only; AliMeeting views mutually exclusive.',
        fixed=fixed, fixed_counts=total(fixed), source_sha256=hashes, scenarios=scenarios,
        verification='All previous source hashes checked. Integer strict thresholds and minimum-cost n+1 proof checked. Meeting identities unique. Maximizes count, not hours; no dataset minimums imposed.')
    (OUT/'with_childmandarin.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    labels = dict(keep_previous_45='保留原45场',max_under_4='最多场次，＜4%',max_under_3_8='最多场次，＜3.8%')
    lines = ['# 加入全部ChildMandarin后的配比候选', '',
             '三个完整单人test共12,735条＋ChildMandarin本地train开发短句2,712条全部保留。儿童不是整场对话。SED跳过照常计分，原参考不改。', '',
             '| 方案 | 会议场次 | CER | WER | 中文CER | 英文CER | 总小时 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for key,s in scenarios.items():
        lines.append(f"| {labels[key]} | {s['meetings']} | {s['counts']['cer']['rate']:.4%} | {s['counts']['wer']['rate']:.4%} | {s['by_language']['zh']['cer']['rate']:.4%} | {s['by_language']['en']['cer']['rate']:.4%} | {s['total_hours']:.4f} |")
    lines += ['', '整体CER=错误字符总数/参考字符总数，不是各数据集CER简单平均。会议时长按会话时间线计一次，AMI仍只评官方目标范围。来源为看过成绩后的开发组合，不能作为独立测试或中文/会议分别低于4%的证明。']
    for key,s in scenarios.items():
        lines += ['', '## '+labels[key], '', '| 来源 | 场次 | 音轨 | 小时 |', '|---|---:|---:|---:|']
        for name,g in s['by_dataset'].items():
            lines.append(f"| {name} | {g['meetings']} | {g['tracks']} | {g['hours']:.4f} |")
        lines += ['', '| 部分 | 参考字符 | 字符占比 | 小时 | 时长占比 |', '|---|---:|---:|---:|---:|']
        for name,g in s['ratios'].items():
            lines.append(f"| {name} | {g['reference_characters']} | {g['character_fraction']:.2%} | {g['hours']:.4f} | {g['duration_fraction']:.2%} |")
        lines += ['', '| 数据集 | 完整会话ID | 该场CER |', '|---|---|---:|']
        for c in s['selected']:
            lines.append(f"| {c['dataset']} | {c['session_id']} | {c['counts']['cer']['rate']:.4%} |")
    (OUT/'with_childmandarin.md').write_text('\n'.join(lines)+'\n')
    for key,s in scenarios.items():
        print(key, json.dumps({k:v for k,v in s.items() if k!='selected'},ensure_ascii=False))


if __name__ == '__main__':
    main()
