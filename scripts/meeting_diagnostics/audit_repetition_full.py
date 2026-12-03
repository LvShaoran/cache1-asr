"""Independent RapidFuzz edit counts for the frozen full-strategy comparison."""
import collections
import json
from rapidfuzz.distance import Levenshtein
from repetition_full import OUT,NAMES,r


def main():
    status=json.loads((OUT/'status.json').read_text());assert status['stage']=='complete'
    summary=json.loads((OUT/'summary.json').read_text())
    counts={group:{name:{m:collections.Counter() for m in ['cer','wer']} for name in NAMES}
            for group in ['all_11','other_10','first_meeting','baseline_flagged_blocks','baseline_unflagged_blocks']}
    blocks=0
    for line in (OUT/'comparison.jsonl').read_text().splitlines():
        b=json.loads(line);blocks+=1
        reference=r.norm(b['reference'],True)
        ref_tokens={'cer':r.character_tokens(reference),'wer':list(r.TOKENIZER.cut(''.join(reference.split()),HMM=False))}
        for name in NAMES:
            hypothesis=r.norm(b['hypotheses'][name],True)
            hyp_tokens={'cer':r.character_tokens(hypothesis),'wer':list(r.TOKENIZER.cut(''.join(hypothesis.split()),HMM=False))}
            for metric in ['cer','wer']:
                ref,hyp=ref_tokens[metric],hyp_tokens[metric]
                ops=collections.Counter(op.tag for op in Levenshtein.editops(ref,hyp))
                errors=sum(ops.values());assert errors==b['scores'][name][metric]['errors']
                assert len(ref)==b['scores'][name][metric]['reference_units']
                for group in ['all_11','first_meeting' if b['recording_id']==r.RID else 'other_10','baseline_flagged_blocks' if b['baseline_flagged'] else 'baseline_unflagged_blocks']:
                    counts[group][name][metric].update(errors=errors,reference_units=len(ref),substitutions=ops['replace'],deletions=ops['delete'],insertions=ops['insert'])
    for group,names in counts.items():
        for name,metrics in names.items():
            for metric,value in metrics.items():
                for field in ['errors','reference_units']:assert value[field]==summary['aggregates'][group][name][metric][field]
    assert blocks==383
    result={'updated_at':r.now(),'independent_distance_implementation':'rapidfuzz.distance.Levenshtein.editops',
            'blocks_verified':blocks,'all_three_strategies_verified':True,'reference_normalization':'Same frozen scoring rules; independently counted edit operations and reference tokens.',
            'all_corpus_and_subgroup_totals_match':True,'counts':counts,
            'operation_note':'S/D/I are one minimal alignment; other equally minimal edit alignments may assign operations differently. Total edit distance is independently verified.'}
    r.save(OUT/'independent_scoring_audit.json',result)
    print(json.dumps({'all_11':counts['all_11'],'other_10':counts['other_10']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
