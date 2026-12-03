"""Recompute current pilot exports from frozen inputs and cached evidence only."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from run_pilot import OUT, ROOT, sha, now, summarize, save, AttributionConfig, AttributionEngine, Sample


def main():
    previous=json.loads((OUT/'verification.json').read_text())
    old_folder=Path(previous['evaluation_dir'])
    manifest=json.loads((old_folder/'manifest.json').read_text())
    plan=json.loads((OUT/'sample_manifest.json').read_text())
    assert sha(OUT/'input.jsonl')==plan['input_sha256']
    protected={str(p):sha(p) for p in old_folder.rglob('*') if p.is_file()}
    billing={str(p):sha(p) for p in (OUT/'billing').glob('*') if p.is_file()}

    class CachedText:
        backend_type='TEXT_LLM'
        supports_audio_input=False
        cache_identity=manifest['services']['text']
        def classify(self,**request):
            # SystemExit bypasses the engine's retry/error conversion. A cache
            # miss must stop the refresh, never turn into a new inference call.
            raise SystemExit('Missing frozen text evidence; offline refresh stopped')

    with patch('socket.socket.connect',side_effect=AssertionError('Network disabled for offline refresh')):
        engine=AttributionEngine(OUT/'evaluation',text_judge=CachedText(),config=AttributionConfig(**plan['config']))
        if engine.store.folder==old_folder:raise SystemExit('Already current; no refresh required')
        bundles=[]
        for line in (OUT/'input.jsonl').read_text().splitlines():
            sample=Sample(**json.loads(line));result=engine.evaluate_sample(sample)
            bundle=json.loads(Path(result['result_path']).read_text())['bundle'];bundles.append(bundle)
            assert result['status']=='COMPLETE'
            assert all(e['status']=='SUCCESS' and e['cached'] for e in bundle['evidence_records'])
        cached=sum(len(b['evidence_records']) for b in bundles)
        assert cached==4 and len(bundles)==6
        result=summarize(engine,plan,None)
        folder=engine.store.folder
        for name in ('samples','differences.predicted','evidence'):
            rows=[json.loads(line) for line in (folder/(name+'.jsonl')).read_text().splitlines()]
            save(folder/(name+'.pretty.json'),rows)
            assert json.loads((folder/(name+'.pretty.json')).read_text())==rows
        by_id={b['sample']['sample_id']:b for b in bundles}
        control=by_id['kespeech_1000137_a368073f']['sample']
        assert control['raw_metrics']['cer']['errors']==0 and control['raw_metrics']['wer']['errors']==0
        insertion=by_id['kespeech_1000114_c67b976d']
        assert insertion['sample']['raw_metrics']['cer']['errors']==1
        assert insertion['sample']['raw_metrics']['cer']['reference_units']==18
        assert insertion['differences'][0]['span']['hypothesis_span']=='年'
        assert all(sha(p)==h for p,h in protected.items())
        assert all(sha(p)==h for p,h in billing.items())
        verification=dict(checked_at=now(),status='passed',previous_evaluation_dir=str(old_folder),
            evaluation_dir=str(folder),samples=6,cached_text_evidence=cached,new_model_calls=0,new_cost_cny=0,
            all_processing_complete=True,audio_support_remains_not_evaluated=True,
            prior_run_unchanged=True,billing_unchanged=True,
            punctuation_control_raw_cer=control['raw_metrics']['cer']['rate'],
            insertion_raw_cer=insertion['sample']['raw_metrics']['cer']['rate'],
            source_sha256={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'DataFlow/dataflow/asr_attribution').rglob('*.py')})
        save(OUT/'refresh_verification.json',verification)
        print(json.dumps(verification,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
