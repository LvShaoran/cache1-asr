"""Fixed 10-example local cascade evaluation; verified SED/ASR reuse, no paid API."""
import os,sys,json,fcntl,shutil
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path('/data/lsr/dataflow');OLD=ROOT/'evidence/translation/covost2_dev_pilot';OUT=ROOT/'evidence/translation/qwen25_local_pilot/covost_text_evaluation'
sys.path.insert(0,'/data/lsr/local_services')
from runtime_env import environment
os.environ.update(environment())
sys.path.insert(0,str(ROOT/'DataFlow'));sys.path.append('/data/lsr/tmp/translation_test_deps')
from dataflow.statics.pipelines.api_pipelines.speech_translation_benchmark_pipeline import SpeechTranslationBenchmarkPipeline
from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechProcessingPipeline
from dataflow.utils.speech.stage_support import save
from dataflow.utils.speech.benchmark import digest,file_hash
from dataflow.serving.local_translation_serving import LocalTranslationServing
from dataflow.operators.translation import TranslationQualityEvaluator

def read(p):return json.loads(Path(p).read_text())

class ReusedSpeech(SpeechProcessingPipeline):
    """Replay only the explicit, preflight-verified completed SED speech artifact."""
    def __init__(self,language,inp,out,snapshot):
        self.language=language;self.inp=Path(inp);self.out=Path(out);self.snapshot=snapshot
        self.sed={'status':'verified_cached_SED'}
    def forward(self):
        old=OLD/'evaluation/speech'/self.language
        for name,sha in self.snapshot.items():
            if file_hash(old/name)!=sha:raise ValueError('Speech artifact changed: '+name)
        manifest=read(old/'manifest.json')
        supplied=[json.loads(s) for s in self.inp.read_text().splitlines()]
        assert len(supplied)==len(manifest['records'])
        for actual,frozen in zip(supplied,manifest['records']):
            assert all(frozen.get(k)==v for k,v in actual.items())
            assert file_hash(actual['audio_path'])==frozen['source_sha256']
            name='recordings/'+digest([actual['dataset'],actual['recording_id']])+'.json'
            result=read(old/name)
            assert result['source_record']==frozen
            assert result['annotations']['sed']['status']=='valid'
            assert manifest['config']['sed'] and manifest['config']['sed_routing']
            assert all('asr_alignment' in seg for seg in result['segments'])
            save(self.out/name,result)
        summary=read(old/'summary.json');save(self.out/'summary.json',summary)
        save(self.out/'reuse_provenance.json',dict(source=str(old),verified_sha256=self.snapshot,sed_reused=True,new_speech_inference=False))
        return summary

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        inputs=OLD/'input.jsonl';plan=read(OLD/'sample_manifest.json');assert file_hash(inputs)==plan['input_sha256']
        assert plan['records']==10 and not plan['test_used']
        model=Path('/data/lsr/models/Qwen2.5-1.5B-Instruct');mm=read(model/'local_manifest.json')
        for f in mm['files']:assert file_hash(model/f['path'])==f['sha256']
        snapshot={}
        for lang in ['en','zh']:
            source=OLD/'evaluation/speech'/lang
            assert read(source/'status.json')['stage']=='complete'
            paths=[source/'manifest.json',source/'summary.json',*sorted((source/'recordings').glob('*.json'))]
            snapshot[lang]={str(p.relative_to(source)):file_hash(p) for p in paths}
        serving=LocalTranslationServing(model,'/data/lsr/miniconda3/envs/qwen3-asr/bin/python',4,OUT/'worker.log')
        protocol=dict(source_input_sha256=file_hash(inputs),model_manifest=mm,speech_snapshot=snapshot,
            serving_sha256=file_hash(Path(sys.modules[LocalTranslationServing.__module__].__file__)),runner_sha256=file_hash(__file__),
            decoding=serving.configs,gpu=4,paid_calls=0,reference_diagnostic=True,translation_response_format="text")
        pp=OUT/'protocol.json'
        if pp.exists():assert read(pp)==protocol
        else:save(pp,protocol)
        def factory(lang,path,out):return ReusedSpeech(lang,path,out,snapshot[lang])
        save(OUT/'status.json',dict(stage='running',records=10))
        try:
            p=SpeechTranslationBenchmarkPipeline(factory,serving,inputs,OUT/'pipeline',digest(snapshot),digest(protocol),True,translation_response_format="text")
            summary=p.run()
        finally:
            serving.cleanup()
            save(OUT/'requests.json',serving.audit);save(OUT/'resources.json',serving.resources)
        results=[json.loads(line) for line in (OUT/'pipeline/translations.jsonl').read_text().splitlines()]
        allowed={(r['direction'],s) for r in results for s in [r['asr_transcript'],r['asr_reference']]}
        for call in serving.audit:
            payload=json.loads(call['request']['user']);assert set(payload)=={'source'}
            direction='en-zh' if 'into Chinese' in call['request']['system'] else 'zh-en'
            assert (direction,payload['source']) in allowed
        routes={'end_to_end':[],'reference_transcript_diagnostic':[]}
        for r in results:
            for name,source,t in [('end_to_end',r['asr_transcript'],r),('reference_transcript_diagnostic',r['asr_reference'],r['reference_transcript_diagnostic'])]:
                routes[name].append(dict(sample_id=r['sample_id'],dataset=r['dataset'],split=r['split'],direction=r['direction'],source=source,references=r['translation_references'],translation=t['translation'],translation_details=t['translation_details']))
        for name,rows in routes.items():assert TranslationQualityEvaluator().evaluate(rows,allow_empty_source=True)['groups']==summary[name]['groups']
        save(OUT/'verification.json',dict(status='passed',samples=10,source_audio_and_speech_hashes_checked=True,
            sed_reused=True,actual_asr_main_input=True,corpus_scores_recomputed=True,paid_calls=0,human_semantic_review=False))
        stage='complete' if summary['invalid_translation_count']==0 else 'completed_with_failures'
        save(OUT/'status.json',dict(stage=stage,records=10,requests=len(serving.audit),paid_calls=0,updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))
        print(json.dumps(dict(status=stage,end_to_end=summary['end_to_end']['groups'],diagnostic=summary['reference_transcript_diagnostic']['groups'],resources=serving.resources),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
