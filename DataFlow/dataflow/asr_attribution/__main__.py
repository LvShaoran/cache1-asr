"""Bounded JSONL runner: python -m dataflow.asr_attribution --help."""
import argparse
import json
import os
from . import AttributionConfig,AttributionEngine,Sample
from .judges import TextJudge,AudioJudge,OpenAICompatibleAudioClient,OpenAICompatibleTextClient


def main():
    p=argparse.ArgumentParser(description='Annotate existing ASR pairs; no ASR/SED reruns or model deployment.')
    p.add_argument('--input',required=True,help='JSONL: sample_id,audio_path,reference,hypothesis, optional metadata/context/alignments/processing_provenance')
    p.add_argument('--output-dir',required=True)
    p.add_argument('--language',choices=['zh','en'],default='zh')
    p.add_argument('--audio-endpoint');p.add_argument('--audio-model');p.add_argument('--audio-revision')
    p.add_argument('--audio-supports-input',action='store_true',help='Confirm configured model supports actual input_audio')
    p.add_argument('--text-endpoint');p.add_argument('--text-model');p.add_argument('--text-revision')
    p.add_argument('--key-env',default='ATTRIBUTION_API_KEY')
    p.add_argument('--consistency-check',choices=['all','sample','off'],default='off',
                   help='Optional full-audio audit; disabled by default')
    p.add_argument('--audit-sample-rate',type=float,default=.1)
    p.add_argument('--max-audio-seconds',type=float,default=120)
    p.add_argument('--checkpoint-every',type=int,default=20)
    args=p.parse_args()
    for kind in ('audio','text'):
        values=[getattr(args,kind+'_'+field) for field in ('endpoint','model','revision')]
        if any(values) and not all(values):p.error(kind+' endpoint, model and revision must be supplied together')
    if args.checkpoint_every<1:p.error('checkpoint-every must be positive')
    audio_judge=text_judge=None
    if args.audio_endpoint:
        if not args.audio_supports_input:p.error("Audio endpoint requires explicit --audio-supports-input capability confirmation")
        client=OpenAICompatibleAudioClient(args.audio_endpoint,args.audio_model,args.audio_revision,api_key=os.environ.get(args.key_env),supports_audio_input=True)
        audio_judge=AudioJudge(client,args.audio_revision)
    if args.text_endpoint:
        serving=OpenAICompatibleTextClient(args.text_endpoint,args.text_model,args.text_revision,
                                           api_key=os.environ.get(args.key_env))
        text_judge=TextJudge(serving,args.text_revision,dict(endpoint=args.text_endpoint,model=args.text_model,temperature=0,max_tokens=2048))
    engine=AttributionEngine(args.output_dir,text_judge=text_judge,audio_judge=audio_judge,
        config=AttributionConfig(language=args.language,consistency_check=args.consistency_check,
            audit_sample_rate=args.audit_sample_rate,max_audio_seconds=args.max_audio_seconds))
    seen=set();count=0
    try:
        with open(args.input,encoding='utf-8') as source:
            for line in source:
                if not line.strip():continue
                sample=Sample(**json.loads(line))
                if sample.sample_id in seen:raise ValueError('Duplicate sample_id in input JSONL')
                seen.add(sample.sample_id)
                result=engine.evaluate_sample(sample);count+=1
                print(json.dumps(result,ensure_ascii=False),flush=True)
                if count%args.checkpoint_every==0:engine.export(review=False)
    finally:
        print(str(engine.export()),flush=True)


if __name__=='__main__':main()
