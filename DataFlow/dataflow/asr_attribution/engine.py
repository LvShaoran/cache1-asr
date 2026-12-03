"""Single-sample annotation engine, independent of DataFlowStorage."""
from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path

from .schema import AttributionConfig, Sample, SCHEMA_VERSION, LABELS, provenance
from .normalization import normalize, metrics
from .differences import extract
from .features import extract_features
from .audio_spans import inspect_audio,validate_alignment,locate,clip
from .judges.interfaces import identity,backend_identity,validate_backend,text_only
from .validation import validate_audio,validate_text,validate_consistency,validate_case
from .routing import plan,validate_provider
from .decisions import decide,rules
from .persistence import RunStore,digest,fingerprint,atomic_json


class AttributionEngine:
    def __init__(self,output_dir,text_judge=None,audio_judge=None,aligner=None,evidence_provider=None,config=None):
        self.config=config or AttributionConfig()
        if not isinstance(self.config,AttributionConfig):raise TypeError('config must be AttributionConfig')
        self.text_judge=text_judge;self.audio_judge=audio_judge;self.aligner=aligner;self.evidence_provider=evidence_provider
        self.services={name:identity(service) for name,service in [('text',text_judge),('audio',audio_judge),('aligner',aligner),('external',evidence_provider)]}
        for service,methods in [(text_judge,['classify']),(audio_judge,['compare_candidates']),
                                (aligner,['align']),(evidence_provider,['collect'])]:
            if service is not None and any(not callable(getattr(service,m,None)) for m in methods):
                raise TypeError('Service does not implement its declared interface')
        self.services['text']=backend_identity(text_judge,'text')
        self.services['audio']=backend_identity(audio_judge,'audio')
        root=Path(__file__).parent
        code={str(p.relative_to(root)):p.read_text() for p in sorted(root.rglob('*')) if p.suffix in ('.py','.json')}
        versions={}
        for name in ('rapidfuzz','jieba','pypinyin','soundfile'):
            try:versions[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:versions[name]='not_installed'
        protocol=dict(schema_version=SCHEMA_VERSION,config=self.config.to_dict(),services=self.services,
                      implementation_hash=digest(code),dependencies=versions,decision_rules=rules(),
                      source_policy='Preserve released references and hypotheses. No SED/ASR reruns. Inputs are upstream evaluation units.',
                      confidence_policy='Development threshold on uncalibrated model self-ratings; no calibrated accuracy claim')
        from dataflow.utils.speech import error_rates
        import hashlib
        protocol['shared_normalization_sha256']=hashlib.sha256(Path(error_rates.__file__).read_bytes()).hexdigest()
        self.store=RunStore(output_dir,protocol)
        self.versions=versions
        self._tokenizer=None
        self.tokenizer_name='jieba-HMM-false' if self.config.word_tokenizer=='jieba' or (self.config.word_tokenizer=='auto' and self.config.language=='zh') else 'whitespace'
        # Export the exact labels used by this run, not an independently maintained copy.
        atomic_json(self.store.folder/'label_definitions.json',dict(version=SCHEMA_VERSION,labels=LABELS))
        from .validation import case_json_schema
        atomic_json(self.store.folder/'difference.schema.json',case_json_schema())

    def word_tokens(self,text):
        if self.tokenizer_name=='whitespace':return text.split()
        if self._tokenizer is None:
            import jieba
            self._tokenizer=jieba.Tokenizer()
            folder=self.store.cache/'tokenizer';folder.mkdir(exist_ok=True)
            self._tokenizer.tmp_dir=str(folder)
            self._tokenizer.cache_file='jieba.cache'
        return [x for x in self._tokenizer.cut(text,HMM=False) if x.strip()]

    def stage(self,name,request,service_name,call,validator):
        if service_name in ('text','audio'):
            validate_backend(self.text_judge if service_name=='text' else self.audio_judge,service_name)
        files=['schema.py','validation.py','persistence.py']
        if service_name in ('text','audio'):
            files+=['judges/interfaces.py','judges/'+service_name+'.py','resources/prompts.json']
            if service_name=='text':files+=['judges/audio.py']
        elif service_name=='aligner':files+=['judges/alignment.py','audio_spans.py']
        elif service_name=='external':files+=['routing.py']
        return self.store.stage(name,request,self.services[service_name],fingerprint(*files),call,validator,self.config.max_attempts)

    def evaluate_sample(self,sample):
        if not isinstance(sample,Sample):raise TypeError('Sample required')
        if not isinstance(sample.sample_id,str) or not sample.sample_id.strip():raise ValueError('Nonempty sample_id required')
        # File lock covers sample processing; cache and exports cannot race another writer.
        with self.store.lock():return self._evaluate(sample)

    def _evaluate(self,sample):
        raw=asdict(sample);input_error=None;audio=None
        try:
            if any(not isinstance(v,str) for v in (sample.audio_path,sample.reference,sample.hypothesis)):
                raise ValueError('audio_path and texts must be strings; empty text is valid, missing text is not')
            if max(len(sample.reference),len(sample.hypothesis))>self.config.max_text_chars:raise ValueError('Text limit exceeded')
            if any(not isinstance(v,dict) for v in (sample.metadata,sample.context,sample.alignments,sample.processing_provenance)):
                raise ValueError('Metadata, context, alignments and provenance must be objects')
            # Invalid JSON-like metadata fails before model calls.
            digest(raw)
            audio=inspect_audio(sample.audio_path,self.config.max_audio_seconds)
        except (ValueError,TypeError,OSError,RuntimeError) as exc:input_error=type(exc).__name__
        input_hash=digest(dict(sample=raw,audio=audio,input_error=input_error))
        self.store.check_sample(sample.sample_id,input_hash)
        record=dict(schema_version=SCHEMA_VERSION,sample_id=sample.sample_id,
                    audio_id=(audio or {}).get('sha256'),audio_path=sample.audio_path,
                    raw_input=dict(reference=sample.reference,hypothesis=sample.hypothesis),
                    sample_metadata=sample.metadata,context=sample.context,
                    processing_provenance=sample.processing_provenance,
                    asr_system=sample.metadata.get('asr_system') if isinstance(sample.metadata,dict) else None,
                    processing_status='INPUT_FAILED' if input_error else 'COMPLETE',
                    audio=audio,input_error=input_error,run_id=self.store.run_id)
        bundle=dict(sample=record,differences=[],audio_checks=[],normalization_log=[],evidence_records=[],review_queue=[])
        if input_error:
            bundle['review_queue'].append(dict(sample_id=sample.sample_id,reason_codes=['INPUT_FAILED'],error_type=input_error))
            return self._commit(sample,input_hash,bundle)
        r=normalize(sample.reference,self.config);h=normalize(sample.hypothesis,self.config)
        record['normalization']=dict(reference=r,hypothesis=h)
        record['raw_metrics']=metrics(sample.reference,sample.hypothesis,self.word_tokens,self.tokenizer_name,
                                      language=self.config.language)
        record['normalized_metrics']=metrics(r['text'],h['text'],self.word_tokens,self.tokenizer_name,
                                             normalize_numbers=self.config.normalize_numbers,language=self.config.language)
        for side,result in [('reference',r),('hypothesis',h)]:
            for log in result['rules']:bundle['normalization_log'].append(dict(sample_id=sample.sample_id,side=side,**log))
        if sample.reference!=sample.hypothesis and r['text']==h['text']:
            record['text_comparison']='NONE_AFTER_NORMALIZATION'
        else:record['text_comparison']='IDENTICAL' if sample.reference==sample.hypothesis else 'DIFFERENT'
        spans=extract(sample.reference,sample.hypothesis,r,h,self.config)
        alignments={};alignment_warnings=[]
        if spans:
            for side,text in [('reference',sample.reference),('hypothesis',sample.hypothesis)]:
                if side in sample.alignments:
                    try:alignments[side]=validate_alignment(sample.alignments[side],text,audio['duration_sec'])
                    except (ValueError,TypeError,KeyError):alignment_warnings.append(side+': invalid supplied alignment; full-sample fallback')
                elif self.aligner is not None and text:
                    request=dict(audio=audio,text=text,language=self.config.language)
                    evidence=self.stage('alignment',request,'aligner',lambda text=text:self.aligner.align(audio,text,self.config.language),
                                        lambda value,text=text:validate_alignment(value,text,audio['duration_sec']))
                    bundle['evidence_records'].append(evidence)
                    if evidence['status']=='SUCCESS':alignments[side]=evidence['result']
                    else:alignment_warnings.append(side+': alignment failed; full-sample fallback')
        record['alignment_warnings']=alignment_warnings
        for index,span in enumerate(spans):
            span.update(locate(span,alignments,audio['duration_sec'],self.config.audio_padding_sec))
            case=self._new_case(sample,span,f'{sample.sample_id}_diff_{index:04d}','TEXT_DIFFERENCE')
            self._annotate(sample,audio,case,bundle)
            bundle['differences'].append(case)
        self._audit(sample,audio,bundle)
        statuses=[e['status'] for e in bundle['evidence_records']]
        if 'FAILED' in statuses:record['processing_status']='PARTIAL'
        # Completion describes the configured workflow, independently of whether
        # its evidence can resolve the transcription. Disabled/unselected audits
        # and unconfigured optional audio judges do not make execution partial.
        if any(x['selected'] and x['status'] in ('FAILED','NOT_EVALUATED') for x in bundle['audio_checks']):
            record['processing_status']='PARTIAL'
        for check in bundle['audio_checks']:
            if check['status'] in ('FAILED','NOT_EVALUATED') and check['selected']:
                bundle['review_queue'].append(dict(sample_id=sample.sample_id,case_id=check['check_id'],reason_codes=['AUDIO_CHECK_'+check['status']]))
        for case in bundle['differences']+[a['finding'] for a in bundle['audio_checks'] if a.get('finding')]:
            validate_case(case)
            if case['evaluation']['human_review_required']:
                bundle['review_queue'].append(dict(sample_id=sample.sample_id,case_id=case['case_id'],
                    trigger=case['trigger'],reason_codes=case['evaluation']['review_reason_codes']))
        return self._commit(sample,input_hash,bundle)

    def _commit(self,sample,input_hash,bundle):
        path=self.store.save_sample(sample.sample_id,input_hash,bundle)
        return dict(sample_id=sample.sample_id,status=bundle['sample']['processing_status'],
                    difference_count=len(bundle['differences']),review_count=len(bundle['review_queue']),
                    run_id=self.store.run_id,result_path=str(path))

    def _new_case(self,sample,span,case_id,trigger):
        features=extract_features(span,self.config.language)
        case=dict(schema_version=SCHEMA_VERSION,sample_id=sample.sample_id,case_id=case_id,trigger=trigger,span=span,
            difference_relation=dict(edit_operation=span.get('edit_operation'),
                                     pronunciation_relation=features['pronunciation_relation'],semantic_relation='UNKNOWN',format_relation='NONE'),
            content_attributes=features['content_attributes'],features=features,
            risk=dict(risk_types=['NONE_IDENTIFIED'],severity='UNKNOWN'),
            evidence=dict(required_evidence_types=['TEXT_PAIR','LOCAL_AUDIO'],
                evidence_availability={'TEXT_PAIR':'AVAILABLE','LOCAL_AUDIO':'NOT_REQUESTED'},audio_support='NOT_EVALUATED',
                context_support='NOT_EVALUATED',external_support='NOT_AVAILABLE',overall_evidence_status='UNRESOLVED'),
            provenance={},module_failures=[],accepted_audio_evidence=False,
            external_evidence_obtainable=sample.metadata.get('external_evidence_obtainable',False) is True)
        if trigger=='TEXT_DIFFERENCE':case['difference_id']=case_id
        else:
            case['difference_relation']['pronunciation_relation']='UNKNOWN'
        for field in ('edit_operation',):
            case['provenance']['difference_relation.'+field]=provenance('ALIGNMENT_ALGORITHM','rapidfuzz-'+self.versions['rapidfuzz'])
        case['provenance']['difference_relation.pronunciation_relation']=provenance('PINYIN_RULE','conservative-g2p-v1/'+self.versions['pypinyin'])
        for field in case['content_attributes']:
            case['provenance']['content_attributes.'+field]=provenance('REGEX_RULE','descriptive-features-v1')
        return case

    def _context(self,sample,case):
        return dict(full_reference=sample.reference,full_hypothesis=sample.hypothesis,
                    sample_context=sample.context,metadata=sample.metadata,
                    span=case['span'],scope='local_scope' if case['trigger']=='TEXT_DIFFERENCE' else 'full_scope',
                    policy=self.config.transcription_policy)

    def _annotate(self,sample,audio,case,bundle,initial_audio=None):
        e=case['evidence'];context=self._context(sample,case)
        if self.text_judge is not None:
            request=text_only(dict(case=case['span'],features=case['features'],context=context,policy={'transcription':self.config.transcription_policy}))
            ev=self.stage('text',request,'text',lambda:self.text_judge.classify(**request),validate_text)
            bundle['evidence_records'].append(ev)
            if ev['status']=='SUCCESS':
                result=ev['result'];case['difference_relation']['semantic_relation']=result['semantic_relation']
                for field in case['content_attributes']:case['content_attributes'][field]=result[field]
                case['risk']={k:result[k] for k in ('risk_types','severity')}
                # Names may have special readings; dictionary agreement alone is insufficient.
                if result['entity_type'] not in ('NONE','UNKNOWN'):
                    case['difference_relation']['pronunciation_relation']='UNKNOWN'
                    case['features']['phonetics']['uncertainty_reason']='Named entity pronunciation needs verification'
                e['context_support']=result['context_support'];e['required_evidence_types']=result['required_evidence_types']
                fields=['difference_relation.semantic_relation','evidence.context_support']+['content_attributes.'+k for k in case['content_attributes']]+['risk.risk_types','risk.severity']
                for field in fields:case['provenance'][field]=provenance('TEXT_LLM',self.services['text']['revision'],[ev['evidence_id']],result['confidence'])
            else:case['module_failures'].append('TEXT_CLASSIFICATION_FAILED')
        e['required_evidence_types']=plan(case)
        for kind in e['required_evidence_types']:
            if kind not in e['evidence_availability']:e['evidence_availability'][kind]='NOT_REQUESTED'
        for kind,key in [('LOCAL_TEXT_CONTEXT','previous_text'),('LONG_TEXT_CONTEXT','long_context')]:
            if kind in e['required_evidence_types']:
                present=bool(sample.context.get(key)) or (kind=='LOCAL_TEXT_CONTEXT' and bool(case['span'].get('left_context') or case['span'].get('right_context')))
                e['evidence_availability'][kind]='AVAILABLE' if present else 'MISSING'
        provider=None
        if self.evidence_provider is not None:
            request=dict(sample=sample.to_dict(),case=case,required_evidence_types=e['required_evidence_types'])
            ev=self.stage('external',request,'external',lambda:self.evidence_provider.collect(**request),validate_provider)
            bundle['evidence_records'].append(ev)
            if ev['status']=='SUCCESS':
                provider=ev['result'];e['external_support']=provider['external_support']
                if provider['application_fidelity'] in ('PASS','FAIL') and not sample.metadata.get('format_requirement_id'):
                    provider=dict(provider,application_fidelity='UNVERIFIABLE')
                for kind in provider['available_types']:e['evidence_availability'][kind]='AVAILABLE'
                case['provenance']['evidence.external_support']=provenance('PROVIDED_EVIDENCE',self.services['external']['revision'],[ev['evidence_id']]+provider['evidence_ids'])
            else:case['module_failures'].append('EXTERNAL_EVIDENCE_FAILED')
        for kind in ('EXTERNAL_ENTITY_KNOWLEDGE','DOMAIN_KNOWLEDGE'):
            if kind in e['required_evidence_types'] and e['evidence_availability'][kind]=='NOT_REQUESTED':e['evidence_availability'][kind]='MISSING'
        ev=initial_audio
        if ev is None and self.audio_judge is not None:
            interval=case['span']['audio_time_range_sec'];path,actual=clip(audio,interval,self.store.cache/'audio')
            target=dict(path=path,sha256=audio['sha256'],source_time_range_sec=actual,
                        duration_sec=actual[1]-actual[0],sample_rate=audio['sample_rate'])
            context['attachment_time_origin_sec']=actual[0]
            request=dict(audio=target,reference=case['span']['reference_span'],hypothesis=case['span']['hypothesis_span'],context=context)
            ev=self.stage('audio_compare',request,'audio',lambda:self.audio_judge.compare_candidates(**request),validate_audio)
            bundle['evidence_records'].append(ev)
        if ev is not None:
            e['evidence_availability']['LOCAL_AUDIO']='AVAILABLE' if ev['status']=='SUCCESS' else 'FAILED'
            case['provenance']['evidence.audio_support']=provenance(self.services['audio']['backend_type'],self.services['audio'].get('revision','not_configured'),[ev['evidence_id']],ev['result']['confidence'] if ev['status']=='SUCCESS' else None)
        decide(case,ev,self.config,provider)
        for field in case['evaluation']:
            case['provenance']['evaluation.'+field]=provenance('DECISION_RULE',rules()['version'],[ev['evidence_id']] if ev else [])

    def _audit(self,sample,audio,bundle):
        mode=self.config.consistency_check
        selected=mode=='all' or (mode=='sample' and int(digest([self.config.audit_seed,sample.sample_id])[:16],16)/16**16 < self.config.audit_sample_rate)
        audit=dict(sample_id=sample.sample_id,check_id=sample.sample_id+'_audio_check',
                   scope='complete input audio and hypothesis; includes text-agreement regions',
                   audio_time_range_sec=[0.0,audio['duration_sec']],status='NOT_EVALUATED',
                   selection_mode=mode,selected=selected,finding=None)
        bundle['audio_checks'].append(audit)
        if not selected:audit['reason']='NOT_SELECTED' if mode=='sample' else 'DISABLED';return
        if self.audio_judge is None:audit['reason']='AUDIO_JUDGE_NOT_CONFIGURED';return
        if not callable(getattr(self.audio_judge,'check_consistency',None)):
            audit['reason']='AUDIO_AUDITOR_NOT_CONFIGURED';return
        context=dict(metadata=sample.metadata,policy=self.config.transcription_policy,provided_context=sample.context)
        request=dict(audio=audio,transcript=sample.hypothesis,context=context)
        ev=self.stage('audio_consistency',request,'audio',lambda:self.audio_judge.check_consistency(**request),
                      lambda v:validate_consistency(v,audio['duration_sec']))
        bundle['evidence_records'].append(ev);audit['evidence_id']=ev['evidence_id']
        if ev['status']!='SUCCESS':audit['status']='FAILED';return
        result=ev['result'];audit['observation']=result
        score=result['confidence']
        audit['status']=result['status'] if score is not None and score>=self.config.audio_confidence_threshold else 'UNCERTAIN'
        if audit['status']=='UNCERTAIN':
            bundle['review_queue'].append(dict(sample_id=sample.sample_id,case_id=audit['check_id'],reason_codes=['CONSISTENCY_UNCERTAIN']))
        if audit['status']!='MISMATCH_FOUND':return
        # Whole-sample evidence case, no fake edit operation. Local issues remain in observation.
        span=dict(reference_span=sample.reference,hypothesis_span=sample.hypothesis,
                  reference_char_range=[0,len(sample.reference)],hypothesis_char_range=[0,len(sample.hypothesis)],
                  audio_time_range_sec=[0.0,audio['duration_sec']],timestamp_source='FULL_SAMPLE_CHECK',edit_operation=None)
        case=self._new_case(sample,span,audit['check_id']+'_finding','AUDIO_CONSISTENCY_CHECK')
        case['consistency_hypothesis_mismatch']=True
        initial=None
        if sample.reference==sample.hypothesis:
            initial=dict(evidence_id=ev['evidence_id'],status='SUCCESS',result=dict(audio_support='NEITHER_COMPATIBLE',
                         confidence=score,reason='Same literal text in both candidates; consistency check found mismatch: '+result['reason']))
        self._annotate(sample,audio,case,bundle,initial_audio=initial)
        audit['finding']=case
        audit['counting_policy']='Diagnostic whole-sample finding; do not add to character edit counts or duplicate overlapping text differences'

    def export(self,review=True):
        folder=self.store.export()
        if review:
            from .review import export_review
            export_review(folder)
        return folder
