import copy
import json
from pathlib import Path
import tempfile
import unittest
from rules import predict,ALARM,QUIET,UNKNOWN,METHODS
from run import read,current,SOURCE,identity
from agreement import inventory,normalized,alignment_window
from review import agreement_metrics,independent_targets

def feature():
    return dict(candidate_id='fixture',raw_reference='甲',raw_hypothesis='乙',
        form={'pronunciation_relation':'DIFFERENT_PRONUNCIATION','format_relation':'NOT_ESTABLISHED'},
        q0={'reference_score':1.0,'hypothesis_score':1.1},
        context={'usable_judgment':'INSUFFICIENT','citation_validation':'PASSED','citations':[]},
        mapping={'A':'reference','B':'hypothesis'},text_status='SUCCESS')

class RuleTests(unittest.TestCase):
    def test_fixed_strict_boundary(self):
        f=feature();f['q0']={'reference_score':0.0,'hypothesis_score':0.03}
        self.assertEqual(predict(f,'nll')['audio']['status'],QUIET)
        self.assertEqual(predict(f,'full_with_nll')['audio']['status'],UNKNOWN)
        f['q0']['hypothesis_score']=0.030000001
        self.assertEqual(predict(f,'full_with_nll')['audio']['status'],ALARM)
    def test_nll_changes_prediction_not_final_support(self):
        f=feature()
        self.assertEqual(predict(f,'full_no_nll')['audio']['status'],UNKNOWN)
        p=predict(f,'full_with_nll');self.assertEqual(p['audio']['status'],ALARM)
        self.assertEqual(p['audio_support'],'NOT_ESTABLISHED');self.assertFalse(p['is_final_verdict'])
    def test_homophone_not_audio_proof_and_near_not_exempt(self):
        f=feature();f['form']['pronunciation_relation']='IDENTICAL_PRONUNCIATION'
        p=predict(f,'full_with_nll');self.assertEqual(p['audio']['status'],QUIET);self.assertEqual(p['status'],UNKNOWN)
        f['form']['pronunciation_relation']='NEAR_PRONUNCIATION'
        self.assertEqual(predict(f,'full_with_nll')['audio']['status'],ALARM)
    def test_equivalence_exempts_difference_not_common_errors(self):
        f=feature();f['form']['format_relation']='DETERMINISTIC_EQUIVALENT'
        p=predict(f,'full_with_nll');self.assertEqual(p['status'],QUIET);self.assertTrue(p['common_error_possible'])
    def test_context_visibility_and_target_are_separate(self):
        f=feature();f['form']['pronunciation_relation']='IDENTICAL_PRONUNCIATION'
        e=dict(citation_verified=True,kind='SEMANTIC_CONSTRAINT',supports='A',asr_visible=None)
        f['context'].update(usable_judgment='REFERENCE_ONLY',citations=[e])
        self.assertEqual(predict(f,'full_with_nll')['context']['status'],UNKNOWN)
        e['asr_visible']=True
        p=predict(f,'full_with_nll');self.assertEqual(p['context']['status'],ALARM);self.assertEqual(p['audio']['status'],QUIET)
        e['asr_visible']=False
        self.assertEqual(predict(f,'full_with_nll')['context']['status'],UNKNOWN)
    def test_conflict_and_unlocatable_citation(self):
        f=feature();e=dict(citation_verified=True,kind='SEMANTIC_CONSTRAINT',supports='B',asr_visible=None)
        f['context'].update(usable_judgment='HYPOTHESIS_ONLY',citations=[e])
        self.assertEqual(predict(f,'full_with_nll')['audio']['rule_ids'],['F2'])
        e['citation_verified']=False
        self.assertEqual(predict(f,'full_with_nll')['audio']['rule_ids'],['F3'])
    def test_negative_delta_not_proof_hypothesis_correct(self):
        f=feature();f['q0']={'reference_score':2.487101,'hypothesis_score':2.057281}
        p=predict(f,'full_with_nll');self.assertEqual(p['audio']['status'],QUIET);self.assertTrue(p['common_error_possible'])
    def test_gold_inputs_rejected(self):
        f=feature();f['gold_for_evaluation_only']={'audio_support':'REFERENCE_ONLY'}
        with self.assertRaises(ValueError):predict(f,'full_with_nll')
    def test_cached_prediction_reproducibility(self):
        out=current();features=read(out/'features.gold_free.json');pred=read(out/'predictions.frozen.json')
        for f,p in zip(features,pred):
            self.assertEqual(p['methods'],{m:predict(f,m) for m in METHODS})

class AgreementTests(unittest.TestCase):
    def test_raw_and_normalized_inventory_are_separate(self):
        items=inventory('甲乙，丙丁','甲乙丙丁','hash')
        raw=[s for s in items if s['kind']=='RAW_EXACT'];norm=[s for s in items if s['kind']=='NORMALIZED_ONLY']
        self.assertEqual(len(raw),2);self.assertEqual(len(norm),1)
        self.assertNotEqual(norm[0]['reference_text'],norm[0]['hypothesis_text'])
        self.assertEqual(normalized(norm[0]['reference_text'])[0],normalized(norm[0]['hypothesis_text'])[0])
    def test_sample_determinism(self):
        self.assertEqual(inventory('甲乙甲乙丙丁','甲乙戊己丙丁','hash'),inventory('甲乙甲乙丙丁','甲乙戊己丙丁','hash'))
    def test_alignment_missing_remains_missing(self):
        self.assertFalse(alignment_window({'references':[]},'reference','甲乙',[0,2],2)['available'])
    def test_review_requires_grounded_common_error(self):
        segment={'id':'s','kind':'RAW_EXACT','A':'甲乙','A_range':[2,4]}
        manifest={'dataset_id':'test','records':[{'id':'r','duration':4,'segments':[segment]}]}
        z={'judgment':'COMMON_ERROR','error_quote':'乙','heard':'丙','reason':'听到丙','error_start':'','error_end':''}
        a={'status':'confirmed','listened':True,'full_heard':True,'segments':{'s':z},'omission':'NO'}
        data={'schema_version':'agreement-blind-v1','dataset_id':'test','annotator':'fixture','records':{'r':a}}
        x=agreement_metrics(data,manifest);self.assertEqual(x['fragments']['RAW_EXACT']['counts']['COMMON_ERROR'],1)
        self.assertEqual(x['reviewed_segments'][0]['error_location']['full_sentence_A'],[3,4])
        z['error_quote']='未提供'
        with self.assertRaises(ValueError):agreement_metrics(data,manifest)
    def test_unreviewed_is_null_and_omissions_separate(self):
        manifest={'dataset_id':'test','records':[{'id':'r','duration':4,'segments':[]}]}
        data={'schema_version':'agreement-blind-v1','dataset_id':'test','annotator':'fixture','records':{}}
        x=agreement_metrics(data,manifest);self.assertIsNone(x['shared_omissions']['YES']);self.assertFalse(x['complete'])
        data['records']['r']={'status':'confirmed','listened':True,'full_heard':True,'segments':{},'omission':'YES','omission_start':'1','omission_end':'2','omission_heard':'漏字','omission_reason':'整段听到'}
        x=agreement_metrics(data,manifest);self.assertEqual(x['shared_omissions']['YES'],1);self.assertEqual(x['segments_reviewed'],0)

class EvaluationTests(unittest.TestCase):
    def test_audio_yes_does_not_deny_context_error(self):
        a={'audio_B':'YES','context_B':'NO','second_review':'NO','quote':'茉莉的莉','reason':'同一人的字形说明','asr_visible':'YES'}
        x=independent_targets(a,'B');self.assertEqual(x['audio'],'NOT_ERROR');self.assertEqual(x['context'],'ERROR')
        a['asr_visible']='UNCERTAIN';self.assertEqual(independent_targets(a,'B')['context'],'UNCERTAIN')
        a['asr_visible']='NO';self.assertEqual(independent_targets(a,'B')['context'],'NOT_ERROR')
    def test_gold_denominators_and_precision(self):
        m=read(current()/'metrics.json')
        self.assertEqual(sum(m['gold_counts'].values()),114)
        for name,v in m['methods'].items():
            self.assertEqual(v['false_positive_all_supported']['d'],56)
            self.assertEqual(v['recall_reference_only']['d'],16)
            self.assertEqual(v['recall_including92']['d'],17)
            c=v['confirmed_audio'];self.assertEqual(c['alarm']+c['no_alarm']+c['insufficient'],114)
            p=v['screened_precision_deferring92'];self.assertEqual(p['human_supports_alarm']+p['human_denies_alarm']+p['unverified_alarm'],c['alarm'])
        self.assertIsNone(m['methods']['full_no_nll']['screened_precision_including92']['decidable_precision']['rate'])
    def test_final_verdicts_untouched(self):
        source={r['candidate_id']:r for r in read(SOURCE/'differences.pretty.json')}
        for r in read(current()/'differences.pretty.json'):
            s=source[r['candidate_id']]
            self.assertEqual(r['final_verdict'],{'baseline':s['decision_baseline'],'with_q0':s['decision_with_q0']})
            self.assertEqual(r['gold_for_evaluation_only'],s['gold_for_evaluation_only'])

if __name__=='__main__':unittest.main()
