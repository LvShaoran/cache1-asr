import copy
import json
from pathlib import Path
import unittest
from pilot import validate, ROOT

class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.schema=json.loads((ROOT/'runs/cb4015883b4a6d557c25/frozen/output.schema.json').read_text())
        self.payload={'context_views':[{'turn_id':'view_1','text':'三大圣湖之首','target_range':[5,6]}]}
        self.obj={'schema_version':'text-context-screen-v2.1','semantic_attributes':{'entity_type':'NONE','quantitative_type':'NOT_QUANTITATIVE','linguistic_functions':['CONTENT_WORD'],'format_type':[]},'context_support':{'judgment':'SUPPORT_A','preference':'A','basis':'LANGUAGE_CONSTRAINT','evidence_source':'TEXT','evidence':[{'turn_id':'view_1','quote':'三大圣湖之首','range':[0,6]}],'reason':'三大圣湖之提供排名语境。','confidence':'HIGH'}}
    def check(self): return validate(json.dumps(self.obj),self.payload,self.schema)
    def test_target_overlap_allowed(self):
        out=self.check(); self.assertTrue(out['citation_audit'][0]['overlaps_target']); self.assertFalse(out['inference_verified'])
    def test_self_only_rejected(self):
        self.obj['context_support']['evidence'][0].update(quote='首',range=[5,6])
        with self.assertRaises(ValueError): self.check()
    def test_unique_relocation_audited(self):
        self.obj['context_support']['evidence'][0]['range']=[1,7]
        out=self.check(); self.assertTrue(out['citation_audit'][0]['relocated']); self.assertEqual(out['citation_audit'][0]['original_range'],[1,7])
    def test_nonunique_rejected(self):
        self.payload['context_views'][0]['text']='三大圣湖之首三大圣湖之首'
        with self.assertRaises(ValueError): self.check()
    def test_direction_rejected(self):
        self.obj['context_support']['preference']='B'
        with self.assertRaises(ValueError): self.check()
    def test_weak_preference_preserved(self):
        self.obj['context_support'].update(judgment='INSUFFICIENT',basis='NATURALNESS_ONLY')
        self.assertEqual(self.check()['parsed']['context_support']['preference'],'A')
    def test_naturalness_cannot_strong(self):
        self.obj['context_support']['basis']='NATURALNESS_ONLY'
        with self.assertRaises(ValueError): self.check()
    def test_empty_target(self):
        self.payload['context_views'][0]['target_range']=[3,3]
        self.assertTrue(self.check()['citation_audit'][0]['overlaps_target'])
    def test_extra_audio_field(self):
        self.obj['audio_support']='A'
        with self.assertRaises(ValueError): self.check()
    def test_missing_quote(self):
        self.obj['context_support']['evidence'][0]['quote']='不存在'
        with self.assertRaises(ValueError): self.check()
    def test_no_evidence_insufficient(self):
        self.obj['context_support'].update(judgment='INSUFFICIENT',preference='NONE',basis='NONE',evidence_source='NONE',evidence=[])
        self.assertTrue(self.check()['structural_valid'])

class AudioCheckContractTests(unittest.TestCase):
    def setUp(self):
        self.schema=json.loads((ROOT/'draft_archive/v2_2_before_scores/output.schema.json').read_text())
        self.payload={'context_views':[{'turn_id':'view_1','text':'开发的的一套','target_range':[3,4]}]}
        self.obj={'schema_version':'text-context-screen-v2.2',
            'semantic_attributes':{'entity_type':'NONE','quantitative_type':'NOT_QUANTITATIVE',
                                   'linguistic_functions':['DISFLUENCY'],'format_type':[]},
            'context_support':{'judgment':'INSUFFICIENT','preference':'B','basis':'NATURALNESS_ONLY',
                'evidence_source':'TEXT','evidence':[{'turn_id':'view_1','quote':'开发的的一套','range':[0,6]}],
                'reason':'需听音核实是否说了两次“的”；删去一次更自然不能排除真实重复。',
                'confidence':'HIGH','audio_check':'REPETITION_OR_RESTART'}}
    def check(self): return validate(json.dumps(self.obj),self.payload,self.schema)
    def test_marker_preserves_uncertainty_and_preference(self):
        result=self.check()
        self.assertEqual(result['parsed'],self.obj)
        self.assertFalse(result['inference_verified'])
        self.assertNotIn('audio_support',result)
    def test_marker_cannot_override_naturalness_guard(self):
        self.obj['context_support']['judgment']='SUPPORT_B'
        with self.assertRaises(ValueError): self.check()
    def test_marker_required_in_new_version(self):
        del self.obj['context_support']['audio_check']
        with self.assertRaises(ValueError): self.check()
    def test_confirmed_audio_value_not_allowed(self):
        self.obj['context_support']['audio_check']='CONFIRMED_REPETITION'
        with self.assertRaises(ValueError): self.check()

class ScoreTests(unittest.TestCase):
    def setUp(self):
        from prepare import schema
        self.schema=schema()
        self.payload={'context_views':[{'turn_id':'view_1','text':'开发的的一套','target_range':[3,4]}]}
        self.obj={'schema_version':'text-context-screen-v2.3',
            'semantic_attributes':{'entity_type':'NONE','quantitative_type':'NOT_QUANTITATIVE',
                                   'linguistic_functions':['DISFLUENCY'],'format_type':[]},
            'context_support':{'score_A':3,'score_B':3,'basis':'NATURALNESS_ONLY',
                'evidence_source':'TEXT','evidence':[{'turn_id':'view_1','quote':'开发的的一套','range':[0,6]}],
                'reason':'内容均能解释，实际说了一次还是两次“的”需要听音。',
                'audio_check':'REPETITION_OR_RESTART'}}
    def check(self): return validate(json.dumps(self.obj),self.payload,self.schema)
    def test_repetition_equal_preserved(self):
        r=self.check();self.assertEqual(r['parsed'],self.obj)
        self.assertEqual(r['derived_scores']['delta'],0)
        self.assertEqual(r['derived_scores']['threshold_preference'],'NONE')
        self.assertIsNone(r['derived_scores']['audio_support_prediction'])
    def test_repetition_boundary_one(self):
        self.obj['context_support']['score_B']=2
        self.assertEqual(self.check()['derived_scores']['threshold_preference'],'NONE')
    def test_repetition_violation_not_clipped(self):
        c=self.obj['context_support'];c.update(score_A=4,score_B=0,basis='EXPLICIT_CLUE')
        original=copy.deepcopy(self.obj)
        with self.assertRaisesRegex(ValueError,'delta=4'):self.check()
        self.assertEqual(self.obj,original)
    def test_content_exception_requires_evidence(self):
        c=self.obj['context_support'];c.update(score_A=3,score_B=1,audio_check='REPETITION_WITH_CONTENT_CONSTRAINT')
        with self.assertRaises(ValueError):self.check()
        c['basis']='LANGUAGE_CONSTRAINT'
        self.assertEqual(self.check()['derived_scores']['threshold_preference'],'A')
        c.update(evidence_source='NONE',evidence=[])
        with self.assertRaises(ValueError):self.check()
    def test_threshold_and_swap(self):
        c=self.obj['context_support'];c.update(score_A=3,score_B=1,basis='LANGUAGE_CONSTRAINT',audio_check='NONE')
        self.assertEqual(self.check()['derived_scores']['threshold_preference'],'A')
        c.update(score_A=1,score_B=3)
        self.assertEqual(self.check()['derived_scores']['threshold_preference'],'B')
    def test_equal_scores_different_meanings(self):
        c=self.obj['context_support'];c.update(basis='EXPLICIT_CLUE',audio_check='NONE')
        bands=[]
        for n in [0,2,3]:
            c.update(score_A=n,score_B=n);r=self.check()['derived_scores']
            self.assertEqual(r['delta'],0);bands.append(r['score_A_interpretation'])
        self.assertEqual(len(set(bands)),3)
    def test_unusual_numeric_types_rejected(self):
        for n in [-1,5,True,2.5,'3']:
            self.obj['context_support']['score_A']=n
            with self.subTest(n=n),self.assertRaises(ValueError):self.check()
    def test_four_requires_explicit_clue(self):
        c=self.obj['context_support'];c.update(score_A=4,score_B=2,audio_check='NONE',basis='LANGUAGE_CONSTRAINT')
        with self.assertRaises(ValueError):self.check()
    def test_naturalness_cannot_yield_large_margin(self):
        self.obj['context_support'].update(score_A=3,score_B=1,audio_check='NONE')
        with self.assertRaises(ValueError):self.check()
    def test_model_cannot_supply_delta(self):
        self.obj['context_support']['delta']=0
        with self.assertRaises(ValueError):self.check()
    def test_extreme_scores_cannot_self_cite(self):
        c=self.obj['context_support'];c.update(score_A=4,score_B=0,audio_check='NONE',basis='EXPLICIT_CLUE',
            evidence=[{'turn_id':'view_1','quote':'的的','range':[2,4]}])
        self.payload['context_views'][0]['target_range']=[2,4]
        with self.assertRaises(ValueError):self.check()

if __name__=='__main__': unittest.main()
