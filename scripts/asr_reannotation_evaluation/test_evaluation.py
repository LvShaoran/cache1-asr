import copy
import json
import unittest
from pathlib import Path
from evaluate import evaluate, label, context_label, tally, METHODS, ALARM, QUIET, UNKNOWN, OUT, V2

def row(page,gold,state=ALARM,clar=False):
    return {'page':page,'candidate_id':str(page),'gold':gold,'clarification':{'note':'held'} if clar else None,
        'predictions':{m:{'status':state,'audio':{'status':state},'context':{'status':UNKNOWN}} for m in METHODS}}

class EvaluationTests(unittest.TestCase):
    def test_mapping_is_per_case(self):
        a={'A':'YES','B':'NO'}
        self.assertEqual(label({'a_side':'reference'},a),'REFERENCE_ONLY')
        self.assertEqual(label({'a_side':'hypothesis'},a),'HYPOTHESIS_ONLY')
        self.assertEqual(context_label({'a_side':'hypothesis'},{'judgment':'SUPPORT_A'}),'HYPOTHESIS_ONLY')
        self.assertEqual(label({'a_side':'reference'},{'A':'UNCERTAIN','B':'YES'}),'UNCERTAIN')

    def test_unknown_alarms_not_false_positives_or_precision_denominator(self):
        rows=[row(1,'REFERENCE_ONLY'),row(2,'BOTH_COMPATIBLE'),row(3,'UNCERTAIN'),row(4,'HYPOTHESIS_ONLY',QUIET)]
        q=evaluate(rows,'gold')['methods']['nll']
        self.assertEqual(q['precision_decidable'],{'n':1,'d':2,'rate':.5})
        self.assertEqual(q['false_positive_supported'],{'n':1,'d':2,'rate':.5})
        self.assertEqual(q['alarm_audit']['unverified'],1)
        self.assertEqual(q['audio']['n'],4)

    def test_holding_annotations_preserves_all_predictions_and_both_sides(self):
        rows=[row(1,'REFERENCE_ONLY',clar=True),row(2,'BOTH_COMPATIBLE',clar=True),row(3,'REFERENCE_ONLY')]
        original=copy.deepcopy(rows)
        q=evaluate(rows,'gold',True)
        self.assertEqual(q['n'],3);self.assertEqual(q['methods']['nll']['audio']['alarm'],3)
        self.assertEqual(q['methods']['nll']['alarm_audit']['supported'],1)
        self.assertEqual(q['methods']['nll']['alarm_audit']['unverified'],2)
        self.assertEqual(rows,original)

    def test_pending_counts_as_missed_recall_and_reduces_coverage(self):
        rows=[row(1,'REFERENCE_ONLY',UNKNOWN),row(2,'REFERENCE_ONLY'),row(3,'HYPOTHESIS_ONLY',QUIET)]
        q=evaluate(rows,'gold')['methods']['nll']
        self.assertEqual(q['recall_reference_only']['rate'],.5)
        self.assertEqual(q['audio']['coverage']['rate'],2/3)
        self.assertEqual(q['missed_reference_pages'],[1])

    def test_no_alarm_precision_null_not_one(self):
        q=evaluate([row(1,'REFERENCE_ONLY',UNKNOWN)],'gold')['methods']['nll']
        self.assertIsNone(q['precision_decidable']['rate'])
        self.assertEqual(q['recall_reference_only']['rate'],0)

    def test_neither_error_is_separate_from_reference_only(self):
        q=evaluate([row(1,'NEITHER_COMPATIBLE'),row(2,'REFERENCE_ONLY',QUIET)],'gold')['methods']['nll']
        self.assertEqual(q['recall_reference_only']['n'],0)
        self.assertEqual(q['recall_all_audio_errors']['n'],1)
        self.assertEqual(q['recall_all_audio_errors']['d'],2)

    def test_baselines_context_is_unassessed_not_confirmed_quiet(self):
        r=[row(1,'BOTH_COMPATIBLE')]
        self.assertEqual(tally(r,'nll','context')['not_assessed'],1)
        self.assertEqual(tally(r,'nll','context')['quiet'],0)
        self.assertEqual(tally(r,'full_with_nll','context')['pending'],1)

    def test_artifact_tallies_and_counterfactual_changes(self):
        m=json.loads((OUT/'metrics.json').read_text());rows=json.loads((OUT/'per_difference.json').read_text());changes=json.loads((OUT/'prediction_changes.json').read_text())
        self.assertEqual(len(rows),120);self.assertEqual(len(changes),46)
        protocol=json.loads((OUT/'protocol.json').read_text());source=json.loads((V2/'idea1_reannotation_v2_1-120.json').read_text())
        self.assertEqual(protocol['annotation_export_time'],source['exported_at'])
        for scope in m['scopes'].values():
            self.assertEqual(sum(scope['label_counts'].values()),scope['n'])
            for meth,q in scope['methods'].items():
                self.assertEqual(sum(q['audio'][k] for k in ('alarm','quiet','pending')),scope['n'])
                self.assertEqual(sum(q['alarm_audit'][k] for k in ('supported','denied','unverified')),q['audio']['alarm'])
        raw=m['scopes']['current120']['methods'];self.assertEqual(raw['nll']['alarm_audit']['denied_pages'],[46,60,104,109,111,112,120])
        self.assertEqual(raw['full_with_nll']['alarm_audit']['denied_pages'],[60,104,109,111,112,120])
        for r in rows:
            self.assertEqual(r['predictions']['full_no_nll']['context'],r['predictions']['full_with_nll']['context'])
        # New context preferences and integrated answers must not feed audio gold.
        r=rows[110];self.assertEqual(r['audio_current'],'BOTH_COMPATIBLE');self.assertEqual(r['integrated_current'],'REFERENCE_ONLY')
        self.assertIn(111,raw['full_with_nll']['alarm_audit']['denied_pages'])

if __name__=='__main__':unittest.main()
