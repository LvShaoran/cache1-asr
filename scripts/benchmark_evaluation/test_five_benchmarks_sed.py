"""Boundary regression tests independent of model imports or inference."""
import ast
from pathlib import Path
import unittest

source=Path(__file__).with_name('run_five_benchmarks_sed.py')
node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='common_blocks')
ns={}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns)
common_blocks=ns['common_blocks']

def span(a,b): return dict(start_sample=a,end_sample=b)

class CommonBlocksTest(unittest.TestCase):
    def test_different_asr_boundaries_never_split_either_hypothesis(self):
        self.assertEqual(common_blocks([span(1,9)], [span(0,5),span(5,10)], [span(0,7),span(7,10)], 10),[(0,10)])

    def test_sed_gap_retains_reference_and_no_reference_timeline(self):
        refs=[span(2,8)];old=[span(0,10)];new=[span(0,4),span(6,10)]
        self.assertEqual(common_blocks(refs,old,new,12),[(0,10),(10,12)])

    def test_touching_intervals_remain_separate(self):
        clips=[span(0,5),span(5,10)]
        self.assertEqual(common_blocks(clips,clips,clips,10),[(0,5),(5,10)])

    def test_overlapping_speakers_join_transitively(self):
        self.assertEqual(common_blocks([span(1,4),span(3,8)],[],[],10),[(0,1),(1,8),(8,10)])

if __name__=='__main__':unittest.main()
