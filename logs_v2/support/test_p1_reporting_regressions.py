"""Isolated regression tests; extracts functions via AST, no project/GPU imports.
Run after applying the reporting patch:
  python logs_v2/support/test_p1_reporting_regressions.py
Check the pending patch against temporary source copies:
  python logs_v2/support/test_p1_reporting_regressions.py --candidate-patch
"""
import argparse
import ast
import contextlib
import copy
import io
import math
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from collections import defaultdict

ROOT=Path('/root/experiments/traffic_signs')
SEEDS=(42,2026,3407,1337,9001)

def extract(path,names,namespace):
    tree=ast.parse(path.read_text())
    functions=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in names]
    if {node.name for node in functions}!=set(names):raise RuntimeError('Missing function from '+str(path))
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(path),'exec'),namespace)
    return namespace

class ReportingRegressions(unittest.TestCase):
    source_root=ROOT

    def test_belgium_exploratory_dataset_and_unchanged_numerics(self):
        """Execute the actual stats.main with deterministic synthetic seed results."""
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);agg=root/'aggregate';agg.mkdir()
            specs=[('BT_AB','btsc','C8',{'E13_btsc_mnv3s_V111':1,'E13_btsc_mnv3s_V100':-1},'macro_f1')]
            extras=[('BT_AB_ACC','exploratory','C8',specs[0][3],'accuracy')]
            rows=[];cache={};diff=np.array([.01,.02,.015,.025,.03])
            for i,seed in enumerate(SEEDS):
                for arm,base in [('E13_btsc_mnv3s_V100',.7),('E13_btsc_mnv3s_V111',.7+diff[i])]:
                    rid=f'{arm}_s{seed}'
                    rows.append({'run_id':rid,'view':'official_full','dataset':'btsc','macro_f1':base,'accuracy':base+.05})
                    cache[rid+'__official_full']=np.full(2000,base)
                    cache[rid+'__accuracy']=np.full(2000,base+.05)
            np.savez(agg/'bootstrap_cache.npz',**cache)
            captured=[]
            cols='contrast_id family is_primary claim definition metric dataset view n diffs mean_diff sd_diff t df p_raw ci_low ci_high dz boot_ci_low boot_ci_high p_holm significant_holm'.split()
            env={'__name__':'regression_stats','argparse':argparse,'np':np,'stats':scipy_stats,'math':math,'defaultdict':defaultdict,'FORMAL_SEEDS':SEEDS,'EXTRA_SEEDS':(),'ROOT':root,'AGG':agg,
                'os':SimpleNamespace(chdir=lambda _:None),'read_csv':lambda p:copy.deepcopy(rows) if Path(p).name=='test_results.csv' else [],'read_json':lambda p:{'expand':False},
                'definitions':lambda all_families:copy.deepcopy(specs),'exploratory':lambda _:copy.deepcopy(extras),'columns':lambda _:cols,
                'atomic_csv':lambda p,c,r:captured.extend(copy.deepcopy(r))}
            extract(self.source_root/'v2/stats.py',{'seed_test','holm','main'},env)
            with patch('sys.argv',['stats.py','--family','all']),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(env['main'](),0)
            self.assertEqual(len(captured),2)
            by_id={r['contrast_id']:r for r in captured}
            self.assertEqual(by_id['BT_AB']['dataset'],'btsc')
            self.assertEqual(by_id['BT_AB_ACC']['dataset'],'btsc')
            self.assertEqual(by_id['BT_AB_ACC']['family'],'exploratory')
            self.assertEqual(by_id['BT_AB_ACC']['p_holm'],'')
            # Dataset metadata must not change statistical results: both synthetic
            # endpoints have the same paired effects despite shifted raw values.
            expected_t=scipy_stats.ttest_1samp(diff,0)
            for row in captured:
                self.assertEqual(row['n'],5);self.assertEqual(row['df'],4)
                self.assertAlmostEqual(row['mean_diff'],float(diff.mean()),places=12)
                self.assertAlmostEqual(row['sd_diff'],float(diff.std(ddof=1)),places=12)
                self.assertAlmostEqual(row['t'],float(expected_t.statistic),places=10)
                self.assertAlmostEqual(row['p_raw'],float(expected_t.pvalue),places=12)
                half=float(scipy_stats.t.ppf(.975,4)*diff.std(ddof=1)/np.sqrt(5))
                self.assertAlmostEqual(row['ci_low'],float(diff.mean())-half,places=12)
                self.assertAlmostEqual(row['ci_high'],float(diff.mean())+half,places=12)
                self.assertAlmostEqual(row['boot_ci_low'],float(diff.mean()),places=12)
                self.assertAlmostEqual(row['boot_ci_high'],float(diff.mean()),places=12)

    def test_p1_uses_five_seed_references_without_mutating_source(self):
        """Run actual figures.p1, capture T8/F9 source frames, and compare inputs."""
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'results_v2/pilot').mkdir(parents=True)
            (root/'results_v2/pilot/module_pilot.json').write_text('{}')
            original=[];formal=[]
            for i in range(8):
                arm='E2_mnv3s_V'+format(i,'03b')
                row={'arm_id':arm,'exp_id':'E2','view':'official_full','arch':'mobilenet_v3_small','n_seeds':10,'test_acc_mean':.91,'test_acc_sd':.02}
                original.append(row);formal.append({**row,'n_seeds':5,'test_acc_mean':.81,'test_acc_sd':.01})
            for variant in ('R1','R2','R4','R5'):
                original.append({'arm_id':'E10_mnv3s_'+variant,'exp_id':'E10','view':'official_full','arch':'mobilenet_v3_small','n_seeds':5,'test_acc_mean':.85,'test_acc_sd':.01})
            for size in (96,160,224):
                original.append({'arm_id':f'E12_mnv3s_V111_res{size}','exp_id':'E12','view':'official_full','arch':'mobilenet_v3_small','n_seeds':5,'test_acc_mean':.84,'test_acc_sd':.01})
            source=pd.DataFrame(original);formal_source=pd.DataFrame(formal)
            old_source=source.copy(deep=True);old_formal=formal_source.copy(deep=True)
            eff=pd.DataFrame([{'arch':'mobilenet_v3_small','module':'M000','input_size':size,'gflops':size/1000} for size in (96,128,160,224)])
            contrasts=pd.DataFrame([{'family':'cross_backbone_resnet18','contrast_id':'resnet18_P'}])
            tables={};figures={}
            class Axis:
                def __getattr__(self,name):return lambda *args,**kwargs:None
            env={'__name__':'regression_figures','pd':pd,'ROOT':root,'summary':lambda:source,'frame':lambda name:{'summary_formal5.csv':formal_source,'efficiency.csv':eff,'contrasts.csv':contrasts}[name],
                 'read_json':lambda p:{'passed':False},'table':lambda name,df:tables.update({name:df.copy(deep=True)}),'forest':lambda *a:None,
                 'plt':SimpleNamespace(subplots=lambda *a,**k:(object(),[Axis(),Axis()])), 'COLORS':['blue','red'],
                 'savefig':lambda name,fig,df,note:figures.update({name:df.copy(deep=True)}),
                 'qualitative':lambda _:self.fail('G4 failed; qualitative module branch must not run')}
            extract(self.source_root/'v2/figures.py',{'p1'},env);env['p1']()
            pd.testing.assert_frame_equal(source,old_source);pd.testing.assert_frame_equal(formal_source,old_formal)
            t8=tables['T8_augmentation_decomposition'];self.assertEqual(len(t8),8)
            self.assertTrue((t8['n_seeds']==5).all())
            self.assertTrue((t8.loc[t8['exp_id']=='E2','test_acc_mean']==.81).all())
            self.assertTrue((t8.loc[t8['exp_id']=='E10','test_acc_mean']==.85).all())
            f9=figures['F9_resolution_sensitivity'];self.assertEqual(set(f9['input_size']),{96,128,160,224})
            self.assertTrue((f9['n_seeds']==5).all())
            reference=f9.loc[f9['input_size']==128].iloc[0]
            self.assertEqual(reference['test_acc_mean'],.81);self.assertEqual(reference['test_acc_sd'],.01)
            self.assertNotIn('T7_module_ablation',tables)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--candidate-patch',action='store_true');args=parser.parse_args()
    with contextlib.ExitStack() as stack:
        if args.candidate_patch:
            tmp=Path(stack.enter_context(tempfile.TemporaryDirectory()));(tmp/'v2').mkdir()
            for name in ('stats.py','figures.py'):(tmp/'v2'/name).write_text((ROOT/'v2'/name).read_text())
            subprocess.run(['git','apply','--unsafe-paths',str(ROOT/'logs_v2/support/p1_dataset_and_formal5.patch')],cwd=tmp,check=True)
            ReportingRegressions.source_root=tmp
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(ReportingRegressions)
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() else 1)
