"""Wait for E13, validate analysis-only fixes, then evaluate and finish P1."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path('/root/experiments/traffic_signs');sys.path.insert(0,str(ROOT))
from v2.common import atomic_json,read_json,read_csv,lock,utc,sha
STATE=ROOT/'results_v2/btsc_p1_finish.json'

def main():
    os.chdir(ROOT);stage='WAIT_E13';started=utc()
    def mark(status,**kw):atomic_json(STATE,dict(stage=stage,status=status,pid=os.getpid(),started_at_utc=started,updated_at_utc=utc(),**kw))
    def run(command):
        mark('RUNNING',command=command)
        with (ROOT/f'logs_v2/{stage}_finish.log').open('a') as stream:
            subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    py=sys.executable
    with lock(ROOT/'logs_v2/btsc_p1_finish.lock'):
        try:
            mark('WAITING')
            with (ROOT/'logs_v2/btsc_p1_continuation.lock').open('a') as stream:
                fcntl.flock(stream,fcntl.LOCK_EX);fcntl.flock(stream,fcntl.LOCK_UN)
            state=read_json(ROOT/'results_v2/btsc_p1_continuation.json')
            if state['stage']!='READY_FOR_ANALYSIS_FIXES' or state['status']!='READY':raise RuntimeError('E13 continuation did not finish successfully')
            reg=read_json(ROOT/'results_v2/registry.json')
            if sum(k.startswith('E13_') and v['status']=='SUCCEEDED' for k,v in reg.items())!=20:raise RuntimeError('E13 incomplete')
            if subprocess.check_output(['git','diff','--cached','--name-only'],text=True).strip():raise RuntimeError('Existing staged changes require separate review')
            if subprocess.check_output(['git','status','--porcelain','--','v2','configs/v2','docs/exp_plan'],text=True).strip():raise RuntimeError('Unexpected code changes before applying reviewed fixes')
            stage='analysis_fixes'
            before={'protocol_sha256':sha(ROOT/'configs/v2/protocol_v2.yaml'),'train_source_sha256':sha(ROOT/'v2/train.py'),'evaluate_source_sha256':sha(ROOT/'v2/evaluate.py'),'primary_contrasts':[r for r in read_csv(ROOT/'results_v2/aggregate/contrasts.csv') if r['family']=='primary']}
            atomic_json(ROOT/'logs_v2/support/before_analysis_fixes.json',before)
            patches=['logs_v2/support/aggregate_btsc_missing_classes.patch','logs_v2/support/p1_dataset_and_formal5.patch']
            run(['git','apply','--check',*patches]);run(['git','apply',*patches])
            run([py,'-B','logs_v2/support/test_aggregate_btsc_missing_classes.py','--source','v2/aggregate.py'])
            run([py,'-B','logs_v2/support/test_p1_reporting_regressions.py'])
            run([py,'-B','-m','unittest','v2.tests.test_core','v2.tests.test_selection'])
            run(['git','diff','--check'])
            paths=['v2/aggregate.py','v2/stats.py','v2/figures.py','logs_v2/support/test_aggregate_btsc_missing_classes.py','logs_v2/support/test_p1_reporting_regressions.py']
            run(['git','add','--',*paths]);run(['git','commit','-m','Fix cross-dataset bootstrap and formal-seed P1 reporting','--',*paths])
            if any(sha(ROOT/path)!=before[key] for path,key in [('configs/v2/protocol_v2.yaml','protocol_sha256'),('v2/train.py','train_source_sha256'),('v2/evaluate.py','evaluate_source_sha256')]):raise RuntimeError('Training/evaluation protocol unexpectedly changed')
            for stage,args in [
                ('S15.1_evaluate',['-m','v2.evaluate','--exp','E10,E11,E12,E13']),
                ('S15.1_efficiency_resolutions',['-m','v2.efficiency','--archs','mobilenet_v3_small','--input-sizes','96,160,224']),
                ('S15.1_efficiency_modules',['-m','v2.efficiency','--archs','mobilenet_v3_small','--input-sizes','128','--module-grid']),
                ('S15.2_aggregate',['-m','v2.aggregate']),
                ('S15.2_stats',['-m','v2.stats','--family','all']),
                ('S15.2_figures',['-m','v2.figures','--phase','P1']),
                ('S15.2_report',['logs_v2/support/btsc_p1_report.py'])]:
                run([py,'-B',*args])
            stage='final_integrity'
            after={r['contrast_id']:r for r in read_csv(ROOT/'results_v2/aggregate/contrasts.csv') if r['family']=='primary'}
            for old in before['primary_contrasts']:
                for key in ('mean_diff','sd_diff','ci_low','ci_high','p_raw','p_holm','boot_ci_low','boot_ci_high'):
                    if abs(float(old[key])-float(after[old['contrast_id']][key]))>1e-12:raise RuntimeError('P0 primary results changed: '+old['contrast_id']+' '+key)
            checked=read_json(ROOT/'results_v2/p1_completion_validation.json')
            checked['P0_primary_results_unchanged']=True
            atomic_json(ROOT/'results_v2/p1_completion_validation.json',checked)
            prior=read_json(ROOT/'results_v2/p1_execution.json')
            atomic_json(ROOT/'logs_v2/support/p1_execution_before_completion.json',prior)
            atomic_json(ROOT/'results_v2/p1_execution.json',dict(stage='P1_COMPLETE',status='PASS',pid=os.getpid(),updated_at_utc=utc(),validation='results_v2/p1_completion_validation.json',report='results_v2/reports/P1_report.md'))
            stage='P1_COMPLETE';mark('PASS',validation=checked)
        except BaseException as exc:
            mark('FAILED',error=repr(exc));raise
if __name__=='__main__':main()
