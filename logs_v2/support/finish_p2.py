"""Finish P2 after the E14/E15 controller, retaining official TSRD split."""
import fcntl,os,sys,subprocess
from pathlib import Path
ROOT=Path('/root/experiments/traffic_signs');sys.path.insert(0,str(ROOT))
from v2.common import atomic_json,read_json,read_csv,sha,lock,utc

def main():
 os.chdir(ROOT);stage='WAIT_E14_E15';path=ROOT/'results_v2/p2_finish.json'
 def mark(status,**kw):atomic_json(path,dict(stage=stage,status=status,pid=os.getpid(),updated_at_utc=utc(),**kw))
 def run(args,chunked=False):
  mark('RUNNING',command=[sys.executable,'-B',*args])
  with (ROOT/f'logs_v2/{stage}_p2_finish.log').open('a') as log:
   while True:
    p=subprocess.run([sys.executable,'-B',*args],stdout=log,stderr=subprocess.STDOUT)
    if chunked and p.returncode==75:continue
    p.check_returncode();break
 with lock(ROOT/'logs_v2/p2_finish.lock'):
  try:
   mark('WAITING')
   with (ROOT/'logs_v2/p2_execution.lock').open('a') as stream:
    fcntl.flock(stream,fcntl.LOCK_EX);fcntl.flock(stream,fcntl.LOCK_UN)
   state=read_json(ROOT/'results_v2/p2_execution.json')
   if state['stage']!='E14_E15_TRAINING_COMPLETE' or state['status']!='READY':raise RuntimeError('E14/E15 did not finish')
   before=read_csv(ROOT/'results_v2/aggregate/contrasts.csv')
   atomic_json(ROOT/'logs_v2/support/p2_prior_contrasts.json',before)
   meta=read_json(ROOT/'results_v2/pilot/tsrd_meta.json')
   if meta['status']!='PASS' or meta['num_classes']!=58:raise RuntimeError('TSRD source not ready')
   for split in ('train','test'):
    if sha(ROOT/f'data/manifests_v2/tsrd_{split}.csv')!=meta[f'{split}_manifest_sha256']:raise RuntimeError('TSRD manifest changed')
   stage='G8';run(['-m','v2.select','--stage','g8'])
   stage='S19.1';run(['-m','v2.matrix','--step','S19.1','--max-minutes','10'],True)
   for stage,args in [
    ('P2_evaluate',['-m','v2.evaluate','--exp','E14,E15,E17']),
    ('P2_aggregate',['-m','v2.aggregate']),
    ('P2_figures',['-m','v2.figures','--phase','P2']),
    ('P2_report',['logs_v2/support/p2_report.py'])]:run(args)
   if read_csv(ROOT/'results_v2/aggregate/contrasts.csv')!=before:raise RuntimeError('Previously registered contrasts changed')
   validation=read_json(ROOT/'results_v2/p2_completion_validation.json');validation['P0_P1_contrasts_unchanged']=True
   atomic_json(ROOT/'results_v2/p2_completion_validation.json',validation)
   stage='P2_COMPLETE';mark('PASS',validation=validation)
   atomic_json(ROOT/'results_v2/p2_execution.json',dict(stage=stage,status='PASS',updated_at_utc=utc(),report='results_v2/reports/P2_report.md',validation='results_v2/p2_completion_validation.json'))
  except BaseException as exc:mark('FAILED',error=repr(exc));raise
if __name__=='__main__':main()
