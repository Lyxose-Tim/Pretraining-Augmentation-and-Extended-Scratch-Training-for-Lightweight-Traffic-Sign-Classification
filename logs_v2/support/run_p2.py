"""Serial, resumable execution of preregistered P2 training steps."""
import os,sys,subprocess
from pathlib import Path
ROOT=Path('/root/experiments/traffic_signs');sys.path.insert(0,str(ROOT))
from v2.common import atomic_json,lock,utc

def main():
 os.chdir(ROOT);stage='START';state=ROOT/'results_v2/p2_execution.json'
 def mark(status,**kw):atomic_json(state,dict(stage=stage,status=status,pid=os.getpid(),updated_at_utc=utc(),**kw))
 with lock(ROOT/'logs_v2/p2_execution.lock'):
  try:
   for step in ('S16.1','S17.1'):
    stage=step;mark('RUNNING')
    subprocess.run([sys.executable,'-B','-m','v2.select','--stage','g8'],check=True)
    with (ROOT/f'logs_v2/{step}_p2.log').open('a') as log:
     while True:
      p=subprocess.run([sys.executable,'-B','-m','v2.matrix','--step',step,'--max-minutes','10'],stdout=log,stderr=subprocess.STDOUT)
      if p.returncode==75:continue
      p.check_returncode();break
   stage='E14_E15_TRAINING_COMPLETE';mark('READY')
  except BaseException as e:mark('FAILED',error=repr(e));raise
if __name__=='__main__':main()
