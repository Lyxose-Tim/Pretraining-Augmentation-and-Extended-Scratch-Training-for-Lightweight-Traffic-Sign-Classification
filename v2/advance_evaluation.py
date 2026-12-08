"""Run S8.1 once, reconstruct result tables, and stop if G5 fails."""
import os
from pathlib import Path
import subprocess
import sys
from .common import ROOT,atomic_json,read_json,utc,lock

STATE=ROOT/'results_v2/evaluation_execution.json'

def main():
    os.chdir(ROOT)
    with lock(ROOT/'logs_v2/evaluation_orchestration.lock'):
        state={'status':'RUNNING','stage':'S8.1','started_at_utc':utc(),'pid':os.getpid(),
               'scope':'E2/E3/E4/E16 clean test evaluation, aggregate, G5; stop on failed gate'}
        atomic_json(STATE,state)
        try:
            commands=[('test',[sys.executable,'-B','-m','v2.evaluate','--exp','E2,E3,E4,E16']),
                      ('aggregate',[sys.executable,'-B','-m','v2.aggregate']),
                      ('g5',[sys.executable,'-B','-m','v2.select','--stage','g5'])]
            for label,cmd in commands:
                state.update(action=label,command=cmd,updated_at_utc=utc());atomic_json(STATE,state)
                with (ROOT/f'logs_v2/S8.1_{label}.log').open('a') as log:
                    child=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    state['child_pid']=child.pid;atomic_json(STATE,state)
                    while True:
                        try:code=child.wait(timeout=30);break
                        except subprocess.TimeoutExpired:
                            state['updated_at_utc']=utc();atomic_json(STATE,state)
                            print('S8.1 '+label+' RUNNING',flush=True)
                state.update(child_pid=None,last_exit_code=code);atomic_json(STATE,state)
                if code:
                    state.update(status='STOP' if label=='g5' else 'FAILED',finished_at_utc=utc());atomic_json(STATE,state)
                    print(state['status']+' '+label,flush=True);return code
            state.update(status='PASS_G5',finished_at_utc=utc());atomic_json(STATE,state)
            print('G5 PASS',flush=True);return 0
        except BaseException as error:
            state.update(status='FAILED',error=repr(error),finished_at_utc=utc());atomic_json(STATE,state);raise
if __name__=='__main__':sys.exit(main())
