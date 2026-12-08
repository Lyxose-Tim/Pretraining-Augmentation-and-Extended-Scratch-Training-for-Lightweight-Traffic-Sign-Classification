"""Run the registered three-stage pilot and stop at the G1 decision boundary."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from .common import ROOT,atomic_json,read_json,utc,lock

STATE=ROOT/'results_v2/pilot_execution.json'

def commit(step):
    subprocess.run(['git','add','results_v2','logs_v2','configs/v2'],cwd=ROOT,check=True)
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=ROOT).returncode:
        subprocess.run(['git','-c','user.name=Codex','-c','user.email=codex@localhost','commit','-qm',f'[{step}] record pilot results and selection'],cwd=ROOT,check=True)

def run_command(cmd,log_name,state):
    state.update(command=cmd,updated_at_utc=utc());atomic_json(STATE,state)
    print('COMMAND '+' '.join(cmd),flush=True)
    with (ROOT/'logs_v2'/log_name).open('a') as log:
        process=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        state.update(child_pid=process.pid);atomic_json(STATE,state)
        while True:
            try:code=process.wait(timeout=30);break
            except subprocess.TimeoutExpired:
                state.update(updated_at_utc=utc());atomic_json(STATE,state)
                reg=ROOT/'results_v2/registry.json'
                if reg.exists():
                    data=read_json(reg);running=[rid for rid,row in data.items() if row['status']=='RUNNING']
                    print('RUNNING '+','.join(running),flush=True)
    state.update(child_pid=None,last_returncode=code,updated_at_utc=utc());atomic_json(STATE,state)
    return code

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--max-minutes',type=float,default=600)
    args=parser.parse_args();os.chdir(ROOT)
    from .evaluate import passed_step
    passed_step('S1.3')
    state={'status':'RUNNING','stage':'S2.1','started_at_utc':utc(),'updated_at_utc':utc(),'pid':os.getpid(),
           'scope':'S2.1 through S2.4; three-stage pilot and G1; no formal test evaluation'}
    with lock(ROOT/'logs_v2/pilot_orchestration.lock'):
        if STATE.exists():
            previous=read_json(STATE)
            if previous['status'] in ('STOP','FAILED'):raise RuntimeError('Inspect previous stopped execution before resuming.')
            if previous['status']=='PILOT_COMPLETE':print('PILOT_ALREADY_COMPLETE');return 0
        atomic_json(STATE,state)
        try:
            for step,selection in [('S2.1','S1'),('S2.2','S2'),('S2.3','S3')]:
                state['stage']=step;atomic_json(STATE,state)
                while True:
                    command=[sys.executable,'-B','-m','v2.matrix','--matrix','docs/exp_plan/02_run_matrix.csv','--step',step,'--max-minutes',str(args.max_minutes)]
                    code=run_command(command,step+'_driver.log',state)
                    if code==75:continue
                    if code!=0:raise RuntimeError(step+' driver failed; inspect log, no automatic rule changes.')
                    break
                command=[sys.executable,'-B','-m','v2.select','--stage',selection]
                code=run_command(command,step+'_selection.log',state)
                commit(step)
                if code!=0:
                    state.update(status='STOP',finished_at_utc=utc());atomic_json(STATE,state);commit(step)
                    print('STOP '+step,flush=True);return code
            state['stage']='S2.4';atomic_json(STATE,state)
            code=run_command([sys.executable,'-B','-m','v2.select','--stage','freeze'],'S2.4_freeze.log',state)
            state.update(status='PILOT_COMPLETE' if code==0 else 'STOP',finished_at_utc=utc());atomic_json(STATE,state);commit('S2.4')
            print(state['status']+' G1',flush=True);return code
        except BaseException as error:
            state.update(status='FAILED',error=repr(error),finished_at_utc=utc());atomic_json(STATE,state)
            raise
if __name__=='__main__':sys.exit(main())
