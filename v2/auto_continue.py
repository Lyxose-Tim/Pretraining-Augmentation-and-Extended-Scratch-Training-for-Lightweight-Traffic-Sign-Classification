"""Completion-triggered continuation; installs new code only after pilot releases its lock."""
import argparse
import ast
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path('/root/experiments/traffic_signs')
STATE=ROOT/'results_v2/auto_continuation.json'

def utc():return datetime.now(timezone.utc).isoformat()
def load(path):return json.loads(Path(path).read_text())
def save(state):
    temp=STATE.with_suffix('.json.tmp');temp.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n');os.replace(temp,STATE)
def alive(pid):
    if not isinstance(pid,int) or pid<=0:return False
    try:os.kill(pid,0)
    except ProcessLookupError:return False
    return True

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--poll-seconds',type=int,default=30)
    args=parser.parse_args();os.chdir(ROOT)
    with (ROOT/'logs_v2/auto_continuation.lock').open('a') as own_lock:
        fcntl.flock(own_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if STATE.exists() and load(STATE)['status'] in ('STOP','FAILED','P0_TRAINING_COMPLETE'):
            raise RuntimeError('Existing terminal continuation state; inspect before restarting.')
        state={'status':'WAITING_FOR_PILOT','pid':os.getpid(),'created_at_utc':utc(),'updated_at_utc':utc(),
               'poll_seconds':args.poll_seconds,'trigger':'pilot_execution.status == PILOT_COMPLETE AND G1 PASS AND pilot lock released',
               'next_step':'S3.1','scope':'Automatic P0 training through S7.1; no test inference; stops on failed gate',
               'source_dir':str(args.source_dir),'child_pid':None}
        save(state);print('AUTO_CONTINUATION_ARMED',flush=True)
        try:
            while True:
                pilot=load(ROOT/'results_v2/pilot_execution.json')
                state.update(pilot_status=pilot['status'],pilot_stage=pilot['stage'],updated_at_utc=utc());save(state)
                if pilot['status'] in ('STOP','FAILED'):raise RuntimeError('Pilot stopped; subsequent training is prohibited.')
                if pilot['status']=='PILOT_COMPLETE':break
                if not alive(pilot.get('pid')):raise RuntimeError('Pilot process exited without completion; inspection required.')
                time.sleep(args.poll_seconds)
            with (ROOT/'logs_v2/pilot_orchestration.lock').open('a') as pilot_lock:
                while True:
                    try:fcntl.flock(pilot_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                    except BlockingIOError:time.sleep(2)
                if load(ROOT/'results_v2/pilot_execution.json')['status']!='PILOT_COMPLETE':raise RuntimeError('Pilot completion state changed.')
                if not (ROOT/'results_v2/PROTOCOL_FROZEN.json').is_file():raise RuntimeError('No frozen protocol.')
                dirty=subprocess.check_output(['git','status','--porcelain','--','v2','configs/v2','docs/exp_plan'],cwd=ROOT,text=True)
                if dirty.strip():raise RuntimeError('Uncommitted code/config changes; refusing to overwrite or train.')
                state.update(status='INSTALLING_CONTINUATION',updated_at_utc=utc());save(state)
                for name in ('advance_training.py','auto_continue.py'):
                    source=args.source_dir/name;target=ROOT/'v2'/name
                    text=source.read_text();ast.parse(text)
                    if target.exists() and target.read_text()!=text:raise RuntimeError('Existing continuation module differs: '+name)
                    if not target.exists():target.write_text(text)
                    subprocess.run(['git','add',str(target.relative_to(ROOT))],cwd=ROOT,check=True)
                    if subprocess.run(['git','diff','--cached','--quiet'],cwd=ROOT).returncode:
                        subprocess.run(['git','-c','user.name=Codex','-c','user.email=codex@localhost','commit','-qm',
                                        '[S3.1] add '+name+' for approved automatic continuation'],cwd=ROOT,check=True)
                command=[sys.executable,'-B','-m','v2.advance_training','--max-minutes','600']
                state.update(status='RUNNING_CONTINUATION',command=command,triggered_at_utc=utc(),updated_at_utc=utc());save(state)
            with (ROOT/'logs_v2/automatic_training.log').open('a') as stream:
                child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
                state['child_pid']=child.pid;save(state)
                while True:
                    try:code=child.wait(timeout=30);break
                    except subprocess.TimeoutExpired:
                        state.update(updated_at_utc=utc());save(state)
                result=load(ROOT/'results_v2/training_execution.json') if (ROOT/'results_v2/training_execution.json').exists() else {}
                state.update(status=result.get('status','FAILED'),child_pid=None,returncode=code,finished_at_utc=utc(),updated_at_utc=utc())
                save(state);print(json.dumps(state,ensure_ascii=False,indent=2),flush=True)
                return code
        except BaseException as error:
            state.update(status='FAILED',error=repr(error),finished_at_utc=utc(),updated_at_utc=utc());save(state)
            raise
if __name__=='__main__':sys.exit(main())
