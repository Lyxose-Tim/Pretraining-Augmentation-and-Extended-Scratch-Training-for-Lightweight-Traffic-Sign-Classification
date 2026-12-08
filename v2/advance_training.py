"""Continue registered P0 training through G2/G3, ending before test evaluation."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from .common import ROOT,atomic_json,atomic_text,read_json,record_step,sha,utc,lock

STATE=ROOT/'results_v2/training_execution.json'

class GateStop(RuntimeError):pass

def parse_gate(text):
    match=re.search(r'^\|\s*判定\s*\|\s*([^|]+?)\s*\|',text,re.MULTILINE)
    if not match:raise GateStop('Gate decision is missing.')
    return match.group(1).strip()

def check_gate(name):
    status=parse_gate((ROOT/f'logs_v2/gates/{name}.md').read_text())
    if status!='PASS':raise GateStop(name+': '+status)

def registered_sequence(expand):
    return ['S3.1','G2','S4.1','G3']+(['S18.1'] if expand else [])+['S5.1','S6.1','S7.1']

def commit(step):
    subprocess.run(['git','add','results_v2','logs_v2'],cwd=ROOT,check=True)
    changed=subprocess.run(['git','diff','--cached','--quiet'],cwd=ROOT).returncode
    if changed:
        subprocess.run(['git','-c','user.name=Codex','-c','user.email=codex@localhost',
                        'commit','-qm',f'[{step}] record automatic continuation results'],cwd=ROOT,check=True)

def run_command(command,logfile,state):
    state.update(command=command,updated_at_utc=utc());atomic_json(STATE,state)
    print('COMMAND '+' '.join(command),flush=True)
    with (ROOT/'logs_v2'/logfile).open('a') as stream:
        stream.write('\n['+utc()+'] '+' '.join(command)+'\n');stream.flush()
        process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        state.update(child_pid=process.pid);atomic_json(STATE,state)
        while True:
            try:code=process.wait(timeout=30);break
            except subprocess.TimeoutExpired:
                state.update(updated_at_utc=utc());atomic_json(STATE,state)
    state.update(child_pid=None,last_returncode=code,updated_at_utc=utc());atomic_json(STATE,state)
    return code

def training(step,max_minutes,state):
    state['stage']=step;atomic_json(STATE,state)
    while True:
        command=[sys.executable,'-B','-m','v2.matrix','--matrix','docs/exp_plan/02_run_matrix.csv',
                 '--step',step,'--max-minutes',str(max_minutes)]
        code=run_command(command,step+'_driver.log',state)
        if code==75:continue
        if code!=0:raise GateStop(step+' training failed; inspect logs; driver retries exhausted or formal divergence.')
        commit(step);return

def selection(stage,gate_name,state):
    state['stage']=gate_name;atomic_json(STATE,state)
    code=run_command([sys.executable,'-B','-m','v2.select','--stage',stage],gate_name+'_selection.log',state)
    if code!=0:raise GateStop(gate_name+' decision did not pass; inspect gate report.')
    check_gate(gate_name);commit(gate_name)

def sanity(state):
    summary=read_json(ROOT/'results_v2/runs/E5_mnv3s_V111_labelshuffle_s42/summary.json')
    passed=(summary['status']=='SUCCEEDED' and summary['epochs_done']==10 and
            isinstance(summary['final_val_acc'],(int,float)) and summary['final_val_acc']<=.10)
    details={'final_val_acc':summary['final_val_acc'],'threshold':.10,'epochs_done':summary['epochs_done'],'passed':passed}
    record_step('S7.1',summary['started_at_utc'],['python -m v2.matrix --step S7.1'],
                ['results_v2/runs/E5_mnv3s_V111_labelshuffle_s42'],'PASS' if passed else 'STOP',details)
    if not passed:raise GateStop('S7.1 label-shuffle validation accuracy exceeded 0.10 or run incomplete.')
    commit('S7.1')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--max-minutes',type=float,default=600)
    args=parser.parse_args();os.chdir(ROOT)
    with lock(ROOT/'logs_v2/training_orchestration.lock'):
        if STATE.exists():
            prior=read_json(STATE)
            if prior['status'] in ('STOP','FAILED'):raise RuntimeError('Prior STOP/FAILED execution requires inspection.')
            if prior['status']=='P0_TRAINING_COMPLETE':print('Already complete.');return 0
        check_gate('G1')
        frozen=read_json(ROOT/'results_v2/PROTOCOL_FROZEN.json')
        if sha(ROOT/'configs/v2/protocol_v2.yaml')!=frozen['protocol_sha256']:raise GateStop('Frozen protocol hash changed.')
        state={'status':'RUNNING','stage':'S3.1','pid':os.getpid(),'started_at_utc':utc(),'updated_at_utc':utc(),
               'scope':'S3.1 through S7.1, including G2/G3 and S18.1 only if G3 triggers; ends before S8.1',
               'protocol_sha256':frozen['protocol_sha256']}
        atomic_json(STATE,state)
        try:
            training('S3.1',args.max_minutes,state);selection('baseline','G2',state)
            training('S4.1',args.max_minutes,state);selection('seeds','G3',state)
            expand=read_json(ROOT/'results_v2/pilot/seed_decision.json')['expand']
            if expand:training('S18.1',args.max_minutes,state)
            for step in ('S5.1','S6.1','S7.1'):training(step,args.max_minutes,state)
            sanity(state)
            state.update(status='P0_TRAINING_COMPLETE',stage='READY_FOR_S8.1',finished_at_utc=utc(),
                         next_action='Review recorded gates and begin S8.1 test evaluation under existing guards.')
            atomic_json(STATE,state);commit('S7.1')
            print(json.dumps(state,ensure_ascii=False,indent=2),flush=True);return 0
        except BaseException as error:
            status='STOP' if isinstance(error,GateStop) else 'FAILED'
            state.update(status=status,error=repr(error),finished_at_utc=utc(),updated_at_utc=utc())
            atomic_json(STATE,state)
            atomic_text(ROOT/'logs_v2/steps/automatic_continuation_stop.md',
                        '# 自动接续停止记录\n\n```json\n'+json.dumps(state,ensure_ascii=False,indent=2)+'\n```\n')
            commit(state['stage'])
            print(status+' '+repr(error),flush=True);return 2
if __name__=='__main__':sys.exit(main())
