"""Serial matrix driver with explicit dependency, protocol, and retry guards."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import yaml
from .common import (ROOT,RUNS,PILOT,MATRIX,atomic_json,load_config,lock,matrix_rows,read_json,record_step,require_g0,sha,utc)

PREREQUISITES={'S2.1':['S1.3'],'S2.2':['S2.1'],'S2.3':['S2.2'],'S3.1':['S2.4'],
               'S4.1':['S2.4'],'S5.1':['S2.4'],'S6.1':['S3.1'],'S7.1':['S2.4'],
               'S10.2':['S10.1'],'S10.3':['S10.2'],'S11.1':['S2.4'],'S12.1':['S3.1'],
               'S13.1':['S2.4'],'S14.2':['S14.1'],'S16.1':['S2.4'],'S17.1':['S2.4'],
               'S18.1':['S4.2'],'S19.1':['S19.0']}

def resolve(row):
    clauses=row['config_diff'].split(';')
    if not clauses[0].startswith('base='):raise ValueError('Expected explicit base configuration.')
    base=clauses[0][5:]
    base={'@INCUMBENT_S1':str(PILOT/'incumbent_S1.yaml'),'@INCUMBENT_S2':str(PILOT/'incumbent_S2.yaml')}.get(base,base)
    cfg=load_config(ROOT/base)
    override={}
    for clause in clauses[1:]:
        if clause=='@MODULE_FINAL':
            decision=read_json(PILOT/'module_final.json')
            override.update(decision['components']);continue
        key,value=clause.split('=',1)
        if key not in cfg:raise ValueError('Unknown override: '+key)
        override[key]=value if value.startswith('@') else yaml.safe_load(value)
    cfg.update(override)
    if cfg['lr']=='@LR_BASELINE':cfg['lr']=read_json(PILOT/'baseline_lr.json')[cfg['arch']]
    if cfg['num_classes']=='@TSRD_CLASSES':cfg['num_classes']=read_json(PILOT/'tsrd_meta.json')['num_classes']
    if cfg['dataset']!='gtsrb':
        if not all(k in override for k in ('train_manifest','val_manifest','test_manifest')):
            raise ValueError('F06 requires three explicit cross-dataset manifest overrides.')
        if cfg['val_manifest'] is not None:raise ValueError('Cross-dataset validation is prohibited.')
    if any(isinstance(value,str) and value.startswith('@') for value in cfg.values()):raise ValueError('Unresolved alias.')
    if 'protocol_v2.yaml' in base:
        frozen=read_json(ROOT/'results_v2/PROTOCOL_FROZEN.json')
        if sha(ROOT/'configs/v2/protocol_v2.yaml')!=frozen['protocol_sha256']:raise RuntimeError('Frozen protocol was modified.')
    return cfg

def ready(step):
    require_g0()
    if step not in PREREQUISITES:raise ValueError('Unknown or non-training matrix step: '+step)
    for previous in PREREQUISITES[step]:
        path=ROOT/f'logs_v2/steps/{previous}.md'
        if not path.exists():raise RuntimeError('Missing prerequisite '+previous)
        text=path.read_text()
        if not any(token in text for token in ('"status": "PASS"','"status": "STEP_COMPLETE"','判定：PASS')):
            raise RuntimeError('Prerequisite not passed: '+previous)
    for path in (ROOT/'logs_v2/gates').glob('G*.md'):
        if '| 判定 | STOP |' in path.read_text() or '判定：STOP' in path.read_text():raise RuntimeError('Active STOP gate: '+path.name)
    if step not in ('S2.1','S2.2','S2.3') and not (ROOT/'results_v2/PROTOCOL_FROZEN.json').exists():
        raise RuntimeError('Protocol not frozen.')

def skip_reason(row):
    if row['exp_id']=='E16':
        decision=read_json(PILOT/'seed_decision.json')
        if not decision['expand']:return 'G3 did not trigger; F04 prohibits E16.'
    if row['exp_id'] in ('E4','E11','E13') and (PILOT/'select_baseline.json').exists():
        for arch in read_json(PILOT/'select_baseline.json').get('excluded_archs',[]):
            if 'arch='+arch in row['config_diff']:return 'G2 excluded '+arch
    if '@MODULE_FINAL' in row['config_diff'] or row['step_id']=='S10.3':
        if (PILOT/'module_pilot.json').exists() and not read_json(PILOT/'module_pilot.json')['passed']:
            return 'G4 did not pass.'
        if '@MODULE_FINAL' in row['config_diff'] and (PILOT/'module_final.json').exists():
            if read_json(PILOT/'module_final.json')['selected']=='M000':return 'F11: M000 aliases E2 V111.'
    return None

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix',default=str(MATRIX));parser.add_argument('--step',required=True)
    parser.add_argument('--max-minutes',type=float,default=10);parser.add_argument('--status',action='store_true')
    args=parser.parse_args()
    if Path(args.matrix).resolve()!=MATRIX:raise ValueError('Use the approved matrix.')
    os.chdir(ROOT);rows=[r for r in matrix_rows() if r['step_id']==args.step and r['kind']=='train']
    if not rows:raise ValueError('No matching training rows.')
    registry_path=ROOT/'results_v2/registry.json'
    registry=read_json(registry_path) if registry_path.exists() else {}
    if args.status:
        print(__import__('json').dumps([{ 'run_id':r['run_id'],**registry.get(r['run_id'],{'status':'PENDING'})} for r in rows],indent=2));return 0
    ready(args.step);started=utc();deadline=time.monotonic()+args.max_minutes*60
    with lock(ROOT/'logs_v2/matrix.lock'):
        registry=read_json(registry_path) if registry_path.exists() else {}
        for row in rows:
            rid=row['run_id'];entry=registry.setdefault(rid,{'status':'PENDING','attempts':0})
            reason=skip_reason(row)
            if reason:
                entry.update(status='SKIPPED_BY_GATE',last_error=reason,updated_at_utc=utc());atomic_json(registry_path,registry);continue
            cfg=resolve(row)
            out=RUNS/rid
            if (out/'summary.json').exists():
                summary=read_json(out/'summary.json')
                if summary['config']!=cfg or summary['seed']!=int(row['seeds']):raise RuntimeError('Resolved configuration drift.')
                if summary['status']=='SUCCEEDED':
                    if summary['epochs_done']!=cfg['epochs'] or sha(out/'checkpoints/final.pt')!=summary['final_ckpt_sha256']:
                        raise RuntimeError('Completed run integrity check failed.')
                    entry.update(status='SUCCEEDED',updated_at_utc=utc());atomic_json(registry_path,registry);continue
                if summary['status']=='FAILED_DIVERGED':
                    entry.update(status='FAILED_DIVERGED',updated_at_utc=utc());atomic_json(registry_path,registry)
                    if rid.startswith(('P_','PB_','PM_')):continue
                    raise RuntimeError('Formal run diverged; STOP.')
            while True:
                remaining=(deadline-time.monotonic())/60
                if remaining<=0.5:print('next_action=CONTINUE');return 75
                if entry['status'] in ('PENDING','FAILED'):
                    if entry['attempts']>=2:raise RuntimeError('Retry exhausted: '+rid)
                    entry['attempts']+=1
                entry.update(status='RUNNING',started_at_utc=utc());atomic_json(registry_path,registry)
                from .common import save_config
                out.mkdir(parents=True,exist_ok=True)
                resolved=out/'resolved_config.yaml'
                save_config(resolved,cfg)
                cmd=[sys.executable,'-B','-m','v2.train','--config',str(resolved),'--run-id',rid,'--seed',row['seeds'],'--max-minutes',str(remaining)]
                print('RUN '+rid,flush=True)
                with (ROOT/f'logs_v2/{rid}.log').open('a') as log:
                    code=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
                entry.update(updated_at_utc=utc(),last_exit_code=code)
                if code==75:
                    atomic_json(registry_path,registry);print('next_action=CONTINUE run='+rid,flush=True);return 75
                summary=read_json(out/'summary.json') if (out/'summary.json').exists() else {}
                if code==0 and summary.get('status')=='SUCCEEDED':
                    entry.update(status='SUCCEEDED',last_error='');atomic_json(registry_path,registry)
                    if args.step=='S2.1':
                        from .common import AGG,atomic_csv
                        timing=AGG/'timing.csv'
                        if not timing.exists():
                            seconds=summary['train_seconds']/summary['epochs_done']
                            atomic_csv(timing,['arch','input_size','ls_stem','sec_per_epoch_measured','est_gpu_h_per_run','measured_from_run'],[
                                {'arch':cfg['arch'],'input_size':cfg['input_size'],'ls_stem':cfg['ls_stem'],
                                 'sec_per_epoch_measured':seconds,'est_gpu_h_per_run':seconds*cfg['epochs']/3600,'measured_from_run':rid}])
                            if seconds>39:print('BUDGET_RISK: measured sec/epoch exceeds 1.5x the 26s estimate.',flush=True)
                    break
                if summary.get('status')=='FAILED_DIVERGED':
                    entry.update(status='FAILED_DIVERGED',last_error='Non-finite loss');atomic_json(registry_path,registry)
                    if rid.startswith(('P_','PB_','PM_')):break
                    raise RuntimeError('Formal divergence; STOP.')
                entry.update(status='FAILED',last_error='Exit '+str(code));atomic_json(registry_path,registry)
                if entry['attempts']>=2:raise RuntimeError('Retry exhausted: '+rid)
        record_step(args.step,started,[' '.join(sys.argv)],['results_v2/registry.json']+[str(RUNS/r['run_id']) for r in rows],
                    'STEP_COMPLETE',{r['run_id']:registry[r['run_id']]['status'] for r in rows})
        print('STEP_COMPLETE '+args.step,flush=True);return 0
if __name__=='__main__':sys.exit(main())
