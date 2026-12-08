"""Deterministic selection and decision gates using preregistered evidence."""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys
from .common import (ROOT,RUNS,PILOT,FORMAL_SEEDS,PILOT_SEEDS,atomic_json,atomic_text,git_commit,load_config,
                     matrix_rows,read_json,record_step,save_config,sha,utc)

def evidence(run_ids):
    rows=[]
    for rid in run_ids:
        summary=read_json(RUNS/rid/'summary.json')
        if summary['status']=='FAILED_DIVERGED':
            rows.append({'run_id':rid,'seed':summary['seed'],'status':'FAILED_DIVERGED','value':None});continue
        if summary['status']!='SUCCEEDED':raise RuntimeError('Incomplete candidate: '+rid)
        cfg=summary['config']
        metrics=[json.loads(line) for line in (RUNS/rid/'metrics.jsonl').read_text().splitlines()]
        if len(metrics)!=cfg['epochs'] or metrics[-1]['epoch']!=cfg['epochs']:raise RuntimeError('Incomplete epochs: '+rid)
        value=metrics[-1]['val_macro_f1']
        if not isinstance(value,(int,float)) or not math.isfinite(value):raise RuntimeError('Invalid validation value.')
        rows.append({'run_id':rid,'seed':summary['seed'],'status':'SUCCEEDED','value':value})
    valid=all(r['status']=='SUCCEEDED' for r in rows)
    return {'runs':rows,'mean':statistics.mean(r['value'] for r in rows) if valid else None,'valid':valid}

def candidates(step):
    groups={}
    for row in matrix_rows():
        if row['step_id']==step and row['kind']=='train':groups.setdefault(row['run_id'].rsplit('_s',1)[0],[]).append(row['run_id'])
    output=[]
    for name,ids in groups.items():
        ev=evidence(ids)
        if {r['seed'] for r in ev['runs']}!=set(PILOT_SEEDS):raise RuntimeError('Pilot seeds differ.')
        cfg=read_json(RUNS/ids[0]/'summary.json')['config']
        output.append({'name':name,'config':cfg,**ev})
    return output

def gate(gate_id,status,details,rule,next_action):
    text=f'# {gate_id}\n\n| 字段 | 内容 |\n|---|---|\n| 判定 | {status} |\n| 规则条文 | {rule} |\n| 后续动作 | {next_action} |\n\n```json\n'+json.dumps(details,ensure_ascii=False,indent=2,allow_nan=False)+'\n```\n'
    atomic_text(ROOT/f'logs_v2/gates/{gate_id}.md',text)
    return status!='STOP'

def save_selection(stage,result,selected):
    if selected is not None:
        result['selected']=selected['name']
        result['reference_pilot_runs']=[r['run_id'] for r in selected['runs']]
        result['config']=selected['config'];result['selected_mean']=selected['mean']
        save_config(PILOT/f'incumbent_{stage}.yaml',selected['config'])
    atomic_json(PILOT/f'select_{stage}.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

def pilot(stage):
    current=candidates({'S1':'S2.1','S2':'S2.2','S3':'S2.3'}[stage])
    result={'stage':stage,'candidates':current,'checked_at_utc':utc(),'conclusion':'CONTINUE'}
    if stage=='S1':
        valid=[c for c in current if c['valid']]
        if not valid:
            result['conclusion']='STOP';save_selection(stage,result,None)
            gate('G1','STOP',result,'F09: no valid S1 candidates','Stop dependent steps.');return 2
        highest=max(c['mean'] for c in valid)
        eligible=[c for c in valid if highest-c['mean']<0.001]
        selected=min(eligible,key=lambda c:(c['config']['schedule']!='cosine',c['config']['lr']))
        result['rule']='F05: all within <0.001 of maximum; cosine first, then lowest lr.'
    else:
        prior=read_json(PILOT/('select_'+('S1' if stage=='S2' else 'S2')+'.json'))
        baseline={'name':prior['selected'],'config':prior['config'],**evidence(prior['reference_pilot_runs'])}
        candidate=current[0]
        old={r['seed']:r['value'] for r in baseline['runs']}
        improve=candidate['valid'] and candidate['mean']-baseline['mean']>=0.002 and all(r['value']>=old[r['seed']] for r in candidate['runs'])
        selected=candidate if improve else baseline
        result.update({'baseline':baseline,'adopt':bool(improve),'rule':'Mean gain >=0.002 and neither seed worse; divergence means do not adopt (F09).'})
    save_selection(stage,result,selected);return 0

def freeze():
    started=utc();selected=read_json(PILOT/'select_S3.json')
    ev=evidence(selected['reference_pilot_runs'])
    for rid in selected['reference_pilot_runs']:
        if read_json(RUNS/rid/'summary.json')['config']!=selected['config']:raise RuntimeError('Reference pilot config mismatch.')
    passed=ev['valid'] and ev['mean']>=0.975
    detail={'reference_pilot_runs':selected['reference_pilot_runs'],'evidence':ev,'threshold':0.975}
    gate('G1','PASS' if passed else 'STOP',detail,'G1: pilot mean >=0.975','Freeze protocol' if passed else 'Stop all dependent steps')
    if not passed:return 2
    path=ROOT/'configs/v2/protocol_v2.yaml';certificate=ROOT/'results_v2/PROTOCOL_FROZEN.json'
    if certificate.exists():
        if load_config(path)!=selected['config'] or sha(path)!=read_json(certificate)['protocol_sha256']:raise RuntimeError('Frozen protocol mismatch.')
        return 0
    save_config(path,selected['config'])
    atomic_json(certificate,{'frozen_at_utc':utc(),'protocol_sha256':sha(path),'git_commit':git_commit(),
                             'reference_pilot_runs':selected['reference_pilot_runs'],'pilot_val_mean':ev['mean'],
                             'plan_sha256':sha(ROOT/'docs/exp_plan/01_experiment_plan.md'),
                             'rulings_sha256':sha(ROOT/'logs_v2/steps/approved_rulings.md')})
    record_step('S2.4',started,['python -m v2.select --stage freeze'],[str(path),str(certificate)],'PASS',detail)
    return 0

def baseline():
    current=candidates('S3.1');selected={};excluded=[];details={};failed=[]
    thresholds={'resnet18':0.984,'efficientnet_b0':0.980,'mobilenet_v2':0.970,'shufflenet_v2_x1_0':0.970}
    for arch,threshold in thresholds.items():
        valid=[c for c in current if c['config']['arch']==arch and c['valid']]
        if valid:
            top=max(c['mean'] for c in valid)
            winner=min([c for c in valid if top-c['mean']<0.001],key=lambda c:c['config']['lr'])
            passed=winner['mean']>=threshold
            details[arch]={'selected':winner,'threshold':threshold,'passed':passed}
            if passed:selected[arch]=winner['config']['lr']
        else:passed=False;details[arch]={'selected':None,'threshold':threshold,'passed':False}
        if not passed:
            if arch=='shufflenet_v2_x1_0':excluded.append(arch)
            else:failed.append(arch)
    result={'candidates':current,'decisions':details,'excluded_archs':excluded,'failed_archs':failed,'checked_at_utc':utc()}
    atomic_json(PILOT/'select_baseline.json',result)
    gate('G2','STOP' if failed else 'PASS',result,'G2 architecture thresholds; only ShuffleNet exclusion permitted.','Stop' if failed else 'S6.1')
    if failed:return 2
    atomic_json(PILOT/'baseline_lr.json',selected);return 0

def seeds():
    values={}
    for variant in ('V100','V101','V110','V111'):
        ev=evidence([f'E2_mnv3s_{variant}_s{s}' for s in FORMAL_SEEDS])
        if not ev['valid']:raise RuntimeError('Incomplete formal arm.')
        values[variant]=[r['value'] for r in ev['runs']]
    pooled=math.sqrt(statistics.mean(statistics.variance(v) for v in values.values()))
    result={'values':values,'pooled_sd':pooled,'threshold':0.004,'expand':pooled>0.004,'checked_at_utc':utc()}
    atomic_json(PILOT/'seed_decision.json',result);gate('G3','PASS',result,'F05: sqrt(mean(sample variance ddof=1)), expand iff >0.004','S18.1' if result['expand'] else 'S8.1 after remaining prerequisites')
    record_step('S4.2',utc(),['python -m v2.select --stage seeds'],[str(PILOT/'seed_decision.json')],'PASS',result);return 0

def module_pilot():
    current=candidates('S10.2');frozen=read_json(ROOT/'results_v2/PROTOCOL_FROZEN.json')
    baseline=evidence(frozen['reference_pilot_runs']);full=next(c for c in current if c['name']=='PM_FULL')
    old={r['seed']:r['value'] for r in baseline['runs']}
    passed=full['valid'] and full['mean']-baseline['mean']>=0.003 and all(r['value']>old[r['seed']] for r in full['runs'])
    result={'candidates':current,'baseline':baseline,'passed':bool(passed),'checked_at_utc':utc()}
    atomic_json(PILOT/'module_pilot.json',result);gate('G4','PASS' if passed else 'SKIPPED_BY_GATE',result,'G4: mean +0.003 and both strictly improve','S10.3' if passed else 'Skip E9 and module aliases; continue other P1.')
    return 0

def module_final():
    candidates_=[]
    for index in range(8):
        code='M'+format(index,'03b')
        ids=[(f'E2_mnv3s_V111_s{s}' if index==0 else f'E9_mnv3s_{code}_s{s}') for s in FORMAL_SEEDS]
        ev=evidence(ids)
        if not ev['valid']:raise RuntimeError('Incomplete module arm.')
        candidates_.append({'code':code,'component_count':code.count('1'),**ev})
    best=max(c['mean'] for c in candidates_)
    selected=min([c for c in candidates_ if best-c['mean']<0.001],key=lambda c:(c['component_count'],-c['mean'],c['code']))
    result={'candidates':candidates_,'selected':selected['code'],'components':dict(zip(('ls_stem','msf_head','class_balanced_sampling'),[c=='1' for c in selected['code'][1:]])),
            'rule':'F05: within 0.001, fewest components, highest mean, lexical code; F11 M000 alias.', 'checked_at_utc':utc()}
    atomic_json(PILOT/'module_final.json',result);return 0

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=['S1','S2','S3','freeze','baseline','seeds','g5','module_pilot','module_final','g7','g8'])
    args=parser.parse_args();PILOT.mkdir(parents=True,exist_ok=True)
    if args.stage in ('S1','S2','S3'):return pilot(args.stage)
    if args.stage in ('g5','g7','g8'):
        from .remaining_gates import run_gate
        return run_gate(args.stage)
    return {'freeze':freeze,'baseline':baseline,'seeds':seeds,'module_pilot':module_pilot,'module_final':module_final}[args.stage]()
if __name__=='__main__':sys.exit(main())
