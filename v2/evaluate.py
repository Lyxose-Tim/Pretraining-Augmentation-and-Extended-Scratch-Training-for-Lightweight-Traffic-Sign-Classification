"""Guarded final-checkpoint test evaluation and isolated v1 verification."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score,f1_score,precision_recall_fscore_support
from .common import (ROOT,RUNS,AGG,atomic_json,append_unique,atomic_csv,git_commit,load_config,lock,matrix_rows,
                     read_csv,read_json,require_g0,sha,utc)
from .data import ImageDataset
from .models import from_config

COLUMNS=['run_id','arm_id','exp_id','dataset','view','n','accuracy','macro_f1','final_ckpt_sha256','evaluated_at_utc','git_commit']
CLASS_COLUMNS=['run_id','view','class_id','support','precision','recall','f1']

def passed_step(step):
    path=ROOT/f'logs_v2/steps/{step}.md'
    if not path.exists() or not any(t in path.read_text() for t in ('"status": "PASS"','"status": "STEP_COMPLETE"','判定：PASS')):
        raise RuntimeError('Test access prerequisite not met: '+step)

def guard(run_id,verify=False):
    require_g0()
    if verify:
        passed_step('S1.2')
        if run_id!='V111_s42':raise RuntimeError('S1.3 permits only registered v1 checkpoint.')
        return
    if run_id.startswith(('P_','PB_','PM_','SMOKE')):raise RuntimeError('Pilot and smoke test access prohibited.')
    frozen=ROOT/'results_v2/PROTOCOL_FROZEN.json'
    if not frozen.exists():raise RuntimeError('Protocol not frozen.')
    if sha(ROOT/'configs/v2/protocol_v2.yaml')!=read_json(frozen)['protocol_sha256']:raise RuntimeError('Frozen protocol changed.')
    summary=read_json(RUNS/run_id/'summary.json');exp=summary['exp_id']
    if summary['status']!='SUCCEEDED' or summary['epochs_done']!=summary['config']['epochs']:raise RuntimeError('Incomplete run.')
    if exp in ('E2','E3','E4','E16'):
        for step in ('S4.1','S4.2','S5.1','S6.1','S7.1'):passed_step(step)
        decision=read_json(ROOT/'results_v2/pilot/seed_decision.json')
        if decision['expand']:passed_step('S18.1')
        if exp=='E16' and not decision['expand']:raise RuntimeError('Untriggered E16 forbidden.')
    else:
        passed_step('S9.3');passed_step(summary['step_id'])
    for path in (ROOT/'logs_v2/gates').glob('G*.md'):
        if '| 判定 | STOP |' in path.read_text():raise RuntimeError('Active STOP gate: '+path.name)

def log_access(run_id,mode):
    path=ROOT/'results_v2/test_access_log.csv'
    existing=read_csv(path) if path.exists() else []
    existing.append({'utc':utc(),'run_id':run_id,'git_commit':git_commit(),'command':' '.join(sys.argv),'mode':mode})
    atomic_csv(path,['utc','run_id','git_commit','command','mode'],existing)

def infer(checkpoint,cfg,dataset=None):
    if not torch.cuda.is_available():raise RuntimeError('Registered GPU unavailable.')
    model=from_config(cfg,pretrained=False)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model.load_state_dict(state['model']);model.to('cuda').eval()
    ds=dataset if dataset is not None else ImageDataset(ROOT/cfg['test_manifest'],cfg)
    loader=DataLoader(ds,batch_size=128,shuffle=False,num_workers=4,pin_memory=True)
    ids=[];truth=[];prediction=[];probabilities=[]
    with torch.inference_mode():
        for x,y,sids in loader:
            prob=torch.softmax(model(x.to('cuda',non_blocking=True)),dim=1).cpu().numpy()
            if not np.isfinite(prob).all():raise RuntimeError('Non-finite probabilities.')
            ids.extend(sids);truth.extend(y.numpy().tolist());prediction.extend(prob.argmax(1).tolist());probabilities.append(prob.astype(np.float16))
    if len(set(ids))!=len(ids):raise RuntimeError('Duplicate sample IDs.')
    return {'sample_id':np.array(ids),'y_true':np.array(truth,dtype=np.int64),'y_pred':np.array(prediction,dtype=np.int64),'prob':np.concatenate(probabilities)}

def verify_v1(path,condition=None):
    expected=(ROOT/'results/runs/V111_s42/checkpoints/best.pt').resolve()
    if Path(path).resolve()!=expected:raise RuntimeError('Only preregistered checkpoint allowed.')
    guard('V111_s42',verify=True)
    probe=read_json(ROOT/'results_v2/env_probe.json')
    if sha(expected)!=probe['checkpoint_sha256']:raise RuntimeError('v1 checkpoint changed.')
    cfg=load_config(ROOT/'configs/v2/base.yaml');cfg['test_manifest']='data/manifests/test.csv'
    log_access('V111_s42','verify_v1')
    dataset=None
    if condition:
        if condition!='brightness_0.6':raise RuntimeError('Unregistered S1.3 condition.')
        from .robust import CorruptDataset
        dataset=CorruptDataset(ROOT/cfg['test_manifest'],cfg,condition)
    values=infer(expected,cfg,dataset)
    reference=(ROOT/'results/aggregate/robustness_predictions'/f'V111_s42__{condition}.jsonl') if condition else ROOT/'results/aggregate/predictions/V111_s42.jsonl'
    old={}
    with reference.open() as stream:
        for line in stream:
            row=json.loads(line)
            if row['sample_id'] in old:raise RuntimeError('Duplicate reference ID.')
            old[row['sample_id']]=row
    if set(values['sample_id'])!=set(old):raise RuntimeError('Reference sample set differs.')
    mismatches=[]
    for sid,true,pred in zip(values['sample_id'],values['y_true'],values['y_pred']):
        if int(old[str(sid)]['true_label'])!=int(true):raise RuntimeError('Reference label differs.')
        if int(old[str(sid)]['predicted_label'])!=int(pred):mismatches.append(str(sid))
    result={'mode':'verify_v1','condition':condition or 'clean','run_id':'V111_s42','n':len(values['y_true']),
            'mismatch_count':len(mismatches),'mismatched_sample_ids':mismatches,'threshold':2,
            'status':'PASS' if len(mismatches)<=2 else 'FAIL','checkpoint_sha256':sha(expected),'checked_at_utc':utc()}
    atomic_json(ROOT/'results_v2/verification'/((condition or 'clean')+'.json'),result)
    print(json.dumps(result,indent=2));return 0 if result['status']=='PASS' else 2

def save_npz(path,values):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise RuntimeError('Predictions already exist; overwrite forbidden.')
    tmp=path.with_name(path.stem+'.tmp.npz');np.savez_compressed(tmp,**values);os.replace(tmp,path)

def result_rows(summary,values,stamp):
    cfg=summary['config'];ids=values['sample_id'];truth=values['y_true'];pred=values['y_pred']
    views={'official_full':np.ones(len(ids),dtype=bool)}
    if cfg['dataset']=='gtsrb':
        excluded={r['test']['sample_id'] for r in read_json(ROOT/'results/overlap_allowlist.json')['overlaps']}
        views['nonoverlap']=np.array([sid not in excluded for sid in ids])
        if len(ids)!=12630 or views['nonoverlap'].sum()!=12622:raise RuntimeError('GTSRB view size mismatch.')
    classes=list(range(43)) if cfg['dataset']=='gtsrb' else sorted(set(truth.tolist()))
    results=[];per_class=[]
    for view,mask in views.items():
        y,p=truth[mask],pred[mask]
        results.append({'run_id':summary['run_id'],'arm_id':summary['arm_id'],'exp_id':summary['exp_id'],'dataset':cfg['dataset'],
                        'view':view,'n':int(mask.sum()),'accuracy':float(accuracy_score(y,p)),
                        'macro_f1':float(f1_score(y,p,labels=classes,average='macro',zero_division=0)),
                        'final_ckpt_sha256':summary['final_ckpt_sha256'],'evaluated_at_utc':stamp,'git_commit':git_commit()})
        precision,recall,f1,support=precision_recall_fscore_support(y,p,labels=classes,zero_division=0)
        for i,c in enumerate(classes):per_class.append({'run_id':summary['run_id'],'view':view,'class_id':int(c),
             'support':int(support[i]),'precision':float(precision[i]),'recall':float(recall[i]),'f1':float(f1[i])})
    return results,per_class

def evaluate_run(rid):
    guard(rid);summary=read_json(RUNS/rid/'summary.json');ckpt=RUNS/rid/'checkpoints/final.pt'
    if sha(ckpt)!=summary['final_ckpt_sha256']:raise RuntimeError('Checkpoint hash mismatch.')
    path=ROOT/'results_v2/preds'/f'{rid}__test_clean.npz'
    if path.exists():
        print('SKIP_EXISTING '+rid,flush=True);return
    log_access(rid,'eval');values=infer(ckpt,summary['config']);save_npz(path,values)
    rows,perclass=result_rows(summary,values,utc())
    append_unique(AGG/'test_results.csv',COLUMNS,rows,['run_id','view'])
    append_unique(AGG/'per_class.csv',CLASS_COLUMNS,perclass,['run_id','view','class_id'])
    print('EVALUATED '+rid,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp');parser.add_argument('--verify-v1')
    args=parser.parse_args();os.chdir(ROOT)
    with lock(ROOT/'logs_v2/test_access.lock'):
        if args.verify_v1:return verify_v1(args.verify_v1)
        if not args.exp:parser.error('--exp or --verify-v1 required')
        if not (ROOT/'results_v2/PROTOCOL_FROZEN.json').exists():raise RuntimeError('Protocol not frozen.')
        exps=set(args.exp.split(','));registry=read_json(ROOT/'results_v2/registry.json')
        rows=[r for r in matrix_rows() if r['exp_id'] in exps and r['kind']=='train']
        if not rows:raise RuntimeError('No registered runs.')
        for row in rows:
            if registry.get(row['run_id'],{}).get('status') in ('SKIPPED_BY_GATE','BLOCKED'):continue
            evaluate_run(row['run_id'])
    return 0
if __name__=='__main__':sys.exit(main())
