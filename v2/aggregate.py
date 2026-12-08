"""Rebuild registered CSVs from run metadata and immutable predictions."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys
import numpy as np
from scipy.stats import t as tdist
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from .common import (ROOT,RUNS,AGG,FORMAL_SEEDS,EXTRA_SEEDS,ANALYSIS_SEED,atomic_csv,atomic_text,read_csv,read_json,matrix_rows)
from .evaluate import result_rows,COLUMNS,CLASS_COLUMNS

def columns(section):
    text=(ROOT/'docs/exp_plan/03_result_schema.md').read_text()
    part=text.split('### '+section+' ',1)[1]
    return [item.strip() for item in re.search(r'`([^`\n]+,[^`\n]+)`',part).group(1).split(',')]

def metrics(y,p,classes):
    return float(accuracy_score(y,p)),float(f1_score(y,p,labels=classes,average='macro',zero_division=0))

def bootstrap(values,classes,draws):
    y,p=values['y_true'],values['y_pred']
    # Keep predictions outside the scored class set: they contribute false
    # negatives to scored classes even when their own class has no test support.
    scored_classes=list(classes)
    extra_classes=sorted((set(y.tolist())|set(p.tolist()))-set(scored_classes))
    all_classes=scored_classes+extra_classes
    mapping={c:i for i,c in enumerate(all_classes)};k=len(all_classes)
    code=np.array([mapping[int(a)]*k+mapping[int(b)] for a,b in zip(y,p)],dtype=np.int32)
    result=np.empty(len(draws))
    for index,draw in enumerate(draws):
        matrix=np.bincount(code[draw],minlength=k*k).reshape(k,k)
        denominator=matrix.sum(0)+matrix.sum(1)
        result[index]=np.divide(2*np.diag(matrix),denominator,out=np.zeros(k),where=denominator>0)[:len(scored_classes)].mean()
    return result

def stratified_draws(y):
    rng=np.random.default_rng(ANALYSIS_SEED)
    groups=[np.flatnonzero(y==c) for c in np.unique(y)]
    return np.concatenate([rng.choice(g,size=(2000,len(g)),replace=True) for g in groups],axis=1).astype(np.int32)

def interval(values):
    a=np.asarray(values,dtype=float);sd=float(a.std(ddof=1));mean=float(a.mean())
    half=float(tdist.ppf(.975,len(a)-1)*sd/np.sqrt(len(a)))
    return mean,sd,mean-half,mean+half

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.parse_args();os.chdir(ROOT);AGG.mkdir(parents=True,exist_ok=True)
    matrix=matrix_rows();metadata={r['run_id']:r for r in matrix}
    summaries={p.parent.name:read_json(p) for p in RUNS.glob('*/summary.json')}
    records=[]
    for rid,s in summaries.items():
        row={c:'' for c in columns('3.1')};cfg=s['config'];meta=metadata[rid]
        row.update({k:v for k,v in s.items() if k in row});row.update({k:v for k,v in cfg.items() if k in row})
        row.update(priority=meta['priority'],is_pilot=int(rid.startswith(('P_','PB_','PM_'))),
                   variant=next((x for x in rid.split('_') if re.fullmatch(r'(V[01]{3}(?:x3)?|M[01]{3}|R[1245]|T[02]|FULL)',x)),''),epochs=cfg['epochs'])
        records.append(row)
    atomic_csv(AGG/'runs.csv',columns('3.1'),records)
    old_test={(r['run_id'],r['view']):r for r in read_csv(AGG/'test_results.csv')} if (AGG/'test_results.csv').exists() else {}
    access=read_csv(ROOT/'results_v2/test_access_log.csv') if (ROOT/'results_v2/test_access_log.csv').exists() else []
    called={r['run_id'] for r in access if r['mode']=='eval'}
    all_results=[];all_classes=[];predictions={}
    for rid,s in summaries.items():
        if s['status']!='SUCCEEDED' or rid.startswith(('P_','PB_','PM_')) or s['exp_id'] in ('E0','E1','E1b','E5'):continue
        path=ROOT/'results_v2/preds'/f'{rid}__test_clean.npz'
        if not path.exists():
            if rid in called:raise RuntimeError('Evaluated run lacks predictions: '+rid)
            continue
        with np.load(path) as saved:values={k:saved[k] for k in saved.files}
        order=np.argsort(values['sample_id']);values={k:v[order] for k,v in values.items()}
        predictions[rid]=values
        stamp=old_test.get((rid,'official_full'),{}).get('evaluated_at_utc','')
        if not stamp:
            matching=[r['utc'] for r in access if r['run_id']==rid and r['mode']=='eval']
            if not matching:raise RuntimeError('Prediction lacks access provenance: '+rid)
            stamp=matching[0]
        rows,perclass=result_rows(s,values,stamp)
        for row in rows:
            old=old_test.get((rid,row['view']))
            if old and any(abs(float(old[k])-row[k])>1e-9 for k in ('accuracy','macro_f1')):raise RuntimeError('Prediction metric mismatch.')
            if old:row['git_commit']=old['git_commit']
        all_results.extend(rows);all_classes.extend(perclass)
    if all_results:
        atomic_csv(AGG/'test_results.csv',COLUMNS,all_results);atomic_csv(AGG/'per_class.csv',CLASS_COLUMNS,all_classes)
    test_index={(r['run_id'],r['view']):r for r in all_results}
    expected=defaultdict(list)
    for r in matrix:
        if r['kind']=='train' and r['exp_id'] not in ('E0','E1','E1b','E5','E16') and not r['run_id'].startswith(('P_','PB_','PM_')):
            expected[r['run_id'].rsplit('_s',1)[0]].append(r['run_id'])
    # F04: E16 extends E2 arms; keep a separate five-seed view for T2.
    formal_expected={arm:list(ids) for arm,ids in expected.items()}
    decision_path=ROOT/'results_v2/pilot/seed_decision.json'
    if decision_path.exists() and read_json(decision_path)['expand']:
        for row in matrix:
            if row['kind']=='train' and row['exp_id']=='E16':
                arm=row['run_id'].rsplit('_s',1)[0].replace('E16_','E2_',1)
                expected[arm].append(row['run_id'])
    incomplete=[];arm_rows=[];formal_rows=[];boot_cache={};draw_cache={} 
    allow=read_json(ROOT/'results/overlap_allowlist.json')
    excluded={r['test']['sample_id'] for r in allow['overlaps']}
    for arm,ids in expected.items():
        if any(rid not in predictions for rid in ids):
            incomplete.append(arm+': missing completed/evaluated seeds '+','.join(rid for rid in ids if rid not in predictions));continue
        ss=[summaries[rid] for rid in ids];cfg=ss[0]['config'];views=('official_full','nonoverlap') if cfg['dataset']=='gtsrb' else ('official_full',)
        for view in views:
            boots=[];aggregate_cm=None
            for rid in ids:
                values=predictions[rid]
                mask=np.ones(len(values['sample_id']),bool) if view=='official_full' else np.array([sid not in excluded for sid in values['sample_id']])
                values={k:v[mask] for k,v in values.items()}
                classes=list(range(43)) if cfg['dataset']=='gtsrb' else sorted(set(values['y_true'].tolist()))
                key=(cfg['dataset'],view)
                if key not in draw_cache:draw_cache[key]=(values['sample_id'],values['y_true'],stratified_draws(values['y_true']))
                sample_ids,y,draws=draw_cache[key]
                if not np.array_equal(sample_ids,values['sample_id']) or not np.array_equal(y,values['y_true']):raise RuntimeError('Bootstrap sample alignment mismatch.')
                b=bootstrap(values,classes,draws);boots.append(b);boot_cache[rid+'__'+view]=b
                cm=confusion_matrix(values['y_true'],values['y_pred'],labels=list(range(cfg['num_classes'])))
                aggregate_cm=cm if aggregate_cm is None else aggregate_cm+cm
            macro=interval([test_index[rid,view]['macro_f1'] for rid in ids]);acc=interval([test_index[rid,view]['accuracy'] for rid in ids])
            vals=[s['final_val_macro_f1'] for s in ss]
            vmean=float(np.mean(vals)) if cfg['val_manifest'] else '';vsd=float(np.std(vals,ddof=1)) if cfg['val_manifest'] else ''
            boot=np.mean(boots,axis=0);low,high=np.quantile(boot,[.025,.975])
            row=dict(zip(columns('3.6'),[arm,ss[0]['exp_id'],cfg['dataset'],view,cfg['arch'],
                 next((r['variant'] for r in records if r['run_id']==ids[0]),''),len(ids),';'.join(str(s['seed']) for s in ss),vmean,vsd,
                 *macro,*acc,float(low),float(high),ss[0]['params'],float(np.mean([s['train_seconds'] for s in ss]))]))
            arm_rows.append(row)
            if view=='official_full':
                np.save(AGG/f'confusion_{arm}.npy',aggregate_cm)
                if arm=='E2_mnv3s_V111':
                    formal_cm=sum(confusion_matrix(predictions[rid]['y_true'],predictions[rid]['y_pred'],labels=list(range(43))) for rid in formal_expected[arm])
                    np.save(AGG/'confusion_E2_mnv3s_V111_formal5.npy',formal_cm)
            if ss[0]['exp_id']=='E2':
                formal_ids=formal_expected[arm]
                fm=interval([test_index[rid,view]['macro_f1'] for rid in formal_ids])
                fa=interval([test_index[rid,view]['accuracy'] for rid in formal_ids])
                fs=[summaries[rid] for rid in formal_ids]
                fb=np.mean([boot_cache[rid+'__'+view] for rid in formal_ids],axis=0)
                fl,fh=np.quantile(fb,[.025,.975])
                formal_rows.append(dict(zip(columns('3.6'),[arm,ss[0]['exp_id'],cfg['dataset'],view,cfg['arch'],row['variant'],
                    len(formal_ids),';'.join(str(x['seed']) for x in fs),float(np.mean([x['final_val_macro_f1'] for x in fs])),
                    float(np.std([x['final_val_macro_f1'] for x in fs],ddof=1)),*fm,*fa,float(fl),float(fh),ss[0]['params'],
                    float(np.mean([x['train_seconds'] for x in fs]))])))
    if arm_rows:atomic_csv(AGG/'summary_by_arm.csv',columns('3.6'),arm_rows)
    if formal_rows:atomic_csv(AGG/'summary_formal5.csv',columns('3.6'),formal_rows)
    if boot_cache:
        temp=AGG/'bootstrap_cache.tmp.npz';np.savez_compressed(temp,**boot_cache);os.replace(temp,AGG/'bootstrap_cache.npz')
    atomic_text(ROOT/'logs_v2/incomplete.md','# 未完成配置\n\n'+'\n'.join('- '+x for x in incomplete)+'\n')
    robust_rows=read_csv(AGG/'robustness.csv') if (AGG/'robustness.csv').exists() else []
    byrun=defaultdict(list)
    for row in robust_rows:byrun[row['run_id']].append(row)
    robust_summary=[]
    for rid,rows in byrun.items():
        if len(rows)!=17:continue
        levels=defaultdict(list)
        for row in rows:levels[(row['family'],float(row['level']))].append(float(row['macro_f1']))
        levelmeans={k:float(np.mean(v)) for k,v in levels.items()}
        ins=[v for (family,level),v in levelmeans.items() if family in ('brightness','contrast') and level in (.8,1.2)]
        outs=[v for (family,level),v in levelmeans.items() if not(family in ('brightness','contrast') and level in (.8,1.2))]
        if len(ins)!=4 or len(outs)!=10:raise RuntimeError('Corruption levels incomplete.')
        clean=test_index[rid,'official_full']['macro_f1'];out=float(np.mean(outs))
        robust_summary.append(dict(zip(columns('3.5'),[rid,summaries[rid]['arm_id'],clean,float(np.mean(ins)),out,1-out/clean,
            *[float(np.mean([v for (f,_),v in levelmeans.items() if f==family])) for family in ('brightness','contrast','blur','noise')]])))
    if robust_summary:atomic_csv(AGG/'robustness_summary.csv',columns('3.5'),robust_summary)
    print(json.dumps({'runs':len(records),'evaluated_runs':len(predictions),'complete_arm_views':len(arm_rows),'incomplete_arms':len(incomplete)}))
    return 0
if __name__=='__main__':sys.exit(main())
