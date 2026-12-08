"""Registered paired seed-level contrasts, Holm correction, and image bootstrap."""
import argparse
from collections import defaultdict
import json
import math
import os
import sys
import numpy as np
from scipy import stats
from .common import ROOT,RUNS,AGG,FORMAL_SEEDS,EXTRA_SEEDS,atomic_csv,read_csv,read_json
from .aggregate import columns,stratified_draws,bootstrap


def definitions(all_families=False):
    a=lambda v:'E2_mnv3s_'+v
    specs=[('H1','primary','C2',{a('V100'):1,a('V000'):-1},'macro_f1'),
           ('H2','primary','C2',{a('V100'):1,'E3_mnv3s_V000x3':-1},'macro_f1'),
           ('H3','primary','C3',{a('V110'):.5,a('V111'):.5,a('V100'):-.5,a('V101'):-.5},'macro_f1'),
           ('H4','primary','C3',{a('V101'):.5,a('V111'):.5,a('V100'):-.5,a('V110'):-.5},'macro_f1'),
           ('H5','primary','C3',{a('V111'):1,a('V110'):-1,a('V101'):-1,a('V100'):1},'macro_f1'),
           ('H6','primary','C3',{a('V111'):1,a('V100'):-1},'macro_f1'),
           ('H7','primary','C4',{a('V111'):1,a('V100'):-1},'mF1_out')]
    if not all_families:return specs
    module_path=ROOT/'results_v2/pilot/module_pilot.json'
    module_enabled=module_path.exists() and read_json(module_path)['passed']
    if module_enabled:
        chosen=read_json(ROOT/'results_v2/pilot/module_final.json')['selected']
        arm=lambda code:a('V111') if code=='M000' else 'E9_mnv3s_'+code
        specs.append(('M_FINAL','module','C6',{} if chosen=='M000' else {arm(chosen):1,arm('M000'):-1},'macro_f1'))
        for bit,label in enumerate(('L','M','C')):
            weights={arm('M'+format(i,'03b')):(.25 if format(i,'03b')[bit]=='1' else -.25) for i in range(8)}
            specs.append(('M_'+label,'module','C6',weights,'macro_f1'))
    for variant in ('R1','R2','R4','R5'):specs.append(('A_'+variant,'aug_decomp','C3',{'E10_mnv3s_'+variant:1,a('V100'):-1},'macro_f1'))
    for arch in ('resnet18','mobilenet_v2'):
        family='cross_backbone_'+arch
        specs.extend([(arch+'_P',family,'C7',{'E11_'+arch+'_V100':1,'E11_'+arch+'_V000':-1},'macro_f1'),
                      (arch+'_AB',family,'C7',{'E4_'+arch+'_V111':1,'E11_'+arch+'_V100':-1},'macro_f1')])
    specs.append(('BT_AB','btsc','C8',{'E13_btsc_mnv3s_V111':1,'E13_btsc_mnv3s_V100':-1},'macro_f1'))
    if module_enabled and read_json(ROOT/'results_v2/pilot/module_final.json')['selected']!='M000':
        specs.append(('BT_MODULE','btsc','C8',{'E13_btsc_mnv3s_FULL':1,'E13_btsc_mnv3s_V111':-1},'macro_f1'))
    return specs


def exploratory(specs):
    a=lambda v:'E2_mnv3s_'+v
    extra=[(name+'_ACC','exploratory',claim,weights,'accuracy') for name,family,claim,weights,metric in specs if metric=='macro_f1' and weights]
    extra.extend([('P0_GEOMETRY','exploratory','C3',{a('V010'):.5,a('V011'):.5,a('V000'):-.5,a('V001'):-.5},'macro_f1'),
                  ('P0_PHOTOMETRIC','exploratory','C3',{a('V001'):.5,a('V011'):.5,a('V000'):-.5,a('V010'):-.5},'macro_f1'),
                  ('P0_INTERACTION','exploratory','C3',{a('V011'):1,a('V010'):-1,a('V001'):-1,a('V000'):1},'macro_f1'),
                  ('P_AB','exploratory','C2',{a('V111'):1,a('V011'):-1},'macro_f1'),
                  ('P_AB_BUDGET','exploratory','C2',{a('V111'):1,'E3_mnv3s_V011x3':-1},'macro_f1')])
    for arch in ('resnet18','mobilenet_v2','efficientnet_b0','shufflenet_v2_x1_0'):
        extra.append(('MAIN_VS_'+arch,'exploratory','C5',{a('V111'):1,'E4_'+arch+'_V111':-1},'macro_f1'))
    return extra


def seed_test(diffs):
    diffs=np.asarray(diffs,dtype=float);n=len(diffs);mean=float(diffs.mean());sd=float(diffs.std(ddof=1));df=n-1
    if sd==0:t=0. if mean==0 else math.copysign(math.inf,mean);p=1. if mean==0 else 0.;dz=0. if mean==0 else math.copysign(math.inf,mean)
    else:
        t=float(stats.ttest_1samp(diffs,0).statistic);p=float(stats.ttest_1samp(diffs,0).pvalue);dz=mean/sd
    half=float(stats.t.ppf(.975,df)*sd/math.sqrt(n))
    return {'n':n,'diffs':';'.join(repr(float(x)) for x in diffs),'mean_diff':mean,'sd_diff':sd,'t':t,'df':df,'p_raw':p,
            'ci_low':mean-half,'ci_high':mean+half,'dz':dz}


def holm(rows):
    groups=defaultdict(list)
    for row in rows:
        if row['family']!='exploratory' and row['p_raw']!='':groups[row['family']].append(row)
    for family,group in groups.items():
        ordered=sorted(group,key=lambda r:r['p_raw']);running=0.
        for rank,row in enumerate(ordered):
            running=max(running,min(1.,(len(group)-rank)*row['p_raw']))
            row['p_holm']=running;row['significant_holm']=int(running<.05)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--family',choices=['primary','all'],required=True)
    args=parser.parse_args();os.chdir(ROOT)
    tests=read_csv(AGG/'test_results.csv');index={r['run_id']:r for r in tests if r['view']=='official_full'}
    robust={r['run_id']:r for r in read_csv(AGG/'robustness_summary.csv')} if (AGG/'robustness_summary.csv').exists() else {}
    expand=read_json(ROOT/'results_v2/pilot/seed_decision.json')['expand'];specs=definitions(args.family=='all');specs+=exploratory(specs)
    rows=[];boot_cache={};draw_cache={}
    if (AGG/'bootstrap_cache.npz').exists():
        with np.load(AGG/'bootstrap_cache.npz') as saved:boot_cache={k:saved[k] for k in saved.files}
    def rid_for(arm,seed):
        if seed in EXTRA_SEEDS and arm.startswith('E2_'):return arm.replace('E2_','E16_',1)+'_s'+str(seed)
        return arm+'_s'+str(seed)
    def boot_run(rid,metric):
        key=rid+'__official_full' if metric=='macro_f1' else rid+'__'+metric
        if key in boot_cache:return boot_cache[key]
        cleanpath=ROOT/'results_v2/preds'/f'{rid}__test_clean.npz'
        with np.load(cleanpath) as data:values={k:data[k] for k in data.files}
        order=np.argsort(values['sample_id']);values={k:v[order] for k,v in values.items()}
        dataset=index[rid]['dataset'];classes=list(range(43)) if dataset=='gtsrb' else sorted(set(values['y_true'].tolist()))
        if dataset not in draw_cache:draw_cache[dataset]=(values['sample_id'],values['y_true'],stratified_draws(values['y_true']))
        ids,y,draws=draw_cache[dataset]
        if not np.array_equal(ids,values['sample_id']) or not np.array_equal(y,values['y_true']):raise RuntimeError('Bootstrap alignment mismatch.')
        if metric=='accuracy':result=np.mean((values['y_true']==values['y_pred'])[draws],axis=1)
        elif metric=='macro_f1':result=bootstrap(values,classes,draws)
        else:
            from .robust import CONDITIONS
            bylevel=defaultdict(list)
            for condition in CONDITIONS:
                parts=condition.split('_');level=float(parts[1])
                if parts[0] in ('brightness','contrast') and level in (.8,1.2):continue
                with np.load(ROOT/'results_v2/robust_preds'/f'{rid}__{condition}.npz') as saved:corrupted={k:saved[k] for k in saved.files}
                order=np.argsort(corrupted['sample_id']);corrupted={k:v[order] for k,v in corrupted.items()}
                if not np.array_equal(ids,corrupted['sample_id']):raise RuntimeError('Corruption bootstrap alignment mismatch.')
                bylevel[(parts[0],level)].append(bootstrap(corrupted,classes,draws))
            if len(bylevel)!=10:raise RuntimeError('Out-of-range conditions incomplete.')
            result=np.mean([np.mean(v,axis=0) for v in bylevel.values()],axis=0)
        boot_cache[key]=result;return result
    for name,family,claim,weights,metric in specs:
        seeds=FORMAL_SEEDS+EXTRA_SEEDS if expand and name in ('H3','H4','H5','H6','H7') else FORMAL_SEEDS
        row={k:'' for k in columns('3.7')};row.update(contrast_id=name,family=family,is_primary=int(family=='primary'),claim=claim,
             definition=' + '.join(str(coef)+'*'+arm for arm,coef in weights.items()),metric=metric,dataset='btsc' if family=='btsc' or any(arm.startswith('E13_') for arm in weights) else 'gtsrb',view='official_full')
        if not weights:
            row['definition']='F11: M000 selected; comparison is an alias; no inferential test.';rows.append(row);continue
        missing=[rid_for(arm,seed) for arm in weights for seed in seeds if rid_for(arm,seed) not in index or (metric=='mF1_out' and rid_for(arm,seed) not in robust)]
        if missing:
            if family=='primary':raise RuntimeError('Missing preregistered primary evidence: '+','.join(missing))
            row['definition']+='; NOT_EVALUATED: missing or gate-skipped complete arm';rows.append(row);continue
        diffs=[]
        for seed in seeds:
            diffs.append(sum(coef*float((robust if metric=='mF1_out' else index)[rid_for(arm,seed)][metric]) for arm,coef in weights.items()))
        row.update(seed_test(diffs))
        boots=sum(coef*np.mean([boot_run(rid_for(arm,s),metric) for s in seeds],axis=0) for arm,coef in weights.items())
        row['boot_ci_low'],row['boot_ci_high']=map(float,np.quantile(boots,[.025,.975]));rows.append(row)
    holm(rows);atomic_csv(AGG/'contrasts.csv',columns('3.7'),rows)
    for row in rows:
        if row['family']=='primary':print(row['contrast_id'],row['mean_diff'],row['ci_low'],row['ci_high'],row['p_holm'])
    return 0
if __name__=='__main__':sys.exit(main())
