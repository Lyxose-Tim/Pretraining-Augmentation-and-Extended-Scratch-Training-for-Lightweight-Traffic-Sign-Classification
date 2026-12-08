"""G5 result consistency, G7 dataset checks, and G8 calendar rules."""
from collections import defaultdict
from datetime import datetime, timezone
from .common import ROOT,AGG,PILOT,atomic_json,read_csv,read_json,record_step,utc
from .select import gate

def run_gate(stage):
    if stage=='g5':return g5()
    if stage=='g7':return g7()
    if stage=='g8':return g8()
    raise ValueError(stage)

def g5():
    started=utc();tests=read_csv(AGG/'test_results.csv');runs=read_csv(AGG/'runs.csv')
    run_index={r['run_id']:r for r in runs};byrun=defaultdict(dict)
    for row in tests:
        if row['view'] in byrun[row['run_id']]:raise RuntimeError('Duplicate test view.')
        byrun[row['run_id']][row['view']]=row
    checks={'a':True,'b':True,'c':True,'d':True,'e':True};details={}
    means=defaultdict(lambda:{'val':[],'test':[]})
    for rid,views in byrun.items():
        run=run_index[rid]
        if run['dataset']!='gtsrb':continue
        correct=set(views)=={'official_full','nonoverlap'} and int(views['official_full']['n'])==12630 and int(views['nonoverlap']['n'])==12622
        checks['a'] &= correct
        if not correct:continue
        checks['b'] &= abs(float(views['official_full']['macro_f1'])-float(views['nonoverlap']['macro_f1']))<=0.0005
        if run['exp_id'] in ('E2','E16','E4') and run['pretrained'].lower() in ('true','1'):
            arm=run['arm_id'].replace('E16_','E2_',1)
            means[arm]['val'].append(float(run['final_val_macro_f1']));means[arm]['test'].append(float(views['official_full']['macro_f1']))
    # G5 must reject missing evaluated runs, not only malformed rows that exist.
    expected={r['run_id'] for r in runs if r['exp_id'] in ('E2','E3','E4','E16') and r['status']=='SUCCEEDED'}
    checks['a'] &= bool(expected) and expected.issubset(byrun)
    missing_runs=sorted(expected-set(byrun))
    import statistics
    for arm,values in means.items():
        delta=abs(statistics.mean(values['val'])-statistics.mean(values['test']))
        checks['c'] &= delta<=0.02;details[arm]={'val_mean':statistics.mean(values['val']),'test_mean':statistics.mean(values['test']),'difference':delta}
    sanity=read_json(ROOT/'results_v2/runs/E5_mnv3s_V111_labelshuffle_s42/summary.json')
    checks['d']=sanity['status']=='SUCCEEDED' and sanity['epochs_done']==10 and sanity['final_val_acc']<=0.10
    values=[float(r['macro_f1']) for r in tests if r['run_id'].startswith('E2_mnv3s_V111_') and r['view']=='official_full']
    checks['e']=len(values)==5 and statistics.mean(values)>=0.9635
    payload={'checks':checks,'arm_means':details,'sanity_val_acc':sanity['final_val_acc'],
             'V111_test_macro_f1_mean':statistics.mean(values) if values else None,'v1_floor':0.9635,
             'missing_runs':missing_runs,'expected_P0_runs':len(expected),'evaluated_runs':len(byrun),'checked_at_utc':utc()}
    atomic_json(PILOT/'select_g5.json',payload);passed=all(checks.values())
    gate('G5','PASS' if passed else 'STOP',payload,'04_risk_and_gates.md G5 a–e','S8.2' if passed else 'Stop; do not change protocol or reevaluate.')
    record_step('S8.1',started,['python -m v2.select --stage g5'],[str(PILOT/'select_g5.json')],'PASS' if passed else 'STOP',payload)
    return 0 if passed else 2

def g7():
    meta=read_json(ROOT/'data/manifests_v2/btsc_meta.json')
    checks={'train_classes':meta['train_classes']==62,'test_classes':meta['test_classes']==62,
            'images_readable':meta['bad_images']==0,'overlap_recorded':'train_test_overlap_before' in meta}
    passed=all(checks.values());result={'checks':checks,'meta':meta,'checked_at_utc':utc()}
    atomic_json(PILOT/'select_g7.json',result)
    gate('G7','PASS' if passed else 'BLOCKED',result,'G7: 62 classes in each split; all images readable.','S14.2' if passed else 'E13 blocked; continue other experiments.')
    return 0 if passed else 2

def g8():
    today=datetime.now(timezone.utc).date()
    def passed(step):
        p=ROOT/f'logs_v2/steps/{step}.md'
        return p.exists() and any(x in p.read_text(encoding='utf-8') for x in ('"status": "PASS"','"status": "STEP_COMPLETE"'))
    phase='ALL_P1';stop=False
    if today.month==11 and today.day>=28 or today.month==12:
        if not passed('S9.3'):phase='P1_E9_E10_ONLY'
    if today.month==12 and today.day>=9:phase='NO_NEW_ARMS'
    if today.month==12 and today.day>=15:stop=True;phase='STOP_ALL_TRAINING'
    result={'phase':phase,'stop_all_training':stop,
            'drop_order':['E12','E11','E13','E10','E9'],'checked_at_utc':utc()}
    atomic_json(PILOT/'select_g8.json',result)
    gate('G8','STOP' if stop else 'PASS',result,'04_risk_and_gates.md §2 calendar gates',phase)
    return 2 if stop else 0
