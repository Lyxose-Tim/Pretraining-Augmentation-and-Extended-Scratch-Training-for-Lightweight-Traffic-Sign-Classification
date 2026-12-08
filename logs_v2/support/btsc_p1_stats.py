"""Run registered statistics, deriving dataset metadata from actual comparison arms.
Only contrasts.csv dataset cells may change; all numerical values stay intact.
"""
import hashlib,json,sys
from pathlib import Path
ROOT=Path('/root/experiments/traffic_signs');sys.path.insert(0,str(ROOT))
from v2 import stats
from v2.common import atomic_json,read_csv,sha,utc
_original_atomic_csv=stats.atomic_csv

def corrected_atomic_csv(path,columns,rows):
    if Path(path).resolve()!=(ROOT/'results_v2/aggregate/contrasts.csv').resolve():
        return _original_atomic_csv(path,columns,rows)
    specs=stats.definitions(True);specs+=stats.exploratory(specs)
    weights={item[0]:item[3] for item in specs}
    datasets={}
    for row in read_csv(ROOT/'results_v2/aggregate/test_results.csv'):
        datasets.setdefault(row['arm_id'],set()).add(row['dataset'])
    rows=list(rows)
    invariant=lambda values:hashlib.sha256(json.dumps([{k:v for k,v in row.items() if k!='dataset'} for row in values],sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    before=invariant(rows);corrected=[];changes=[]
    for row in rows:
        arms=weights[row['contrast_id']]
        actual=set()
        for arm in arms:
            if arm not in datasets:raise RuntimeError('Cannot infer dataset from missing evaluated arm: '+arm)
            actual.update(datasets[arm])
        if not arms:actual={'gtsrb'}  # F11 M000 alias: no comparison, GTSRB module context.
        if len(actual)!=1:raise RuntimeError('Contrast spans inconsistent datasets: '+row['contrast_id'])
        dataset=actual.pop();out=dict(row);out['dataset']=dataset;corrected.append(out)
        if row['dataset']!=dataset:changes.append({'contrast_id':row['contrast_id'],'old_dataset':row['dataset'],'new_dataset':dataset,'comparison_arms':list(arms)})
    after=invariant(corrected)
    if before!=after:raise RuntimeError('Unexpected numerical/statistical modification')
    _original_atomic_csv(path,columns,corrected)
    atomic_json(ROOT/'logs_v2/support/p1_stats_dataset_provenance.json',{'checked_at_utc':utc(),'purpose':'Derive dataset from evaluated comparison arms, including exploratory accuracy contrasts','changes':changes,'all_fields_except_dataset_sha256_before':before,'all_fields_except_dataset_sha256_after':after,'numerical_values_unchanged':True,'test_results_sha256':sha(ROOT/'results_v2/aggregate/test_results.csv'),'contrasts_sha256':sha(path)})

if __name__=='__main__':
    stats.atomic_csv=corrected_atomic_csv
    sys.argv=[__file__,'--family','all']
    raise SystemExit(stats.main())
