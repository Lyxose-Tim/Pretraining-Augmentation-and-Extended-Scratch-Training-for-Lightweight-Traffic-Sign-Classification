"""Render registered P1 figures using only the five formal seeds in E2 references.
Run only after aggregate/stats/efficiency are complete. Does not modify v2 code.
"""
import sys
from pathlib import Path
ROOT=Path('/root/experiments/traffic_signs')
sys.path.insert(0,str(ROOT))
import pandas as pd
from v2 import figures
from v2.common import atomic_json,sha,utc
_original_summary=figures.summary

def formal_p1_summary():
    summary=_original_summary()
    formal=figures.frame('summary_formal5.csv').query("view == 'official_full'")
    if len(formal)!=8 or not (formal['n_seeds']==5).all():
        raise RuntimeError('P1 requires all eight E2 references from five formal seeds.')
    original_e2=summary[summary['exp_id']=='E2']
    if set(original_e2['arm_id'])!=set(formal['arm_id']):
        raise RuntimeError('E2 reference arm sets do not match')
    replacement=pd.concat([summary[summary['exp_id']!='E2'],formal],ignore_index=True)
    evidence={'checked_at_utc':utc(),'purpose':'Use five formal seeds for P1 E2 references per approved F04','replacement_exp_id':'E2','replacement_arm_ids':formal['arm_id'].tolist(),'original_n_seeds':dict(zip(original_e2['arm_id'],original_e2['n_seeds'].astype(int))),'replacement_n_seeds':5,'summary_by_arm_sha256':sha(ROOT/'results_v2/aggregate/summary_by_arm.csv'),'summary_formal5_sha256':sha(ROOT/'results_v2/aggregate/summary_formal5.csv'),'original_summary_unchanged':True,'scope':'In-memory figures.summary override only; non-E2 rows unchanged'}
    atomic_json(ROOT/'logs_v2/support/p1_figures_formal5_provenance.json',evidence)
    return replacement

if __name__=='__main__':
    figures.summary=formal_p1_summary
    sys.argv=[__file__,'--phase','P1']
    raise SystemExit(figures.main())
