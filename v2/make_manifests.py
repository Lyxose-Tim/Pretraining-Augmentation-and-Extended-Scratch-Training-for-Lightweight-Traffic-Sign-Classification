"""Create the preregistered leakage-free v2 manifests without modifying v1."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--drop-track')
    group.add_argument('--drop-hashes')
    args = parser.parse_args()
    gate = json.loads((ROOT/'results_v2/g0_repro_comparison.json').read_text())
    if gate['decision'] not in ('PASS_EXACT','PASS_DRIFT','NOT_EVALUATED_PLATFORM'):
        raise RuntimeError('G0 must pass before generating v2 manifests.')
    started = datetime.now(timezone.utc).isoformat()
    source, target = ROOT/'data/manifests', ROOT/'data/manifests_v2'
    allow = json.loads((ROOT/'results/overlap_allowlist.json').read_text())
    hashes = set(allow['overlap_hashes'])
    splits = {}
    for split in ('train','val','test'):
        with (source/(split+'.csv')).open(newline='') as stream:
            reader=csv.DictReader(stream)
            splits[split] = list(reader)
            if split == 'train': columns=reader.fieldnames
    if args.drop_track:
        if args.drop_track != '00014_00023': raise ValueError('Only preregistered track is authorized.')
        removed=[r for r in splits['train'] if r['group_id']==args.drop_track]
    else:
        raise ValueError('The approved protocol removes the entire track; hash-only removal requires explicit preregistration amendment.')
    retained=[r for r in splits['train'] if r['group_id']!=args.drop_track]
    checks={
        'train_rows':len(retained)==32579,'val_rows':len(splits['val'])==6600,
        'test_rows':len(splits['test'])==12630,'removed_rows':len(removed)==30,
        'removed_class14':all(r['label']=='14' for r in removed),
        'removed_overlap_rows':sum(r['sha256'] in hashes for r in removed)==8,
        'zero_train_test_overlap':not ({r['sha256'] for r in retained}&{r['sha256'] for r in splits['test']}),
        'zero_train_val_overlap':not ({r['sha256'] for r in retained}&{r['sha256'] for r in splits['val']}),
    }
    if not all(checks.values()): raise RuntimeError(json.dumps(checks))
    buffer=io.StringIO(newline='')
    writer=csv.DictWriter(buffer,fieldnames=columns);writer.writeheader();writer.writerows(retained)
    contents={'train_v2.csv':buffer.getvalue().encode(),'val.csv':(source/'val.csv').read_bytes(),'test.csv':(source/'test.csv').read_bytes()}
    target.mkdir(parents=True,exist_ok=True)
    for name,content in contents.items():
        path=target/name
        if path.exists() and path.read_bytes()!=content: raise RuntimeError('Existing manifest differs: '+name)
    for name,content in contents.items():
        path=target/name
        if not path.exists():
            temp=path.with_suffix('.csv.tmp');temp.write_bytes(content);temp.replace(path)
    meta={'started_at_utc':started,'finished_at_utc':datetime.now(timezone.utc).isoformat(),
          'command':'python -B -m v2.make_manifests --drop-track '+args.drop_track,
          'rows':{'train_v2':len(retained),'val':len(splits['val']),'test':len(splits['test'])},
          'sha256':{name:sha(target/name) for name in contents},
          'source_sha256':{split:sha(source/(split+'.csv')) for split in splits},
          'removed_sample_ids':[r['sample_id'] for r in removed],'removed_track':args.drop_track,
          'class14_train_rows_before':sum(r['label']=='14' for r in splits['train']),
          'class14_train_rows_after':sum(r['label']=='14' for r in retained),'checks':checks}
    (target/'manifest_meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    (ROOT/'logs_v2/steps/S0.4.md').write_text('# S0.4 生成 v2 数据清单\n\n判定：PASS。\n\n```json\n'+json.dumps(meta,ensure_ascii=False,indent=2)+'\n```\n')
    print(json.dumps(meta,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
