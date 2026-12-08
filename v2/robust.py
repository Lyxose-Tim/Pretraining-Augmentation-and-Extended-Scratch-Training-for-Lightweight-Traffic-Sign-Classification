"""Preregistered corruption evaluation; corrupt() copied verbatim from v1."""
import argparse
import hashlib
import os
import sys
import numpy as np
from PIL import Image,ImageEnhance,ImageFilter
from .common import ROOT,RUNS,AGG,append_unique,read_json,read_csv,matrix_rows,lock,sha
from .data import ImageDataset
from .evaluate import guard,log_access,infer,save_npz,verify_v1
from sklearn.metrics import accuracy_score,f1_score

def corrupt(img,c,seed):
 if c=='clean': return img
 if c.startswith('brightness_'): return ImageEnhance.Brightness(img).enhance(float(c.split('_')[1]))
 if c.startswith('contrast_'): return ImageEnhance.Contrast(img).enhance(float(c.split('_')[1]))
 if c.startswith('blur_'): return img.filter(ImageFilter.GaussianBlur(float(c.split('_')[1])))
 if c.startswith('noise_'):
  bits=c.split('_'); std=float(bits[1]); fixed=int(bits[2].replace('seed','')) if len(bits)>2 else seed
  a=np.asarray(img).astype(np.float32)/255.; a=np.clip(a+np.random.default_rng(fixed + seed).normal(0,std,a.shape),0,1); return Image.fromarray(np.uint8(a*255))
 raise ValueError(c)

CONDITIONS=([f'{family}_{value}' for family in ('brightness','contrast') for value in (0.6,0.8,1.2,1.4)]
            +[f'blur_{value}' for value in (0.5,1.0,1.5)]
            +[f'noise_{value}_seed{seed}' for value in (0.01,0.03,0.05) for seed in (11,23)])
COLUMNS=['run_id','arm_id','condition','family','level','noise_seed','in_range','n','accuracy','macro_f1']

class CorruptDataset(ImageDataset):
    def __init__(self,manifest,cfg,condition):
        super().__init__(manifest,cfg)
        self.condition=condition
    def __getitem__(self,i):
        r=self.rows[i]
        seed=int(hashlib.sha256((r['sample_id']+'|'+self.condition).encode()).hexdigest()[:8],16)
        with Image.open(r['path']) as image:x=self.transform(corrupt(image.convert('RGB'),self.condition,seed))
        return x,int(r['label']),r['sample_id']

def run_condition(rid,condition):
    guard(rid)
    summary=read_json(RUNS/rid/'summary.json');cfg=summary['config']
    path=ROOT/'results_v2/robust_preds'/f'{rid}__{condition}.npz'
    if path.exists():print('SKIP_EXISTING '+path.name,flush=True);return
    checkpoint=RUNS/rid/'checkpoints/final.pt'
    if sha(checkpoint)!=summary['final_ckpt_sha256']:raise RuntimeError('Checkpoint mismatch.')
    log_access(rid,'eval')
    values=infer(checkpoint,cfg,CorruptDataset(ROOT/cfg['test_manifest'],cfg,condition))
    if len(values['y_true'])!=12630:raise RuntimeError('Robustness requires full GTSRB test view.')
    save_npz(path,values)
    parts=condition.split('_');family=parts[0];level=float(parts[1]);noise_seed=int(parts[2][4:]) if len(parts)>2 else ''
    row={'run_id':rid,'arm_id':summary['arm_id'],'condition':condition,'family':family,'level':level,'noise_seed':noise_seed,
         'in_range':int(family in ('brightness','contrast') and level in (0.8,1.2)),'n':len(values['y_true']),
         'accuracy':float(accuracy_score(values['y_true'],values['y_pred'])),
         'macro_f1':float(f1_score(values['y_true'],values['y_pred'],labels=list(range(43)),average='macro',zero_division=0))}
    append_unique(AGG/'robustness.csv',COLUMNS,[row],['run_id','condition'])
    print('ROBUST_DONE '+rid+' '+condition,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp');parser.add_argument('--pretrained-only',action='store_true');parser.add_argument('--variants')
    parser.add_argument('--verify-v1');parser.add_argument('--condition')
    args=parser.parse_args();os.chdir(ROOT)
    with lock(ROOT/'logs_v2/test_access.lock'):
        if args.verify_v1:return verify_v1(args.verify_v1,args.condition)
        if not args.exp:parser.error('--exp required')
        if args.condition:raise RuntimeError('Formal robustness requires the full registered condition set.')
        from .evaluate import passed_step
        passed_step('S8.1')
        rows=[r for r in matrix_rows() if r['exp_id'] in args.exp.split(',') and r['kind']=='train']
        registry=read_json(ROOT/'results_v2/registry.json')
        for row in rows:
            rid=row['run_id']
            if registry.get(rid,{}).get('status') in ('SKIPPED_BY_GATE','BLOCKED'):continue
            summary=read_json(RUNS/rid/'summary.json')
            if args.pretrained_only and not summary['config']['pretrained']:continue
            if args.variants:
                variant=args.variants
                if variant=='@MODULE_FINAL':
                    variant=read_json(ROOT/'results_v2/pilot/module_final.json')['selected']
                    if variant=='M000':continue
                if '_'+variant+'_' not in rid:continue
            for condition in CONDITIONS:run_condition(rid,condition)
    return 0
if __name__=='__main__':sys.exit(main())
