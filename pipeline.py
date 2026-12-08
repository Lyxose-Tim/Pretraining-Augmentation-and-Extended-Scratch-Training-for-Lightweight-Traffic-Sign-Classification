import argparse, json, os, platform, shutil, subprocess, sys, time
from pathlib import Path
import yaml, torch
sys.path.insert(0,str(Path(__file__).parent))
from datasets.gtsrb import build_manifest

ROOT=Path(__file__).parent; CFG=ROOT/'configs/base.yaml'; DATA=Path('/root/rivermind-data/gtsrb'); MAN=ROOT/'data/manifests'; OUT=ROOT/'results/runs'
VARIANTS={f'V{p}{a}{b}':{'pretrained':bool(int(p)),'geometric':bool(int(a)),'photometric':bool(int(b))} for p in '01' for a in '01' for b in '01'}
VARIANTS.update({
    'R1': {'pretrained':True,'geometric':True,'photometric':False,'rotation_enabled':True,'translate_enabled':False},
    'R2': {'pretrained':True,'geometric':True,'photometric':False,'rotation_enabled':False,'translate_enabled':True},
    'R4': {'pretrained':True,'geometric':False,'photometric':True,'brightness_enabled':True,'contrast_enabled':False},
    'R5': {'pretrained':True,'geometric':False,'photometric':True,'brightness_enabled':False,'contrast_enabled':True},
    'R8': {'pretrained':True,'geometric':True,'photometric':False,'blur':True,'blur_kernel':5,'blur_sigma':[0.1,1.0],'blur_probability':0.5},
    'T0': {'pretrained':True,'geometric':False,'photometric':False,'freeze_backbone':True},
    'T2': {'pretrained':True,'geometric':True,'photometric':True,'freeze_backbone':True},
})
def audit():
    info={'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'torchvision':__import__('torchvision').__version__,'numpy':__import__('numpy').__version__,'cuda':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'gpu_count':torch.cuda.device_count(),'cpu_count':os.cpu_count(),'disk_free_bytes':shutil.disk_usage('/root').free}
    if torch.cuda.is_available(): info['gpus']=[{'name':torch.cuda.get_device_name(i),'memory':torch.cuda.get_device_properties(i).total_memory} for i in range(torch.cuda.device_count())]
    (ROOT/'environment.json').write_text(json.dumps(info,indent=2)); (ROOT/'environment.txt').write_text('\n'.join(f'{k}: {v}' for k,v in info.items())); print(json.dumps(info,indent=2))
def plan():
    rows=[]
    for v in VARIANTS:
        for s in [42,2026,3407]: rows.append({'variant':v,'seed':s,'dependency':'none','priority':'core','estimated':'15 epochs'})
    with open(ROOT/'execution_plan.csv','w') as f:
        f.write('variant,seed,dependency,priority,estimated\n'); f.writelines(','.join(map(str,[r['variant'],r['seed'],r['dependency'],r['priority'],r['estimated']]))+'\n' for r in rows)
    print('planned',len(rows),'runs')
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--phase',default='all'); ap.add_argument('--profile',default='core'); ap.add_argument('--resume',action='store_true'); ap.add_argument('--dry-run',action='store_true'); ap.add_argument('--variant'); ap.add_argument('--seed',type=int); ap.add_argument('--model',default='mobilenet_v3_small'); ap.add_argument('--config'); a=ap.parse_args()
    if a.phase in ('audit','all'): audit()
    if a.phase in ('prepare','all'): print('manifest counts',build_manifest(DATA,MAN))
    if a.phase in ('plan','all') or a.dry_run: plan()
    if a.phase=='smoke':
        cfg=yaml.safe_load(open(CFG)); cfg.update({'max_epochs':1,'patience':1,'batch_size':32,'num_workers':2,'pretrained':False,'geometric':True,'photometric':True}); p=ROOT/'configs/smoke.yaml'; p.write_text(yaml.safe_dump(cfg)); subprocess.run([sys.executable,str(ROOT/'scripts/train.py'),'--config',str(p),'--variant','SMOKE','--seed','42','--data-dir',str(MAN),'--out-root',str(ROOT/'results/runs')],check=True)
    if a.phase=='train':
        cfg=yaml.safe_load(open(a.config or CFG)); vars=[a.variant] if a.variant else list(VARIANTS); seeds=[a.seed] if a.seed else [42,2026,3407]
        for v in vars:
            for s in seeds:
                c=dict(cfg,**VARIANTS[v]) if v in VARIANTS else dict(cfg); print('running',v,s)
                Path(ROOT/'configs/run.yaml').write_text(yaml.safe_dump(c)); subprocess.run([sys.executable,str(ROOT/'scripts/train.py'),'--config',str(ROOT/'configs/run.yaml'),'--variant',v,'--seed',str(s),'--data-dir',str(MAN),'--out-root',str(OUT),'--model',a.model],check=False)
if __name__=='__main__': main()
