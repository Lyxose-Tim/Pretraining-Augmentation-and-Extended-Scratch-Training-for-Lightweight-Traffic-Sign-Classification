from pathlib import Path
import csv, hashlib, json, random
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def build_manifest(root, out_dir, seed=42):
    root=Path(root); out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    rows=[]; bad=[]
    for p in sorted((root/'train').glob('*/*.png')):
        try:
            with Image.open(p) as im: im.verify()
            label=int(p.parent.name); parts=p.stem.split('_')
            group='_'.join(parts[:2]) if len(parts)>=3 else parts[0]
            rows.append({'sample_id':p.stem,'path':str(p),'label':label,'group_id':group,'sha256':sha256_file(p)})
        except Exception as e: bad.append({'path':str(p),'error':repr(e)})
    groups={}
    for r in rows: groups.setdefault((r['label'],r['group_id']),[]).append(r)
    rng=random.Random(seed); keys=list(groups); rng.shuffle(keys)
    target={c:sum(1 for r in rows if r['label']==c) for c in range(43)}; val_target={c:round(n*.15) for c,n in target.items()}; counts={c:0 for c in range(43)}
    val=[]; train=[]
    for k in keys:
        c=k[0]
        if counts[c] < val_target[c]: val.extend(groups[k]); counts[c]+=len(groups[k])
        else: train.extend(groups[k])
    for name, data in [('train',train),('val',val)]:
        with open(out/f'{name}.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['sample_id','path','label','group_id','sha256']); w.writeheader(); w.writerows(data)
    test=[]
    with open(root/'Test.csv',newline='') as f:
        for r in csv.DictReader(f):
            rel=r.get('Filename') or r.get('Path'); p=root/rel; test.append({'sample_id':p.stem,'path':str(p),'label':int(r['ClassId']),'group_id':None,'sha256':sha256_file(p)})
    with open(out/'test.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['sample_id','path','label','group_id','sha256']); w.writeheader(); w.writerows(test)
    json.dump({'train':len(train),'val':len(val),'test':len(test),'bad_files':bad,'classes':43,'split_seed':seed},open(out/'audit.json','w'),indent=2)
    return len(train),len(val),len(test)

class GTSRB(Dataset):
    def __init__(self, csv_path, cfg, train=False):
        self.rows=list(csv.DictReader(open(csv_path))); self.train=train
        ops=[transforms.Resize(tuple(cfg['input_size']), interpolation=transforms.InterpolationMode.BILINEAR)]
        if train and cfg.get('geometric'):
            degrees = cfg.get('rotation_degrees', 8) if cfg.get('rotation_enabled', True) else 0
            translate = tuple(cfg.get('translate_fraction', [0.05, 0.05])) if cfg.get('translate_enabled', True) else None
            ops.append(transforms.RandomApply([transforms.RandomAffine(degrees, translate=translate, fill=(128,128,128))], p=.5))
        if train and cfg.get('photometric'):
            brightness = tuple(cfg.get('brightness_range', [0.8, 1.2])) if cfg.get('brightness_enabled', True) else 1.0
            contrast = tuple(cfg.get('contrast_range', [0.8, 1.2])) if cfg.get('contrast_enabled', True) else 1.0
            ops.append(transforms.RandomApply([transforms.ColorJitter(brightness=brightness, contrast=contrast)], p=.5))
        if train and cfg.get('blur'):
            ops.append(transforms.RandomApply([transforms.GaussianBlur(kernel_size=cfg.get('blur_kernel', 5), sigma=cfg.get('blur_sigma', [0.1, 1.0]))], p=cfg.get('blur_probability', .5)))
        ops += [transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
        self.tf=transforms.Compose(ops)
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; return self.tf(Image.open(r['path']).convert('RGB')), int(r['label']), r
