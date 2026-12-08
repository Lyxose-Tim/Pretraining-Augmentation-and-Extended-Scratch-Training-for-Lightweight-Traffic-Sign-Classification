import argparse, csv, hashlib, json, os, random, time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch, yaml
from sklearn.metrics import f1_score, accuracy_score
from torch.utils.data import DataLoader
from datasets.gtsrb import GTSRB
from models.models import make_model

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def evaluate(model, loader, device):
    model.eval(); ys=[]; ps=[]; loss=0.; n=0; ce=torch.nn.CrossEntropyLoss()
    with torch.inference_mode():
        for x,y,_ in loader:
            x=x.to(device); y=y.to(device); z=model(x); loss+=ce(z,y).item()*len(y); n+=len(y); ys.extend(y.cpu().numpy()); ps.extend(z.argmax(1).cpu().numpy())
    return loss/n, accuracy_score(ys,ps), f1_score(ys,ps,labels=list(range(43)),average='macro',zero_division=0)

def run(cfg, variant, seed, data_dir, out_root, model_name='mobilenet_v3_small'):
    seed_all(seed); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rid=f'{variant}_s{seed}'; out=Path(out_root)/rid; (out/'checkpoints').mkdir(parents=True,exist_ok=True)
    train_ds=GTSRB(Path(data_dir)/'train.csv',cfg,True); val_ds=GTSRB(Path(data_dir)/'val.csv',cfg,False)
    gen=torch.Generator().manual_seed(seed+100000); train_dl=DataLoader(train_ds,batch_size=cfg['batch_size'],shuffle=True,generator=gen,num_workers=cfg['num_workers'],pin_memory=True); val_dl=DataLoader(val_ds,batch_size=cfg['batch_size'],shuffle=False,num_workers=cfg['num_workers'],pin_memory=True)
    model=make_model(model_name,cfg['pretrained'],cfg['num_classes']).to(device)
    if cfg.get('freeze_backbone'):
        for n,p in model.named_parameters():
            if 'classifier' not in n and not n.startswith('fc'): p.requires_grad=False
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['lr'],weight_decay=cfg['weight_decay']); best=-1.; bad=0; rows=[]; start=time.time()
    for epoch in range(1,cfg['max_epochs']+1):
        model.train()
        if cfg.get('freeze_backbone'):
            for module in model.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm): module.eval()
        total=0.; count=0
        for x,y,_ in train_dl:
            x=x.to(device); y=y.to(device); opt.zero_grad(set_to_none=True); z=model(x); l=torch.nn.functional.cross_entropy(z,y); l.backward(); opt.step(); total+=l.item()*len(y); count+=len(y)
        vl,va,vf=evaluate(model,val_dl,device); rec={'epoch':epoch,'train_loss':total/count,'val_loss':vl,'val_accuracy':va,'val_macro_f1':vf,'elapsed_seconds':time.time()-start}; rows.append(rec)
        torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'best':best,'config':cfg,'model_name':model_name,'rng_state':torch.get_rng_state()},out/'checkpoints/last.pt')
        if vf>best: best=vf; bad=0; torch.save({'model':model.state_dict(),'epoch':epoch,'val_macro_f1':vf},out/'checkpoints/best.pt')
        else: bad+=1
        if bad>=cfg['patience']: break
    json.dump({'schema_version':1,'run_id':rid,'seed':seed,'status':'SUCCEEDED','best_val_macro_f1':best,'epochs':len(rows),'device':str(device),'model_name':model_name,'config':cfg,'trainable_params':sum(p.numel() for p in model.parameters() if p.requires_grad),'parameters':sum(p.numel() for p in model.parameters()),'training_seconds':time.time()-start},open(out/'summary.json','w'),indent=2)
    with open(out/'metrics.jsonl','w') as f:
        for r in rows: f.write(json.dumps(r)+'\n')
    return best

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--config',required=True); ap.add_argument('--variant',default='V111'); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--data-dir',required=True); ap.add_argument('--out-root',required=True); ap.add_argument('--model',default='mobilenet_v3_small'); a=ap.parse_args(); cfg=yaml.safe_load(open(a.config)); run(cfg,a.variant,a.seed,a.data_dir,a.out_root,a.model)
