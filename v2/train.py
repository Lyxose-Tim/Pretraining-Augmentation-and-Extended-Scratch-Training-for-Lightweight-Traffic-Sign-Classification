"""Deterministic FP32 training, final-epoch selection, and atomic epoch resumes."""
import argparse
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback
import numpy as np
import torch
from sklearn.metrics import accuracy_score,f1_score
import yaml
from .common import (ROOT,atomic_json,atomic_text,code_clean,env_snapshot,git_commit,load_config,
                     lock,protocol_id,read_json,require_g0,run_metadata,save_config,sha,utc)
from .data import loaders
from .models import from_config

class Diverged(RuntimeError):pass

def lr_at(cfg,step,steps_per_epoch):
    lr=cfg['lr']
    if cfg['schedule']=='constant':return lr
    if cfg['schedule']!='cosine':raise ValueError('Unknown LR schedule.')
    total=cfg['epochs']*steps_per_epoch;warm=cfg['warmup_epochs']*steps_per_epoch
    if step<warm:return lr*(step+1)/warm
    return 0.5*lr*(1+math.cos(math.pi*(step-warm)/(total-warm)))

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def atomic_torch(path,obj):
    temp=path.with_suffix('.pt.tmp');torch.save(obj,temp);os.replace(temp,path)

def evaluate_val(model,loader,device,classes):
    if loader is None:return {'loss':'','acc':'','macro_f1':''},None
    model.eval();loss=0.;n=0;truth=[];prediction=[];ids=[]
    with torch.inference_mode():
        for x,y,sids in loader:
            x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
            logits=model(x)
            if not torch.isfinite(logits).all():raise Diverged('Non-finite validation logits.')
            loss+=torch.nn.functional.cross_entropy(logits,y).item()*len(y);n+=len(y)
            truth.extend(y.cpu().tolist());prediction.extend(logits.argmax(1).cpu().tolist());ids.extend(sids)
    return {'loss':loss/n,'acc':float(accuracy_score(truth,prediction)),
            'macro_f1':float(f1_score(truth,prediction,labels=list(range(classes)),average='macro',zero_division=0))}, {'sample_id':np.array(ids),'y_true':np.array(truth),'y_pred':np.array(prediction)}

def validate_config(cfg):
    base=load_config(ROOT/'configs/v2/base.yaml')
    if set(cfg)!=set(base):raise ValueError('Configuration keys differ from registered base.')
    for key in ('num_classes','input_size','batch_size','epochs'):
        if type(cfg[key])!=int or cfg[key]<=0:raise ValueError('Invalid '+key)
    if cfg['batch_size']!=64 or cfg['num_workers']!=8:raise ValueError('Batch/workers must match protocol.')
    if cfg['aug_p']!=0.5 or cfg['cbs_power']!=0.5:raise ValueError('Unregistered augmentation or sampling setting.')
    if cfg['schedule'] not in ('cosine','constant'):raise ValueError('Invalid schedule.')
    if not 0<=cfg['warmup_epochs']<cfg['epochs']:raise ValueError('Invalid warmup.')
    if cfg['class_balanced_sampling'] and cfg['arch']!='mobilenet_v3_small':raise ValueError('CBS module requires main architecture.')
    for key in ('train_manifest','val_manifest'):
        if cfg[key] and not (ROOT/cfg[key]).is_file():raise FileNotFoundError(cfg[key])
    if cfg['dataset']=='gtsrb':
        if cfg['num_classes']!=43:raise ValueError('GTSRB requires 43 classes.')
        manifest_meta=read_json(ROOT/'data/manifests_v2/manifest_meta.json')
        for key in ('train_manifest','val_manifest'):
            name=Path(cfg[key]).name
            if name not in manifest_meta['sha256'] or sha(ROOT/cfg[key])!=manifest_meta['sha256'][name]:
                raise RuntimeError('Registered manifest changed: '+key)
    if cfg['dataset']!='gtsrb' and (cfg['val_manifest'] is not None or 'manifests_v2/train_v2.csv' in cfg['train_manifest']):
        raise ValueError('Cross-dataset paths must be explicitly resolved.')

def train(args):
    os.chdir(ROOT);require_g0();code_clean()
    cfg=load_config(args.config)
    for assignment in args.set or []:
        key,value=assignment.split('=',1)
        if key not in cfg:raise ValueError('Unknown configuration key: '+key)
        cfg[key]=yaml.safe_load(value)
    validate_config(cfg)
    meta=run_metadata(args.run_id,args.seed)
    if '/' in args.run_id or args.run_id in ('.','..'):raise ValueError('Unsafe run id.')
    out_root=(ROOT/args.out_root).resolve()
    if out_root not in ((ROOT/'results_v2/runs').resolve(),(ROOT/'results_v2/smoke').resolve()):
        raise ValueError('Unregistered output root.')
    if args.run_id.startswith('SMOKE') and out_root.name!='smoke':raise ValueError('Smoke output must be isolated.')
    if args.max_minutes<=0:raise ValueError('max-minutes must be positive.')
    out=out_root/args.run_id;out.mkdir(parents=True,exist_ok=True)
    with lock(ROOT/'logs_v2/gpu_train.lock'):
        return train_locked(args,cfg,meta,out)

def train_locked(args,cfg,meta,out):
    started=utc();clock=time.monotonic();commit=git_commit()
    config_path=out/'config.yaml'
    if config_path.exists():
        if load_config(config_path)!=cfg:raise RuntimeError('Existing run configuration differs.')
    else:save_config(config_path,cfg)
    config_hash=sha(config_path)
    summary_path=out/'summary.json'
    if summary_path.exists():
        existing=read_json(summary_path)
        if existing.get('status')=='SUCCEEDED':
            if existing['config_sha256']!=config_hash or existing['seed']!=args.seed:raise RuntimeError('Completed run mismatch.')
            if sha(out/'checkpoints/final.pt')!=existing['final_ckpt_sha256']:raise RuntimeError('Completed checkpoint mismatch.')
            print('ALREADY_SUCCEEDED '+args.run_id,flush=True);return 0
        if existing.get('status')=='FAILED_DIVERGED':raise RuntimeError('Diverged runs cannot be retried.')
    if not torch.cuda.is_available():raise RuntimeError('Registered GPU unavailable.')
    if not (out/'env.json').exists():atomic_json(out/'env.json',env_snapshot())
    (out/'checkpoints').mkdir(exist_ok=True)
    seed_all(args.seed);device=torch.device('cuda');model=from_config(cfg).to(device)
    if cfg['freeze_backbone']:
        for name,p in model.named_parameters():
            if 'classifier' not in name and not name.startswith('fc'):p.requires_grad=False
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    gen=torch.Generator();train_loader,val_loader=loaders(cfg,args.seed,gen)
    metrics=[];n_resumes=0;last=out/'checkpoints/last.pt'
    if last.exists():
        checkpoint=torch.load(last,map_location=device,weights_only=False)
        if checkpoint['config']!=cfg or checkpoint['seed']!=args.seed or checkpoint['run_id']!=args.run_id:
            raise RuntimeError('Resume checkpoint identity/config mismatch.')
        if checkpoint['git_commit']!=commit:raise RuntimeError('Code commit changed during training; inspect before resuming.')
        model.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer'])
        metrics=checkpoint['metrics'];n_resumes=checkpoint['n_resumes']+1;started=checkpoint['started_at_utc']
        if len(metrics)!=checkpoint['epoch'] or [m['epoch'] for m in metrics]!=list(range(1,checkpoint['epoch']+1)):
            raise RuntimeError('Resume metrics are not complete epoch sequence.')
        atomic_text(out/'metrics.jsonl',''.join(__import__('json').dumps(m,allow_nan=False)+'\n' for m in metrics))
    predictions=None
    common={'schema_version':2,**{k:meta[k] for k in ('run_id','arm_id','exp_id','step_id')},
            'seed':args.seed,'git_commit':commit,'protocol_id':protocol_id(args.run_id),
            'config_sha256':config_hash,'config':cfg,'weights':model._v2_weights,
            'bn_momentum_values':sorted({m.momentum for m in model.modules() if isinstance(m,torch.nn.BatchNorm2d)}),
            'params':sum(p.numel() for p in model.parameters()),'trainable_params':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'train_manifest_sha256':sha(ROOT/cfg['train_manifest']),
            'val_manifest_sha256':sha(ROOT/cfg['val_manifest']) if cfg['val_manifest'] else '',
            'started_at_utc':started}
    try:
        for epoch in range(len(metrics)+1,cfg['epochs']+1):
            epoch_start=time.monotonic();s=args.seed*1000+epoch;seed_all(s);gen.manual_seed(s+500)
            model.train()
            if cfg['freeze_backbone']:
                for layer in model.modules():
                    if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):layer.eval()
            total_loss=0.;count=0;correct=0
            for iteration,(x,y,_) in enumerate(train_loader):
                lr=lr_at(cfg,(epoch-1)*len(train_loader)+iteration,len(train_loader))
                for group in optimizer.param_groups:group['lr']=lr
                x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
                optimizer.zero_grad(set_to_none=True);logits=model(x)
                loss=torch.nn.functional.cross_entropy(logits,y,label_smoothing=cfg['label_smoothing'])
                if not torch.isfinite(loss):raise Diverged('Non-finite training loss.')
                loss.backward();optimizer.step()
                total_loss+=loss.item()*len(y);count+=len(y);correct+=int((logits.argmax(1)==y).sum().item())
            validation,predictions=evaluate_val(model,val_loader,device,cfg['num_classes'])
            rec={'epoch':epoch,'lr_end':lr,'train_loss':total_loss/count,'train_acc':correct/count,
                 'val_loss':validation['loss'],'val_acc':validation['acc'],'val_macro_f1':validation['macro_f1'],
                 'epoch_seconds':time.monotonic()-epoch_start}
            metrics.append(rec)
            atomic_torch(last,{'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,
                         'config':cfg,'metrics':metrics,'n_resumes':n_resumes,'seed':args.seed,'run_id':args.run_id,
                         'git_commit':commit,'started_at_utc':started})
            atomic_text(out/'metrics.jsonl',''.join(__import__('json').dumps(m,allow_nan=False)+'\n' for m in metrics))
            print(__import__('json').dumps({'run_id':args.run_id,**rec}),flush=True)
            if epoch<cfg['epochs'] and ((args.stop_after_epoch is not None and epoch>=args.stop_after_epoch) or
                                        time.monotonic()-clock+rec['epoch_seconds']>args.max_minutes*60):
                print('RESUMABLE_EXIT_75 '+args.run_id,flush=True);return 75
        if predictions is None and val_loader is not None:
            _,predictions=evaluate_val(model,val_loader,device,cfg['num_classes'])
        final=out/'checkpoints/final.pt';atomic_torch(final,{'model':model.state_dict(),'epoch':cfg['epochs']})
        if predictions is not None:
            temp=out/'val_pred.tmp.npz';np.savez_compressed(temp,**predictions);os.replace(temp,out/'val_pred.npz')
        last_metric=metrics[-1]
        best=max(metrics,key=lambda m:m['val_macro_f1']) if val_loader is not None else None
        summary={**common,'status':'SUCCEEDED','epochs_done':len(metrics),'n_resumes':n_resumes,
                 'train_seconds':sum(m['epoch_seconds'] for m in metrics),
                 'final_train_loss':last_metric['train_loss'],'final_train_acc':last_metric['train_acc'],
                 'final_val_loss':last_metric['val_loss'],'final_val_acc':last_metric['val_acc'],
                 'final_val_macro_f1':last_metric['val_macro_f1'],'best_val_macro_f1':best['val_macro_f1'] if best else '',
                 'best_val_epoch':best['epoch'] if best else '', 'final_ckpt_sha256':sha(final),'finished_at_utc':utc()}
        atomic_json(summary_path,summary);print('SUCCEEDED '+args.run_id,flush=True);return 0
    except (Diverged,Exception) as error:
        status='FAILED_DIVERGED' if isinstance(error,Diverged) else 'FAILED'
        atomic_json(summary_path,{**common,'status':status,'epochs_done':len(metrics),'n_resumes':n_resumes,
                                'train_seconds':sum(m['epoch_seconds'] for m in metrics),'finished_at_utc':utc()})
        atomic_text(out/'error.txt',traceback.format_exc())
        raise

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--run-id',required=True)
    parser.add_argument('--seed',type=int,required=True);parser.add_argument('--set',nargs='*',default=[])
    parser.add_argument('--out-root',default='results_v2/runs');parser.add_argument('--max-minutes',type=float,default=10)
    parser.add_argument('--stop-after-epoch',type=int)
    return train(parser.parse_args())

if __name__=='__main__':sys.exit(main())
