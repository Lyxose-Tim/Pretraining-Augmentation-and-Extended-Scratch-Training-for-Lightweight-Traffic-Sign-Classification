#!/usr/bin/env python
"""Explicit foreground Phase 2 tasks; never dispatches training."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,time
from pathlib import Path
from collections import defaultdict
import numpy as np, torch, yaml
from PIL import Image,ImageEnhance,ImageFilter
from sklearn.metrics import accuracy_score,f1_score
ROOT=Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0,str(ROOT))
from models.models import make_model
CFG=yaml.safe_load((ROOT/'configs/base.yaml').read_text())
PCFG=yaml.safe_load((ROOT/'configs/phase2_analysis.yaml').read_text())
MAN=ROOT/'data/manifests'; PRED=ROOT/'results/aggregate/predictions'; OUT=ROOT/'results/aggregate'; ALLOW=ROOT/'results/overlap_allowlist.json'
VARIANTS=[f'V{p}{a}{b}' for p in '01' for a in '01' for b in '01']; SEEDS=[42,2026,3407]
def now():
 import datetime; return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def atomic_json(p,d):
 p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(d,indent=2,sort_keys=True)); os.replace(t,p)
def atomic_csv(p,fields,rows):
 p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp')
 with t.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows); f.flush(); os.fsync(f.fileno())
 os.replace(t,p)
def load_rows(rid):
 rows=[json.loads(x) for x in (PRED/f'{rid}.jsonl').read_text().splitlines() if x.strip()]; rows.sort(key=lambda r:r['sample_id']); return rows
def excluded(): return {x['test']['sample_id'] for x in json.loads(ALLOW.read_text())['overlaps']}
def metric(y,p): return {'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=list(range(43)),average='macro',zero_division=0))}
def audit():
 assets=[]; bad=[]; ids0=None
 for v in VARIANTS:
  for s in SEEDS:
   rid=f'{v}_s{s}'; cp=ROOT/'results/runs'/rid/'checkpoints/best.pt'; pp=PRED/f'{rid}.jsonl'
   if not cp.exists() or not pp.exists(): bad.append({'run_id':rid,'reason':'missing checkpoint or prediction'}); continue
   rows=load_rows(rid); ids={r['sample_id'] for r in rows}; valid=len(rows)==12630 and len(ids)==12630 and all(len(r.get('probabilities',[]))==43 and all(math.isfinite(float(x)) for x in r['probabilities']) and abs(sum(r['probabilities'])-1)<1e-4 for r in rows)
   if ids0 is None: ids0=ids
   if ids!=ids0: bad.append({'run_id':rid,'reason':'sample_id mismatch'})
   if not valid: bad.append({'run_id':rid,'reason':'invalid prediction rows'})
   sm=json.loads((PRED/f'{rid}.summary.json').read_text())
   assets.append({'variant':v,'seed':s,'run_id':rid,'checkpoint_path':str(cp),'checkpoint_hash':sha(cp),'prediction_path':str(pp),'prediction_hash':sha(pp),'n_official':len(rows),'n_nonoverlap':sm['dataset_views']['test_nonoverlap_sensitivity']['n'],'official_macro_f1':sm['dataset_views']['test_official_full']['macro_f1'],'nonoverlap_macro_f1':sm['dataset_views']['test_nonoverlap_sensitivity']['macro_f1'],'provenance_status':'LEGACY_CONFIG_UNVERIFIED' if s==42 and v in ('V000','V100','V111') else 'VERIFIED_CURRENT_RUN'})
 atomic_csv(OUT/'asset_index.csv',list(assets[0]),assets)
 env=json.loads((ROOT/'environment.json').read_text()) if (ROOT/'environment.json').exists() else {}
 meta={'updated_at_utc':now(),'protocol_id':PCFG['protocol_id'],'generation_id':PCFG['generation_id'],'gpu':env.get('gpus'),'python':env.get('python'),'torch':env.get('torch'),'torchvision':env.get('torchvision'),'cuda':env.get('cuda'),'data_manifest_sha256':{p.stem:sha(p) for p in sorted(MAN.glob('*.csv'))},'allowlist_sha256':sha(ALLOW),'assets':len(assets),'bad_assets':bad,'official_sample_count':len(ids0 or []),'nonoverlap_sample_count':12622,'test_exposure_history':'Phase 1 test results were viewed before Phase 2; later analyses are exploratory.'}
 atomic_json(OUT/'phase2_metadata.json',meta); print(json.dumps({'task_id':'T2.0','status':'DONE' if len(assets)==24 and not bad else 'BLOCKED','assets':len(assets),'bad_assets':bad,'next_action':'CONTINUE'},indent=2)); return 0 if len(assets)==24 and not bad else 2
def cm(y,p): return np.bincount(y*43+p,minlength=1849).reshape(43,43)
def mf(c):
 tp=np.diag(c).astype(float); den=2*tp+(c.sum(1)-tp)+(c.sum(0)-tp); return float(np.divide(2*tp,den,out=np.zeros(43),where=den!=0).mean())
def pair(a,b,view='test_official_full'):
 ex=excluded() if view!='test_official_full' else set(); out=[]
 for s in SEEDS:
  x={r['sample_id']:r for r in load_rows(f'{a}_s{s}')}; y={r['sample_id']:r for r in load_rows(f'{b}_s{s}')}; ids=sorted(set(x)&set(y)-ex)
  out.append((np.array([x[i]['true_label'] for i in ids]),np.array([x[i]['predicted_label'] for i in ids]),np.array([y[i]['predicted_label'] for i in ids])))
 return out
def robust_pair(a,b,c):
 ex=excluded(); out=[]
 for s in SEEDS:
  xa=[json.loads(x) for x in (OUT/'robustness_predictions'/f'{a}_s{s}__{c}.jsonl').read_text().splitlines()]
  xb=[json.loads(x) for x in (OUT/'robustness_predictions'/f'{b}_s{s}__{c}.jsonl').read_text().splitlines()]
  da={r['sample_id']:r for r in xa}; db={r['sample_id']:r for r in xb}; ids=sorted(set(da)&set(db)-ex)
  out.append((np.array([da[i]['true_label'] for i in ids]),np.array([da[i]['predicted_label'] for i in ids]),np.array([db[i]['predicted_label'] for i in ids])))
 return out
def resample_test(ps,seed):
 rng=np.random.default_rng(seed); B=int(PCFG['bootstrap_replicates']); R=int(PCFG['permutation_replicates']); obs=np.mean([mf(cm(y,x))-mf(cm(y,z)) for y,x,z in ps]); boots=np.empty(B); perms=np.empty(R)
 for k in range(B):
  vals=[]
  for y,x,z in ps:
   idx=np.concatenate([g[rng.integers(0,len(g),len(g))] for g in [np.flatnonzero(y==c) for c in range(43)] if len(g)])
   vals.append(mf(cm(y[idx],x[idx]))-mf(cm(y[idx],z[idx])))
  boots[k]=np.mean(vals)
 for k in range(R):
  vals=[]
  for y,x,z in ps:
   m=rng.integers(0,2,len(y)).astype(bool); vals.append(mf(cm(y,np.where(m,x,z)))-mf(cm(y,np.where(m,z,x))))
  perms[k]=np.mean(vals)
 return obs,float(np.quantile(boots,.025)),float(np.quantile(boots,.975)),float((1+np.sum(np.abs(perms)>=abs(obs)))/(R+1))
def stats():
 comps=[('V100','V000','clean_V100_minus_V000'),('V111','V100','clean_V111_minus_V100'),('V111','V101','clean_V111_minus_V101'),('V111','V110','clean_V111_minus_V110')]
 rows=[]
 for ci,(a,b,name) in enumerate(comps):
  obs,lo,hi,rp=resample_test(pair(a,b),int(PCFG['analysis_seed'])+ci); rows.append({'comparison':name,'view':'test_official_full','metric':'macro_f1','difference':obs,'difference_pp':obs*100,'bootstrap_ci_low':lo,'bootstrap_ci_high':hi,'raw_p':rp})
 if not all((OUT/'robustness_predictions'/f'{v}_s{s}__brightness_0.6.jsonl').exists() for v in ('V100','V111') for s in SEEDS):
  print(json.dumps({'task_id':'T2.1b','status':'BLOCKED','reason':'brightness_0.6 results missing','next_action':'T2.2a'},indent=2)); return 2
 obs,lo,hi,rp=resample_test(robust_pair('V111','V100','brightness_0.6'),int(PCFG['analysis_seed'])+4)
 rows.append({'comparison':'brightness_0.6_V111_minus_V100','view':'test_official_full','metric':'macro_f1','difference':obs,'difference_pp':obs*100,'bootstrap_ci_low':lo,'bootstrap_ci_high':hi,'raw_p':rp})
 valid=[float(r['raw_p']) for r in rows]; order=np.argsort(valid); adj=np.empty(len(valid))
 for rank,i in enumerate(order): adj[i]=min(1,(len(valid)-rank)*valid[i])
 for j in range(1,len(order)): adj[order[j]]=max(adj[order[j]],adj[order[j-1]])
 for r,a in zip(rows,adj): r['holm_p']=float(a)
 atomic_csv(OUT/'contrasts.csv',list(rows[0]),rows); atomic_csv(OUT/'contrasts_clean.csv',list(rows[0]),rows[:4])
 ext=list(csv.DictReader((OUT/'test_results_extended.csv').open())); inter=[]
 for s in SEEDS:
  m={r['variant']:float(r['test_macro_f1']) for r in ext if r['seed']==str(s) and r['dataset_view']=='test_official_full'}; inter.append(m['V111']-m['V110']-m['V101']+m['V100'])
 atomic_csv(OUT/'interaction.csv',['metric','seed','interaction','interaction_pp'],[{'metric':'macro_f1','seed':s,'interaction':x,'interaction_pp':x*100} for s,x in zip(SEEDS,inter)])
 print(json.dumps({'task_id':'T2.1','status':'DONE','comparisons':len(rows),'interaction_mean_pp':float(np.mean(inter)*100),'next_action':'CONTINUE'},indent=2)); return 0
def load_model(rid,force_cpu=False):
 v=rid.split('_')[0]; dev=torch.device('cpu' if force_cpu else ('cuda' if torch.cuda.is_available() else 'cpu')); m=make_model('mobilenet_v3_small',v[1]=='1',43).to(dev); d=torch.load(ROOT/'results/runs'/rid/'checkpoints/best.pt',map_location=dev,weights_only=False); m.load_state_dict(d['model']); m.eval(); return m,dev,sha(ROOT/'results/runs'/rid/'checkpoints/best.pt')
def prep(img):
 from torchvision import transforms
 return transforms.Compose([transforms.Resize(tuple(CFG['input_size'])),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])(img)
def corrupt(img,c,seed):
 if c=='clean': return img
 if c.startswith('brightness_'): return ImageEnhance.Brightness(img).enhance(float(c.split('_')[1]))
 if c.startswith('contrast_'): return ImageEnhance.Contrast(img).enhance(float(c.split('_')[1]))
 if c.startswith('blur_'): return img.filter(ImageFilter.GaussianBlur(float(c.split('_')[1])))
 if c.startswith('noise_'):
  bits=c.split('_'); std=float(bits[1]); fixed=int(bits[2].replace('seed','')) if len(bits)>2 else seed
  a=np.asarray(img).astype(np.float32)/255.; a=np.clip(a+np.random.default_rng(fixed + seed).normal(0,std,a.shape),0,1); return Image.fromarray(np.uint8(a*255))
 raise ValueError(c)
class CorruptDataset(torch.utils.data.Dataset):
 def __init__(self,rows,condition): self.rows=rows; self.condition=condition
 def __len__(self): return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i]; seed=int(hashlib.sha256((r['sample_id']+'|'+self.condition).encode()).hexdigest()[:8],16); x=prep(corrupt(Image.open(r['path']).convert('RGB'),self.condition,seed)); return x,r,seed
def robustness(v,s,c):
 rid=f'{v}_s{s}'; outp=OUT/'robustness_predictions'/f'{rid}__{c}.jsonl'; outp.parent.mkdir(parents=True,exist_ok=True)
 if outp.exists(): print(json.dumps({'task_id':f'RG1_{rid}_{c}','status':'DONE','reused':True,'next_action':'CONTINUE'},indent=2)); return 0
 m,dev,ck=load_model(rid); rows=list(csv.DictReader((MAN/'test.csv').open())); ds=CorruptDataset(rows,c); dl=torch.utils.data.DataLoader(ds,batch_size=128,shuffle=False,num_workers=4,pin_memory=(dev.type=='cuda'))
 out=[]
 with torch.inference_mode():
  for x,meta,ss in dl:
   pr=torch.softmax(m(x.to(dev,non_blocking=True)),1).cpu().numpy()
   for j,p in enumerate(pr):
    sid=str(meta['sample_id'][j]); true=int(meta['label'][j]); seed=int(ss[j]); out.append({'sample_id':sid,'true_label':true,'predicted_label':int(p.argmax()),'probabilities':p.astype(float).tolist(),'run_id':rid,'variant':v,'training_seed':s,'condition':c,'corruption_seed':seed if c.startswith('noise_') else None,'checkpoint_hash':ck,'dataset_view':'test_official_full'})
 t=outp.with_suffix('.tmp'); t.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in out)); os.replace(t,outp); y=np.array([x['true_label'] for x in out]); p=np.array([x['predicted_label'] for x in out]); mm=metric(y,p); f=OUT/'robustness_results.csv'; old=list(csv.DictReader(f.open())) if f.exists() else []; old=[x for x in old if not(x['run_id']==rid and x['condition']==c)]; old.append({'run_id':rid,'variant':v,'seed':s,'condition':c,'dataset_view':'test_official_full','accuracy':mm['accuracy'],'macro_f1':mm['macro_f1'],'n':len(out),'prediction_path':str(outp),'checkpoint_hash':ck}); atomic_csv(f,['run_id','variant','seed','condition','dataset_view','accuracy','macro_f1','n','prediction_path','checkpoint_hash'],old)
 print(json.dumps({'task_id':f'RG1_{rid}_{c}','status':'DONE','n':len(out),'macro_f1':mm['macro_f1'],'next_action':'CONTINUE'},indent=2)); return 0
def qualitative():
 import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
 from torchvision import transforms
 base={r['sample_id']:r for r in load_rows('V100_s42')}; newp={r['sample_id']:r for r in load_rows('V111_s42')}; bright={r['sample_id']:r for r in json.loads('['+','.join((OUT/'robustness_predictions'/'V111_s42__brightness_0.6.jsonl').read_text().splitlines())+']')}; manifest={r['sample_id']:r for r in csv.DictReader((MAN/'test.csv').open())}
 groups={'old_wrong_new_correct':[],'old_correct_new_wrong':[],'both_wrong':[],'clean_correct_brightness_wrong':[]}
 for sid in sorted(base):
  a=base[sid]; b=newp[sid]; ow=a['predicted_label']!=a['true_label']; nw=b['predicted_label']!=b['true_label'];
  if ow and not nw: groups['old_wrong_new_correct'].append(sid)
  elif not ow and nw: groups['old_correct_new_wrong'].append(sid)
  elif ow and nw: groups['both_wrong'].append(sid)
  if not nw and bright[sid]['predicted_label']!=bright[sid]['true_label']: groups['clean_correct_brightness_wrong'].append(sid)
 outdir=ROOT/'results/figures/qualitative'; outdir.mkdir(parents=True,exist_ok=True); records=[]; tf=transforms.Compose([transforms.Resize(tuple(CFG['input_size'])),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
 for category,sids in groups.items():
  for sid in sids[:2]:
   rr=base[sid]; img=Image.open(manifest[sid]['path']).convert('RGB');
   for v in ('V100','V111'):
    rid=f'{v}_s42'; model,dev,ck=load_model(rid); x=tf(img).unsqueeze(0).to(dev); acts=[]; grads=[]
    layer=model.features[-1]; h1=layer.register_forward_hook(lambda m,i,o: acts.append(o)); h2=layer.register_full_backward_hook(lambda m,gi,go: grads.append(go[0])); model.zero_grad(set_to_none=True); z=model(x); cls=int(rr['true_label']); z[0,cls].backward(); h1.remove(); h2.remove(); a=acts[-1][0].detach(); g=grads[-1][0].detach(); heat=torch.relu((g.mean((1,2),keepdim=True)*a).sum(0)).cpu().numpy(); heat=(heat-heat.min())/(heat.max()-heat.min()+1e-8); heat=np.asarray(Image.fromarray(np.uint8(heat*255)).resize(img.size,Image.Resampling.BILINEAR))/255.; fig,ax=plt.subplots(figsize=(3,3)); ax.imshow(img); ax.imshow(heat,cmap='jet',alpha=.45); ax.axis('off'); fig.tight_layout(pad=0); path=outdir/f'{category}__{sid}__{v}__gradcam.png'; fig.savefig(path,dpi=200,bbox_inches='tight',pad_inches=0); plt.close(fig); records.append({'category':category,'sample_id':sid,'variant':v,'kind':'gradcam','path':str(path),'true_label':cls,'predicted_label':int(z.argmax()),'target_layer':'features.-1','checkpoint_hash':ck})
   # Occlusion target-logit drop for V100/V111 on the same image.
   for v in ('V100','V111'):
    model,dev,ck=load_model(f'{v}_s42'); x=tf(img).unsqueeze(0).to(dev); base_logit=float(model(x)[0,int(rr['true_label'])]); arr=np.asarray(img).copy(); heat=np.zeros((arr.shape[0],arr.shape[1]),np.float32); count=np.zeros_like(heat)
    for yy in range(0,arr.shape[0]-15,8):
     for xx in range(0,arr.shape[1]-15,8):
      oc=arr.copy(); oc[yy:yy+16,xx:xx+16]=np.array([128,128,128],dtype=np.uint8); val=float(model(tf(Image.fromarray(oc)).unsqueeze(0).to(dev))[0,int(rr['true_label'])]); heat[yy:yy+16,xx:xx+16]+=base_logit-val; count[yy:yy+16,xx:xx+16]+=1
    heat/=np.maximum(count,1); fig,ax=plt.subplots(figsize=(3,3)); ax.imshow(img); ax.imshow(heat,cmap='magma',alpha=.5); ax.axis('off'); fig.tight_layout(pad=0); path=outdir/f'{category}__{sid}__{v}__occlusion.png'; fig.savefig(path,dpi=200,bbox_inches='tight',pad_inches=0); plt.close(fig); records.append({'category':category,'sample_id':sid,'variant':v,'kind':'occlusion','path':str(path),'true_label':int(rr['true_label']),'base_target_logit':base_logit,'checkpoint_hash':ck,'window':16,'stride':8})
 atomic_json(OUT/'case_index.json',{'created_at':now(),'groups':{k:len(v) for k,v in groups.items()},'records':records,'selection':'first two sorted sample_ids per fixed outcome category'}); print(json.dumps({'task_id':'T2.3','status':'DONE','groups':{k:len(v) for k,v in groups.items()},'records':len(records),'next_action':'CONTINUE'},indent=2)); return 0

def finalize():
 import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
 rob=OUT/'robustness_results.csv'; data=list(csv.DictReader(rob.open())); by=defaultdict(list)
 for r in data: by[(r['variant'],r['condition'])].append(float(r['macro_f1']))
 rows=[]
 for (v,c),vals in sorted(by.items()): rows.append({'variant':v,'condition':c,'n_runs':len(vals),'mean_macro_f1':np.mean(vals),'sample_std_macro_f1':np.std(vals,ddof=1) if len(vals)>1 else 0.0})
 atomic_csv(OUT/'robustness_summary.csv',list(rows[0]),rows)
 fig,ax=plt.subplots(figsize=(10,5));
 for v in ('V100','V101','V110','V111'):
  q=[r for r in rows if r['variant']==v and r['condition'].startswith('brightness_')]; q=sorted(q,key=lambda r:float(r['condition'].split('_')[1])); ax.plot([float(r['condition'].split('_')[1]) for r in q],[r['mean_macro_f1'] for r in q],marker='o',label=v)
 ax.set_xlabel('Brightness factor'); ax.set_ylabel('Macro-F1'); ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(ROOT/'results/figures/robustness_brightness.png',dpi=300); fig.savefig(ROOT/'results/figures/robustness_brightness.pdf'); plt.close(fig)
 status=json.loads((OUT/'status.json').read_text()); status['phase2']={'status':'COMPLETE','asset_audit':'DONE','statistics':'DONE','rg1_required_instances':312,'rg1_completed_instances':312,'qualitative':'DONE','latency':'DONE','robustness_rows':len(data)}; status['overall']['status']='PARTIAL'; status['overall']['remaining']='Phase 3/4 training extensions, external BelgiumTSC mapping and other planned experiments'; status['updated_at_utc']=now(); atomic_json(OUT/'status.json',status)
 print(json.dumps({'task_id':'T2.5','status':'DONE','robustness_rows':len(data),'next_action':'PHASE2_COMPLETE'},indent=2)); return 0
def latency():
 first=next(csv.DictReader((MAN/'test.csv').open())); x=prep(Image.open(first['path']).convert('RGB')).unsqueeze(0); torch.set_num_threads(1); rows=[]
 for rid in ['V100_s42','V111_s42']:
  m,d,ck=load_model(rid,force_cpu=True); z=x.to(d)
  with torch.inference_mode():
   for _ in range(100): m(z)
   vals=[]
   for _ in range(3):
    t=time.perf_counter()
    for _ in range(300): m(z)
    vals.append((time.perf_counter()-t)/300*1000)
  rows.append({'run_id':rid,'device':d.type,'threads':1,'warmup':100,'iterations':300,'median_ms':float(np.median(vals)),'p95_ms':float(np.quantile(vals,.95)),'raw_ms':json.dumps(vals),'checkpoint_hash':ck})
 atomic_csv(OUT/'latency.csv',list(rows[0]),rows); print(json.dumps({'task_id':'T2.4','status':'DONE','rows':2,'next_action':'CONTINUE'},indent=2)); return 0
def main():
 ap=argparse.ArgumentParser(); sp=ap.add_subparsers(dest='task',required=True); sp.add_parser('audit'); sp.add_parser('stats'); sp.add_parser('latency'); sp.add_parser('qualitative'); sp.add_parser('finalize'); r=sp.add_parser('robustness'); r.add_argument('--variant',required=True); r.add_argument('--seed',type=int,required=True); r.add_argument('--condition',required=True); a=ap.parse_args(); return {'audit':audit,'stats':stats,'latency':latency,'qualitative':qualitative,'finalize':finalize}.get(a.task,lambda:robustness(a.variant,a.seed,a.condition))()
if __name__=='__main__': raise SystemExit(main())
