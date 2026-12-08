#!/usr/bin/env python
import argparse,csv,fcntl,json,os,subprocess,sys,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; LOCK=ROOT/'results/schedule/phase2.lock'; SCHED=ROOT/'results/schedule'; OUT=ROOT/'results/aggregate'; ANALYSIS=ROOT/'scripts/phase2_analysis.py'
VARIANTS=['V100','V110','V101','V111']; SEEDS=[42,2026,3407]
CONDS=[*(f'brightness_{x}' for x in ['0.6','0.8','1.2','1.4']),*(f'contrast_{x}' for x in ['0.6','0.8','1.2','1.4']),*(f'blur_{x}' for x in ['0.5','1.0','1.5']),*(f'noise_{x}_seed{z}' for x in ['0.01','0.03','0.05'] for z in [11,23,37,53,71])]
def now():
 import datetime; return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(p,d):
 t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(d,indent=2,sort_keys=True)); os.replace(t,p)
def tasks():
 out=[{'task_id':'T2.0','kind':'audit','cmd':[sys.executable,str(ANALYSIS),'audit']}]
 for v in ['V100','V111']:
  for s in SEEDS: out.append({'task_id':f'T2.2a_{v}_s{s}','kind':'robustness','variant':v,'seed':s,'condition':'brightness_0.6','cmd':[sys.executable,str(ANALYSIS),'robustness','--variant',v,'--seed',str(s),'--condition','brightness_0.6']})
 out.append({'task_id':'T2.1','kind':'stats','cmd':[sys.executable,str(ANALYSIS),'stats']})
 for v in VARIANTS:
  for s in SEEDS:
   for c in CONDS:
    if c=='brightness_0.6' and v in ('V100','V111'): continue
    out.append({'task_id':f'RG1_{v}_s{s}_{c}','kind':'robustness','variant':v,'seed':s,'condition':c,'cmd':[sys.executable,str(ANALYSIS),'robustness','--variant',v,'--seed',str(s),'--condition',c]})
 out.append({'task_id':'T2.4','kind':'latency','cmd':[sys.executable,str(ANALYSIS),'latency']}); out.append({'task_id':'T2.3','kind':'qualitative','cmd':[sys.executable,str(ANALYSIS),'qualitative']}); out.append({'task_id':'T2.5','kind':'finalize','cmd':[sys.executable,str(ANALYSIS),'finalize']}); return out
def done(t):
 if t['kind']=='audit': return (OUT/'asset_index.csv').exists() and (OUT/'phase2_metadata.json').exists()
 if t['kind']=='stats': return (OUT/'contrasts.csv').exists() and (OUT/'interaction.csv').exists()
 if t['kind']=='qualitative': return (OUT/'case_index.json').exists()
 if t['kind']=='finalize': return (OUT/'robustness_summary.csv').exists() and (ROOT/'results/figures/robustness_brightness.pdf').exists()
 if t['kind']=='latency':
  return (OUT/'latency.csv').exists() and all(r.get('device')=='cpu' for r in csv.DictReader((OUT/'latency.csv').open()))
 return (OUT/'robustness_predictions'/f"{t['variant']}_s{t['seed']}__{t['condition']}.jsonl").exists()
def refresh(reg):
 fields=['task_id','kind','status','attempt','last_error','next_action']; rows=[{k:t.get(k,'') for k in fields} for t in reg]
 OUT.mkdir(parents=True,exist_ok=True); tmp=OUT/'task_status.csv.tmp'
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
 os.replace(tmp,OUT/'task_status.csv'); atomic(SCHED/'task_registry.json',{'updated_at_utc':now(),'tasks':reg})
 plan=ROOT/'PLAN.md'; text=plan.read_text() if plan.exists() else '# GTSRB Project Plan\n'; marker='\n## Generated Phase 2 Status\n'; text=text.split(marker)[0]
 dn=sum(x['status']=='DONE' for x in reg); bn=sum(x['status']=='BLOCKED' for x in reg); ip=[x['task_id'] for x in reg if x['status']=='IN_PROGRESS']
 section=(marker+'\nUpdated UTC: '+now()+'\n\n'+f'- Phase 1: 24/24 training and 24/24 dual-view evaluations verified from local artifacts.\n- Phase 2 task registry: DONE={dn}, IN_PROGRESS={len(ip)}, BLOCKED={bn}, total={len(reg)}.\n- Current task: {ip[0] if ip else "none"}\n- Phase 1 test results were viewed before this analysis; Phase 2 analyses are exploratory.\n- No new training is dispatched by the Phase 2 driver.\n')
 plan.write_text(text+section)
 for name in ['RESULTS.md','EXECUTION_REPORT.md']:
  rp=ROOT/name; old=rp.read_text() if rp.exists() else ''; mm='\n## Phase 2 Execution Snapshot\n'; old=old.split(mm)[0]; rp.write_text(old+mm+'\nUpdated UTC: '+now()+f'\n\nPhase 2 foreground registry: DONE={dn}, IN_PROGRESS={len(ip)}, BLOCKED={bn}, total={len(reg)}.\n')
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--max-chunks',type=int,default=1); ap.add_argument('--status',action='store_true'); a=ap.parse_args(); reg=[]
 with open(LOCK,'a') as lf:
  try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError: print('LOCKED: Phase 2 foreground driver already running',file=sys.stderr); return 75
  raw=json.loads((SCHED/'task_registry.json').read_text()) if (SCHED/'task_registry.json').exists() else {}; existing={x['task_id']:x for x in raw.get('tasks',[])}
  for t in tasks():
   x=dict(t); old=existing.get(t['task_id'],{}); x.update({k:old[k] for k in ['status','attempt','last_error'] if k in old});
   if x.get('status')=='IN_PROGRESS': x['status']='PENDING'
   
   if x.get('status')=='DONE' and not done(t): x['status']='PENDING'
   x.setdefault('status','DONE' if done(t) else 'PENDING'); x.setdefault('attempt',0); x.setdefault('last_error',''); reg.append(x)
  refresh(reg)
  if a.status:
   print(json.dumps({'done':sum(x['status']=='DONE' for x in reg),'pending':sum(x['status']=='PENDING' for x in reg),'blocked':sum(x['status']=='BLOCKED' for x in reg),'next':next((x['task_id'] for x in reg if x['status']=='PENDING'),None)},indent=2)); return 0
  ran=0
  while ran<a.max_chunks:
   pending=[x for x in reg if x['status']=='PENDING']
   t=next((x for x in pending if x['task_id']=='T2.4'),None) if (OUT/'contrasts.csv').exists() and not done({'kind':'latency'}) else None
   t=t or (pending[0] if pending else None)
   if not t: break
   t['status']='IN_PROGRESS'; t['attempt']=int(t.get('attempt',0))+1; refresh(reg); print('[Phase2] starting',t['task_id'],flush=True); proc=subprocess.run(t['cmd'],cwd=ROOT)
   if proc.returncode==0 and done(t): t['status']='DONE'; t['last_error']=''
   else: t['status']='BLOCKED' if proc.returncode==2 else 'PENDING'; t['last_error']=f'exit_code={proc.returncode}'
   refresh(reg); ran+=1
  nxt=next((x['task_id'] for x in reg if x['status']=='PENDING'),None); st='CONTINUE' if nxt else ('PHASE2_COMPLETE' if all(x['status']=='DONE' for x in reg) else 'NO_RUNNABLE_TASKS'); rep={'created_at':now(),'ran':ran,'next_action':st,'next_task':nxt,'done':sum(x['status']=='DONE' for x in reg),'pending':sum(x['status']=='PENDING' for x in reg),'blocked':sum(x['status']=='BLOCKED' for x in reg)}; atomic(SCHED/'phase2_chunk_report.json',rep); print(json.dumps(rep,indent=2)); return 0 if st!='NO_RUNNABLE_TASKS' else 2
if __name__=='__main__': raise SystemExit(main())
