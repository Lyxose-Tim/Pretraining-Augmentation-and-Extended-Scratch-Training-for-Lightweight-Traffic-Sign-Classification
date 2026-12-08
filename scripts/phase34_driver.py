#!/usr/bin/env python
import argparse, datetime, fcntl, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[1]
REG=ROOT/'results/schedule/phase34_registry.json'
LOCK=ROOT/'results/schedule/phase34_foreground.lock'
LOGDIR=ROOT/'logs/phase34'; LOGDIR.mkdir(parents=True, exist_ok=True)

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha256(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def save(reg):
 reg['updated_at_utc']=now(); tmp=REG.with_suffix('.tmp'); tmp.write_text(json.dumps(reg,indent=2)); os.replace(tmp,REG)
def counts(reg):
 ts=reg['tasks']; return {'total':len(ts),'train_done':sum(t['train_status']=='DONE' for t in ts),'eval_done':sum(t['eval_status']=='DONE' for t in ts),'pending_train':sum(t['train_status'] in ('PENDING','IN_PROGRESS') for t in ts),'pending_eval':sum(t['train_status']=='DONE' and t['eval_status'] in ('PENDING','IN_PROGRESS') for t in ts),'failed':sum(t['train_status']=='FAILED' or t['eval_status']=='FAILED' for t in ts),'blocked':sum(t['train_status']=='BLOCKED' or t['eval_status']=='BLOCKED' for t in ts)}
def run_cmd(cmd,log):
 with open(log,'a') as f:
  f.write(f'[{now()}] command={cmd}\n'); f.flush()
  return subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--phase',default='3'); ap.add_argument('--max-chunks',type=int,default=1); ap.add_argument('--max-minutes',type=float,default=12); ap.add_argument('--status',action='store_true'); ap.add_argument('--overlap-allowlist',default='results/overlap_allowlist.json'); a=ap.parse_args()
 reg=json.loads(REG.read_text())
 filt=[t for t in reg['tasks'] if a.phase in ('all','3','4') and (a.phase=='all' or t['phase']==a.phase)]
 if a.status:
  print(json.dumps({'phase':a.phase,'counts':counts(reg),'next':next((t['task_id'] for t in filt if t['train_status']!='DONE' or t['eval_status']!='DONE'),None)},indent=2)); return 0
 with open(LOCK,'w') as lf:
  try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError: print('LOCKED: phase34 foreground driver already running',file=sys.stderr); return 75
  task=next((t for t in filt if t['train_status']=='DONE' and t['eval_status']!='DONE'),None)
  action='eval' if task else 'train'
  if not task: task=next((t for t in filt if t['train_status'] in ('PENDING','IN_PROGRESS') or (t['train_status']=='FAILED' and t.get('attempt',0)<2)),None)
  if not task:
   c=counts(reg); print(json.dumps({'status':'NO_RUNNABLE_TASKS','counts':c,'next_action':'PHASE_COMPLETE' if c['pending_train']==0 and c['pending_eval']==0 else 'BLOCKED'},indent=2)); return 0
  rid=f"{task['variant']}_s{task['seed']}"; out=ROOT/'results/runs'/rid; out.mkdir(parents=True,exist_ok=True)
  cfg=dict(task['config']); cfgpath=ROOT/'results/schedule'/f"config_{task['task_id']}.yaml"; cfgpath.write_text(yaml.safe_dump(cfg))
  task['attempt']+=1; task['last_started_at']=now(); task['last_action']=action; task['status']='IN_PROGRESS'; save(reg)
  log=LOGDIR/f'{task["task_id"]}.log'
  if action=='train':
   task['train_status']='IN_PROGRESS'; save(reg)
   cmd=[sys.executable,str(ROOT/'pipeline.py'),'--phase','train','--variant',task['variant'],'--seed',str(task['seed']),'--model',task['model'],'--config',str(cfgpath)]
   rc=run_cmd(cmd,log)
   summary=out/'summary.json'; ok=rc==0 and summary.exists() and json.loads(summary.read_text()).get('status')=='SUCCEEDED' and (out/'checkpoints/best.pt').exists() and (out/'checkpoints/last.pt').exists()
   task['train_status']='DONE' if ok else 'FAILED'; task['eval_status']='PENDING'; task['last_exit_code']=rc; task['last_error']='' if ok else f'train rc={rc}'
  else:
   task['eval_status']='IN_PROGRESS'; save(reg)
   eval_cfg=dict(cfg); eval_cfg['pretrained']=False; evalpath=ROOT/'results/schedule'/f"eval_config_{task['task_id']}.yaml"; evalpath.write_text(yaml.safe_dump(eval_cfg))
   cmd=[sys.executable,str(ROOT/'scripts/evaluate_legacy.py'),'--allowlist',str(ROOT/a.overlap_allowlist),'--variants',task['variant'],'--seeds',str(task['seed']),'--model',task['model'],'--config',str(evalpath)]
   rc=run_cmd(cmd,log); summ=ROOT/'results/aggregate/predictions'/f'{rid}.summary.json'; ok=rc==0 and summ.exists()
   task['eval_status']='DONE' if ok else 'FAILED'; task['last_exit_code']=rc; task['last_error']='' if ok else f'eval rc={rc}'
  task['status']='DONE' if task['train_status']=='DONE' and task['eval_status']=='DONE' else task['status']; task['last_finished_at']=now(); save(reg)
  c=counts(reg); remaining=sum(t['train_status']!='DONE' or t['eval_status']!='DONE' for t in filt)
  report={'task_id':task['task_id'],'run_id':rid,'action':action,'exit_code':task.get('last_exit_code'),'success':task['last_error']=='','counts':c,'remaining_phase_tasks':remaining,'next_action':'CONTINUE' if remaining else 'PHASE_COMPLETE','log':str(log),'updated_at_utc':now()}
  rp=ROOT/'results/schedule'/f'phase34_chunk_report.json'; tmp=rp.with_suffix('.tmp'); tmp.write_text(json.dumps(report,indent=2)); os.replace(tmp,rp); print(json.dumps(report,indent=2)); return 0 if report['success'] else 1
if __name__=='__main__': raise SystemExit(main())
