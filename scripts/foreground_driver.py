#!/usr/bin/env python
import argparse, datetime, fcntl, json, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; QUEUE=ROOT/'results/schedule/queue.json'; LOCK=ROOT/'results/schedule/foreground.lock'; REPORT_DIR=ROOT/'results/schedule'
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def load(): return json.loads(QUEUE.read_text())
def save(q):
 q['updated_at']=now(); t=QUEUE.with_suffix('.tmp'); t.write_text(json.dumps(q,indent=2)); os.replace(t,QUEUE)
def summary(q):
 from collections import Counter
 train=Counter(x.get('train_status') for x in q['tasks']); ev=Counter(x.get('eval_status') for x in q['tasks']); both=sum(x.get('eval_status')=='EVAL_SUCCEEDED' for x in q['tasks']); return {'train_completed':sum(x.get('train_status')=='SUCCEEDED' for x in q['tasks']),'train_total':len(q['tasks']),'eval_both_views_completed':both,'eval_total':len(q['tasks']),'train_counts':dict(train),'eval_counts':dict(ev),'ready':train.get('READY',0),'interrupted':train.get('INTERRUPTED',0),'failed':train.get('FAILED',0),'blocked':sum(x.get('train_status','').startswith('BLOCKED') for x in q['tasks'])}
def run_eval(task,allow):
 cmd=[sys.executable,str(ROOT/'scripts/evaluate_legacy.py'),'--allowlist',str(allow),'--variants',task['variant'],'--seeds',str(task['seed'])]
 log=ROOT/'logs/resume'/f"eval_{task['run_id']}.log"; log.parent.mkdir(parents=True,exist_ok=True)
 with open(log,'a') as lf:
  lf.write(f'[{now()}] command={cmd}\n'); rc=subprocess.run(cmd,cwd=ROOT,stdout=lf,stderr=subprocess.STDOUT).returncode
 # evaluate_legacy writes summary only if checkpoint exists; validate it.
 good=(rc==0 and (ROOT/'results/aggregate/predictions'/f"{task['run_id']}.summary.json").exists())
 return rc,good,cmd,str(log)
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--phase',default='1'); ap.add_argument('--max-chunks',type=int,default=1); ap.add_argument('--max-minutes',type=float,default=12); ap.add_argument('--until-empty',action='store_true'); ap.add_argument('--status',action='store_true'); ap.add_argument('--finalize-if-ready',action='store_true'); ap.add_argument('--overlap-allowlist',default='results/overlap_allowlist.json'); a=ap.parse_args()
 with open(LOCK,'w') as lf:
  try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError: print('LOCKED: foreground driver already running',file=sys.stderr); return 75
  from manage_overlap_exception import verify
  try: allow=verify(str(ROOT/a.overlap_allowlist) if not os.path.isabs(a.overlap_allowlist) else a.overlap_allowlist)
  except Exception as e: print(f'AUDIT_BLOCKED: {e}',file=sys.stderr); return 2
  q=load(); selected=None; action=None
  # Evaluation has priority. Existing prediction summaries are the completion evidence.
  for t in q['tasks']:
   if t.get('train_status')=='SUCCEEDED' and t.get('eval_status')!='EVAL_SUCCEEDED': selected=t; action='eval'; break
  if selected is None:
   for t in q['tasks']:
    if t.get('train_status') in ('READY','INTERRUPTED','READY_RESUME'):
     selected=t; action='train'; break
  if a.status:
   print(json.dumps({'next_action':('CONTINUE' if selected else 'PHASE1_COMPLETE'),'action':action,'selected':selected,'summary':summary(q)},indent=2)); return 0
  if selected is None:
   report={'created_at':now(),'status':'NO_RUNNABLE_TASKS','next_action':'PHASE1_COMPLETE' if summary(q)['train_completed']==24 and summary(q)['eval_both_views_completed']==24 else 'NO_RUNNABLE_TASKS','summary':summary(q)}; (REPORT_DIR/'chunk_report.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); return 0
  task=selected; task['eval_status']='EVAL_RUNNING' if action=='eval' else task.get('eval_status','PENDING'); task['last_progress_at']=now(); save(q)
  if action=='eval': rc,good,cmd,log=run_eval(task,ROOT/a.overlap_allowlist); task['eval_status']='EVAL_SUCCEEDED' if good else 'EVAL_FAILED'
  else:
   cmd=[str(ROOT/'resume_pipeline.sh'),'--phase','1','--variant',task['variant'],'--seed',str(task['seed']),'--resume','--max-tasks-per-batch','1','--overlap-allowlist',str(ROOT/a.overlap_allowlist)]; log=ROOT/'logs/resume'/f"{task['run_id']}.foreground.log"; log.parent.mkdir(parents=True,exist_ok=True)
   with open(log,'a') as lf: lf.write(f'[{now()}] command={cmd}\n'); rc=subprocess.run(cmd,cwd=ROOT,stdout=lf,stderr=subprocess.STDOUT).returncode
   good=rc==0 and (ROOT/'results/runs'/task['run_id']/'summary.json').exists() and json.loads((ROOT/'results/runs'/task['run_id']/'summary.json').read_text()).get('status')=='SUCCEEDED'; task['train_status']='SUCCEEDED' if good else 'FAILED'; task['eval_status']='PENDING';
  task['updated_at']=now(); task['last_exit_code']=rc; task['log']=str(log); save(q); s=summary(q); report={'created_at':now(),'action':action,'run_id':task['run_id'],'exit_code':rc,'success':good,'next_action':'CONTINUE' if any(x.get('train_status') in ('READY','INTERRUPTED','READY_RESUME') or (x.get('train_status')=='SUCCEEDED' and x.get('eval_status')!='EVAL_SUCCEEDED') for x in q['tasks']) else 'PHASE1_COMPLETE','summary':s}; (REPORT_DIR/'chunk_report.json').write_text(json.dumps(report,indent=2)); (REPORT_DIR/f"chunk_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json").write_text(json.dumps(report,indent=2)); print(f"[Train: {s['train_completed']}/{s['train_total']} completed, {s['train_total']-s['train_completed']} remaining]"); print(f"[Eval: {s['eval_both_views_completed']}/{s['eval_total']} complete for both views]"); print(f"[Queue: ready={s['ready']}, interrupted={s['interrupted']}, failed={s['failed']}, blocked={s['blocked']}]"); print(json.dumps(report,indent=2)); return 0 if good else 1
if __name__=='__main__': raise SystemExit(main())
