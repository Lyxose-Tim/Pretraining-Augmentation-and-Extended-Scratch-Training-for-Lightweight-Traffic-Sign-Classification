#!/usr/bin/env python
import argparse, datetime, fcntl, json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
QUEUE=ROOT/'results/schedule/queue.json'; LOCK=ROOT/'results/schedule/resume.lock'; HEART=ROOT/'results/schedule/heartbeat.json'
sys.path.insert(0,str(ROOT/'scripts'))
from manage_overlap_exception import verify

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def loadq(): return json.loads(QUEUE.read_text())
def saveq(q):
 q['updated_at']=now(); t=QUEUE.with_suffix('.tmp'); t.write_text(json.dumps(q,indent=2)); os.replace(t,QUEUE)
def atomic_json(path,data):
 t=path.with_suffix('.tmp'); t.write_text(json.dumps(data,indent=2)); os.replace(t,path)
def heartbeat(**kw):
 d={'updated_at':now(),'pid':os.getpid(),'alive':True}; d.update(kw); atomic_json(HEART,d)
def selected(tasks,a): return [x for x in tasks if (not a.variant or x['variant']==a.variant) and (a.seed is None or x['seed']==a.seed)]
def audit_allowlist(path):
 if not path: return {'valid':False,'reason':'no allowlist supplied'}
 return verify(path)
def reconcile(q,allow_result):
 changes=[]
 for t in q['tasks']:
  if t.get('protected'): continue
  old=t.get('train_status'); reason=t.get('blocked_reason') or ('DATA_OVERLAP' if 'overlap' in t.get('reason','') else None)
  if old in ('BLOCKED_PROTECTED_ASSET','BLOCKED') and reason=='DATA_OVERLAP':
   t['train_status']='READY'; t['eval_status']='PENDING'; t['blocked_reason']=None; t['reason']='exact overlap covered by frozen allowlist; overlap disclosed'; changes.append({'run_id':t['run_id'],'from':old,'to':'READY','basis':'DATA_OVERLAP covered by allowlist'})
 q['active_overlap_allowlist']=allow_result['allowlist_sha256']
 report={'created_at':now(),'allowlist':allow_result,'changes':changes,'unchanged_protected':[t['run_id'] for t in q['tasks'] if t.get('protected')],'remaining_blocked':[{'run_id':t['run_id'],'reason':t.get('blocked_reason')} for t in q['tasks'] if t.get('train_status','').startswith('BLOCKED') and t.get('blocked_reason')!='DATA_OVERLAP']}
 atomic_json(ROOT/'results/schedule/reconcile_report.json',report); q['blocked_by_data_audit']=bool(report['remaining_blocked']); saveq(q); return report
def status(q, tasks):
 from collections import Counter
 return {'blocked_by_data_audit':q.get('blocked_by_data_audit'),'counts':dict(Counter(t.get('train_status') for t in q['tasks'])),'eval_counts':dict(Counter(t.get('eval_status') for t in q['tasks'])),'selected':tasks}
def run_tasks(q,tasks,a):
 start=time.monotonic(); admitted=0; batch_id=datetime.datetime.now(datetime.timezone.utc).strftime('batch_%Y%m%dT%H%M%SZ'); batch=ROOT/'results/schedule'/batch_id; batch.mkdir(parents=True,exist_ok=True); manifest={'batch_id':batch_id,'started_at':now(),'max_minutes':a.max_minutes,'stop_admitting_minutes':a.stop_admitting_minutes,'allowlist':a.overlap_allowlist,'tasks':[]}
 for task in tasks:
  if task.get('protected') or task.get('train_status') not in ('READY','PENDING','INTERRUPTED'): continue
  if task.get('train_status')=='INTERRUPTED' and not (a.resume or a.retry_failed): continue
  if admitted>=a.max_tasks_per_batch or time.monotonic()-start >= a.stop_admitting_minutes*60: break
  task['train_status']='RUNNING'; task['started_at']=now(); saveq(q); heartbeat(phase=a.phase,current_run=task['run_id'],train_status='RUNNING',last_progress_at=now(),batch_id=batch_id)
  log=ROOT/'logs/resume'/f"{task['run_id']}.log"; log.parent.mkdir(parents=True,exist_ok=True)
  cmd=[sys.executable,str(ROOT/'pipeline.py'),'--phase','train','--variant',task['variant'],'--seed',str(task['seed'])]
  with open(log,'a') as lf:
   lf.write(f'[{now()}] command={cmd}\n'); proc=subprocess.Popen(cmd,cwd=ROOT,stdout=lf,stderr=subprocess.STDOUT); task['child_pid']=proc.pid; saveq(q)
   while proc.poll() is None:
    heartbeat(phase=a.phase,current_run=task['run_id'],train_status='RUNNING',last_progress_at=now(),child_pid=proc.pid,batch_id=batch_id)
    time.sleep(30)
   rc=proc.returncode
  summary=ROOT/'results/runs'/task['run_id']/'summary.json'; success=False
  if summary.exists():
   try: success=json.loads(summary.read_text()).get('status')=='SUCCEEDED'
   except Exception: pass
  task['train_status']='SUCCEEDED' if rc==0 and success else 'FAILED'; task['last_exit_code']=rc; task['updated_at']=now(); task['log']=str(log); task['last_progress_at']=now(); manifest['tasks'].append({'run_id':task['run_id'],'command':cmd,'exit_code':rc,'status':task['train_status']}); admitted+=1; saveq(q); heartbeat(phase=a.phase,current_run=None,train_status=task['train_status'],last_progress_at=now(),batch_id=batch_id)
  if task['train_status']=='FAILED' and not a.retry_failed: continue
 manifest['finished_at']=now(); manifest['admitted']=admitted; manifest['status']='COMPLETE' if all(x['status']=='SUCCEEDED' for x in manifest['tasks']) else 'PARTIAL'; atomic_json(batch/'batch_manifest.json',manifest); (batch/'batch_report.md').write_text(f"# Batch Report\n\nStatus: {manifest['status']}\n\nTasks admitted: {admitted}\n")
 return admitted

def main():
 ap=argparse.ArgumentParser(description='Incremental GTSRB resume scheduler')
 ap.add_argument('--phase',choices=['audit','1','2','3','all'],default='1'); ap.add_argument('--variant'); ap.add_argument('--seed',type=int); ap.add_argument('--max-minutes',type=float,default=120); ap.add_argument('--stop-admitting-minutes',type=float,default=90); ap.add_argument('--max-tasks-per-batch',type=int,default=7); ap.add_argument('--resume',action='store_true'); ap.add_argument('--retry-failed',action='store_true'); ap.add_argument('--dry-run',action='store_true'); ap.add_argument('--status',action='store_true'); ap.add_argument('--drain',action='store_true'); ap.add_argument('--overlap-allowlist'); ap.add_argument('--reconcile-blocked',action='store_true'); ap.add_argument('--audit-only',action='store_true'); a=ap.parse_args()
 q=loadq(); tasks=selected(q['tasks'],a)
 allow=None
 if a.overlap_allowlist:
  try: allow=audit_allowlist(a.overlap_allowlist)
  except Exception as e: print(f'BLOCKED: invalid overlap allowlist: {e}',file=sys.stderr); return 2
 if a.status or a.dry_run or a.phase=='audit': print(json.dumps(status(q,tasks),indent=2))
 with open(LOCK,'w') as lf:
  try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError: print('scheduler lock held',file=sys.stderr); return 75
  if a.reconcile_blocked:
   if not allow or not allow.get('valid'): print('BLOCKED: reconcile requires a valid overlap allowlist',file=sys.stderr); return 2
   report=reconcile(q,allow); print(json.dumps(report,indent=2)); q=loadq(); tasks=selected(q['tasks'],a)
  elif (q.get('blocked_by_data_audit') or q.get('active_overlap_allowlist')) and not (allow and allow.get('valid')):
   if a.audit_only or a.dry_run: return 2
   if a.status: return 0
   print('BLOCKED_PROTECTED_ASSET: valid overlap allowlist required',file=sys.stderr); return 2
  if a.audit_only or a.dry_run or a.status: return 0
  if not a.drain:
   run_tasks(q,tasks,a); return 0
  total=0
  while True:
   q=loadq(); tasks=selected(q['tasks'],a); n=run_tasks(q,tasks,a); total+=n
   q=loadq(); pending=[x for x in selected(q['tasks'],a) if x.get('train_status') in ('READY','PENDING')]
   if not pending or n==0: break
   heartbeat(phase=a.phase,current_run=None,train_status='BATCH_COMPLETE',last_progress_at=now(),pending=len(pending))
  heartbeat(phase=a.phase,current_run=None,train_status='DRAIN_COMPLETE',last_progress_at=now(),pending=len(pending)); print(json.dumps({'total_admitted':total,'pending':len(pending)},indent=2)); return 0
if __name__=='__main__': raise SystemExit(main())
