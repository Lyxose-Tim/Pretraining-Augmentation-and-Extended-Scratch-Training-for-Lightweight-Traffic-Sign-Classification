"""Shared v2 provenance, atomic I/O, and configuration helpers."""
from contextlib import contextmanager
from datetime import datetime, timezone
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import yaml

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'results_v2/runs'
PILOT=ROOT/'results_v2/pilot'
AGG=ROOT/'results_v2/aggregate'
MATRIX=ROOT/'docs/exp_plan/02_run_matrix.csv'
FORMAL_SEEDS=(42,2026,3407,1337,9001)
PILOT_SEEDS=(101,202)
EXTRA_SEEDS=(314,1618,2718,4242,8086)
ANALYSIS_SEED=20261115

def utc(): return datetime.now(timezone.utc).isoformat()
def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
def read_json(path): return json.loads(Path(path).read_text())
def atomic_text(path,text):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w') as stream:
        stream.write(text);stream.flush();os.fsync(stream.fileno())
    os.replace(tmp,path)
def atomic_json(path,value): atomic_text(path,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def yaml_text(value): return yaml.safe_dump(value,sort_keys=True,allow_unicode=True)
def save_config(path,cfg): atomic_text(path,yaml_text(cfg))
def load_config(path):
    value=yaml.safe_load(Path(path).read_text())
    if not isinstance(value,dict): raise ValueError('Configuration must be a mapping.')
    return value

def read_csv(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def atomic_csv(path,columns,rows):
    import io
    buffer=io.StringIO(newline='');writer=csv.DictWriter(buffer,fieldnames=columns)
    writer.writeheader();writer.writerows(rows);atomic_text(path,buffer.getvalue())
def append_unique(path,columns,rows,key):
    path=Path(path);existing=read_csv(path) if path.exists() else []
    seen={tuple(str(r[k]) for k in key) for r in existing}
    if len(seen)!=len(existing): raise ValueError('Existing duplicate keys: '+str(path))
    for row in rows:
        ident=tuple(str(row[k]) for k in key)
        if ident in seen:raise ValueError('Duplicate key: '+str(ident))
        seen.add(ident);existing.append(row)
    atomic_csv(path,columns,existing)

def git_commit():
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
def code_clean():
    result=subprocess.check_output(['git','status','--porcelain','--','v2','configs/v2','docs/exp_plan'],cwd=ROOT,text=True)
    if result.strip():raise RuntimeError('Commit code/config changes before training: '+result)
def matrix_rows():
    rows=read_csv(MATRIX)
    if len({r['run_id'] for r in rows})!=len(rows):raise ValueError('Duplicate run ids in matrix.')
    return rows

def run_metadata(run_id,seed):
    if run_id.startswith('SMOKE'):
        if seed not in PILOT_SEEDS:raise ValueError('Unregistered smoke seed.')
        return {'run_id':run_id,'arm_id':run_id,'exp_id':'SMOKE','step_id':'S1.2','priority':'P0'}
    matches=[r for r in matrix_rows() if r['run_id']==run_id and int(r['seeds'])==seed]
    if len(matches)!=1:raise ValueError('Run and seed must match preregistered matrix.')
    return {**matches[0],'arm_id':run_id.rsplit('_s',1)[0]}

def protocol_id(run_id):
    if run_id.startswith(('P_','PB_','PM_','SMOKE')):return 'pilot'
    return sha(ROOT/'results_v2/PROTOCOL_FROZEN.json')[:12]

def env_snapshot():
    import socket,numpy,torch,torchvision
    freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
    return {'python':sys.version,'torch':torch.__version__,'torchvision':torchvision.__version__,
            'numpy':numpy.__version__,'cuda':torch.version.cuda,
            'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else '',
            'hostname':socket.gethostname(),'pip_freeze_sha256':hashlib.sha256(freeze.encode()).hexdigest()}

@contextmanager
def lock(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another process holds '+str(path))
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)

def require_g0():
    gate=read_json(ROOT/'results_v2/g0_repro_comparison.json')
    if gate['decision'] not in ('PASS_EXACT','PASS_DRIFT','NOT_EVALUATED_PLATFORM'):
        raise RuntimeError('G0 does not permit continuation.')

def record_step(step,started,commands,outputs,status,checks):
    value={'step_id':step,'started_at_utc':started,'finished_at_utc':utc(),'commands':commands,'outputs':outputs,'status':status,'checks':checks}
    atomic_text(ROOT/f'logs_v2/steps/{step}.md',f'# {step}\n\n```json\n'+json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n```\n')
