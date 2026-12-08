"""Resume registered E13 and finish P1; all GPU stages run serially."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path('/root/experiments/traffic_signs')
sys.path.insert(0,str(ROOT))
from v2.common import atomic_json,lock,utc

STATE=ROOT/'results_v2/btsc_p1_continuation.json'
def main():
    os.chdir(ROOT)
    stage='WAIT_EXISTING_MATRIX'
    started=utc()
    def mark(status,**details):
        atomic_json(STATE,dict(stage=stage,status=status,pid=os.getpid(),started_at_utc=started,updated_at_utc=utc(),**details))
    def execute(command,chunked=False):
        mark('RUNNING',command=command)
        with (ROOT/f'logs_v2/{stage}_uploaded_continuation.log').open('a') as stream:
            while True:
                result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
                if chunked and result.returncode==75:continue
                result.check_returncode()
                break
    with lock(ROOT/'logs_v2/btsc_p1_continuation.lock'):
        try:
            mark('WAITING')
            with (ROOT/'logs_v2/matrix.lock').open('a') as stream:
                fcntl.flock(stream,fcntl.LOCK_EX)
                fcntl.flock(stream,fcntl.LOCK_UN)
            stage='G8'
            execute([sys.executable,'-B','-m','v2.select','--stage','g8'])
            stage='S14.2'
            execute([sys.executable,'-B','-m','v2.matrix','--step','S14.2','--max-minutes','10'],chunked=True)
            stage='READY_FOR_ANALYSIS_FIXES'
            mark('READY')
            return
        except BaseException as exc:
            mark('FAILED',error=repr(exc))
            raise
if __name__=='__main__':main()
