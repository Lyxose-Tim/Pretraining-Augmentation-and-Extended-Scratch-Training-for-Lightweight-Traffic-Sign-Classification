"""Wait for verified P0 completion, run T7–T9, then start gated P1 experiments."""
import json,os,subprocess,sys,time
from .common import ROOT,atomic_json,atomic_text,read_json,record_step,utc,lock

def main():
    os.chdir(ROOT); state=ROOT/'results_v2/p1_execution.json'; stage='WAIT_P0'; stage_start=utc()
    def mark(status,**extra):atomic_json(state,dict(stage=stage,status=status,pid=os.getpid(),updated_at_utc=utc(),**extra))
    def run(module,*args):
        command=[sys.executable,'-B','-m','v2.'+module,*args]
        with (ROOT/f'logs_v2/{stage}_continuation.log').open('a') as log:
            while True:
                p=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
                if module=='matrix' and p.returncode==75:continue
                p.check_returncode();break
    with lock(ROOT/'logs_v2/p1_continuation.lock'):
        try:
            mark('WAITING')
            while True:
                p=read_json(ROOT/'results_v2/p0_finish.json')
                if p.get('status')=='FAILED':raise RuntimeError('P0 failed: '+str(p))
                if p['stage']=='P0_COMPLETE':break
                os.kill(p['pid'],0);time.sleep(30)
            from .evaluate import passed_step
            passed_step('S9.3');stage='S10.1';stage_start=utc();mark('RUNNING')
            import torch
            from .models import build_model,MNV3MSF
            torch.set_num_threads(1);torch.manual_seed(101)
            base=build_model('mobilenet_v3_small',True,43).eval();x=torch.randn(2,3,128,128);y=x.clone();channels={}
            with torch.inference_mode():
                for i,layer in enumerate(base.features):
                    y=layer(y)
                    if i in (3,8,12):channels[i]=y.shape[1]
                taps=[channels[i] for i in (12,3,8)]
                if taps!=[576,24,48]:raise RuntimeError('T7 tap channels: '+str(taps))
                ref=base(x);n=sum(p.numel() for p in base.parameters());delta=(MNV3MSF(base).eval()(x)-ref).abs().max().item()
                if delta>1e-5:raise RuntimeError('T8 logit delta: '+str(delta))
                stem=build_model('mobilenet_v3_small',False,43,ls_stem=True).eval();size=list(stem.features(x).shape[-2:]);n2=sum(p.numel() for p in stem.parameters());assert size==[8,8] and n==n2
            record_step(stage,stage_start,['v2.p1_start T7–T9'],['v2/models.py'],'PASS',{'T7_channels':taps,'T8_max_abs':delta,'T9_shape':size,'params':n2})
            for step in ['S10.2','S10.3','S11.1','S12.1','S13.1']:
                stage=step;stage_start=utc();mark('RUNNING');run('select','--stage','g8');cal=read_json(ROOT/'results_v2/pilot/select_g8.json')
                if cal['phase']!='ALL_P1':raise RuntimeError('Calendar gate requires scope review: '+cal['phase'])
                run('matrix','--step',step,'--max-minutes','600')
                if step=='S10.2':run('select','--stage','module_pilot')
                if step=='S10.3' and read_json(ROOT/'results_v2/pilot/module_pilot.json')['passed']:run('select','--stage','module_final')
            mark('READY_FOR_S14.1');return 0
        except BaseException as error:
            mark('STOP',error=repr(error))
            if stage=='S10.1':record_step(stage,stage_start,['v2.p1_start T7–T9'],['v2/models.py'],'STOP',{'error':repr(error)})
            raise
if __name__=='__main__':sys.exit(main())
