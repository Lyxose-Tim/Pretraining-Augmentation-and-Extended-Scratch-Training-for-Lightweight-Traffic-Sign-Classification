"""Self-checked MAC counts and registered CPU/GPU efficiency measurements."""
import argparse
import itertools
import os
import platform
import statistics
import sys
import time
import numpy as np
import torch
from torchvision import models as tv
from .common import ROOT,AGG,atomic_csv,read_csv,read_json,utc,lock
from .models import ARCHS,WEIGHTS,build_model

COLUMNS=['arch','module','input_size','params','gflops','flops_selfcheck_ratio','cpu_ms_median','cpu_ms_iqr','gpu_ms_b1_median','gpu_ms_b1_iqr','gpu_ips_b256_median','cpu_model','gpu_model','torch_version','measured_at_utc']

def count_macs(model,size):
    total=[0];handles=[]
    def hook(layer,inputs,output):
        if isinstance(layer,torch.nn.Conv2d):total[0]+=output.numel()*(layer.in_channels//layer.groups)*layer.kernel_size[0]*layer.kernel_size[1]
        elif isinstance(layer,torch.nn.Linear):total[0]+=output.numel()*layer.in_features
    for layer in model.modules():
        if isinstance(layer,(torch.nn.Conv2d,torch.nn.Linear)):handles.append(layer.register_forward_hook(hook))
    try:
        model.eval()
        with torch.inference_mode():model(torch.zeros(1,3,size,size,device=next(model.parameters()).device))
    finally:
        for handle in handles:handle.remove()
    return total[0]/1e9

def selfcheck(arch):
    model=getattr(tv,arch)(weights=None).eval()
    measured=count_macs(model,224);expected=WEIGHTS[arch].DEFAULT.meta['_ops']
    ratio=measured/expected
    if abs(ratio-1)>0.05:raise RuntimeError('FLOPs selfcheck failed: '+arch+' '+str(ratio))
    return ratio

def latency(model,x,gpu=False):
    means=[]
    with torch.inference_mode():
        for _ in range(100):model(x)
        if gpu:torch.cuda.synchronize()
        for _ in range(5):
            measurements=[]
            for _ in range(300):
                if gpu:torch.cuda.synchronize()
                start=time.perf_counter();model(x)
                if gpu:torch.cuda.synchronize()
                measurements.append((time.perf_counter()-start)*1000)
            means.append(statistics.mean(measurements))
    return float(np.median(means)),float(np.percentile(means,75)-np.percentile(means,25))

def throughput(model,x):
    rates=[]
    with torch.inference_mode():
        for _ in range(20):model(x)
        for _ in range(5):
            torch.cuda.synchronize();start=time.perf_counter()
            for _ in range(50):model(x)
            torch.cuda.synchronize();rates.append(50*len(x)/(time.perf_counter()-start))
    return float(np.median(rates))

def cpu_name():
    for line in open('/proc/cpuinfo'):
        if line.startswith('model name'):return line.split(':',1)[1].strip()
    return platform.processor()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archs',required=True);parser.add_argument('--module');parser.add_argument('--input-sizes',default='128')
    parser.add_argument('--module-grid',action='store_true')
    args=parser.parse_args();os.chdir(ROOT)
    archs=ARCHS if args.archs=='all' else args.archs.split(',');sizes=[int(x) for x in args.input_sizes.split(',')]
    components=[('M000',False,False)]
    if args.module_grid:components=[('M000',False,False),('M100',True,False),('M010',False,True),('M110',True,True)]
    elif args.module:
        selected=read_json(ROOT/'results_v2/pilot/module_final.json')['selected'] if args.module=='@MODULE_FINAL' else args.module
        if selected not in ['M'+format(i,'03b') for i in range(8)]:raise ValueError('Invalid module code.')
        components=[(selected,selected[1]=='1',selected[2]=='1')]
    torch.set_num_threads(1)
    if not torch.cuda.is_available():raise RuntimeError('GPU required for complete efficiency row.')
    with lock(ROOT/'logs_v2/gpu_train.lock'):
        rows=read_csv(AGG/'efficiency.csv') if (AGG/'efficiency.csv').exists() else []
        keys={(r['arch'],r['module'],int(r['input_size'])) for r in rows}
        for arch in archs:
            ratio=selfcheck(arch)
            for size,(code,ls,msf) in itertools.product(sizes,components):
                if (arch,code,size) in keys:continue
                model=build_model(arch,False,43,ls_stem=ls,msf_head=msf).eval()
                params=sum(p.numel() for p in model.parameters())
                if arch=='mobilenet_v3_small' and code=='M000' and params!=1561931:raise RuntimeError('Parameter selfcheck failed.')
                gflops=count_macs(model,size);cpu_ms,cpu_iqr=latency(model,torch.randn(1,3,size,size))
                model.cuda();gpu_ms,gpu_iqr=latency(model,torch.randn(1,3,size,size,device='cuda'),True)
                ips=throughput(model,torch.randn(256,3,size,size,device='cuda'))
                rows.append(dict(zip(COLUMNS,[arch,code,size,params,gflops,ratio,cpu_ms,cpu_iqr,gpu_ms,gpu_iqr,ips,cpu_name(),torch.cuda.get_device_name(0),torch.__version__,utc()])))
                atomic_csv(AGG/'efficiency.csv',COLUMNS,rows)
                print('MEASURED',arch,code,size,flush=True)
                del model;torch.cuda.empty_cache()
    return 0
if __name__=='__main__':sys.exit(main())
