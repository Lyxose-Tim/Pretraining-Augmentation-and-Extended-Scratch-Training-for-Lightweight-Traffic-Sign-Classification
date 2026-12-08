"""Join the active robustness run, validate all registered outputs and finish P0."""
import os, sys, subprocess, time
from pathlib import Path
from .common import ROOT, AGG, lock, atomic_json, atomic_text, atomic_csv, read_json, read_csv, record_step, utc
from .robust import CONDITIONS

def main():
    os.chdir(ROOT); state=ROOT/'results_v2/p0_finish.json'
    def status(stage,**extra):atomic_json(state,dict(stage=stage,utc=utc(),pid=os.getpid(),**extra))
    def run(step,mod,*args):
        command=[sys.executable,'-B','-m','v2.'+mod,*args]
        with (ROOT/f'logs_v2/{step}_{mod}.log').open('a') as stream:subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
    with lock(ROOT/'logs_v2/p0_finish.lock'):
        try:
            stage='S8.2'; assert all(read_json(ROOT/'results_v2/pilot/select_g5.json')['checks'].values());start=utc();status(stage)
            import fcntl
            with (ROOT/'logs_v2/test_access.lock').open('a') as guard:fcntl.flock(guard,fcntl.LOCK_EX);fcntl.flock(guard,fcntl.LOCK_UN)
            rows=read_csv(AGG/'robustness.csv');ids={r['run_id'] for r in read_csv(AGG/'runs.csv') if r['exp_id'] in ('E2','E4','E16') and r['status']=='SUCCEEDED' and r['pretrained']=='True'}
            expected={(rid,c) for rid in ids for c in CONDITIONS}
            if len(rows)!=1020 or {(r['run_id'],r['condition']) for r in rows}!=expected or not all(int(r['n'])==12630 and (ROOT/'results_v2/robust_preds'/(r['run_id']+'__'+r['condition']+'.npz')).is_file() for r in rows):raise RuntimeError('Incomplete robustness outputs; inspect the original worker log before resuming.')
            record_step(stage,start,['v2.robust --exp E2,E4,E16 --pretrained-only'],['results_v2/aggregate/robustness.csv'],'PASS',{'models':len(ids),'rows':len(rows)})
            stage='S8.3';start=utc();status(stage);run(stage,'efficiency','--archs','all');eff=read_csv(AGG/'efficiency.csv');assert len(eff)==5 and all(abs(float(r['flops_selfcheck_ratio'])-1)<=.05 for r in eff)
            record_step(stage,start,['v2.efficiency --archs all'],['results_v2/aggregate/efficiency.csv'],'PASS',{'architectures':[x['arch'] for x in eff]})
            stage='S9.1';start=utc();status(stage);run(stage,'aggregate');run(stage,'stats','--family','primary');tests=[r for r in read_csv(AGG/'contrasts.csv') if r['family']=='primary'];assert {x['contrast_id'] for x in tests}=={'H'+str(i) for i in range(1,8)} and all(int(x['n'])==(5 if x['contrast_id'] in ('H1','H2') else 10) for x in tests)
            record_step(stage,start,['v2.aggregate','v2.stats --family primary'],['results_v2/aggregate/contrasts.csv'],'PASS',{'primary_tests':7})
            stage='S9.2';start=utc();status(stage);run(stage,'figures','--phase','P0');files=[]
            for prefix,count,folder,exts in [('T',6,'tables',['.csv','.tex']),('F',7,'figures',['.pdf','.png','_source.csv'])]:
                for i in range(1,count+1):
                    for ext in exts:
                        paths=list((ROOT/'results_v2'/folder).glob(f'{prefix}{i}_*{ext}'));assert len(paths)==1 and paths[0].stat().st_size>0;files.append(str(paths[0].relative_to(ROOT)))
            record_step(stage,start,['v2.figures --phase P0'],files,'PASS',{'validated_outputs':len(files)})
            stage='S9.3';start=utc();status(stage);summ=read_csv(AGG/'summary_formal5.csv');mainrow=next(r for r in summ if r['variant']=='V111' and r['view']=='official_full');g5=read_json(ROOT/'results_v2/pilot/select_g5.json');pct=lambda x:f'{100*float(x):.3f}'
            lines=['# P0 实验报告','',f"主模型在官方测试集上的准确率为 {pct(mainrow['test_acc_mean'])}%，Macro-F1 为 {pct(mainrow['test_macro_f1_mean'])}%（五个正式 seed）；相对 v1 的 Macro-F1 均值差为 {pct(float(mainrow['test_macro_f1_mean'])-g5['v1_floor'])} 个百分点。",'', 'G0 精确复现；G1 协议冻结；G2 基线通过；G3 触发扩 seed；G5 五项通过。GTSRB 使用 PNG 版本并剔除重复 track，v1 已接触测试集。v2 仅按验证集选择协议，统一使用最后一轮权重。无预训练对照沿用微调超参，T6 同时给出三倍训练预算结果。','', '|主检验|逐 seed 均值差（百分点）|95% CI（百分点）|Holm p|结论|','|---|---:|---|---:|---|']
            for r in tests:lines.append(f"|{r['contrast_id']}|{pct(r['mean_diff'])}|[{pct(r['ci_low'])}, {pct(r['ci_high'])}]|{float(r['p_holm']):.5g}|"+('显著' if r['significant_holm']=='1' else '未检出显著差异')+'|')
            lines+=['','T1 记录所有 pilot 候选；T2 仅用五个正式 seed；T3 为同协议实测基线；T4 为不同协议的文献报告值；T5 和 T6 分别给出统计检验与预算对照。各表、图及源数据见同级 tables、figures、aggregate 目录。图片级区间以已训练模型为条件，不含训练随机性。P1/P2 未完成项见 logs_v2/incomplete.md。']
            report=ROOT/'results_v2/reports/P0_report.md';atomic_text(report,'\n'.join(lines)+'\n');record_step(stage,start,['v2.p0_finish'],[str(report)],'PASS',{'primary_tests':7,'tables':6,'figures':7});status('P0_COMPLETE');return 0
        except BaseException as e:status(stage,status='FAILED',error=repr(e));raise
if __name__=='__main__':sys.exit(main())
