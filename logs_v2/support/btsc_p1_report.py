"""Validate completed G4-skipped P1 evidence, then write report and S15 logs.
This does not train, evaluate, tune, or alter existing scientific result tables.
Run after evaluation, efficiency, aggregate, stats all, and btsc_p1_figures.py.
"""
import csv,hashlib,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
ROOT=Path('/root/experiments/traffic_signs');sys.path.insert(0,str(ROOT))
from v2.common import atomic_json,atomic_text,read_csv,read_json,record_step,utc,FORMAL_SEEDS
AGG=ROOT/'results_v2/aggregate';RUNS=ROOT/'results_v2/runs'

def require(condition,message):
    if not condition:raise RuntimeError(message)

def near(a,b,message,tolerance=1e-10):
    require(math.isclose(float(a),float(b),rel_tol=tolerance,abs_tol=tolerance),message)

def check_contrast(row,weights,index):
    diffs=[sum(w*float(index[arm+'_s'+str(seed)]['macro_f1']) for arm,w in weights.items()) for seed in FORMAL_SEEDS]
    require(int(row['n'])==5 and int(row['df'])==4,'P1 contrast must use exactly five formal seeds: '+row['contrast_id'])
    require(row['metric']=='macro_f1','Incorrect P1 metric')
    require(np.allclose([float(x) for x in row['diffs'].split(';')],diffs,rtol=1e-10,atol=1e-10),'Paired differences mismatch')
    mean=float(np.mean(diffs));sd=float(np.std(diffs,ddof=1));half=float(stats.t.ppf(.975,4)*sd/math.sqrt(5))
    near(row['mean_diff'],mean,'Mean difference mismatch');near(row['sd_diff'],sd,'SD mismatch')
    near(row['ci_low'],mean-half,'CI low mismatch');near(row['ci_high'],mean+half,'CI high mismatch')
    if sd>0:
        result=stats.ttest_1samp(diffs,0)
        near(row['t'],result.statistic,'t statistic mismatch');near(row['p_raw'],result.pvalue,'Raw p mismatch')
    require(float(row['boot_ci_low'])<=float(row['boot_ci_high']),'Bootstrap interval inverted')

def main():
    started=utc();pilot=read_json(ROOT/'results_v2/pilot/module_pilot.json')
    require(pilot['passed'] is False,'This validator is specifically for the G4 failed branch')
    matrix=read_csv(ROOT/'docs/exp_plan/02_run_matrix.csv');registry=read_json(ROOT/'results_v2/registry.json')
    targets=[r for r in matrix if r['kind']=='train' and r['exp_id'] in ('E10','E11','E12','E13') and '@MODULE_FINAL' not in r['config_diff']]
    require(Counter(r['exp_id'] for r in targets)==Counter(E10=20,E11=30,E12=15,E13=20),'Unexpected P1 matrix scope')
    ids={r['run_id'] for r in targets};require(len(ids)==85,'P1 must contain 85 distinct formal runs')
    skipped=[r for r in matrix if r['step_id']=='S10.3' or (r['exp_id']=='E13' and '@MODULE_FINAL' in r['config_diff'])]
    require(len(skipped)==40 and all(registry.get(r['run_id'],{}).get('status')=='SKIPPED_BY_GATE' for r in skipped),'G4 skipped runs incorrectly recorded')
    alltests=read_csv(AGG/'test_results.csv');tests=[r for r in alltests if r['run_id'] in ids]
    require(len(tests)==150 and len({(r['run_id'],r['view']) for r in tests})==150,'P1 test rows must total 150 unique run/view keys')
    index={r['run_id']:r for r in alltests if r['view']=='official_full'}
    meta=read_json(ROOT/'data/manifests_v2/btsc_meta.json')
    require(meta['train_classes']==meta['test_classes']==62 and meta['bad_images']==0 and meta['train_test_overlap_after']==0,'BelgiumTSC G7 checks failed')
    for r in targets:
        rid=r['run_id'];s=read_json(RUNS/rid/'summary.json');cfg=s['config']
        require(registry[rid]['status']=='SUCCEEDED' and s['status']=='SUCCEEDED' and s['epochs_done']==30 and cfg['epochs']==30,'Incomplete formal run: '+rid)
        require(s['seed']==int(r['seeds']) and s['seed'] in FORMAL_SEEDS,'Wrong formal seed: '+rid)
        rows=[t for t in tests if t['run_id']==rid];want={'official_full'} if r['exp_id']=='E13' else {'official_full','nonoverlap'}
        require({t['view'] for t in rows}==want,'Incorrect views: '+rid)
        require(all(t['final_ckpt_sha256']==s['final_ckpt_sha256'] for t in rows),'Test checkpoint identity mismatch: '+rid)
        for t in rows:
            expected_n=meta['test_images'] if r['exp_id']=='E13' else (12630 if t['view']=='official_full' else 12622)
            require(int(t['n'])==expected_n,'Test size mismatch: '+rid)
        with np.load(ROOT/'results_v2/preds'/f'{rid}__test_clean.npz') as pred:
            require(len(pred['sample_id'])==int(index[rid]['n']) and len(set(pred['sample_id']))==len(pred['sample_id']),'Prediction count mismatch: '+rid)
            require(len(pred['y_true'])==len(pred['y_pred'])==len(pred['sample_id']),'Prediction arrays misaligned: '+rid)
        if r['exp_id']=='E13':
            require(cfg['dataset']=='btsc' and cfg['num_classes']==62 and cfg['val_manifest'] is None,'Cross-dataset configuration mismatch: '+rid)
    eff=read_csv(AGG/'efficiency.csv');keys={(r['arch'],r['module'],int(r['input_size'])) for r in eff}
    archs=['mobilenet_v3_small','resnet18','efficientnet_b0','mobilenet_v2','shufflenet_v2_x1_0']
    expected={(a,'M000',128) for a in archs}|{('mobilenet_v3_small','M000',s) for s in (96,160,224)}|{('mobilenet_v3_small',m,128) for m in ('M100','M010','M110')}
    require(len(eff)==11 and keys==expected,'Efficiency must contain 11 unique registered rows')
    require(all(abs(float(r['flops_selfcheck_ratio'])-1)<=.05 and all(math.isfinite(float(r[k])) and float(r[k])>0 for k in ('params','gflops','cpu_ms_median','gpu_ms_b1_median','gpu_ips_b256_median')) for r in eff),'Efficiency values failed checks')
    contrast=read_csv(AGG/'contrasts.csv');p1=[r for r in contrast if r['family'] in ('aug_decomp','cross_backbone_resnet18','cross_backbone_mobilenet_v2','btsc')]
    require(len(p1)==9 and not any(r['family']=='module' for r in contrast),'G4-failed P1 must have nine confirmatory contrasts, no module family')
    definitions={**{'A_'+v:{'E10_mnv3s_'+v:1,'E2_mnv3s_V100':-1} for v in ('R1','R2','R4','R5')},'BT_AB':{'E13_btsc_mnv3s_V111':1,'E13_btsc_mnv3s_V100':-1}}
    for arch in ('resnet18','mobilenet_v2'):
        definitions[arch+'_P']={'E11_'+arch+'_V100':1,'E11_'+arch+'_V000':-1}
        definitions[arch+'_AB']={'E4_'+arch+'_V111':1,'E11_'+arch+'_V100':-1}
    require({r['contrast_id'] for r in p1}==set(definitions),'P1 contrast IDs differ')
    for r in p1:check_contrast(r,definitions[r['contrast_id']],index)
    for family in {r['family'] for r in p1}:
        rows=sorted([r for r in p1 if r['family']==family],key=lambda r:float(r['p_raw']));prev=0
        for i,r in enumerate(rows):
            prev=max(prev,min(1,(len(rows)-i)*float(r['p_raw'])));near(r['p_holm'],prev,'Holm mismatch: '+family)
            require(int(r['significant_holm'])==int(prev<.05),'Significance flag mismatch')
    bt_acc=[r for r in contrast if r['contrast_id']=='BT_AB_ACC']
    require(len(bt_acc)==1 and bt_acc[0]['dataset']=='btsc' and bt_acc[0]['family']=='exploratory','BT_AB_ACC dataset metadata must be btsc, exploratory family retained')
    primary=[r for r in contrast if r['family']=='primary']
    require({r['contrast_id'] for r in primary}=={'H'+str(i) for i in range(1,8)},'Primary family missing')
    expand=read_json(ROOT/'results_v2/pilot/seed_decision.json')['expand']
    require(all(int(r['n'])==(10 if expand and r['contrast_id'] in ('H3','H4','H5','H6','H7') else 5) for r in primary),'P0 seed rule broken')
    outputs=[]
    for name,nrows in [('T8_augmentation_decomposition',8),('T9_cross_backbone',8),('T10_belgiumtsc',4)]:
        for ext in ('.csv','.tex'):
            p=ROOT/'results_v2/tables'/(name+ext);require(p.is_file() and p.stat().st_size>0,'Missing '+str(p));outputs.append(str(p.relative_to(ROOT)))
        rows=read_csv(ROOT/'results_v2/tables'/(name+'.csv'));require(len(rows)==nrows and all(int(r['n_seeds'])==5 for r in rows),'P1 table must use five formal seeds: '+name)
    for name in ('F9_resolution_sensitivity','F10_cross_backbone_effects'):
        for ext in ('.pdf','.png','_source.csv'):
            p=ROOT/'results_v2/figures'/(name+ext);require(p.is_file() and p.stat().st_size>0,'Missing '+str(p));outputs.append(str(p.relative_to(ROOT)))
    f9=read_csv(ROOT/'results_v2/figures/F9_resolution_sensitivity_source.csv')
    require(len(f9)==4 and {int(r['input_size']) for r in f9}=={96,128,160,224} and all(int(r['n_seeds'])==5 for r in f9),'F9 must contain four resolutions and five seeds each')
    formal={r['arm_id']:r for r in read_csv(AGG/'summary_formal5.csv') if r['view']=='official_full'}
    f9ref=next(r for r in f9 if int(r['input_size'])==128)
    for field in ('test_acc_mean','test_acc_sd','test_macro_f1_mean','test_macro_f1_sd'):
        near(f9ref[field],formal['E2_mnv3s_V111'][field],'F9 formal-five reference mismatch')
    for r in read_csv(ROOT/'results_v2/tables/T8_augmentation_decomposition.csv'):
        if r['exp_id']=='E2':
            for field in ('test_acc_mean','test_acc_sd','test_macro_f1_mean','test_macro_f1_sd'):
                near(r[field],formal[r['arm_id']][field],'T8 formal-five reference mismatch')
    f10=read_csv(ROOT/'results_v2/figures/F10_cross_backbone_effects_source.csv')
    require(len(f10)==4 and all(int(r['n'])==5 for r in f10),'F10 requires four five-seed contrasts')
    summaries=[r for r in read_csv(AGG/'summary_by_arm.csv') if r['exp_id']=='E13' and r['view']=='official_full']
    require(len(summaries)==4 and all(int(r['n_seeds'])==5 for r in summaries),'E13 four complete arms required')
    train_classes={int(r['label']) for r in read_csv(ROOT/'data/manifests_v2/btsc_train.csv')}
    test_classes={int(r['label']) for r in read_csv(ROOT/'data/manifests_v2/btsc_test.csv')}
    missing_test_classes=sorted(set(range(62))-test_classes)
    require(len(test_classes)>0 and test_classes.issubset(set(range(62))),'Invalid BelgiumTSC test labels')
    pct=lambda x:f'{100*float(x):.3f}'
    lines=['# P1 实验报告','',f'P1 已完成并评估 85 个正式 run：E10 20 个、E11 30 个、E12 15 个、E13 20 个；测试结果共 150 行。所有 P1 推断检验及图表引用均使用五个正式 seed：{", ".join(map(str,FORMAL_SEEDS))}。','',f'BelgiumTSC 使用上传的 Training/Testing ZIP：训练 {meta["train_images"]} 张、测试 {meta["test_images"]} 张，各有 62 个类别目录，训练实际非空类别 {len(train_classes)} 个、测试实际非空类别 {len(test_classes)} 个，全部图像可读；训练–测试文件 SHA-256 交集为 {meta["train_test_overlap_before"]}。不划验证集，不调整超参数，按冻结协议独立训练 30 epoch，以最后 epoch checkpoint 评估。测试集中没有样本的类别为 {missing_test_classes}；Macro-F1 按预注册协议仅对测试中出现的 {len(test_classes)} 类计算，不能声称测试集覆盖全部 62 类。该实验属于另一数据集上的独立训练验证，不是 GTSRB checkpoint 的零样本迁移。','', '|BelgiumTSC 配置|Accuracy 均值 ± SD（%）|Macro-F1 均值 ± SD（%）|seed 数|','|---|---:|---:|---:|']
    for r in summaries:lines.append(f'|{r["arm_id"]}|{pct(r["test_acc_mean"])} ± {pct(r["test_acc_sd"])}|{pct(r["test_macro_f1_mean"])} ± {pct(r["test_macro_f1_sd"])}|5|')
    lines+=['','P1 确认性检验采用配对 seed 的双侧 t 检验；增强分解四项在同一家族内 Holm 校正，跨 backbone 各架构两项分别校正，BelgiumTSC 因 G4 未通过仅保留一项检验。','', '|检验|家族|均值差（百分点）|95% t CI（百分点）|Holm p|结论|','|---|---|---:|---|---:|---|']
    for r in p1:lines.append(f'|{r["contrast_id"]}|{r["family"]}|{pct(r["mean_diff"])}|[{pct(r["ci_low"])}, {pct(r["ci_high"])}]|{float(r["p_holm"]):.6g}|'+('显著' if int(r['significant_holm']) else '未检出显著差异')+'|')
    full=next(c for c in pilot['candidates'] if c['name']=='PM_FULL');baseline=pilot['baseline']
    pilot_lines=['','完整模块 pilot 验证集 Macro-F1（%）：','', '|配置|seed 101|seed 202|均值|','|---|---:|---:|---:|']
    for name,candidate in [('冻结协议基准',baseline)]+[(c['name'],c) for c in pilot['candidates']]:
        byseed={int(r['seed']):r['value'] for r in candidate['runs']}
        pilot_lines.append(f'|{name}|{pct(byseed[101])}|{pct(byseed[202])}|{pct(candidate["mean"])}|')
    lines+=pilot_lines
    lines+=['',f'G4 未通过：FULL 的 pilot 均值为 {pct(full["mean"])}%，基准为 {pct(baseline["mean"])}%，平均提升 {pct(full["mean"]-baseline["mean"])} 个百分点，但未满足两个 pilot seed 均高于基准。按预注册门禁，撤回 C6 模块增益的正式验证主张。因此 E9 的 35 个正式 run、E13 的 5 个 FULL run、模块确认性检验、模块鲁棒性补测及 T7/F8 均按预注册规则跳过；不能据此声称模块在正式测试集上无效。','', '效率结果共 11 行：五个基础架构、MobileNetV3-S 的三种新增分辨率，以及 128 输入下三种模块结构。结构效率测量不构成模块精度验证。T8/T9/T10 与 F9/F10 及其源数据已验证；F9 的 128 参考点与 T8 的 E2 参考臂采用 summary_formal5 的五个正式 seed，避免与扩展十 seed 汇总混用。','', '图片级分层 bootstrap 区间以已训练模型为条件，不含训练随机性；正式显著性结论以 seed 级 Holm 校正结果为准。其余 Acc 对比等仅属探索性、未校正。GTSRB 使用 PNG 版本；v1 曾访问测试集，v2 仅按验证集选择协议。无预训练组沿用为微调选定的超参，基线仅做两档学习率检查。上传 ZIP 未独立对照官方远端哈希；标签由类别目录获得。训练/测试 GT CSV 分别有 4591/2534 行，对应 4575/2520 张图片，多出的 16/14 行为重复文件名记录；所有标签与目录一致，CSV Width/Height 与实际宽高相反。这些字段不被当前分类加载器使用。详见 btsc_uploaded_archive_audit.json。','', 'P2 的 E14、E15、E17 为可选项目，其执行状态以 registry.json 为准；E16 已按 G3 触发在 P0 扩展执行。logs_v2/incomplete.md 还包含门禁跳过和可选配置，不等同于 P1 必需项缺失。']
    lines+=['','可选 P2 当前状态：','', '|实验|未启动|成功|其他状态|','|---|---:|---:|---|']
    for exp in ('E14','E15','E17'):
        states=Counter(registry.get(r['run_id'],{}).get('status','PENDING') for r in matrix if r['kind']=='train' and r['exp_id']==exp)
        others={k:v for k,v in states.items() if k not in ('PENDING','SUCCEEDED')}
        lines.append(f'|{exp}|{states["PENDING"]}|{states["SUCCEEDED"]}|{others or "无"}|')
    if all(registry.get(r['run_id'],{}).get('status','PENDING')=='PENDING' for r in matrix if r['kind']=='train' and r['exp_id'] in ('E14','E15','E17')):
        lines+=['','可选 E14/E15/E17 本次尚未执行，不计入 P1 完成声明。']
    report=ROOT/'results_v2/reports/P1_report.md';atomic_text(report,'\n'.join(lines)+'\n')
    checks={'formal_runs':85,'test_rows':150,'efficiency_rows':11,'P1_confirmatory_contrasts':9,'P1_seeds':list(FORMAL_SEEDS),'g4_skipped_formal_runs':40,'validated_outputs':len(outputs),'E13_train_images':meta['train_images'],'E13_test_images':meta['test_images'],'E13_train_nonempty_classes':len(train_classes),'E13_test_nonempty_classes':len(test_classes),'E13_missing_test_classes':missing_test_classes,'checked_at_utc':utc()}
    atomic_json(ROOT/'results_v2/p1_completion_validation.json',checks)
    record_step('S15.1',started,['python -B -m v2.evaluate --exp E10,E11,E12,E13','python -B -m v2.efficiency --archs mobilenet_v3_small --input-sizes 96,160,224','python -B -m v2.efficiency --archs mobilenet_v3_small --input-sizes 128 --module-grid','python logs_v2/support/btsc_p1_report.py (post-completion validation)'],['results_v2/aggregate/test_results.csv','results_v2/aggregate/efficiency.csv'],'PASS',checks)
    record_step('S15.2',started,['python -B -m v2.aggregate','python -B -m v2.stats --family all','python -B -m v2.figures --phase P1','python logs_v2/support/btsc_p1_report.py (post-completion validation)'],outputs+[str(report.relative_to(ROOT)),'results_v2/p1_completion_validation.json'],'PASS',checks)
    print(json.dumps(checks,ensure_ascii=False,indent=2));print(report)

if __name__=='__main__':main()
