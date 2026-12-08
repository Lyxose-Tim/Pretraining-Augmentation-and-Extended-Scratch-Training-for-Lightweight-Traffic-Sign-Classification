"""Validate registered P2 predictions and artifacts, then write a descriptive report.
Run only after matrix training, guarded evaluation, aggregate and figures --phase P2.
No training, image access, parameter selection or new inferential tests occur here.
"""
import hashlib,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,f1_score
ROOT=Path('/root/experiments/traffic_signs');sys.path.insert(0,str(ROOT))
from v2.common import atomic_json,atomic_text,read_json,read_csv,utc,record_step
AGG=ROOT/'results_v2/aggregate';RUNS=ROOT/'results_v2/runs'

def require(ok,message):
    if not ok:raise RuntimeError(message)

def near(a,b,message):
    require(math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-10),message)

def file_sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    started=utc();registry=read_json(ROOT/'results_v2/registry.json');matrix=read_csv(ROOT/'docs/exp_plan/02_run_matrix.csv')
    groups={exp:[r for r in matrix if r['kind']=='train' and r['exp_id']==exp] for exp in ('E14','E15','E17')}
    require({e:len(v) for e,v in groups.items()}=={'E14':12,'E15':6,'E17':15},'P2 matrix sizes changed')
    require(all(registry.get(r['run_id'],{}).get('status')=='SUCCEEDED' for e in ('E14','E15') for r in groups[e]),'E14/E15 not complete')
    e17status={registry.get(r['run_id'],{}).get('status','PENDING') for r in groups['E17']}
    require(e17status in ({'SUCCEEDED'},{'BLOCKED'}),'E17 must be complete or explicitly BLOCKED with source evidence')
    e17_complete=e17status=={'SUCCEEDED'}
    tsrd_overlap=None
    if not e17_complete:
        source=ROOT/'logs_v2/steps/S19.0.md'
        require(source.is_file() and 'BLOCKED' in source.read_text(),'Missing E17 BLOCKED source evidence')
    active=['E14','E15']+(['E17'] if e17_complete else [])
    tests=read_csv(AGG/'test_results.csv');allsummary=read_csv(AGG/'summary_by_arm.csv');access=read_csv(ROOT/'results_v2/test_access_log.csv')
    logids={r['run_id'] for r in access if r['mode']=='eval'}
    byrun=defaultdict(list)
    for t in tests:byrun[t['run_id']].append(t)
    manifests={};summaries={};verified=0;test_rows=0
    for exp in active:
        seeds={42,2026,3407} if exp in ('E14','E15') else {42,2026,3407,1337,9001}
        arms=defaultdict(set)
        for row in groups[exp]:
            rid=row['run_id'];s=read_json(RUNS/rid/'summary.json');cfg=s['config'];summaries[rid]=s
            require(s['status']=='SUCCEEDED' and s['epochs_done']==cfg['epochs']==30,'Incomplete run '+rid)
            require(s['seed']==int(row['seeds']) and s['seed'] in seeds,'Unexpected seed '+rid)
            arms[rid.rsplit('_s',1)[0]].add(s['seed'])
            require(file_sha(RUNS/rid/'checkpoints/final.pt')==s['final_ckpt_sha256'],'Checkpoint hash mismatch '+rid);verified+=1
            require(rid in logids,'Missing guarded test-access provenance '+rid)
            if exp=='E15':require(cfg['freeze_backbone'] is True and s['trainable_params']<s['params'],'Backbone was not frozen '+rid)
            if exp=='E17':require(cfg['dataset']=='tsrd' and cfg['val_manifest'] is None,'TSRD split/config mismatch '+rid)
            manifest_path=ROOT/cfg['test_manifest']
            if str(manifest_path) not in manifests:manifests[str(manifest_path)]=read_csv(manifest_path)
            manifest=manifests[str(manifest_path)];truth={r['sample_id']:int(r['label']) for r in manifest}
            require(len(truth)==len(manifest),'Duplicate manifest sample IDs')
            with np.load(ROOT/'results_v2/preds'/f'{rid}__test_clean.npz') as pred:
                ids=pred['sample_id'];y=pred['y_true'];p=pred['y_pred']
                require(len(ids)==len(truth) and set(ids)==set(truth),'Prediction sample set mismatch '+rid)
                require(np.array_equal(y,np.array([truth[str(i)] for i in ids])),'Prediction truth mismatch '+rid)
                require(np.all((p>=0)&(p<cfg['num_classes'])),'Prediction outside model classes '+rid)
                classes=list(range(43)) if cfg['dataset']=='gtsrb' else sorted(set(y.tolist()))
                views={'official_full':np.ones(len(ids),dtype=bool)}
                if cfg['dataset']=='gtsrb':
                    excluded={r['test']['sample_id'] for r in read_json(ROOT/'results/overlap_allowlist.json')['overlaps']}
                    views['nonoverlap']=np.array([i not in excluded for i in ids])
                result=byrun[rid];require(len(result)==len(views) and {r['view'] for r in result}==set(views),'Test view rows mismatch '+rid)
                for r in result:
                    mask=views[r['view']];require(int(r['n'])==int(mask.sum()),'Sample count mismatch '+rid)
                    require(r['final_ckpt_sha256']==s['final_ckpt_sha256'],'Evaluation checkpoint mismatch '+rid)
                    near(r['accuracy'],accuracy_score(y[mask],p[mask]),'Accuracy mismatch '+rid)
                    near(r['macro_f1'],f1_score(y[mask],p[mask],labels=classes,average='macro',zero_division=0),'F1 mismatch '+rid)
                test_rows+=len(result)
        require(all(v==seeds for v in arms.values()),'Incomplete registered seed group '+exp)
    require(verified==(33 if e17_complete else 18) and test_rows==(51 if e17_complete else 36),'Unexpected P2 result totals')
    official={r['run_id']:r for r in tests if r['view']=='official_full'}
    rows=[r for r in allsummary if r['exp_id'] in active and r['view']=='official_full']
    require(Counter(r['exp_id'] for r in rows)==Counter({'E14':4,'E15':2,**({'E17':3} if e17_complete else {})}),'Incorrect arm summaries')
    for r in rows:
        ids=[rid for rid in summaries if rid.rsplit('_s',1)[0]==r['arm_id']]
        require(int(r['n_seeds'])==len(ids),'Wrong summary seed count')
        for metric,target in [('accuracy','test_acc'),('macro_f1','test_macro_f1')]:
            values=[float(official[rid][metric]) for rid in ids]
            near(r[target+'_mean'],np.mean(values),'Summary mean mismatch '+r['arm_id'])
            near(r[target+'_sd'],np.std(values,ddof=1),'Summary SD mismatch '+r['arm_id'])
    outputs=[]
    for name,exp,count in [('T11_frozen_backbone','E15',2),('T12_tsrd','E17',3 if e17_complete else 0),('F11_augmentation_strength','E14',4)]:
        directory='figures' if name.startswith('F') else 'tables'
        exts=('_source.csv','.pdf','.png') if directory=='figures' else ('.csv','.tex')
        for ext in exts:
            path=ROOT/'results_v2'/directory/(name+ext)
            require(path.is_file() and path.stat().st_size>0,'Missing output '+str(path));outputs.append(str(path.relative_to(ROOT)))
        path=ROOT/'results_v2'/directory/(name+exts[0]);values=read_csv(path)
        require(len(values)==count,'Unexpected output row count '+name)
        expected={r['arm_id']:r for r in rows if r['exp_id']==exp}
        require({r['arm_id'] for r in values}==set(expected),'Output arm mismatch '+name)
        for r in values:
            for field in ('n_seeds','test_acc_mean','test_acc_sd','test_macro_f1_mean','test_macro_f1_sd'):near(r[field],expected[r['arm_id']][field],'Output metric mismatch '+name)
    e16=[r for r in matrix if r['kind']=='train' and r['exp_id']=='E16']
    require(read_json(ROOT/'results_v2/pilot/seed_decision.json')['expand'] and len(e16)==20 and all(registry.get(r['run_id'],{}).get('status')=='SUCCEEDED' for r in e16),'Prior G3 extension evidence incomplete')
    pct=lambda v:f'{float(v)*100:.3f}'
    lines=['# P2 实验报告','',f'本轮完成并评估 E14 的 12 个 run、E15 的 6 个 run'+('，以及 E17 的 15 个 run。' if e17_complete else '。E17 因数据来源或划分前提未满足而 BLOCKED，原因见 logs_v2/steps/S19.0.md。'),f'合计 {verified} 个新正式模型、{test_rows} 行测试结果。全部模型训练 30 epoch，使用最后一轮权重；E14/E15 使用 seed 42、2026、3407，E17 若执行则使用五个正式 seed。E16 的 20 个扩展 run 已由 G3 在 P0 阶段触发完成，本轮不重复训练。','', '本节属于预注册的可选描述性分析。均值及样本标准差反映注册 seed 之间的变化，不新增显著性检验，不据测试结果调参。','', '|实验配置|Accuracy 均值 ± SD（%）|Macro-F1 均值 ± SD（%）|seed 数|','|---|---:|---:|---:|']
    for r in rows:lines.append(f'|{r["arm_id"]}|{pct(r["test_acc_mean"])} ± {pct(r["test_acc_sd"])}|{pct(r["test_macro_f1_mean"])} ± {pct(r["test_macro_f1_sd"])}|{r["n_seeds"]}|')
    lines+=['','E14 的 G0.5/G1.5 分别将几何增强角度与平移幅度设为原值的 0.5/1.5 倍；B0.5/B1.5 分别使用亮度与对比度 [0.9,1.1]/[0.7,1.3]，其余配置沿用冻结协议。F11 给出四个注册配置的准确率及 seed 间 SD，不将其排序解释为调参选择。','', 'E15 的 T0/T2 分别为冻结骨干时关闭/开启几何和光度增强。两组均保留预训练骨干，仅训练分类头，BatchNorm 使用评估模式。T11 提供两组的描述性结果；不能仅凭这两行断言冻结与全量微调之间存在显著差异。']
    if e17_complete:
        meta=read_json(ROOT/'results_v2/pilot/tsrd_meta.json');tsrd_cfg=next(s['config'] for s in summaries.values() if s['exp_id']=='E17')
        train=read_csv(ROOT/tsrd_cfg['train_manifest']);test=read_csv(ROOT/tsrd_cfg['test_manifest'])
        require(len(train)==4170 and len(test)==1994,'TSRD must preserve the audited official full split')
        shared={r['sha256'] for r in train}&{r['sha256'] for r in test}
        affected_train=[r for r in train if r['sha256'] in shared];affected_test=[r for r in test if r['sha256'] in shared]
        require((len(shared),len(affected_train),len(affected_test))==(80,364,224),'TSRD official overlap differs from audited evidence')
        labels=defaultdict(set)
        for r in affected_train+affected_test:labels[r['sha256']].add(int(r['label']))
        require(all(len(v)==1 for v in labels.values()),'TSRD cross-split duplicate labels conflict')
        evidence='logs_v2/support/tsrd_raw_archive_overlap_verification.json'
        require((ROOT/evidence).is_file() and (ROOT/'logs_v2/support/tsrd_overlap_review.json').is_file(),'Missing raw archive overlap evidence')
        fraction=len(affected_test)/len(test)
        tsrd_overlap={'shared_sha256_hashes':len(shared),'affected_train_samples':len(affected_train),'affected_test_samples':len(affected_test),'test_fraction':fraction,'labels_consistent':True,'split_policy':'preserve official full 4170/1994 split; no new decontamination or blocking rule','raw_archive_evidence':evidence,'extracted_audit':'logs_v2/support/tsrd_overlap_review.json','interpretation':'Overlapping official benchmark description; not leakage-free generalization evidence'}
        warning=f'**TSRD 结果解释限制：官方训练/测试划分存在 80 个共享 SHA-256，涉及 364 张训练图片和 224 张测试图片，占测试集 {fraction*100:.2f}%。这些跨集重复内容的标签一致。因此 E17 仅作为有重叠的官方基准描述，不能作为无泄漏泛化证据。**'
        lines[2:2]=[warning,'']
        lines+=['',f'TSRD 使用 S19.0 核实的官方全量训练/测试划分：训练 {len(train)} 张、测试 {len(test)} 张，模型输出 {tsrd_cfg["num_classes"]} 类，测试实际包含 {len({r["label"] for r in test})} 类。按预注册 S19.0 对官方来源与划分的要求保留全量划分，没有自行增设去重规则或 BLOCKED 门槛。标签及许可来源详见 logs_v2/steps/S19.0.md 和 results_v2/pilot/tsrd_meta.json。不划验证集、不调参；Macro-F1 按测试中实际出现的类别计算。T12 为三组各五 seed 的完整描述性结果。', '',f'重复内容已通过直接读取原始 ZIP 的独立检查复核，不依赖解压文件。原始证据：{evidence}；逐样本/像素重叠审计：logs_v2/support/tsrd_overlap_review.json；首次发现记录保留于 logs_v2/support/tsrd_meta_initial_overlap_review.json。重叠可能使测试结果偏乐观，不得将该官方全量分数解读为未见样本上的无泄漏泛化能力。']
    else:lines+=['','T12_tsrd.csv/.tex 仅为空结果表，状态为 BLOCKED，不计入已完成实验。没有替换数据源、伪造 TSRD 数值或执行缺少数据依据的训练。']
    lines+=['','验收逐一核对最终 checkpoint SHA-256、预测样本与测试清单、真实标签、Accuracy/Macro-F1 重算、各视图样本数、seed 集合、汇总均值/SD及图表源数据。F11、T11'+('、T12' if e17_complete else '')+'已完成；本报告不把因门禁跳过的模块配置解释为实验失败。']
    report=ROOT/'results_v2/reports/P2_report.md';atomic_text(report,'\n'.join(lines)+'\n')
    validation={'status':'PASS','scope':'P2 available experiments with explicit E17 availability outcome','formal_runs':verified,'test_rows':test_rows,'final_checkpoint_hashes_verified':verified,'E14_runs':12,'E15_runs':6,'E17_runs':15 if e17_complete else 0,'E17_status':'COMPLETE' if e17_complete else 'BLOCKED','T12_status':'COMPLETE' if e17_complete else 'BLOCKED_EMPTY_TABLE','prior_E16_runs':20,'outputs':outputs,'checked_at_utc':utc()}
    if tsrd_overlap is not None:validation['TSRD_official_overlap']=tsrd_overlap
    atomic_json(ROOT/'results_v2/p2_completion_validation.json',validation)
    record_step('P2_report',started,['v2.evaluate --exp '+','.join(active),'v2.aggregate','v2.figures --phase P2','python -B logs_v2/support/p2_report.py'],outputs+[str(report.relative_to(ROOT))],'PASS',validation)
    print(json.dumps(validation,ensure_ascii=False,indent=2));print(report)
if __name__=='__main__':main()
