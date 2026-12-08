"""Registered result tables, seed uncertainty plots, and reproducible Grad-CAM."""
import argparse
from collections import Counter,defaultdict
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT,RUNS,AGG,FORMAL_SEEDS,ANALYSIS_SEED,atomic_text,read_csv,read_json,utc

FIG=ROOT/'results_v2/figures';TABLE=ROOT/'results_v2/tables'
COLORS=['#1764AB','#E18A27','#388A59','#AE4267','#7953A5']

def frame(name):return pd.read_csv(AGG/name)
def table(name,df):
    TABLE.mkdir(parents=True,exist_ok=True)
    atomic_text(TABLE/(name+'.csv'),df.to_csv(index=False))
    atomic_text(TABLE/(name+'.tex'),df.to_latex(index=False,escape=True,float_format=lambda x:f'{x:.6g}'))

def savefig(name,fig,source,uncertainty):
    FIG.mkdir(parents=True,exist_ok=True)
    source=source.copy();source['uncertainty']=uncertainty
    atomic_text(FIG/(name+'_source.csv'),source.to_csv(index=False))
    fig.tight_layout();fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');fig.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)

def summary():
    df=frame('summary_by_arm.csv');return df[df['view']=='official_full'].copy()

def tables_p0():
    runs=frame('runs.csv');s=summary();tests=frame('contrasts.csv');eff=frame('efficiency.csv')
    pilot=runs[runs['is_pilot']==1].copy();selection={}
    for stage in ('S1','S2','S3'):
        decision=read_json(ROOT/f'results_v2/pilot/select_{stage}.json')
        for rid in decision['reference_pilot_runs']:selection.setdefault(rid,[]).append(stage)
    pilot['selected_stages']=pilot['run_id'].map(lambda rid:';'.join(selection.get(rid,[])))
    table('T1_protocol_pilot',pilot)
    table('T2_main_factorial',frame('summary_formal5.csv').query("view == 'official_full'"))
    chosen=s[(s['exp_id']=='E4')|(s['arm_id']=='E2_mnv3s_V111')]
    table('T3_backbone_comparison',chosen.merge(eff[(eff['input_size']==128)&(eff['module']=='M000')],on='arch',suffixes=('','_eff')))
    literature=AGG/'literature_verified.csv'
    if not literature.exists():raise RuntimeError('T4 requires verified primary-source literature records; do not fabricate reported values.')
    table('T4_literature_reported',pd.read_csv(literature))
    table('T5_primary_contrasts',tests[tests['family']=='primary'])
    table('T6_budget_comparison',s[(s['arm_id'].isin(['E2_mnv3s_V000','E2_mnv3s_V011','E2_mnv3s_V100','E2_mnv3s_V111']))|(s['exp_id']=='E3')])

def training_curves():
    rows=[]
    for arm in ('E2_mnv3s_V000','E2_mnv3s_V100','E2_mnv3s_V111','E3_mnv3s_V000x3'):
        for seed in FORMAL_SEEDS:
            for line in (RUNS/f'{arm}_s{seed}'/'metrics.jsonl').read_text().splitlines():rows.append({'arm':arm,'seed':seed,**json.loads(line)})
    data=pd.DataFrame(rows);fig,axes=plt.subplots(1,2,figsize=(10,4))
    for color,(arm,group) in zip(COLORS,data.groupby('arm',sort=False)):
        for ax,metric in zip(axes,('train_loss','val_macro_f1')):
            stats=group.groupby('epoch')[metric].agg(['mean','std']);scale=100 if metric=='val_macro_f1' else 1
            ax.plot(stats.index,stats['mean']*scale,label=arm.split('_')[-1],color=color)
            ax.fill_between(stats.index,(stats['mean']-stats['std'])*scale,(stats['mean']+stats['std'])*scale,color=color,alpha=.15)
            ax.set_xlabel('Epoch');ax.set_ylabel('Validation Macro-F1 (%)' if scale==100 else 'Train loss')
    axes[0].legend(frameon=False);savefig('F1_training_curves',fig,data,'Between-seed sample SD')

def forest(name,df):
    df=df[df['mean_diff'].notna()].copy();fig,ax=plt.subplots(figsize=(8,max(3,.55*len(df))))
    positions=np.arange(len(df));mean=df['mean_diff'].to_numpy()*100
    ax.errorbar(mean,positions,xerr=np.vstack([(df['mean_diff']-df['ci_low'])*100,(df['ci_high']-df['mean_diff'])*100]),fmt='o',color=COLORS[0],capsize=3)
    ax.axvline(0,color='#777777',linewidth=.8);ax.set_yticks(positions,df['contrast_id']);ax.invert_yaxis();ax.set_xlabel('Difference in percentage points')
    savefig(name,fig,df,'95% t confidence interval across paired training seeds')

def robust_curves():
    df=frame('robustness.csv');df['arm_id']=df['arm_id'].str.replace('E16_','E2_',regex=False)
    arms=['E2_mnv3s_'+v for v in ('V100','V101','V110','V111')];df=df[df['arm_id'].isin(arms)]
    levels=df.groupby(['run_id','arm_id','family','level'],as_index=False)['macro_f1'].mean()
    fig,axes=plt.subplots(1,4,figsize=(13,3.6))
    for ax,family in zip(axes,('brightness','contrast','blur','noise')):
        if family in ('brightness','contrast'):ax.axvspan(.8,1.2,color='#DADADA',alpha=.5)
        for color,arm in zip(COLORS,arms):
            data=levels[(levels['arm_id']==arm)&(levels['family']==family)].groupby('level')['macro_f1'].agg(['mean','std'])
            ax.errorbar(data.index,data['mean']*100,yerr=data['std']*100,label=arm[-4:],color=color,marker='o',capsize=2)
        ax.set_xlabel(family);ax.set_ylabel('Macro-F1 (%)')
    axes[0].legend(frameon=False);savefig('F3_robustness_curves',fig,levels,'Between-seed sample SD; two noise realizations averaged before seed aggregation')

def efficiency_scatter():
    s=summary();s=s[(s['exp_id']=='E4')|(s['arm_id']=='E2_mnv3s_V111')]
    eff=frame('efficiency.csv');data=s.merge(eff[(eff['input_size']==128)&(eff['module']=='M000')],on='arch',suffixes=('','_eff'))
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,key,label in zip(axes,['params','gflops','cpu_ms_median'],['Parameters (millions)','GMACs','CPU latency (ms)']):
        for color,(_,row) in zip(COLORS,data.iterrows()):
            x=row[key]/1e6 if key=='params' else row[key]
            ax.errorbar(x,row['test_acc_mean']*100,yerr=row['test_acc_sd']*100,fmt='o',color=color,capsize=3,label=row['arch'])
            ax.annotate(row['arch'].replace('mobilenet_','mn_'),(x,row['test_acc_mean']*100),xytext=(3,4),textcoords='offset points',fontsize=7)
        ax.set_xlabel(label);ax.set_ylabel('Accuracy (%)');ax.margins(.2)
    savefig('F4_accuracy_efficiency',fig,data,'Between-seed sample SD on accuracy; timing median over five rounds')

def confusion():
    matrix=np.load(AGG/'confusion_E2_mnv3s_V111_formal5.npy');den=matrix.sum(axis=1,keepdims=True)
    norm=np.divide(matrix,den,out=np.zeros_like(matrix,dtype=float),where=den>0)
    fig,ax=plt.subplots(figsize=(10,8));image=ax.imshow(norm,vmin=0,vmax=1,cmap='Blues');fig.colorbar(image,ax=ax,label='Row-normalized count')
    ax.set_xlabel('Predicted class');ax.set_ylabel('True class');ax.set_xticks(range(43));ax.set_yticks(range(43));ax.tick_params(labelsize=6)
    source=pd.DataFrame([{'true_class':i,'predicted_class':j,'count':int(matrix[i,j]),'normalized':float(norm[i,j])} for i in range(43) for j in range(43)])
    savefig('F5_confusion_matrix',fig,source,'Counts pooled across five formal seeds, then row-normalized')

def per_class():
    data=frame('per_class.csv');data=data[(data['view']=='official_full')&data['run_id'].str.match(r'(E2_mnv3s_V100|E2_mnv3s_V111|E4_resnet18_V111)_s')].copy()
    data['arm']=data['run_id'].str.replace(r'_s\d+$','',regex=True)
    counts=Counter(int(r['label']) for r in read_csv(ROOT/'data/manifests_v2/train_v2.csv'))
    order=sorted(range(43),key=lambda c:(counts[c],c));fig,ax=plt.subplots(figsize=(12,4))
    for color,(arm,group) in zip(COLORS,data.groupby('arm')):
        values=group.groupby('class_id')['f1'].agg(['mean','std']).reindex(order)
        ax.errorbar(range(43),values['mean']*100,yerr=values['std']*100,label=arm,color=color,marker='.',linewidth=.8,capsize=1)
    data['training_class_count']=data['class_id'].map(counts)
    ax.set_xticks(range(43),order,fontsize=7);ax.set_xlabel('Class, sorted by training frequency');ax.set_ylabel('Class F1 (%)');ax.legend(frameon=False)
    savefig('F6_per_class_f1',fig,data,'Between-seed sample SD')

def qualitative(phase):
    from PIL import Image
    import torch
    from .evaluate import guard,log_access,passed_step
    from .data import image_transform
    from .models import from_config
    passed_step('S9.1')
    arms=['E2_mnv3s_V100','E2_mnv3s_V111']
    if phase=='P1' and (ROOT/'results_v2/pilot/module_final.json').exists():
        chosen=read_json(ROOT/'results_v2/pilot/module_final.json')['selected']
        if chosen!='M000':arms.append('E9_mnv3s_'+chosen)
    for arm in arms:guard(arm+'_s42')
    for arm in arms:log_access(arm+'_s42','eval')
    manifest={r['sample_id']:r for r in read_csv(ROOT/'data/manifests_v2/test.csv')}
    matrix=np.load(AGG/'confusion_E2_mnv3s_V111_formal5.npy')
    pairs=sorted([(int(matrix[i,j]),i,j) for i in range(43) for j in range(43) if i!=j],key=lambda t:(-t[0],t[1],t[2]))[:5]
    with np.load(ROOT/'results_v2/preds/E2_mnv3s_V111_s42__test_clean.npz') as data:pred={k:data[k] for k in data.files}
    rng=np.random.default_rng(ANALYSIS_SEED);chosen=[]
    for _,true,predicted in pairs:
        eligible=pred['sample_id'][(pred['y_true']==true)&(pred['y_pred']==predicted)]
        for sid in rng.choice(eligible,size=min(4,len(eligible)),replace=False):chosen.append({'sample_id':str(sid),'true_class':true,'predicted_class':predicted})
    source=pd.DataFrame(chosen);atomic_text(AGG/'qualitative_index.csv',source.to_csv(index=False))
    if not chosen:raise RuntimeError('No registered failure samples; report this condition.')
    fig,axes=plt.subplots(len(chosen),len(arms)+1,figsize=(2.2*(len(arms)+1),2*len(chosen)),squeeze=False)
    for i,row in enumerate(chosen):
        with Image.open(manifest[row['sample_id']]['path']) as image:rgb=image.convert('RGB').resize((128,128))
        axes[i,0].imshow(rgb);axes[i,0].set_title(f"{row['sample_id']} ({row['true_class']}→{row['predicted_class']})",fontsize=7);axes[i,0].axis('off')
    for column,arm in enumerate(arms,1):
        rid=arm+'_s42';s=read_json(RUNS/rid/'summary.json');cfg=s['config'];model=from_config(cfg,pretrained=False)
        state=torch.load(RUNS/rid/'checkpoints/final.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model']);model.cuda().eval()
        activation={}
        def capture(module,inputs,output):activation['value']=output;output.retain_grad()
        handle=model.features[12].register_forward_hook(capture)
        try:
            for i,row in enumerate(chosen):
                with Image.open(manifest[row['sample_id']]['path']) as image:rgb=image.convert('RGB');x=image_transform(cfg)(rgb).unsqueeze(0).cuda();display=rgb.resize((128,128))
                model.zero_grad(set_to_none=True);logits=model(x);logits[0,row['true_class']].backward()
                a=activation['value'];cam=torch.relu((a.grad.mean((2,3),keepdim=True)*a).sum(1,keepdim=True))
                cam=torch.nn.functional.interpolate(cam,size=(128,128),mode='bilinear',align_corners=False)[0,0].detach().cpu().numpy()
                if cam.max()>0:cam/=cam.max()
                axes[i,column].imshow(display);axes[i,column].imshow(cam,cmap='jet',alpha=.4,vmin=0,vmax=1);axes[i,column].axis('off')
                if i==0:axes[i,column].set_title(arm,fontsize=8)
        finally:handle.remove();del model;torch.cuda.empty_cache()
    savefig('F7_failure_cases_gradcam',fig,source,'Prespecified random sample, seed 20261115; target is true class; layer features[12]')

def p1():
    s=summary();contrasts=frame('contrasts.csv');eff=frame('efficiency.csv')
    # F04: all P1 references use the five formal seeds, even when G3 expanded E2.
    formal=frame('summary_formal5.csv').query("view == 'official_full'")
    if len(formal)!=8 or not (formal['n_seeds']==5).all() or set(formal['arm_id'])!=set(s.loc[s['exp_id']=='E2','arm_id']):
        raise RuntimeError('P1 requires all eight E2 references from five formal seeds.')
    s=pd.concat([s[s['exp_id']!='E2'],formal],ignore_index=True)
    decision=read_json(ROOT/'results_v2/pilot/module_pilot.json') if (ROOT/'results_v2/pilot/module_pilot.json').exists() else {'passed':False}
    if decision['passed']:
        modules=s[(s['exp_id']=='E9')|(s['arm_id']=='E2_mnv3s_V111')].copy()
        modules['module']=modules['arm_id'].map(lambda a:'M000' if a=='E2_mnv3s_V111' else a.split('_')[-1])
        modules['structure']=modules['module'].str[:3]+'0';eff=eff.copy();eff['structure']=eff['module'].str[:3]+'0'
        table('T7_module_ablation',modules.merge(eff[(eff['arch']=='mobilenet_v3_small')&(eff['input_size']==128)].drop_duplicates('structure'),on='structure',suffixes=('','_eff')))
        forest('F8_module_effects',contrasts[contrasts['family']=='module'])
    table('T8_augmentation_decomposition',s[(s['exp_id']=='E10')|s['arm_id'].isin(['E2_mnv3s_'+v for v in ('V100','V101','V110','V111')])])
    table('T9_cross_backbone',s[s['exp_id'].isin(['E11','E4'])&s['arch'].isin(['resnet18','mobilenet_v2'])])
    table('T10_belgiumtsc',s[s['exp_id']=='E13'])
    forest('F10_cross_backbone_effects',contrasts[contrasts['family'].str.startswith('cross_backbone_')])
    data=s[(s['exp_id']=='E12')|(s['arm_id']=='E2_mnv3s_V111')].copy()
    data['input_size']=data['arm_id'].map(lambda arm:128 if arm=='E2_mnv3s_V111' else int(arm.rsplit('res',1)[1]))
    efficiency=frame('efficiency.csv');data=data.merge(efficiency[(efficiency['arch']=='mobilenet_v3_small')&(efficiency['module']=='M000')],on='input_size',suffixes=('','_eff')).sort_values('input_size')
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    axes[0].errorbar(data['input_size'],data['test_acc_mean']*100,yerr=data['test_acc_sd']*100,marker='o',color=COLORS[0],capsize=3)
    axes[1].plot(data['input_size'],data['gflops'],marker='o',color=COLORS[0])
    ls=s[s['arm_id']=='E9_mnv3s_M100'];ls_eff=efficiency[(efficiency['module']=='M100')&(efficiency['input_size']==128)]
    if not ls.empty and not ls_eff.empty:
        axes[0].scatter([128],[ls.iloc[0]['test_acc_mean']*100],marker='s',color=COLORS[1],label='Low-stride stem');axes[0].legend(frameon=False)
        axes[1].scatter([128],[ls_eff.iloc[0]['gflops']],marker='s',color=COLORS[1])
    for ax in axes:ax.set_xlabel('Input size (pixels)')
    axes[0].set_ylabel('Accuracy (%)');axes[1].set_ylabel('GMACs');savefig('F9_resolution_sensitivity',fig,data,'Between-seed sample SD on accuracy')
    if decision['passed']:qualitative('P1')

def p2():
    s=summary();table('T11_frozen_backbone',s[s['exp_id']=='E15']);table('T12_tsrd',s[s['exp_id']=='E17'])
    data=s[s['exp_id']=='E14'];fig,ax=plt.subplots(figsize=(8,4))
    ax.errorbar(range(len(data)),data['test_acc_mean']*100,yerr=data['test_acc_sd']*100,fmt='o',color=COLORS[0],capsize=3)
    ax.set_xticks(range(len(data)),data['arm_id'],rotation=25,ha='right',fontsize=8);ax.set_ylabel('Accuracy (%)');savefig('F11_augmentation_strength',fig,data,'Between-seed sample SD')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--phase',choices=['P0','P1','P2'],required=True)
    args=parser.parse_args();os.chdir(ROOT)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.15})
    if args.phase=='P0':
        tables_p0();training_curves();contrasts=frame('contrasts.csv');forest('F2_primary_effects',contrasts[contrasts['contrast_id'].isin(['H'+str(i) for i in range(1,7)])])
        robust_curves();efficiency_scatter();confusion();per_class();qualitative('P0')
    elif args.phase=='P1':p1()
    else:p2()
    return 0
if __name__=='__main__':sys.exit(main())
