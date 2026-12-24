"""Audit frozen validation selection and summarize all nine independent finals."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
MODELS=['BPRMF','LightGCN','DiffRec']
METRICS=['Recall@10','NDCG@10','Recall@20','NDCG@20']


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    manifest=read(OUT/'papertune_manifest.json');status=read(OUT/'papertune_status.json')
    frozen=read(OUT/'papertune_frozen_selection.json')
    assert status['phase']=='complete' and not status['failures']
    for rel,digest in manifest['source_sha256'].items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel
    rows=[];search_rows=[];data_hashes=None;source_hashes=None
    records=status['completed'];trajectory=[]
    for model in MODELS[:2]:
        selection=read(OUT/f'papertune_{model}_selection.json')
        refs=selection['refits'];best=max(refs,key=lambda r:r['score'])
        assert best==selection['selected'] and frozen['selected'][model]==best['config']
        trials=[r for r in records.values() if r['model']==model and r['stage']=='search']
        assert len(trials)==selection['search_trials']
        for key,values in manifest['space'].items():
            if key=='n_layers' and model!='LightGCN':continue
            assert set(values)=={r['config'][key] for r in trials},(model,key)
        def tag(c):return hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()[:12]
        cache={tag(r['config']):r for r in trials}
        current={'lr':.001,'l2':1e-6,'dropout':.1}
        keys=['lr','l2','dropout']
        if model=='LightGCN':current['n_layers']=2;keys+=['n_layers']
        visited=set()
        for sweep in range(2):
            for key in keys:
                candidates=[dict(current,**{key:v}) for v in manifest['space'][key]]
                assert all(tag(c) in cache for c in candidates)
                visited.update(tag(c) for c in candidates)
                current=max([current]+candidates,key=lambda c:cache[tag(c)]['score']).copy()
                trajectory.append(dict(model=model,sweep=sweep+1,dimension=key,selected=current,
                    candidates=[dict(config=c,run=cache[tag(c)]['run'],score=cache[tag(c)]['score']) for c in candidates]))
        assert visited==set(cache)
        top=sorted(trials,key=lambda r:(-r['score'],r['run']))[:3]
        assert [r['config'] for r in refs]==[r['config'] for r in top]
    for name,record in records.items():
        folder=OUT/name;cfg=read(folder/'config.json');result=read(folder/'metrics.json');history=read(folder/'history.json')
        assert cfg['main_metric']=='Recall@20' and cfg['dataset']=='MovieLens_1M_PaperClean'
        assert cfg['selection_round_decimals']==4 and cfg['patience_epochs']==20 and cfg['eval_every']==5
        assert len(history)==result['epochs_completed']
        first_best=max((h for h in history if 'dev' in h),key=lambda h:round(h['dev']['Recall@20'],4))
        assert first_best['epoch']==result['best_epoch']
        assert abs(first_best['dev']['Recall@20']-result['dev']['Recall@20'])<1e-8
        if result['stop_reason']=='early_stopping':assert result['epochs_completed']==result['best_epoch']+19
        for rel,digest in cfg['source_sha256'].items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel
        for phase,digest in cfg['data_sha256'].items():
            assert hashlib.sha256((ROOT/'data'/cfg['dataset']/(phase+'.csv')).read_bytes()).hexdigest()==digest
        if data_hashes is None:data_hashes=cfg['data_sha256'];source_hashes=cfg['source_sha256']
        assert cfg['data_sha256']==data_hashes and cfg['source_sha256']==source_hashes
        if record['stage']!='final':
            assert cfg['validation_only'] and 'test' not in result
            assert cfg['random_seed']==1
            search_rows.append(dict(run=name,model=cfg['model_name'],stage=record['stage'],
                **record['config'],dev_recall20=result['dev']['Recall@20'],selection_score=record['score'],
                best_epoch=result['best_epoch'],epochs=result['epochs_completed'],
                stop_reason=result['stop_reason'],seconds=result['elapsed_seconds']))
            continue
        assert not cfg['validation_only'] and cfg['random_seed'] in [0,1,2]
        model=cfg['model_name']
        for key,value in frozen['selected'][model].items():assert cfg[key]==value
        if model=='DiffRec':
            expected=dict(dims='[200,600]',steps=40,emb_size=10,mean_type='x0',noise_scale=.005,
                noise_min=.005,noise_max=.01,sampling_steps=0,sampling='importance',loss_reweight=1,
                lr=.001,l2=0.,optimizer='AdamW',batch_size=400,effective_diffrec_input_dropout=.5)
            for key,value in expected.items():assert cfg[key]==value,(key,cfg[key])
        else:
            assert cfg['dropout'] in manifest['space']['dropout']
            assert cfg['batch_size']==2048 and cfg['emb_size']==64 and cfg['optimizer']=='Adam'
        assert cfg['epoch']==1000 and cfg['max_seconds']==3600
        rows.append(dict(run=name,model=model,seed=cfg['random_seed'],
            best_epoch=result['best_epoch'],epochs=result['epochs_completed'],
            stop_reason=result['stop_reason'],seconds=result['elapsed_seconds'],
            dev_recall20=result['dev']['Recall@20'],**{m:result['test'][m] for m in METRICS}))
    frame=pd.DataFrame(rows).sort_values(['model','seed'])
    assert len(frame)==9 and not frame.duplicated(['model','seed']).any()
    assert all(set(frame[frame.model==m].seed)=={0,1,2} for m in MODELS)
    frame.to_csv(OUT/'papertune_runs.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(search_rows).to_csv(OUT/'papertune_search.csv',index=False,encoding='utf-8-sig')
    (OUT/'papertune_search_trajectory.json').write_text(json.dumps(trajectory,indent=2),encoding='utf-8')
    summary=[];paired=[]
    for model in MODELS:
        group=frame[frame.model==model]
        item={'model':model,'n':3,'time_budget_runs':int((group.stop_reason=='time_budget').sum())}
        for metric in METRICS:
            item[metric+'_mean']=float(group[metric].mean());item[metric+'_std']=float(group[metric].std(ddof=1))
        summary.append(item)
    pd.DataFrame(summary).to_csv(OUT/'papertune_summary.csv',index=False,encoding='utf-8-sig')
    for baseline in MODELS[:2]:
        diff=frame[frame.model=='DiffRec'].set_index('seed');base=frame[frame.model==baseline].set_index('seed')
        for seed in [0,1,2]:
            paired.append({'baseline':baseline,'seed':seed,**{m:float(diff.loc[seed,m]-base.loc[seed,m]) for m in METRICS}})
    pd.DataFrame(paired).to_csv(OUT/'papertune_paired_deltas.csv',index=False,encoding='utf-8-sig')
    audit={'final_runs':9,'seed_sets_equal':True,'all_source_data_hashes_verified':True,
        'first_rounded_best_checkpoints_verified':True,'no_test_metrics_in_search_or_refits':True,
        'each_published_candidate_value_visited':True,'full_cartesian_grid':False,
        'two_coordinate_sweeps_and_top_three_selection_replayed':True,
        'selection_uses_only_refit_validation':True,'frozen_config_matches_finals':True,
        'sample_std_ddof':1,'search_refit_count':len(search_rows),
        'trial_budget_stops':sum(r['stop_reason']=='time_budget' for r in search_rows if r['stage']=='search'),
        'refit_budget_stops':sum(r['stop_reason']=='time_budget' for r in search_rows if r['stage']=='refit'),
        'final_budget_stops':int((frame.stop_reason=='time_budget').sum()),
        'summed_training_evaluation_seconds':float(sum(r['seconds'] for r in search_rows)+frame.seconds.sum())}
    (OUT/'papertune_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    lines=['# MovieLens 基线调参与三随机种子结果','',
        '本轮直接使用作者公开 clean 划分，保持此前 DiffRec 发布配置；对两个框架基线按论文候选范围调参，再冻结参数跑种子0、1、2。旧双数据集结果和单种子对齐结果保留，不混用统计量。','',
        '## 搜索及最终参数','',
        '两轮坐标搜索依次遍历学习率、权重衰减、dropout，LightGCN另遍历层数；相同配置复用。每个候选种子1，最多1000轮和240秒；每个模型验证表现最好的三组从头复训，最多1000轮和3600秒。最终参数由复训验证Recall@20四位舍入值选定，随后写入冻结文件，才启动正式测试。',
        '这覆盖了每个维度的全部论文候选值，但没有穷举全部参数组合；短预算候选可能被低估，不能称为完整网格搜索或全局最优。','',
        '| 基线 | 实际搜索配置数 | 学习率 | 权重衰减 | dropout | 层数 |',
        '|---|---:|---:|---:|---:|---:|']
    for model in MODELS[:2]:
        cfg=frozen['selected'][model];selection=read(OUT/f'papertune_{model}_selection.json')
        lines.append(f"| {model} | {selection['search_trials']} | {cfg['lr']:g} | {cfg['l2']:g} | {cfg['dropout']:g} | {cfg.get('n_layers','不适用')} |")
    lines+=['','基线采用ReChorus实现、64维、Adam、batch2048。dropout作用于打分前用户/物品向量，LightGCN在图传播后施加；原文未公开其具体位置，这是本项目明确记录的实现选择，并非作者基线代码的逐行复现。BPRMF也不直接等同于论文MF。',
        'DiffRec保持[200,600]、T40、时间嵌入10、x0、importance、加权损失、噪声scale/min/max=.005/.005/.01、T′0、AdamW lr.001 wd0、batch400、网络dropout.5、norm=False。','',
        '## 正式三种子测试','',
        '下表为均值±样本标准差（n=3，ddof=1）。每个种子均从头训练；数据、评价协议和验证选模规则一致。',
        '| 模型 | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |','|---|---:|---:|---:|---:|']
    for r in summary:
        lines.append('| '+r['model']+' | '+' | '.join(f"{r[m+'_mean']:.5f} ± {r[m+'_std']:.5f}" for m in METRICS)+' |')
    lines+=['','| 模型 | 种子 | 最佳/完成轮数 | 停止原因 | Recall@20 | NDCG@20 |',
        '|---|---:|---:|---|---:|---:|']
    for model in MODELS:
        for r in frame[frame.model==model].to_dict('records'):
            lines.append(f"| {model} | {r['seed']} | {r['best_epoch']}/{r['epochs']} | {r['stop_reason']} | {r['Recall@20']:.5f} | {r['NDCG@20']:.5f} |")
    lines+=['','## 结果解释','']
    for metric in ['Recall@20','NDCG@20']:
        best=max(summary,key=lambda r:r[metric+'_mean'])
        lines.append(f"{metric}均值最高的是{best['model']}（{best[metric+'_mean']:.5f}）。")
    for baseline in MODELS[:2]:
        group=[r for r in paired if r['baseline']==baseline]
        for m in ['Recall@20','NDCG@20']:
            values=[r[m] for r in group]
            lines.append(f"DiffRec−{baseline}的{m}配对差值均值为{np.mean(values):+.5f}，三个种子中{sum(v>0 for v in values)}/3为正。")
    lines+=['','仅三个随机种子，不据此宣称统计显著，也不移用原论文显著性结果。无论DiffRec是否领先，均按实际结果解释，不回看测试调参。',
        f"搜索时间触顶{audit['trial_budget_stops']}组，复训时间触顶{audit['refit_budget_stops']}/6组，正式实验时间触顶{audit['final_budget_stops']}/9组。时间触顶不是收敛；早停也不证明全局最优。",'',
        '## 原论文与本轮边界','',
        '原论文Table 2的ML-1M：MF Recall@20=.1503、NDCG@20=.0966；LightGCN .1707/.1083；DiffRec .1787/.1148。上述论文结果仅作外部参照，不与本轮组成同一统计表。',
        '已对齐作者公开划分、DiffRec发布配置、验证Recall@20选模及作者代码的舍入/早停规则。基线搜索范围按论文4.1.3覆盖，但搜索策略受CPU预算限制；仍有基线实现、dropout位置、CPU/依赖、随机数路径差异。因此本轮是更充分的有限预算复现，不能称为完整恢复作者训练环境和全部搜索。','',
        '## 正确性与追溯','',
        '汇总前核对所有搜索/复训/正式实验源码和数据哈希、首个四位舍入最优检查点、早停轮数、候选值覆盖、验证阶段无测试指标、冻结参数与正式配置一致。dropout零值兼容、非零生效、评价关闭和梯度检查见papertune_dropout_checks.json。作者40步核心与指标、CSR图传播等价检查仍适用。',
        '数据5949用户、2810物品，403277/110722/57532训练/验证/测试交互，验证测试均5949用户。仅训练历史输入，验证屏蔽训练，测试屏蔽训练+验证，全物品排序Recall/NDCG@10/20。','',
        '执行方案见../PAPER_TUNING_PROTOCOL.md；原始文件：papertune_manifest.json、papertune_status.json、papertune_frozen_selection.json、papertune_search.csv、papertune_runs.csv、papertune_summary.csv、papertune_paired_deltas.csv、papertune_audit.json及各运行目录。',
        '来源：原论文4.1.3与Table 2；[作者固定提交](https://github.com/YiyanXu/DiffRec/tree/e42532f5f329a5f1c5230f05ad7e2930d77b9f75)。']
    (OUT/'PAPER_TUNED_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    colors=['#677E9D','#D5A75A','#468C78']
    for ax,m in zip(axes,['Recall@20','NDCG@20']):
        means=[r[m+'_mean'] for r in summary];stds=[r[m+'_std'] for r in summary]
        ax.bar(MODELS,means,yerr=stds,capsize=5,color=colors,alpha=.8)
        for i,model in enumerate(MODELS):
            values=frame[frame.model==model].sort_values('seed')[m].to_numpy()
            ax.scatter(i+np.array([-.09,0,.09]),values,s=24,color='#253445',zorder=4)
        ax.set_title(m);ax.set_ylim(bottom=0);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Author ML-1M clean split; tuned baselines; seeds 0, 1, 2\nMean, sample SD and individual runs')
    fig.savefig(OUT/'papertune_comparison.png',dpi=180);plt.close(fig)
    print(pd.DataFrame(summary).to_string(index=False));print(json.dumps(audit,indent=2))


if __name__=='__main__':main()
