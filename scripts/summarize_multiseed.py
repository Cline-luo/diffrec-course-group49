"""Validate complete seed groups, export sample SDs and reproducible plots."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ['MovieLens_1M_TopK','Grocery_and_Gourmet_Food']
MODELS = ['BPRMF','LightGCN','DiffRec']
METRICS = ['Recall@10','NDCG@10','Recall@20','NDCG@20']


def collect():
    rows = []
    for dataset in DATASETS:
        for model in MODELS:
            for seed in [0,1,2]:
                folder = ROOT/'results'/f'round2_{dataset}_{model}_s{seed}'
                result = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
                config = json.loads((folder/'config.json').read_text(encoding='utf-8'))
                assert config['dataset'] == dataset and config['model_name'] == model and config['random_seed'] == seed
                history = json.loads((folder/'history.json').read_text(encoding='utf-8'))
                checkpoints = [r for r in history if 'dev' in r]
                best = max(checkpoints,key=lambda r:r['dev']['NDCG@20'])
                assert best['epoch'] == result['best_epoch']
                assert abs(best['dev']['NDCG@20']-result['dev']['NDCG@20']) < 1e-10
                rows.append(dict(dataset=dataset,model=model,seed=seed,
                    epochs=result['epochs_completed'],best_epoch=result['best_epoch'],
                    stop_reason=result['stop_reason'],seconds=result['elapsed_seconds'],
                    data_hashes=json.dumps(config['data_sha256'],sort_keys=True),
                    source_hashes=json.dumps(config['source_sha256'],sort_keys=True),
                    **result['test']))
    frame = pd.DataFrame(rows)
    for dataset,part in frame.groupby('dataset'):
        assert part.data_hashes.nunique() == 1, f'Data mismatch: {dataset}'
    assert frame.source_hashes.nunique() == 1, 'Training/evaluation source changed between runs'
    return frame


def main():
    frame = collect()
    frame.drop(columns=['data_hashes','source_hashes']).to_csv(ROOT/'results/round2_runs.csv',index=False,encoding='utf-8-sig')
    rows = []
    for dataset in DATASETS:
        for model in MODELS:
            part = frame[(frame.dataset == dataset)&(frame.model == model)]
            assert set(part.seed) == {0,1,2}
            row = dict(dataset=dataset,model=model,seeds=3,
                time_budget_runs=int((part.stop_reason == 'time_budget').sum()),
                early_stopped_runs=int((part.stop_reason == 'early_stopping').sum()),
                epoch_limit_runs=int((part.stop_reason == 'epoch_limit').sum()),
                total_seconds=part.seconds.sum(),best_epochs=','.join(map(str,part.best_epoch)),
                completed_epochs=','.join(map(str,part.epochs)))
            for metric in METRICS:
                row[metric+'_mean'] = part[metric].mean()
                row[metric+'_std'] = part[metric].std(ddof=1)
            rows.append(row)
    aggregate = pd.DataFrame(rows)
    aggregate.to_csv(ROOT/'results/round2_summary.csv',index=False,encoding='utf-8-sig')
    lines = ['# 延长训练与三种子结果','',
        '种子0、1、2；每组从头训练；最高100轮，每5轮验证，连续4次验证不提升早停；训练与周期验证软预算300秒，最终评估另计。网络和学习率沿用首轮。',
        '均值±样本标准差(ddof=1)。检查点仅根据验证NDCG@20选择，测试只在训练结束后计算；三种子不能视为充分的显著性证据。','',
        '| 数据集 | 模型 | Recall@20 | NDCG@20 | 最佳轮次(s0/1/2) | 完成轮次(s0/1/2) | 时间触顶数 |',
        '|---|---|---:|---:|---|---|---:|']
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['model']} | {r['Recall@20_mean']:.5f} ± {r['Recall@20_std']:.5f} | {r['NDCG@20_mean']:.5f} ± {r['NDCG@20_std']:.5f} | {r['best_epochs']} | {r['completed_epochs']} | {r['time_budget_runs']} |")
    lines += ['', '## 主要观察','',
        '按三种子均值，BPRMF在两个数据集的NDCG@20最高。DiffRec在MovieLens的Recall@20均值略高于BPRMF，但其NDCG@20较低；不能笼统描述为所有指标都优于或劣于BPRMF，也未进行显著性检验。',
        'MovieLens的DiffRec三个种子均按验证早停，最佳轮次40–50，明显晚于首轮10轮。Grocery的DiffRec三个种子均触及时间预算，验证曲线末端仍有上升，因此不能宣称充分收敛。',
        'LightGCN在Grocery的不同种子差异较大，最佳轮次为99、10、100；均值应与标准差和曲线一起阅读。',
        '18组运行中11组触及时间预算，6组按验证早停，1组跑满100轮。',
        '', '## 比首轮的变化','']
    baseline = pd.read_csv(ROOT/'results/round1_summary.csv')
    for r in rows:
        old = baseline[(baseline.dataset==r['dataset'])&(baseline.model==r['model'])].iloc[0]
        seed0 = frame[(frame.dataset==r['dataset'])&(frame.model==r['model'])&(frame.seed==0)].iloc[0]
        lines.append(f"- {r['dataset']} / {r['model']}：种子0的NDCG@20从 {old['NDCG@20']:.5f} 变为 {seed0['NDCG@20']:.5f}。")
    lines += ['', '## 结果解释与边界','',
        '时间触顶(time_budget)、轮次触顶(epoch_limit)均不能解释为充分收敛；最佳轮次恰在最后检查点的运行仍可能受到预算限制。',
        '参数固定而训练预算更长，并非穷尽调参。LightGCN使用32768的大批次控制CPU成本，其更新次数和收敛速度与小批次配置不同。',
        '两个进程并行，共四CPU线程；计时受并行负载影响。各组运行秒数是墙钟时间，求和不代表实际等待时间。',
        '时间预算导致不同种子的实际训练轮次可能不同；标准差反映这一完整训练流程的重复运行波动，并非固定轮次下仅由随机初始化导致的波动。',
        'MovieLens验证217用户、测试226用户，Grocery验证和测试均14681用户。数据划分不同，因此只在同一数据集内部比较模型。',
        '训练代码和评估代码SHA256完全一致，各数据集输入文件SHA256一致；汇总时自动核对18份记录、三个种子及最佳检查点。',
        '单次明细见round2_runs.csv，汇总见round2_summary.csv，验证曲线见round2_validation_curves.png。']
    (ROOT/'results/ROUND2_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes = plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    colors = ['#6B8797','#D5A75A','#468C78']
    for ax,dataset in zip(axes,DATASETS):
        for i,model in enumerate(MODELS):
            r = aggregate[(aggregate.dataset==dataset)&(aggregate.model==model)].iloc[0]
            values = [r[m+'_mean'] for m in ['Recall@20','NDCG@20']]
            errors = [r[m+'_std'] for m in ['Recall@20','NDCG@20']]
            bars = ax.bar(np.arange(2)+(i-1)*.24,values,.22,yerr=errors,capsize=3,label=model,color=colors[i])
            ax.bar_label(bars,fmt='%.3f',fontsize=8,padding=6)
        ax.set_xticks([0,1],['Recall@20','NDCG@20'])
        ax.set_title('MovieLens-1M' if dataset==DATASETS[0] else 'Grocery')
        ax.spines[['top','right']].set_visible(False)
        ax.margins(y=.25)
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle('Extended training: mean +/- sample SD over 3 seeds')
    fig.savefig(ROOT/'results/round2_comparison.png',dpi=180)
    plt.close(fig)
    fig,axes = plt.subplots(2,3,figsize=(12,6.5),layout='constrained')
    for row,dataset in enumerate(DATASETS):
        for col,model in enumerate(MODELS):
            ax = axes[row,col]
            for seed in [0,1,2]:
                folder = ROOT/'results'/f'round2_{dataset}_{model}_s{seed}'
                history = json.loads((folder/'history.json').read_text(encoding='utf-8'))
                points = [h for h in history if 'dev' in h]
                r = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
                ax.plot([p['epoch'] for p in points],[p['dev']['NDCG@20'] for p in points],label=f"seed {seed}: {r['stop_reason']}",linewidth=1.3)
            ax.set_title(('ML-1M' if row==0 else 'Grocery')+' / '+model)
            ax.set_xlabel('Epoch'); ax.set_ylabel('Validation NDCG@20')
            ax.legend(fontsize=6,frameon=False)
            ax.spines[['top','right']].set_visible(False)
    fig.savefig(ROOT/'results/round2_validation_curves.png',dpi=180)
    plt.close(fig)
    print(aggregate.to_string(index=False))


if __name__ == '__main__':
    main()
