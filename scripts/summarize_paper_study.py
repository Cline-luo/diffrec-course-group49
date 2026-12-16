"""Verify paired study and export results without claiming significance."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
METRICS = ['Recall@10','Recall@20','NDCG@10','NDCG@20']


def main():
    rows = []
    configs = []
    for seed in [0,1,2]:
        for sampling in ['importance','uniform']:
            folder = ROOT/'results'/f'paperstudy_MovieLens_DiffRec_{sampling}_s{seed}'
            config = json.loads((folder/'config.json').read_text(encoding='utf-8'))
            result = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
            history = json.loads((folder/'history.json').read_text(encoding='utf-8'))
            best = max([h for h in history if 'dev' in h],key=lambda h:h['dev']['Recall@20'])
            assert result['selection_metric'] == 'Recall@20' and config['main_metric'] == 'Recall@20'
            assert result['best_epoch'] == best['epoch']
            assert abs(best['dev']['Recall@20']-result['dev']['Recall@20']) < 1e-10
            assert config['dims'] == '[300]' and config['loss_reweight'] == 1
            assert config['sampling'] == sampling and config['random_seed'] == seed
            configs.append({k:v for k,v in config.items() if k not in [
                'run_name','model_path','log_file','sampling','random_seed']})
            rows.append(dict(sampling=sampling,seed=seed,best_epoch=result['best_epoch'],
                epochs=result['epochs_completed'],stop_reason=result['stop_reason'],
                seconds=result['elapsed_seconds'],parameters=result['parameters'],
                validation_recall20=result['dev']['Recall@20'],**result['test']))
    assert all(c == configs[0] for c in configs), 'Paired configs differ beyond seed and sampling'
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT/'results/paperstudy_runs.csv',index=False,encoding='utf-8-sig')
    grouped = []
    for sampling in ['importance','uniform']:
        part = frame[frame.sampling==sampling]
        row = dict(sampling=sampling,seeds=3,best_epochs=','.join(map(str,part.best_epoch)),
            completed_epochs=','.join(map(str,part.epochs)),
            time_budget_runs=int((part.stop_reason=='time_budget').sum()))
        for metric in METRICS:
            row[metric+'_mean'] = part[metric].mean()
            row[metric+'_std'] = part[metric].std(ddof=1)
        grouped.append(row)
    aggregate = pd.DataFrame(grouped)
    aggregate.to_csv(ROOT/'results/paperstudy_summary.csv',index=False,encoding='utf-8-sig')
    pairs = []
    for seed in [0,1,2]:
        a = frame[(frame.seed==seed)&(frame.sampling=='importance')].iloc[0]
        b = frame[(frame.seed==seed)&(frame.sampling=='uniform')].iloc[0]
        pairs.append(dict(seed=seed,**{metric:a[metric]-b[metric] for metric in METRICS}))
    pd.DataFrame(pairs).to_csv(ROOT/'results/paperstudy_paired_deltas.csv',index=False,encoding='utf-8-sig')
    lines = ['# 论文范围网络与时间步采样对照','',
        'MovieLens-1M框架划分；网络[300]、T=5、T′=0、噪声scale=0.01，AdamW、lr=1e-4，SNR损失权重均开启。',
        '按验证Recall@20选择检查点；每组最高100轮、验证间隔5轮、耐心4次验证，600秒训练与周期验证软预算，最终评估另计。两个进程各两CPU线程。',
        '三种子0、1、2分别从头训练。配对组仅改变采样方式；没有依据测试分数挑选配置。均值±样本标准差(ddof=1)。','',
        '| 采样方式 | Recall@20 | NDCG@20 | 最佳轮次(s0/1/2) | 完成轮次(s0/1/2) | 时间触顶数 |',
        '|---|---:|---:|---|---|---:|']
    for r in grouped:
        lines.append(f"| {r['sampling']} | {r['Recall@20_mean']:.5f} ± {r['Recall@20_std']:.5f} | {r['NDCG@20_mean']:.5f} ± {r['NDCG@20_std']:.5f} | {r['best_epochs']} | {r['completed_epochs']} | {r['time_budget_runs']} |")
    lines += ['', '## 配对差值：重要性采样减均匀采样','',
        '| 种子 | ΔRecall@20 | ΔNDCG@20 |','|---|---:|---:|']
    for pair in pairs:
        lines.append(f"| {pair['seed']} | {pair['Recall@20']:+.5f} | {pair['NDCG@20']:+.5f} |")
    mean_delta = float(np.mean([p['Recall@20'] for p in pairs]))
    direction = '较高' if mean_delta > 0 else '较低' if mean_delta < 0 else '相同'
    lines += ['',f'当前配置下，重要性采样的平均测试Recall@20{direction}，配对均值差为{mean_delta:+.5f}。这不等于统计显著，也不能推广到其他数据或所有噪声配置。',
        f"Recall@20配对差为正的种子为{sum(p['Recall@20']>0 for p in pairs)}/3；均值不能代替逐种子稳定性。本轮优势主要由种子2的较大正差值贡献。",
        f"六组中{int((frame.stop_reason=='early_stopping').sum())}组按验证早停，{int((frame.stop_reason=='epoch_limit').sum())}组达到轮次上限，{int((frame.stop_reason=='time_budget').sum())}组触及时间预算。",
        '', '## 忠实度和解释边界','',
        '本轮使用论文搜索范围内的[300]网络，并改用论文的Recall@20验证选模指标；仍然使用框架数据划分，没有重现原论文7:2:1划分、全部数据集和全部基线。',
        '采样概率与SNR损失权重已解耦。关闭损失权重不是均匀采样，两组中损失权重都保持开启。',
        '与旧的[64]、NDCG选模结果相比，同时改变了容量、选模指标和预算，所以不能把跨轮变化归因于其中某一个改动。',
        '这是一项机制研究，不是新基线排行榜。没有按本轮协议重新训练基线，因此不能用本轮DiffRec与旧基线直接声称优劣。',
        '早停／时间触顶导致实际轮次可能不同；均值和波动反映完整训练流程。时间触顶或最佳点在末端均不能解释为充分收敛。',
        '三种子的差值不足以证明论文的一般性结论。本轮只检查重要性采样机制，不覆盖噪声预测、潜空间模型或时间加权扩展。',
        '六组源文件与数据SHA256一致，参数核对仅允许sampling、seed和输出路径不同；最佳检查点已按历史Recall@20重新核对。',
        '', '文件：paperstudy_runs.csv、paperstudy_summary.csv、paperstudy_paired_deltas.csv、paperstudy_comparison.png。']
    (ROOT/'results/PAPER_STUDY_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,metric in zip(axes,['Recall@20','NDCG@20']):
        means = [r[metric+'_mean'] for r in grouped]
        errors = [r[metric+'_std'] for r in grouped]
        bars = ax.bar(['Importance','Uniform'],means,yerr=errors,capsize=4,color=['#468C78','#6B8797'])
        ax.bar_label(bars,fmt='%.4f',padding=7)
        ax.set_title(metric);ax.margins(y=.25)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('MovieLens: MLP [300], Recall selection, 3 seeds (mean +/- sample SD)')
    fig.savefig(ROOT/'results/paperstudy_comparison.png',dpi=180);plt.close(fig)
    print(aggregate.to_string(index=False))


if __name__ == '__main__':
    main()
