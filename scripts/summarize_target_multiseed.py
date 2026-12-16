"""Validate all six target runs and report paired three-seed statistics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
METRICS = ['Recall@10','Recall@20','NDCG@10','NDCG@20']


def main():
    rows,settings = [],[]
    for seed in [0,1,2]:
        for target in ['x0','eps']:
            folder = ROOT/'results'/f'extension_target_{target}_s{seed}'
            config = json.loads((folder/'config.json').read_text(encoding='utf-8'))
            result = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
            history = json.loads((folder/'history.json').read_text(encoding='utf-8'))
            best = max([h for h in history if 'dev' in h],key=lambda h:h['dev']['Recall@20'])
            assert config['mean_type'] == target and config['random_seed'] == seed
            assert config['main_metric'] == result['selection_metric'] == 'Recall@20'
            assert config['sampling'] == 'importance' and config['loss_reweight'] == 1
            assert best['epoch'] == result['best_epoch']
            assert abs(best['dev']['Recall@20']-result['dev']['Recall@20']) < 1e-10
            settings.append({k:v for k,v in config.items() if k not in [
                'mean_type','random_seed','run_name','model_path','log_file']})
            rows.append(dict(target=target,seed=seed,best_epoch=result['best_epoch'],
                epochs=result['epochs_completed'],stop_reason=result['stop_reason'],
                seconds=result['elapsed_seconds'],python=result['python'],torch=result['torch'],numpy=result['numpy'],
                **result['test']))
    assert all(s==settings[0] for s in settings), 'Uncontrolled differences in config/data/source'
    frame = pd.DataFrame(rows)
    assert frame[['python','torch','numpy']].drop_duplicates().shape[0] == 1
    frame.to_csv(ROOT/'results/target_multiseed_runs.csv',index=False,encoding='utf-8-sig')
    aggregate = []
    for target in ['x0','eps']:
        part = frame[frame.target==target]
        assert set(part.seed) == {0,1,2} and len(part)==3
        row = dict(target=target,n=3,best_epochs=','.join(map(str,part.best_epoch)),
            completed_epochs=','.join(map(str,part.epochs)),
            time_budget_runs=int((part.stop_reason=='time_budget').sum()))
        for metric in METRICS:
            row[metric+'_mean'] = part[metric].mean()
            row[metric+'_std'] = part[metric].std(ddof=1)
        aggregate.append(row)
    pd.DataFrame(aggregate).to_csv(ROOT/'results/target_multiseed_summary.csv',index=False,encoding='utf-8-sig')
    pairs = []
    for seed in [0,1,2]:
        a = frame[(frame.seed==seed)&(frame.target=='x0')].iloc[0]
        b = frame[(frame.seed==seed)&(frame.target=='eps')].iloc[0]
        pairs.append(dict(seed=seed,**{m:a[m]-b[m] for m in METRICS}))
    pd.DataFrame(pairs).to_csv(ROOT/'results/target_multiseed_deltas.csv',index=False,encoding='utf-8-sig')
    lines = ['# MovieLens预测目标三种子对照','',
        '本报告补齐原单种子探索：复用已完成的种子0，仅新增种子1、2的四组运行，共两目标×三个种子=六组。旧单种子报告保留，本报告为该对照的最新汇总。',
        'MLP [300]，T=5、T′=0、噪声scale=0.01；importance采样，两目标使用各自对应的作者ELBO损失权重。AdamW、lr=1e-4、weight decay=1e-6；数据沿用MovieLens_1M_TopK框架划分。',
        '按验证Recall@20选择检查点；最多100轮，每5轮验证，耐心4次验证。每组600秒训练与周期验证软上限，最终评估另计。两个进程各两个CPU线程。',
        '种子0、1、2独立初始化。均值±样本标准差(ddof=1)，不将种子0重复计入。','',
        '| 预测目标 | Recall@20 | NDCG@20 | 最佳轮次(s0/1/2) | 完成轮次 | 时间触顶数 |',
        '|---|---:|---:|---|---|---:|']
    for r in aggregate:
        lines.append(f"| {r['target']} | {r['Recall@20_mean']:.5f} ± {r['Recall@20_std']:.5f} | {r['NDCG@20_mean']:.5f} ± {r['NDCG@20_std']:.5f} | {r['best_epochs']} | {r['completed_epochs']} | {r['time_budget_runs']} |")
    lines += ['', '## 配对差值：x0减eps','',
        '| 种子 | ΔRecall@20 | ΔNDCG@20 |','|---|---:|---:|']
    for r in pairs:
        lines.append(f"| {r['seed']} | {r['Recall@20']:+.5f} | {r['NDCG@20']:+.5f} |")
    wins = sum(p['Recall@20']>0 for p in pairs)
    delta = np.mean([p['Recall@20'] for p in pairs])
    lines += ['',f'当前设置下，x0的Recall@20在{wins}/3种子高于eps，平均配对差{delta:+.5f}。这是描述性重复运行证据，未进行显著性检验。',
        '', '## 正确性与适用范围','',
        '运行前逐项核对了种子0记录的训练与评估源码SHA256、数据SHA256以及Python、PyTorch、NumPy版本。汇总再次核对所有配置，只允许预测目标、种子和输出路径不同，并按历史验证Recall@20重新确认最佳轮次。',
        'eps分支先从预测噪声还原x0，再使用共同的反向均值过程排序；其损失与推理已通过固定时间步的作者代码数值对照，不能把低分直接视为实现错误。',
        '两目标的学习目标和ELBO权重遵循作者对应定义，并非只替换网络输出标签而保留错误的x0损失权重。',
        f"停止原因：{frame.stop_reason.value_counts().to_dict()}。触及预算／轮次上限不等于充分收敛，不同停止轮次是该训练流程的一部分。", 
        '三种子不能证明所有数据和参数下x0都优于eps；数据划分与原论文不同，也未覆盖论文全部超参数搜索。MovieLens验证217用户、测试226用户，指标按用户宏平均。',
        '本表不与旧NDCG选模协议下的基线混表，也不能用原论文的ML-1M数值直接对齐。',
        '', '原始明细：target_multiseed_runs.csv；汇总：target_multiseed_summary.csv；配对差：target_multiseed_deltas.csv；图：target_multiseed_comparison.png及target_multiseed_validation.png。']
    (ROOT/'results/TARGET_MULTISEED_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes = plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    for ax,metric in zip(axes,['Recall@20','NDCG@20']):
        means = [r[metric+'_mean'] for r in aggregate]; errors = [r[metric+'_std'] for r in aggregate]
        bars = ax.bar(['Predict x0','Predict epsilon'],means,yerr=errors,capsize=4,color=['#468C78','#D5A75A'])
        ax.bar_label(bars,fmt='%.4f',padding=7);ax.set_title(metric);ax.margins(y=.3)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('MovieLens target comparison: mean +/- sample SD over 3 seeds')
    fig.savefig(ROOT/'results/target_multiseed_comparison.png',dpi=180);plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,target in zip(axes,['x0','eps']):
        for seed in [0,1,2]:
            folder=ROOT/'results'/f'extension_target_{target}_s{seed}'
            history=json.loads((folder/'history.json').read_text(encoding='utf-8'))
            points=[h for h in history if 'dev' in h]
            ax.plot([h['epoch'] for h in points],[h['dev']['Recall@20'] for h in points],label=f'seed {seed}')
        ax.set_title('Predict '+target);ax.set_xlabel('Epoch');ax.set_ylabel('Validation Recall@20')
        ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
    fig.savefig(ROOT/'results/target_multiseed_validation.png',dpi=180);plt.close(fig)
    print(pd.DataFrame(aggregate).to_string(index=False))


if __name__=='__main__':
    main()
