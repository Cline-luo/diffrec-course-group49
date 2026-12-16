"""Separate three-seed sampling evidence from the single-seed target pilot."""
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
    jobs = json.loads((ROOT/'results/extension_manifest.json').read_text(encoding='utf-8'))['runs']
    rows,configs = [],[]
    for name,job in jobs.items():
        folder = ROOT/'results'/name
        config = json.loads((folder/'config.json').read_text(encoding='utf-8'))
        result = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        history = json.loads((folder/'history.json').read_text(encoding='utf-8'))
        best = max([h for h in history if 'dev' in h],key=lambda h:h['dev']['Recall@20'])
        assert config['main_metric'] == result['selection_metric'] == 'Recall@20'
        assert result['best_epoch'] == best['epoch']
        assert abs(best['dev']['Recall@20']-result['dev']['Recall@20']) < 1e-10
        assert config['dataset'] == job['dataset'] and config['random_seed'] == job['seed']
        assert config['mean_type'] == (job['variant'] if job['study']=='target' else 'x0')
        assert config['sampling'] == (job['variant'] if job['study']=='sampling' else 'importance')
        configs.append((job['study'],config))
        rows.append(dict(study=job['study'],dataset=job['dataset'],variant=job['variant'],seed=job['seed'],
            best_epoch=result['best_epoch'],epochs=result['epochs_completed'],stop_reason=result['stop_reason'],
            seconds=result['elapsed_seconds'],**result['test']))
    assert len({json.dumps(c['source_sha256'],sort_keys=True) for _,c in configs}) == 1
    for study in ['sampling','target']:
        allowed = ['sampling' if study=='sampling' else 'mean_type','random_seed','run_name','model_path','log_file']
        settings = [{k:v for k,v in c.items() if k not in allowed} for s,c in configs if s==study]
        assert all(s==settings[0] for s in settings), 'Uncontrolled parameter or data difference'
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT/'results/extension_runs.csv',index=False,encoding='utf-8-sig')
    grocery = frame[frame.study=='sampling']
    aggregate = []
    for variant in ['importance','uniform']:
        part = grocery[grocery.variant==variant]
        assert set(part.seed) == {0,1,2}
        r = dict(variant=variant,n=3,best_epochs=','.join(map(str,part.best_epoch)),
            completed_epochs=','.join(map(str,part.epochs)),time_budget_runs=int((part.stop_reason=='time_budget').sum()))
        for m in METRICS:
            r[m+'_mean'] = part[m].mean();r[m+'_std'] = part[m].std(ddof=1)
        aggregate.append(r)
    pd.DataFrame(aggregate).to_csv(ROOT/'results/extension_grocery_sampling.csv',index=False,encoding='utf-8-sig')
    deltas = []
    for seed in [0,1,2]:
        a = grocery[(grocery.seed==seed)&(grocery.variant=='importance')].iloc[0]
        b = grocery[(grocery.seed==seed)&(grocery.variant=='uniform')].iloc[0]
        deltas.append(dict(seed=seed,**{m:a[m]-b[m] for m in METRICS}))
    pd.DataFrame(deltas).to_csv(ROOT/'results/extension_grocery_deltas.csv',index=False,encoding='utf-8-sig')
    lines = ['# 跨数据集采样与预测目标试验','',
        '本轮8组运行，统一网络[300]、验证Recall@20选模、T=5、T′=0、噪声scale=0.01。具体参数、预算和限制见MECHANISM_EXTENSION_PROTOCOL.md。',
        'SNR损失加权均开启；eps使用对应的作者加权损失和还原x0的反向推理，不将噪声预测直接当推荐分数。',
        '', '## Grocery采样对照：三个种子','',
        '| 采样 | Recall@20 | NDCG@20 | 最佳轮次(s0/1/2) | 完成轮次 | 时间触顶数 |',
        '|---|---:|---:|---|---|---:|']
    for r in aggregate:
        lines.append(f"| {r['variant']} | {r['Recall@20_mean']:.5f} ± {r['Recall@20_std']:.5f} | {r['NDCG@20_mean']:.5f} ± {r['NDCG@20_std']:.5f} | {r['best_epochs']} | {r['completed_epochs']} | {r['time_budget_runs']} |")
    delta = np.mean([d['Recall@20'] for d in deltas])
    lines += ['',f"重要性采样减均匀采样的平均Recall@20配对差为{delta:+.5f}，正差种子数{sum(d['Recall@20']>0 for d in deltas)}/3。三个种子的均值不构成显著性证据。",'',
              '| 种子 | ΔRecall@20 | ΔNDCG@20 |','|---|---:|---:|']
    for d in deltas:
        lines.append(f"| {d['seed']} | {d['Recall@20']:+.5f} | {d['NDCG@20']:+.5f} |")
    target = frame[frame.study=='target']
    lines += ['', '## MovieLens预测目标：仅种子0的探索','',
              '| 目标 | Recall@20 | NDCG@20 | 最佳轮次 | 完成轮次 | 停止原因 |',
              '|---|---:|---:|---:|---:|---|']
    for _,r in target.iterrows():
        lines.append(f"| {r['variant']} | {r['Recall@20']:.5f} | {r['NDCG@20']:.5f} | {r['best_epoch']} | {r['epochs']} | {r['stop_reason']} |")
    lines += ['', '这是单种子探索，没有标准差，不能宣称目标差异稳定或显著；还需多种子与其他设置确认。',
        '', '## 与上一轮的关系及边界','',
        '此前MovieLens三种子采样研究见PAPER_STUDY_RESULTS.md。本轮Grocery提供另一个数据集上的配对证据；不可跨数据集直接比较分数大小或合并平均。',
        '本轮新增eps分支，代码版本与上一轮不同。默认x0路径仍通过作者数值对照测试；本轮所有组的源码哈希一致，组内只允许预定因素、种子及输出路径不同，数据哈希与最佳检查点已自动核对。',
        '候选物品与历史隔离沿用框架适配协议，没有恢复论文的原始数据划分，也没有重新训练相同协议的全部基线，因此不构成完整论文复现或新排行榜。',
        '最多100轮，每5轮验证，连续4次不提升早停；每组600秒训练与周期验证软预算，最终评估另计。两个进程各两个线程。',
        f"停止原因计数：{frame.stop_reason.value_counts().to_dict()}。时间触顶、轮次触顶、最佳点位于末端均不表示充分收敛；不同实际轮次会影响重复运行波动。",'',
        '原始明细：extension_runs.csv；Grocery汇总：extension_grocery_sampling.csv；配对差值：extension_grocery_deltas.csv；图：extension_comparison.png。']
    earlier = pd.read_csv(ROOT/'results/paperstudy_paired_deltas.csv')
    lines += ['', '## 两个数据集的采样证据如何阅读','',
        f"此前MovieLens的平均Recall@20配对差为{earlier['Recall@20'].mean():+.5f}，正差为{int((earlier['Recall@20']>0).sum())}/3种子；本轮Grocery为{delta:+.5f}，正差为{sum(d['Recall@20']>0 for d in deltas)}/3。", 
        '该比较描述当前设置下的观察，不证明所有数据上稳定受益。数据划分、用户样本数和训练停止情况不同，不能将差异仅归因于数据稀疏度。']
    (ROOT/'results/MECHANISM_EXTENSION_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes = plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    means = [r['Recall@20_mean'] for r in aggregate];errors=[r['Recall@20_std'] for r in aggregate]
    bars=axes[0].bar(['Importance','Uniform'],means,yerr=errors,capsize=4,color=['#468C78','#6B8797'])
    axes[0].bar_label(bars,fmt='%.4f',padding=7);axes[0].set_title('Grocery: mean +/- sample SD (3 seeds)')
    bars=axes[1].bar(target.variant,target['Recall@20'],color=['#468C78','#D5A75A'])
    axes[1].bar_label(bars,fmt='%.4f',padding=7);axes[1].set_title('MovieLens: target pilot (seed 0 only)')
    for ax in axes:
        ax.set_ylabel('Recall@20');ax.margins(y=.3);ax.spines[['top','right']].set_visible(False)
    fig.savefig(ROOT/'results/extension_comparison.png',dpi=180);plt.close(fig)
    print(pd.DataFrame(aggregate).to_string(index=False));print(target.to_string(index=False))


if __name__=='__main__':
    main()
