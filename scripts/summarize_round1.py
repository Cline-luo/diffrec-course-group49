"""Create a transparent first-round result table and figure from recorded runs."""
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = []
    for folder in sorted((ROOT/'results').glob('round1_*_s0')):
        if not (folder/'metrics.json').exists():
            continue
        config = json.loads((folder/'config.json').read_text(encoding='utf-8'))
        result = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        rows.append(dict(dataset=config['dataset'],model=config['model_name'],
            seed=config['random_seed'],best_epoch=result['best_epoch'],
            seconds=result['elapsed_seconds'],**result['test']))
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT/'results/round1_summary.csv',index=False,encoding='utf-8-sig')
    lines = ['# 第一轮完整数据实验', '',
        '固定配置、单种子0、每模型最多10轮训练；验证NDCG@20选检查点。尚未充分调参，不作显著性判断。', '',
        '| 数据集 | 模型 | 最佳轮次 | Recall@20 | NDCG@20 | 总耗时(秒) |',
        '|---|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['model']} | {r['best_epoch']} | {r['Recall@20']:.5f} | {r['NDCG@20']:.5f} | {r['seconds']:.1f} |")
    lines += ['', '指标按用户宏平均，模型输入仅训练历史，测试候选屏蔽训练和验证物品。',
        '本轮BPRMF在两个数据集的Recall@20、NDCG@20均优于DiffRec；这是当前有限预算下的观察，不能据此否定论文。',
        '六组最优验证点均为第10轮，说明训练预算上限仍可能限制结果，下一步应依据验证曲线延长训练。',
        '噪声消融见noise_ablation.csv：0、0.01、0.1三档，其他配置相同。0.1这一单次运行略高，差异未经统计检验，不能据此声称显著优势或用测试集选最佳噪声。',
        'MovieLens全局时间划分的验证仅217用户、测试226用户；不能当作6032用户均参与测试。Grocery验证和测试均14681用户。',
        '数据集协议不同，因此只在同一数据集内比较模型。计时包含训练、周期验证及最终验证与测试，不含进程启动和数据读取。',
        '所有配置、数据和源码哈希、检查点、逐轮记录在各运行目录。阶段标签为round1，勿与早期smoke/pilot结果混合。']
    (ROOT/'results/ROUND1_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig, axes = plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    models = ['BPRMF','LightGCN','DiffRec']
    colors = ['#6B8797','#D5A75A','#468C78']
    for ax,dataset in zip(axes,['MovieLens_1M_TopK','Grocery_and_Gourmet_Food']):
        part = frame[frame.dataset == dataset].set_index('model').reindex(models)
        x = np.arange(2)
        for i,model in enumerate(models):
            values = [part.loc[model,'Recall@20'],part.loc[model,'NDCG@20']]
            bars = ax.bar(x+(i-1)*.24,values,width=.22,label=model,color=colors[i])
            ax.bar_label(bars,fmt='%.3f',fontsize=8,padding=3)
        ax.set_xticks(x,['Recall@20','NDCG@20'])
        ax.set_title('MovieLens-1M' if 'MovieLens' in dataset else 'Grocery')
        ax.set_ylim(0,max(part['Recall@20'].max(),part['NDCG@20'].max())*1.3)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle('First comparison: full ranking, seed 0, 10 epochs (no error bars)')
    fig.savefig(ROOT/'results/round1_comparison.png',dpi=180)
    plt.close(fig)
    print(frame.to_string(index=False))


if __name__ == '__main__':
    main()
