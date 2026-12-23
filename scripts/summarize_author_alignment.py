"""Validate and summarize the three single-seed author-data alignment runs."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
MODELS=['BPRMF','LightGCN','DiffRec']
METRICS=['Recall@10','NDCG@10','Recall@20','NDCG@20']


def main():
    rows=[];configs=[];histories={}
    for model in MODELS:
        folder=ROOT/'results'/f'paperalign_author_{model}_s1'
        cfg=json.loads((folder/'config.json').read_text(encoding='utf-8'))
        result=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        history=json.loads((folder/'history.json').read_text(encoding='utf-8'))
        assert cfg['dataset']=='MovieLens_1M_PaperClean' and cfg['random_seed']==1
        assert cfg['main_metric']==result['selection_metric']=='Recall@20'
        assert cfg['selection_round_decimals']==4 and cfg['patience_epochs']==20
        best=max([h for h in history if 'dev' in h],key=lambda h:round(h['dev']['Recall@20'],4))
        assert best['epoch']==result['best_epoch'] and len(history)==result['epochs_completed']
        assert abs(best['dev']['Recall@20']-result['dev']['Recall@20'])<1e-8
        for rel,digest in cfg['source_sha256'].items():
            assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel
        for phase,digest in cfg['data_sha256'].items():
            assert hashlib.sha256((ROOT/'data'/cfg['dataset']/(phase+'.csv')).read_bytes()).hexdigest()==digest
        for phase in ['dev','test']:
            frame=pd.read_csv(ROOT/'data'/cfg['dataset']/(phase+'.csv'),sep='\t')
            assert frame.user_id.nunique()==5949
        configs.append(cfg);histories[model]=history
        rows.append(dict(model=model,seed=1,best_epoch=result['best_epoch'],epochs=result['epochs_completed'],
            stop_reason=result['stop_reason'],seconds=result['elapsed_seconds'],
            dev_recall20=result['dev']['Recall@20'],**result['test']))
    assert all(c['source_sha256']==configs[0]['source_sha256'] and c['data_sha256']==configs[0]['data_sha256'] for c in configs)
    diff=next(c for c in configs if c['model_name']=='DiffRec')
    for key,value in dict(dims='[200,600]',steps=40,noise_scale=.005,noise_min=.005,noise_max=.01,
                          sampling_steps=0,lr=.001,l2=0,optimizer='AdamW',batch_size=400,mean_type='x0').items():
        assert diff[key]==value,(key,diff[key])
    frame=pd.DataFrame(rows)
    frame.to_csv(ROOT/'results/paperalign_runs.csv',index=False,encoding='utf-8-sig')
    budget=int((frame.stop_reason=='time_budget').sum())
    lines=['# MovieLens作者数据与配置对齐结果','',
        '本轮为种子1的三模型单次对齐实验，不含标准差，不做显著性结论。旧框架两数据集三种子主表继续保留。',
        '直接采用作者固定提交e42532f5f329a5f1c5230f05ad7e2930d77b9f75发布的ml-1m_clean.rar：5949用户、2810物品，训练403277、验证110722、测试57532条。验证与测试均5949用户；仅ID加1，未重切或重新过滤。',
        'DiffRec采用作者发布ML-1M clean模型的[200,600]、T=40、scale=.005、min=.005、max=.01、AdamW lr=.001、weight decay=0、batch400、x0加权目标、importance采样与T′=0；测试输入仅训练历史。',
        '基线仍为ReChorus BPRMF、LightGCN：64维、Adam lr=.001、weight decay=1e-6、batch2048；LightGCN两层。论文未公开其全部最优基线配置，不能将本轮基线当作作者的逐参数复现。',
        '按验证Recall@20舍入四位后选模，平分保留较早检查点；最多1000轮、每5轮验证、训练best_epoch+20前早停。保护预算3600秒，最终评估另计；两个进程各4个CPU线程。','',
        '| 模型 | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | 最佳/完成轮次 | 停止原因 |',
        '|---|---:|---:|---:|---:|---|---|']
    for r in rows:
        lines.append(f"| {r['model']} | {r['Recall@10']:.5f} | {r['NDCG@10']:.5f} | {r['Recall@20']:.5f} | {r['NDCG@20']:.5f} | {r['best_epoch']}/{r['epochs']} | {r['stop_reason']} |")
    best_recall=max(rows,key=lambda r:r['Recall@20'])['model']
    best_ndcg=max(rows,key=lambda r:r['NDCG@20'])['model']
    lines+=['',f'本轮测试Recall@20最高的是{best_recall}，NDCG@20最高的是{best_ndcg}。时间预算触顶{budget}/3组；早停仅表示当前训练规则停止，不证明全局最优。',
        '', '## 原论文Table 2参照（单列，不混作同一实验）','',
        '| 原文名称 | Recall@20 | NDCG@20 |','|---|---:|---:|',
        '| MF | 0.1503 | 0.0966 |','| LightGCN | 0.1707 | 0.1083 |','| DiffRec | 0.1787 | 0.1148 |','',
        '论文MF不等同于已经逐项核验的ReChorus BPRMF实现；本轮也未重复论文的全部参数搜索。即便数值接近或排序一致，也只说明当前种子与当前实现下的观察。',
        '', '## 正确性与复现程度','',
        '三组源码/数据哈希一致，已对照历史验证指标重新确认按四位舍入的首个最佳检查点。原始NPY与转换CSV的用户物品对逐行还原一致。',
        '40步、真实维度网络的损失与推理通过作者核心实现数值对照；指标定义、舍入和早停行为已独立检查。LightGCN CPU固定邻接矩阵缓存仅避免重复稀疏布局转换，已验证前向、梯度、一次Adam更新与原检查点兼容，不改变传播或训练目标。',
        '对齐了作者公开数据、DiffRec发布配置、验证选模和早停约定；仍存在CPU/依赖版本、框架基线及未完整搜索等差异。原文周期性计算测试指标，本轮只在训练结束对所选模型计算测试，避免查看测试过程。',
        '旧表与本轮同时改变了数据划分、网络、噪声参数、学习率和训练条件，不能将变化单独归因于网络变大或训练更久；要分离原因仍需固定其余因素做受控实验。',
        '主配置来源：[作者inference.py](https://github.com/YiyanXu/DiffRec/blob/e42532f5f329a5f1c5230f05ad7e2930d77b9f75/DiffRec/inference.py)；训练约定：[作者main.py](https://github.com/YiyanXu/DiffRec/blob/e42532f5f329a5f1c5230f05ad7e2930d77b9f75/DiffRec/main.py)。',
        '', '文件：paperalign_runs.csv、paperalign_manifest.json、paperalign_status.json、paperalign_comparison.png、paperalign_validation.png；方案见PAPER_ALIGNMENT_PROTOCOL.md。']
    if best_recall==best_ndcg=='DiffRec':
        lines.insert(15,'本轮DiffRec在两项指标上均高于本组两个框架基线，方向与论文Table 2一致；这仍是单种子观察，未证明一般性或显著性。')
    else:
        lines.insert(15,'本轮尚未完全重现DiffRec在两项指标上均领先的方向，具体以本表为准，不根据测试结果调整已冻结配置。')
    (ROOT/'results/PAPER_ALIGNMENT_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for ax,metric in zip(axes,['Recall@20','NDCG@20']):
        bars=ax.bar(MODELS,[r[metric] for r in rows],color=['#677E9D','#D5A75A','#468C78'])
        ax.bar_label(bars,fmt='%.4f',padding=5);ax.set_title(metric);ax.margins(y=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Author ML-1M clean split; seed 1 (single run)')
    fig.savefig(ROOT/'results/paperalign_comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for model,history in histories.items():
        points=[h for h in history if 'dev' in h]
        axes[0].plot([h['epoch'] for h in points],[h['dev']['Recall@20'] for h in points],label=model)
        accumulated=np.cumsum([h['train_seconds'] for h in history])
        axes[1].plot([accumulated[h['epoch']-1]/60 for h in points],[h['dev']['Recall@20'] for h in points],label=model)
    axes[0].set_xlabel('Epoch');axes[1].set_xlabel('Accumulated training minutes (excludes validation)')
    for ax in axes:
        ax.set_ylabel('Validation Recall@20');ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
    fig.savefig(ROOT/'results/paperalign_validation.png',dpi=180);plt.close(fig)
    print(frame.to_string(index=False))


if __name__=='__main__':main()
