"""Audit a controlled noise-scale experiment without changing the main table."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_aligned_noise import KEYS,check_sources

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
METRICS=['Recall@10','NDCG@10','Recall@20','NDCG@20']


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def main():
    plan=read(OUT/'aligned_noise_manifest.json');state=read(OUT/'aligned_noise_status.json')
    assert state['phase']=='complete' and not state['failures']
    assert hashlib.sha256((ROOT/'scripts/run_aligned_noise.py').read_bytes()).hexdigest()==plan['launcher_sha256']
    rows=[]
    for job in plan['jobs']:
        p=OUT/job['run'];cfg=read(p/'config.json');r=read(p/'metrics.json');history=read(p/'history.json')
        ref=read(OUT/f"papertune_final_DiffRec_44136fa355b3_s{job['seed']}/config.json")
        check_sources(cfg)
        for key in KEYS:assert cfg[key]==ref[key],(job['run'],key)
        for key,value in ref.items():
            if key not in ['run_name','model_path','log_file','noise_scale']:
                assert cfg[key]==value,(job['run'],'non-noise setting differs',key)
        assert cfg['source_sha256']==plan['baseline_source_sha256']
        assert cfg['data_sha256']==plan['data_sha256'] and cfg['noise_scale']==job['scale']
        assert cfg['effective_diffrec_input_dropout']==.5 and not r['validation_only']
        best=max((h for h in history if 'dev' in h),key=lambda h:round(h['dev']['Recall@20'],4))
        assert best['epoch']==r['best_epoch'] and len(history)==r['epochs_completed']
        assert abs(best['dev']['Recall@20']-r['dev']['Recall@20'])<1e-8
        if r['stop_reason']=='early_stopping':assert r['epochs_completed']==r['best_epoch']+19
        rows.append(dict(run=job['run'],scale=job['scale'],seed=job['seed'],reused=job['reused'],
            best_epoch=r['best_epoch'],epochs=r['epochs_completed'],stop_reason=r['stop_reason'],
            seconds=r['elapsed_seconds'],dev_recall20=r['dev']['Recall@20'],**r['test']))
    f=pd.DataFrame(rows).sort_values(['scale','seed'])
    assert len(f)==12 and not f.duplicated(['scale','seed']).any() and f.reused.sum()==3
    summaries=[]
    for scale,g in f.groupby('scale',sort=True):
        assert set(g.seed)=={0,1,2}
        a=dict(scale=scale,n=3,reused_runs=int(g.reused.sum()),time_budget_runs=int((g.stop_reason=='time_budget').sum()))
        for m in METRICS:a[m+'_mean']=float(g[m].mean());a[m+'_std']=float(g[m].std(ddof=1))
        summaries.append(a)
    s=pd.DataFrame(summaries);paired=[];ref=f[f.scale==.005].set_index('seed')
    for row in rows:
        if row['scale']==.005:continue
        paired.append(dict(scale=row['scale'],seed=row['seed'],**{m:float(row[m]-ref.loc[row['seed'],m]) for m in METRICS}))
    f.to_csv(OUT/'aligned_noise_runs.csv',index=False,encoding='utf-8-sig')
    s.to_csv(OUT/'aligned_noise_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(paired).to_csv(OUT/'aligned_noise_paired_deltas.csv',index=False,encoding='utf-8-sig')
    audit=dict(runs=12,new_runs=9,reused_runs=3,only_noise_scale_varies=True,source_and_data_hashes_verified=True,
        seed_sets_identical=True,first_rounded_best_checkpoint_verified=True,ddof=1,
        new_budget_stops=int(((~f.reused)&(f.stop_reason=='time_budget')).sum()),
        zero_noise_semantics='no forward noise; unit loss weights; still 40 network calls at inference',
        main_configuration_not_reselected=True)
    (OUT/'aligned_noise_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    lines=['# 作者划分与主实验统一的噪声强度探索','',
        '直接使用作者MovieLens_1M_PaperClean；5949用户、2810物品。只改变noise_scale，保持主实验网络[200,600]、T40、时间嵌入10、x0、importance、加权损失、min=.005/max=.01、T′0、AdamW lr=.001 wd0、batch400、网络dropout.5、norm=False。',
        '每档种子0/1/2、最多1000轮、每5轮验证，按验证Recall@20四位舍入选模；平分保留早期检查点，在开始best_epoch+20之前早停，3600秒软预算，三个进程各两个CPU线程。协议与作者划分主表一致。',
        '.005复用主实验已有三组，其他九组新增；复用不增加独立样本数。各档完整训练后才计算测试，不根据测试结果重选主实验参数。','',
        '| noise_scale | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |','|---:|---:|---:|---:|---:|']
    for a in summaries:
        lines.append('| '+str(a['scale'])+' | '+' | '.join(f"{a[m+'_mean']:.5f} ± {a[m+'_std']:.5f}" for m in METRICS)+' |')
    lines+=['','以上为三种子均值±样本标准差（ddof=1）。仅三种子，不作统计显著或全局最优结论。','',
        '| scale | 种子 | 最佳/完成轮数 | 停止原因 | 复用主表 | Recall@20 | NDCG@20 |',
        '|---:|---:|---|---|---|---:|---:|']
    for a in f.to_dict('records'):
        lines.append(f"| {a['scale']:g} | {a['seed']} | {a['best_epoch']}/{a['epochs']} | {a['stop_reason']} | {a['reused']} | {a['Recall@20']:.5f} | {a['NDCG@20']:.5f} |")
    lines+=['','## 配对观察','']
    for scale in [0.,.01,.1]:
        g=[a for a in paired if a['scale']==scale]
        for m in ['Recall@20','NDCG@20']:
            values=[a[m] for a in g]
            lines.append(f"scale={scale:g}相对.005的{m}配对差均值{np.mean(values):+.5f}，正差{sum(v>0 for v in values)}/3。")
    lines+=['',f"新增九组中时间预算触顶{audit['new_budget_stops']}组；时间触顶不等于收敛，早停也不是全局最优证明。",'',
        'scale=0按当前实现不加训练噪声、权重退化为1，但推理仍保留40次带时间输入的网络迭代；属于本实现的退化对照，不等同于单步无噪声自编码器。',
        '本轮固定其余设置，更适合讨论该配置附近的噪声敏感性；不能将框架划分单种子十轮探索与这里合并统计，也不把改变noise_scale解释为单独改变推理前向加噪步数。',
        '记录见aligned_noise_manifest.json、aligned_noise_status.json、aligned_noise_runs.csv、aligned_noise_summary.csv、aligned_noise_paired_deltas.csv、aligned_noise_audit.json。方案见../ALIGNED_NOISE_PROTOCOL.md。本项目公开源码、实验记录和脱敏报告正文。']
    (OUT/'ALIGNED_NOISE_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,m in zip(axes,['Recall@20','NDCG@20']):
        ax.bar(range(4),s[m+'_mean'],yerr=s[m+'_std'],capsize=4,color=['#8A929D','#468C78','#677E9D','#D5A75A'])
        for i,scale in enumerate(s.scale):ax.scatter(i+np.array([-.08,0,.08]),f[f.scale==scale].sort_values('seed')[m],color='#243447',s=18,zorder=4)
        ax.set_xticks(range(4),[f'{x:g}' for x in s.scale]);ax.set_xlabel('Noise scale');ax.set_title(m);ax.set_ylim(bottom=0);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Author ML-1M clean split; same main configuration; seeds 0, 1, 2')
    fig.savefig(OUT/'aligned_noise_comparison.png',dpi=180);plt.close(fig)
    print(s.to_string(index=False));print(audit)


if __name__=='__main__':main()
