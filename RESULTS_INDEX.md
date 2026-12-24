# 报告使用哪些实验结果

不同阶段的参数、选模指标和代码版本有区别，不能把所有分数直接拼成一张排行榜。按问题分别使用下列报告。

| 报告用途 | 数据与种子 | 选模指标和网络 | 结果文件 | 需要说明 |
|---|---|---|---|---|
| 作者划分统一噪声强度探索 | 作者MovieLens clean，4档scale×0/1/2 | 与主实验相同：[200,600]、T40、验证Recall@20四位舍入、3600秒 | results/ALIGNED_NOISE_RESULTS.md | 9组新增全部早停，.005复用主表3组；零噪声是40次网络迭代退化对照，不重复计数，不据测试重选主参数 |
| 最新作者划分基线调参与三种子比较 | 作者MovieLens clean，0/1/2 | 验证Recall@20四位舍入；DiffRec发布配置；基线两轮坐标搜索后冻结 | results/PAPER_TUNED_RESULTS.md | 22组搜索、6组复训、9组正式，无失败；复训和正式全部正常早停；搜索非完整网格，基线dropout位置为本项目选择 |
| 作者数据与发布配置对齐补充 | 作者MovieLens clean，只有种子1 | 验证Recall@20四位舍入选模；DiffRec [200,600]、T=40 | results/PAPER_ALIGNMENT_RESULTS.md | 三模型均早停；DiffRec两项最高，但为单种子，基线未完整复制论文最优参数 |
| 课程主对比：DiffRec、BPRMF、LightGCN | 两数据集，0/1/2 | 验证NDCG@20；DiffRec [64] | results/ROUND2_RESULTS.md | 统一协议，但不是论文规模；11组触及时间预算 |
| 重要性采样机制：MovieLens | MovieLens，0/1/2 | 验证Recall@20；[300] | results/PAPER_STUDY_RESULTS.md | 均值优势主要由一个种子的较大正差贡献 |
| 重要性采样机制：Grocery | Grocery，0/1/2 | 验证Recall@20；[300] | results/MECHANISM_EXTENSION_RESULTS.md中的采样部分 | 三种子均为正差，但六组均触及时间预算 |
| 预测x0与预测噪声 | MovieLens，0/1/2 | 验证Recall@20；[300] | results/TARGET_MULTISEED_RESULTS.md | 复用原种子0并补齐1/2；不重复计入种子0 |
| 噪声强度探索 | MovieLens，只有种子0 | 原10轮探索配置 | results/noise_ablation.csv | 只能标为探索，不能写成三种子机制结论 |

预测目标六组已完成、无失败；scripts/summarize_target_multiseed.py已核对配置、源码／数据哈希记录、依赖版本及验证最优轮次并生成最新报告。状态见results/target_multiseed_status.json。

## 写作约定

- 每项实验说明自己的数据划分、验证选模指标、模型容量、预算及实际停止情况。不能把新Recall选模的DiffRec与旧NDCG选模的基线混为同一受控主对比。
- 正式三种子统计采用均值±样本标准差(ddof=1)。同一模型、同一配置、同一种子的重复运行或复制记录不增加种子数。
- 描述性优势、三种子同方向、统计显著性是三件不同的事；未做显著性检验就不写“显著优于”。
- 三种子结果是我们规定的实验质量方案；课程PDF没有规定随机种子数量。
- 原单种子预测目标报告保留为历史记录；正式报告采用TARGET_MULTISEED_RESULTS.md中的最新三种子统计。
- 论文结果和本项目结果分别陈述。框架划分实验数据划分不同；最新MovieLens补充已采用作者公开划分，仍有基线实现、有限预算搜索及运行环境差异，没有完整复现L/T/LT-DiffRec或所有原论文实验。
