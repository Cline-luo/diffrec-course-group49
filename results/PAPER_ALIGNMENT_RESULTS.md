# MovieLens作者数据与配置对齐结果

本轮为种子1的三模型单次对齐实验，不含标准差，不做显著性结论。旧框架两数据集三种子主表继续保留。
直接采用作者固定提交e42532f5f329a5f1c5230f05ad7e2930d77b9f75发布的ml-1m_clean.rar：5949用户、2810物品，训练403277、验证110722、测试57532条。验证与测试均5949用户；仅ID加1，未重切或重新过滤。
DiffRec采用作者发布ML-1M clean模型的[200,600]、T=40、scale=.005、min=.005、max=.01、AdamW lr=.001、weight decay=0、batch400、x0加权目标、importance采样与T′=0；测试输入仅训练历史。
基线仍为ReChorus BPRMF、LightGCN：64维、Adam lr=.001、weight decay=1e-6、batch2048；LightGCN两层。论文未公开其全部最优基线配置，不能将本轮基线当作作者的逐参数复现。
按验证Recall@20舍入四位后选模，平分保留较早检查点；最多1000轮、每5轮验证、训练best_epoch+20前早停。保护预算3600秒，最终评估另计；两个进程各4个CPU线程。

| 模型 | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | 最佳/完成轮次 | 停止原因 |
|---|---:|---:|---:|---:|---|---|
| BPRMF | 0.09322 | 0.08152 | 0.15858 | 0.10373 | 50/69 | early_stopping |
| LightGCN | 0.08809 | 0.08038 | 0.15154 | 0.10115 | 90/109 | early_stopping |
| DiffRec | 0.09811 | 0.08430 | 0.16883 | 0.10844 | 5/24 | early_stopping |

本轮测试Recall@20最高的是DiffRec，NDCG@20最高的是DiffRec。时间预算触顶0/3组；早停仅表示当前训练规则停止，不证明全局最优。
本轮DiffRec在两项指标上均高于本组两个框架基线，方向与论文Table 2一致；这仍是单种子观察，未证明一般性或显著性。

## 原论文Table 2参照（单列，不混作同一实验）

| 原文名称 | Recall@20 | NDCG@20 |
|---|---:|---:|
| MF | 0.1503 | 0.0966 |
| LightGCN | 0.1707 | 0.1083 |
| DiffRec | 0.1787 | 0.1148 |

论文MF不等同于已经逐项核验的ReChorus BPRMF实现；本轮也未重复论文的全部参数搜索。即便数值接近或排序一致，也只说明当前种子与当前实现下的观察。

## 正确性与复现程度

三组源码/数据哈希一致，已对照历史验证指标重新确认按四位舍入的首个最佳检查点。原始NPY与转换CSV的用户物品对逐行还原一致。
40步、真实维度网络的损失与推理通过作者核心实现数值对照；指标定义、舍入和早停行为已独立检查。LightGCN CPU固定邻接矩阵缓存仅避免重复稀疏布局转换，已验证前向、梯度、一次Adam更新与原检查点兼容，不改变传播或训练目标。
对齐了作者公开数据、DiffRec发布配置、验证选模和早停约定；仍存在CPU/依赖版本、框架基线及未完整搜索等差异。原文周期性计算测试指标，本轮只在训练结束对所选模型计算测试，避免查看测试过程。
旧表与本轮同时改变了数据划分、网络、噪声参数、学习率和训练条件，不能将变化单独归因于网络变大或训练更久；要分离原因仍需固定其余因素做受控实验。
主配置来源：[作者inference.py](https://github.com/YiyanXu/DiffRec/blob/e42532f5f329a5f1c5230f05ad7e2930d77b9f75/DiffRec/inference.py)；训练约定：[作者main.py](https://github.com/YiyanXu/DiffRec/blob/e42532f5f329a5f1c5230f05ad7e2930d77b9f75/DiffRec/main.py)。

文件：paperalign_runs.csv、paperalign_manifest.json、paperalign_status.json、paperalign_comparison.png、paperalign_validation.png；方案见PAPER_ALIGNMENT_PROTOCOL.md。
