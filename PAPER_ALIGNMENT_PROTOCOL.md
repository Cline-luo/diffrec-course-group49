# MovieLens作者数据与设置对齐实验

本轮保留旧框架实验，另设MovieLens_1M_PaperClean目录和paperalign_author前缀，不覆盖旧结果。

## 来源与数据

作者仓库：https://github.com/YiyanXu/DiffRec ，固定提交e42532f5f329a5f1c5230f05ad7e2930d77b9f75。下载快照及SHA256见references/paper_alignment/downloads.json。
直接使用作者datasets/ml-1m_clean.rar中的train_list.npy、valid_list.npy、test_list.npy，不重新切分或过滤。5949用户、2810物品，训练403277、验证110722、测试57532条；验证、测试均5949用户。转换仅把ID加1以保留框架0号占位，time列为0占位，不参与一般推荐模型。脚本逐行还原验证原始数组，检查重复和跨划分交互重叠。

## 固定训练设置

先完成作者训练代码使用的种子1下，三个模型各一次独立训练；本轮是单种子对齐，不能报告多种子标准差或统计显著性。

| 模型 | 固定参数 |
|---|---|
| DiffRec | 采用作者inference.py中ml-1m_clean发布模型的配置：[200,600]、时间嵌入10、T=40、T′=0、x0目标、linear-var、noise_scale=.005、min=.005、max=.01、加权损失+importance、AdamW、lr=.001、weight decay=0、batch=400；DNN原默认dropout=.5、norm=False |
| BPRMF | ReChorus实现、64维、Adam、lr=.001、weight decay=1e-6、batch=2048、每个正例1个抽样负例 |
| LightGCN | ReChorus实现、64维、2层、Adam、lr=.001、weight decay=1e-6、batch=2048、每个正例1个抽样负例 |

原文仅列MF/LightGCN搜索范围，没有提供其全部最优参数和基线实现；本轮不能宣称逐参数重现原论文的MF/LightGCN。尤其BPRMF是课程框架基线，名称与原文MF分开标记。未使用测试效果选择超参数，一轮计时试跑只用于预算与性能检查，不用于选参。

最多1000轮，每5轮验证，以验证Recall@20按作者四位小数舍入后的值选模；相同值保留较早检查点。遵循作者main.py：在将要训练best_epoch+20轮之前早停。测试输入仅训练历史，不启用作者可选的tst_w_val；验证屏蔽训练，测试屏蔽训练+验证。全部5949用户均有正例，因此作者的全用户平均与我们按有正例用户平均分母一致；最终原始指标不先舍入，展示时另列四位小数。

每模型训练与周期验证保护上限3600秒（轮末检查，非硬截止），最终评估另计；两个进程各4个CPU线程。正常早停或轮次触顶与预算触顶分别记录，不把时间触顶当作收敛。该上限由计时后预先固定，不根据测试输赢调整。

## 正确性与CPU计算

40步、真实维度网络的损失和推理已与固定提交作者核心实现数值对照；指标定义和四位舍入选模/早停均有检查：scripts/check_paper_alignment.py。

CPU上的原COO图传播单轮约198秒，是主要计算瓶颈。本轮在独立paper_graph_ops.py中使用固定邻接矩阵的CSR缓存和缓存转置：前向A@X，反向A.T@dY，保持相同梯度与优化步。已检查真实图的前向、反向、一次Adam更新及原检查点格式兼容。缓存不写入state_dict；不改变LightGCN传播层、损失或批次。旧src模型与评估代码保持不变。独立检查结果见results/paperalign_cpu_graph_check.json。

## 解释范围

本轮对齐作者公开划分、DiffRec发布配置、验证选模指标和早停约定；仍使用CPU、当前依赖版本、ReChorus框架基线，未复现全部论文参数搜索。不同于旧表，不将两套协议直接拼成一个排行榜；跨轮变化同时包含数据、容量与训练设置变化，不能归因于某一单独因素。论文Table 2的ML-1M数值仅作参照，不把接近数值等同于完整复现。
相同种子编号不保证与原环境逐位相同：框架数据加载、随机数消耗路径及CPU/GPU浮点实现仍可能不同。作者周期性计算测试指标，本轮仅在训练结束计算测试；这个差异不涉及用测试指标选模。

## 在新目录中重跑

从作者上述固定提交下载datasets/ml-1m_clean.rar，用7-Zip等工具只提取train_list.npy、valid_list.npy、test_list.npy到data/raw/paper_ml1m/。运行 `python scripts/prepare_paper_movielens.py`，会验证并生成MovieLens_1M_PaperClean；时间列为占位值，不参与当前模型。references/paper_alignment/已包含对应参考快照和下载哈希。

以下命令在ReChorus目录执行，使用当前Python和当前路径；若同名结果已存在，请修改run_name，不删除历史证据。旧paperalign_manifest.json保留原机器路径作为历史记录，迁移后可直接运行下列命令而不覆盖旧冻结清单。

```powershell
python scripts/run_paper_experiment.py --model_name DiffRec --dataset MovieLens_1M_PaperClean --run_name replay_author_DiffRec_s1 --random_seed 1 --epoch 1000 --eval_every 5 --early_stop 20 --main_metric Recall@20 --threads 4 --eval_batch_size 400 --max_seconds 3600 --dims '[200,600]' --steps 40 --emb_size 10 --mean_type x0 --noise_scale .005 --noise_min .005 --noise_max .01 --sampling_steps 0 --sampling importance --loss_reweight 1 --lr .001 --l2 0 --optimizer AdamW --batch_size 400
python scripts/run_paper_experiment.py --model_name BPRMF --dataset MovieLens_1M_PaperClean --run_name replay_author_BPRMF_s1 --random_seed 1 --epoch 1000 --eval_every 5 --early_stop 20 --main_metric Recall@20 --threads 4 --eval_batch_size 400 --max_seconds 3600 --emb_size 64 --lr .001 --l2 1e-6 --optimizer Adam --batch_size 2048
python scripts/run_paper_experiment.py --model_name LightGCN --dataset MovieLens_1M_PaperClean --run_name replay_author_LightGCN_s1 --random_seed 1 --epoch 1000 --eval_every 5 --early_stop 20 --main_metric Recall@20 --threads 4 --eval_batch_size 400 --max_seconds 3600 --emb_size 64 --n_layers 2 --lr .001 --l2 1e-6 --optimizer Adam --batch_size 2048
```

计时与检查脚本用于开发核验；现场展示优先使用已经完成的config/history/metrics记录，不必为展示重复跑满实验。公开仓库不包含数据和权重；本机下载脚本fetch_paper_movielens.py使用本机代理127.0.0.1:7890，其他机器可直接从上述作者链接取得数据，不必沿用该代理设置。
