# 来源与实现边界

补充对齐实验直接采用作者固定提交 `e42532f5f329a5f1c5230f05ad7e2930d77b9f75` 的 `datasets/ml-1m_clean.rar` 及 `DiffRec/inference.py` 发布配置，来源与下载哈希见 `references/paper_alignment/downloads.json`。该固定提交针对本轮下载；不追认历史文件的提交来源。
新实验训练入口、作者舍入选模与早停约定在 `scripts/run_paper_experiment.py`、`paper_alignment_runner.py`。`paper_graph_ops.py` 对固定邻接矩阵缓存CSR及转置，以相同前向和梯度加速CPU LightGCN；缓存不写入检查点。它不改变旧src模型或评估代码，真实图上的前向、梯度、一次Adam更新与检查点兼容检查见 `results/paperalign_cpu_graph_check.json`。这属于计算实现优化，不宣称新推荐算法。

- ReChorus: https://github.com/THUwangcy/ReChorus ，下载基线提交 `c164ec4303cc20ddcfbd1b57de366a481811d1e5`。保留原仓库 MIT LICENSE。
- DiffRec: https://github.com/YiyanXu/DiffRec 。参考 `DiffRec/models/DNN.py` 与 `DiffRec/models/gaussian_diffusion.py`，下载于 2026-11-29。
- 论文：Wang 等，Diffusion Recommender Model，SIGIR 2023，https://doi.org/10.1145/3539618.3591663 。

作者 DNN.py 原样复制至 `src/models/general/diffrec_core/DNN.py`，不宣称原创。
原始参考快照位于本仓库 `references/DiffRec/`（原工作区上级同名目录也保留）；由于网络连接问题未取得作者仓库 HEAD，不能声称参考文件对应某个已核验提交。
快照 SHA256 另存 `reference_hashes.json`。参考文件保留作者归属；上游ReChorus的MIT许可证不自动覆盖作者DiffRec参考文件，不将第三方代码宣称为本组原创。本组发布仓库为 https://github.com/Cline-luo/diffrec-course-group49 。

`diffusion.py` 根据论文和作者实现重新组织。保留 x0 预测、线性累计噪声调度、作者 beta[0]=1e-5 约定、作者省略常数 1/2 的 SNR 损失权重、重要性采样与修正、确定性反向推理。
新增参数检查，修复零噪声分支，使用注册 buffer 保存调度与采样历史；通过固定时间步／随机种子的测试与作者实现比较损失和推理。

`DiffRec.py`、`CourseRunner.py`、`scripts/` 和 `tests/test_diffrec.py` 为本次适配新增。
DiffRec 保持训练历史稀疏存储，按 batch 转为稠密输入，避免一次建立整个用户×物品稠密矩阵。
LightGCN 修改仅为：用注册 buffer 替代写死 `.cuda()`，以及使用当前稀疏张量 API；不改变图传播公式。
CourseRunner 复用上游训练逻辑，提供按用户的统一全物品评估；评估中直接使用基线的学习表示计算内积分数，避免构造巨大的重复候选 embedding。

后续改进：扩散实现增加独立的uniform/importance采样与SNR损失加权开关，默认保留作者的importance+加权设置。新增论文范围[300]网络、验证Recall@20选模的三种子配对研究；旧结果使用原协议保留。见PAPER_STUDY_PROTOCOL.md。

预测目标扩展：新增mean_type=eps，包括作者EPSILON加权目标、第一步重建项、从噪声恢复x0的均值推理。固定时间步的损失与推理通过原作者核心文件数值对照；默认x0行为继续通过原有对照。派生eps权重不写入持久state_dict，保留旧x0检查点兼容性；不支持零噪声eps。

收官整理：将作者数值对照快照放入仓库内，使测试不依赖父目录。训练入口记录Git提交号时增加无Git目录的空值回退，模型、优化、评估代码均未修改；每次运行仍记录实际源码SHA256。历史入口原文件保留于 `references/provenance/run_experiment_before_packaging.py`，与历史实验的入口哈希一致。冻结清单中的绝对路径和源码校验仅适用于历史环境；迁移后使用 `scripts/replay_experiments.py` 生成新名称运行，不覆盖旧实验。
