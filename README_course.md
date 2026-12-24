# DiffRec 课程复现

## 当前补充：基线调参与三随机种子

本轮已完成作者MovieLens clean划分上的基线调参与三种子实验：22组候选搜索、6组候选复训、9组正式实验，无失败；复训及正式实验全部正常早停、无时间触顶。按论文4.1.3候选值进行两轮坐标搜索，仅按验证Recall@20选参，冻结后统一训练种子0/1/2。搜索阶段19组触及240秒筛选预算；这是有限预算坐标搜索，不是完整参数网格。基线dropout具体位置为本项目实现选择，原文未公开该细节。
三种子测试均值±样本标准差：BPRMF Recall@20为0.15928±0.00580、NDCG@20为0.10413±0.00232；LightGCN分别0.15454±0.00023、0.10158±0.00037；DiffRec分别0.17123±0.00219、0.11004±0.00162。DiffRec两项对两个基线均为3/3种子正差，不据此宣称统计显著或完整复现论文。
方案见 `PAPER_TUNING_PROTOCOL.md`，正式结果见 `results/PAPER_TUNED_RESULTS.md`，核查见 `results/papertune_audit.json`。入口 `python scripts/run_paper_baseline_tuning.py`，汇总 `python scripts/summarize_tuned_results.py`。以下单种子结果为历史阶段，最新作者划分三模型比较采用本轮三种子结果。

## 最新补充：MovieLens作者设置对齐

直接采用作者发布的ml-1m_clean划分：5949用户、2810物品，训练403277、验证110722、测试57532条；DiffRec使用作者发布配置[200,600]、40步、AdamW学习率.001等参数。三个模型均按作者的验证Recall@20舍入选模和早停约定完成，未触及3600秒保护预算。
种子1的测试Recall@20 / NDCG@20：BPRMF为0.15858 / 0.10373，LightGCN为0.15154 / 0.10115，DiffRec为0.16883 / 0.10844。当前轮DiffRec两项领先，但这是单种子补充，不能报告多种子标准差或移用原文的显著性结论；基线仍为ReChorus实现与固定参数，未复制论文的全部搜索。
方案见 `PAPER_ALIGNMENT_PROTOCOL.md`，结果见 `results/PAPER_ALIGNMENT_RESULTS.md`。入口 `scripts/run_paper_alignment.py` 保留冻结清单和完整记录；汇总 `python scripts/summarize_author_alignment.py`。旧两数据集三种子实验仍为独立历史主对比，不能跨协议混表。

收官入口：`FINAL_REPRODUCTION.md`。第49组，编程成员（[student-id-redacted]，主要编程）、论文成员（[student-id-redacted]，论文梳理）；本组仓库为 https://github.com/Cline-luo/diffrec-course-group49 ，正式报告、代码与数据已整理，课程平台提交由小组完成。
迁移后运行使用 `scripts/replay_experiments.py`；旧清单保留历史绝对路径。检查使用 `python scripts/verify_submission.py` 与15项单元测试。当前目录不需要Git元数据也能训练，来源提交号缺失时记录null，源码哈希仍照常保存。

## 最新结果：预测目标三种子对照已完成

入口 `python scripts/run_target_multiseed.py`，保留已有种子0，新增种子1、2的x0/eps四组训练；参数与预算直接复制旧冻结清单，启动前核对训练／评估源码、数据与依赖版本。
新增4/4组已完成，无失败；加上原种子0，共6组。全部按验证早停，无时间预算触顶；eps种子2在第100轮同时满足早停条件。方案见 `TARGET_MULTISEED_PROTOCOL.md`。
最新报告见 `results/TARGET_MULTISEED_RESULTS.md`，图见 `results/target_multiseed_comparison.png` 和 `results/target_multiseed_validation.png`；运行 `python scripts/summarize_target_multiseed.py` 可重新核对配置、验证最优轮次并生成汇总。
三种子均值±样本标准差：x0的Recall@20为0.10870±0.00556、NDCG@20为0.08895±0.00163；eps分别为0.00877±0.00216、0.00791±0.00122。三个种子均为x0更高，结论限于当前数据划分、配置和预算，未进行显著性检验。
报告选表与实验口径见 `RESULTS_INDEX.md`。下文的“单种子目标探索”是补齐前的历史阶段，正式目标对照采用上述三种子报告。

## 当前扩展：第二数据集与预测目标

新增 `--mean_type x0|eps`，默认x0。eps分支按作者实现还原x0并计算对应加权目标；零噪声eps组合会被拒绝。旧x0检查点格式保持兼容。
全套15项检查通过，包含作者eps损失／推理数值对照。入口 `python scripts/run_mechanism_extension.py`：Grocery三种子采样对照6组，MovieLens种子0的x0/eps目标探索2组。
配置和预算见 `MECHANISM_EXTENSION_PROTOCOL.md`。8/8组已完成，无失败。报告见 `results/MECHANISM_EXTENSION_RESULTS.md`，图见 `results/extension_comparison.png`；运行 `python scripts/summarize_mechanism_extension.py` 可核对并重建汇总。
Grocery重要性采样Recall@20为0.05588±0.00126，均匀采样0.05204±0.00181，三个种子配对差均为正；六组均时间触顶，仍受预算限制。
当时MovieLens种子0的目标探索：x0的Recall@20为0.10601、eps为0.00823，两组均按验证早停。原8组报告保留；预测目标部分现已补齐三种子，以本页顶部的最新报告为准。
已验证上一轮真实x0检查点可严格加载，且新旧种子0的x0验证、测试和最佳轮次一致，记录见 `results/extension_compatibility_checks.json`。
此前纠错稿中“基础模型只实现x0预测”是当时版本状态；本轮已经实现并验证eps分支。eps网络先预测噪声，再通过 `x0_from_eps()` 还原交互向量，最后使用同一反向均值过程排序；不会把预测噪声直接作为推荐分数。

## 当前改进：论文范围网络与采样对照

新实验入口 `python scripts/run_paper_study.py`；网络[300]、验证Recall@20选模，种子0/1/2分别比较importance与uniform采样；SNR权重保持开启。方案见 `PAPER_STUDY_PROTOCOL.md`。
基础模型新增 `--sampling importance|uniform`、`--loss_reweight 0|1`，两者相互独立。新入口默认按Recall@20选模；旧轮次脚本显式指定NDCG@20，原有结果保留。
6/6组已完成，无失败；5组验证早停、1组达到100轮，无时间触顶。报告见 `results/PAPER_STUDY_RESULTS.md`，数据见 `results/paperstudy_summary.csv`，图见 `results/paperstudy_comparison.png`。
运行 `python scripts/summarize_paper_study.py` 可重新核对并汇总。这是一项新机制研究，不与旧协议的基线直接拼表。正确性检查已增至13项并通过。
重要性采样平均Recall@20为0.10870±0.00556，均匀采样为0.10350±0.00957；配对优势仅出现在1/3种子，不能宣称稳定或显著优势。
已转发的纠错PDF描述的是改进前版本，其中“没有独立CLI开关”是当时状态；当前新增开关以本节为准。

第二轮入口：`python scripts/run_multiseed.py`，执行三模型、两数据集、种子0/1/2的18组延长训练。
最高100轮，每5轮验证，连续4次不提升早停，训练与周期验证300秒软上限，两个进程各两个CPU线程。
18/18组全部完成、无失败；状态见 `results/round2_status.json`，冻结命令见 `results/round2_manifest.json`。
`python scripts/summarize_multiseed.py` 已生成均值±样本标准差、单次明细、验证曲线和图表。10项正确性测试已通过。
最新结果见 `results/ROUND2_RESULTS.md`，汇总数据见 `results/round2_summary.csv`，图见 `results/round2_comparison.png` 和 `results/round2_validation_curves.png`。
18组中11组触及时间预算、6组验证早停、1组到100轮上限；结论限于当前轻量配置和CPU预算。充分调参与最终报告尚未完成。

实现、两个数据集、三模型六组完整数据第一轮对比，以及MovieLens三档噪声消融均已完成，8项检查通过。
实验口径以 `EXPERIMENT_PROTOCOL.md` 为准。主表见 `results/ROUND1_RESULTS.md`，图见 `results/round1_comparison.png`，消融见 `results/noise_ablation.csv`。
以下第一轮为单种子0、最多10轮的历史记录，不能宣称充分收敛或统计显著；最新主表采用上述第二轮三种子结果。

2026-11-29 已通过 7 项检查：多正例指标、按用户采样和训练输入隔离、零噪声／重要性采样分支、检查点及前向公式、验证评估不读取未来测试标签、与作者损失／推理数值对照、两个基线的快速评分与原 forward 对照。
已完成三个模型的小规模训练与保存／加载验证。完整 Grocery 的单轮 DiffRec 试跑：14,681 用户、8,713 物品、121,892 训练交互；32 维隐藏层、5 步扩散，训练约 19.2 秒、每次全量验证约 30.7 秒，总计约 112.4 秒（含训练后验证和测试）。
测试 Recall@20=0.04278、NDCG@20=0.01681，仅用于确认真实数据流程可运行，不是经过调参的最终结果。日志位于 `results/pilot_diffrec_full_1epoch/`。

## 环境

本机验证环境：Windows、Python 3.13.3、PyTorch 2.11.0+cpu。
现有环境未修改；没有安装 CUDA，也没有自动开始大规模参数搜索。
依赖快照见 `requirements-course.txt`。上游 `requirements.txt` 是旧环境，勿直接用来覆盖当前环境。
可选：`python -m venv .venv`，然后使用 `.venv/Scripts/python.exe -m pip install -r requirements-course.txt`。

以下命令均在本目录执行；在上一级执行时为脚本路径加上 `ReChorus/`。

## 快速验证

```powershell
python scripts/prepare_smoke.py
python -m unittest discover -s tests -v
python scripts/run_experiment.py --model_name BPRMF --dataset Grocery_smoke --epoch 2 --emb_size 16 --batch_size 128
python scripts/run_experiment.py --model_name LightGCN --dataset Grocery_smoke --epoch 2 --emb_size 16 --n_layers 1 --batch_size 128
python scripts/run_experiment.py --model_name DiffRec --dataset Grocery_smoke --epoch 3 --dims '[32]' --steps 5 --batch_size 32
```

默认 CPU、4 个计算线程、`num_workers=0`，适用于 Windows。
小样本包含 128 位用户、1023 个物品，来源为框架原有 Grocery 的原始划分。
短训练的分数很低甚至为零，只能说明流程可执行，不能用于判断模型优劣。
每次运行在 `results/` 新建独立目录，保留 `config.json`、`train.log`、`best.pt`、`metrics.json`。
指定 `--run_name` 时不得复用已存在的目录名。

## 完整数据试跑

```powershell
python scripts/run_experiment.py --model_name DiffRec --dataset Grocery_and_Gourmet_Food --epoch 1 --dims '[32]' --steps 5 --batch_size 128 --eval_batch_size 64
```

该命令是完整数据上的单轮性能试跑，仍不是正式主实验。
正式运行应在验证集选择参数；不要把本例的小网络和单轮设置当作论文最优参数。
当前默认优化器沿用 ReChorus Adam；作者原代码使用 AdamW，该差异需在正式实验前固定并在报告记录。
可用 `--optimizer AdamW`；统一评估不要求所有模型使用同一训练损失。
CPU 训练耗时需要先实测，GPU 运行尚未验证。

## 评估约定

- 统一采用 `scripts/run_experiment.py` 入口，复用 ReChorus BaseReader、模型接口、BaseRunner 的训练和检查点流程。
- `CourseRunner` 为三个模型提供同一按用户全物品排序评估；不使用 CSV 内的抽样负例列。
- 用户／物品 ID 从 1 开始，0 保留；物品目录沿用框架，从三个划分的 ID 范围建立，未来交互标签不参与模型训练。
- 模型输入仅使用训练集历史；DiffRec 在一个 epoch 中每个训练用户出现一次。
- 验证屏蔽训练物品；测试屏蔽训练和验证物品，但模型输入仍仅为训练历史。不会用未来测试标签屏蔽验证候选。
- Recall@10/20、NDCG@10/20 均按用户宏平均，多正例合并计算；无正例用户不参与该划分。
- 相同分数按物品 ID 升序打破平局；被屏蔽物品绝不进入推荐结果。
- 新入口默认按验证Recall@20选模；第一、二轮脚本显式锁定NDCG@20。以各运行config.json为准，测试只在训练完成后评估。同一张主表不得混用选模协议。
- 这不是论文原来的数据与实验协议，数值不能直接与论文表格比较。
- 项目入口是上述脚本；上游 `src/main.py` 的预测导出和评估流程尚未适配本项目，不作为实验入口。

## 第二个数据集

框架支持 MovieLens-1M，但仓库只含处理 notebook，没有现成 CSV。
已改用 requests 的 CA 证书库正常下载官方 HTTPS 文件，未关闭证书验证。
取得官方 `ml-1m.zip` 后放入 `data/raw/`，执行：

```powershell
python scripts/prepare_movielens.py
```

脚本已确定采用框架 notebook 的 TopK 规则：评分>=4、迭代5-core、全局按天80/10/10划分并移除验证测试冷用户／冷物品；固定UTC日边界，保存映射和metadata。
该设置与DiffRec论文的7:2:1不同；本项目将其作为课程指定框架／数据上的复现。

## 历史分工安排与收官状态

你负责：模型与训练入口、数据接口、错误修复、README 和实现说明。
同伴负责：公式清单、课程版本／基线类别／预处理口径确认、正式实验运行、日志整理、结果分析和报告统稿。
依据用户授权，已将“同类别”确定为框架中的一般推荐类别，采用 BPRMF 与 LightGCN；项目不声称该决定等同于助教另行批准。

第一轮完整对比：`python scripts/run_round1.py`，完成后生成 `results/round1_summary.csv`。
首轮六组最佳验证点均在第10轮，因此已完成上述第二轮延长训练和三个种子；首轮记录继续保留。
实验口径、模型原理、实现、结果和预算限制现已整理进第49组正式报告，并补入本组仓库链接；后续若继续调参，只能依据验证集。T-DiffRec、L-DiffRec 不在当前实现范围。

模型来源与修改记录见 `SOURCES.md`。保留上游 README 和 LICENSE。
