# 第49组复现与提交说明

成员：编程成员（[student-id-redacted]，主要编程）、论文成员（[student-id-redacted]，论文梳理）。

本组代码仓库：https://github.com/Cline-luo/diffrec-course-group49 。本地报告、结果表和源码已整理；报告首页使用此地址。THUwangcy/ReChorus为上游框架来源，与本组仓库分别注明。

## 当前正式报告与离线提交包

报告第4.1节已补充与主实验统一的三种子噪声强度探索，结果见results/ALIGNED_NOISE_RESULTS.md。12条记录中9条新增、3条复用.005主表，不能合并为额外种子；新增均正常早停。运行入口scripts/run_aligned_noise.py，汇总scripts/summarize_aligned_noise.py。verify_current_submission.py会同时核对这组记录。源码、完整实验记录及脱敏在线报告随本项目公开。

正式报告已以作者MovieLens clean划分上的最新三种子结果为主要性能证据，第5节单列其他数据划分与轻量配置下的补充探索。最新主表见results/PAPER_TUNED_RESULTS.md；框架双数据集见ROUND2_RESULTS.md。两套数据、选模规则、网络和预算不同，不能混表或将跨阶段变化解释为单因素收益。

提交包现在包含MovieLens_1M_PaperClean、MovieLens_1M_TopK和Grocery_and_Gourmet_Food三套处理数据；前者附作者原始三个数值NPY数组，后两者保留课程框架实验。最新九组正式运行记录、22组搜索与6组候选复训记录完整保留；另保留最新三个模型种子0检查点及下文历史检查点。

在ReChorus目录执行 `python scripts/verify_current_submission.py` 可离线核对不同设置的记录、原始作者数组与转换CSV、源码/数据哈希及统计量，并重建最新派生汇总，不启动训练。原 `verify_submission.py` 只检查历史分组，不能单独代替本轮核验。

`python scripts/run_paper_baseline_tuning.py` 会核对冻结清单并复用已有完成记录，不会把已有记录重复计为新种子。若要真正重新训练，应在独立副本中保留证据、使用独立结果目录，按PAPER_TUNING_PROTOCOL.md的固定参数和脚本命令执行，勿覆盖本提交的原始记录。旧框架实验迁移重跑入口见下文。

GitHub提供最新源码、实验记录和docs/COURSE_REPORT.md在线正文，完整课堂提交包另含具名Word/PDF、数据与部分检查点。报告生成脚本、历史报告备份、中断训练和缓存不在提交包中。

## 环境与验证

在本目录打开终端。已验证Windows、Python 3.13.3、PyTorch 2.11.0+cpu；依赖使用requirements-course.txt，不用上游旧版本requirements.txt覆盖当前环境。

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-course.txt
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe scripts/verify_submission.py
```

已有相同依赖时直接使用python执行后两条即可。正确性检查15项，提交核验覆盖12个三种子组、36份记录。该记录数包含不同问题下的重复配置，不是36个独立统计样本。

压缩包内提供两数据集的train/dev/test CSV及MovieLens映射、预处理元数据和官方原始zip，无需联网也能核验。若从精简Git仓库克隆，MovieLens处理文件和原始zip默认不进Git：从提交包补入data/，或自行取得官方ml-1m.zip放入data/raw/后运行scripts/prepare_movielens.py。Grocery沿用框架自带划分。

## 重新训练

历史清单冻结了本机绝对路径与当时源码版本。迁移后使用下面的新入口；默认只打印命令，增加--execute才训练。它按当前Python和数据路径重建命令、显式指定选模指标，并用新名称输出，拒绝覆盖已有目录。

```powershell
python scripts/replay_experiments.py --suite main --prefix rerun_main
python scripts/replay_experiments.py --suite main --prefix rerun_main --execute
python scripts/replay_experiments.py --suite sampling_ml --prefix rerun_ml --execute
python scripts/replay_experiments.py --suite sampling_grocery --prefix rerun_grocery --execute
python scripts/replay_experiments.py --suite target --prefix rerun_target --execute
```

可加--seeds 0减少到种子0，--workers 1改为串行。main计划18组；另外三套每套6组。每组软预算300或600秒，最终评估另计，CPU训练不是瞬间完成。新运行不自动替换历史报告；须根据新run_name另行汇总。时间预算与并行负载会改变实际轮次，不能承诺逐位重现指标。

主对比基于历史[64]网络、验证NDCG@20；机制实验[300]网络、验证Recall@20。当前x0/eps核心与目标实验一致；较早主实验源码版本在配置中留有哈希，不声称当前源码逐字节等同于全部历史阶段。收官阶段仅对训练入口Git提交号记录增加无Git回退，历史入口原文件保留于references/provenance/，模型与评估代码未改。

## 结果与检查点

RESULTS_INDEX.md说明正式报告应引用哪些实验。results/中的config.json、metrics.json、history.json、train.log为原始证据；CSV、PNG和分阶段报告为派生汇总。不会将旧单种子目标报告和新三种子报告重复计数。

提交包保留MovieLens三个主模型种子0及预测x0种子0的best.pt供检查，其余检查点在原工作区保留，压缩包不包含。重新训练会产生新的检查点。推理输入仍须为训练历史，评估屏蔽规则见EXPERIMENT_PROTOCOL.md。

## 提交对分易

1. 代码仓库提供src/、scripts/、tests/、references/、结果记录及运行说明。保留上游README、MIT LICENSE和SOURCES.md中的第三方归属；作者参考文件不因与本项目一同发布而被重新授予MIT许可。
2. 本组仓库不包含数据和权重，课堂提交zip中已另附两数据集与部分检查点；按上文说明放到data/后即可运行。GitHub源码压缩包与完整课堂提交包用途不同。
3. 报告DOCX和PDF首页均应为本组仓库地址，最终提交包内的报告须与外部最新版一致。
4. 将完整zip上传对分易：期末作业-小组编号(49)-编程成员-论文成员.zip，确认上传与提交状态成功。

远程仓库由用户建立，代码按用户授权更新；课程平台提交由小组在对分易完成。当前版本已补充作者MovieLens划分、基线调参与三种子实验并更新正式报告，历史实验原始指标保持不变。公开仓库成员身份已脱敏，课堂文档保留完整姓名、学号与分工。
