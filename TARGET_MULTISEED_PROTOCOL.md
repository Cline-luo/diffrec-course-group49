# 预测目标对照补齐三种子

保留已完成的extension_target_x0_s0与extension_target_eps_s0，补充种子1、2的x0/eps四组独立训练。共两目标×三种子=六组，不重复计入旧种子0。
参数直接复制冻结的extension_manifest.json，仅修改random_seed与输出run_name。启动前核对旧配置记录的全部训练／评估源码SHA256、三个划分的数据SHA256，以及Python、PyTorch、NumPy版本；保持与种子0一致。
网络[300]、T=5、T′=0、importance采样、对应目标的ELBO损失权重开启、AdamW、lr=1e-4、weight decay=1e-6。数据仍为MovieLens_1M_TopK框架划分，按验证Recall@20选检查点。
最高100轮，每5轮验证，耐心4次验证；每组600秒训练与周期验证软预算，最终评估另计；两个进程各两个CPU线程。预算不因测试结果改变。
报告均值±样本标准差(ddof=1)，保留每个种子的配对差值、实际轮次、最佳轮次和停止原因。三种子描述重复运行稳定性，不自动构成统计显著性结论，也不恢复论文原数据划分或全部调参条件。
旧单种子报告不覆盖，最新三种子结果单独保存。入口：python scripts/run_target_multiseed.py；完成后执行python scripts/summarize_target_multiseed.py。
