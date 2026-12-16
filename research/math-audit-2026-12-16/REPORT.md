# 把单次适配、持续学习与后缀信息分开评估

2026-12-16 · [das-autoevolve-agi 审计基线 7913b6089e](https://github.com/makai891124-prog/das-autoevolve-agi/tree/7913b6089e1e3185ba7cbd5dae9d34df8a03f15a) · [复核程序](check.py) · [跨项目总报告](https://github.com/makai891124-prog/manhua-agi-roadmap-and-audits/blob/main/research/math-audit-2026-12-16/INDEX.md)

**优先结论**　保留失败候选与结构消融的价值很高。先修复因果性和锚集复用，再评价 G10。当前结果同时体现不同目标的取舍。

## 三层对抗复核

1. **数据分离成立到哪一步。** `das_autoevolve/immutable_eval_harness.py:107–200` 将 6 个 support 块取自 4 个不同位置，query 为另外 4 块。包含下一 token 目标后，长度 128 下双方各占 513 个位置，交集为零。重置 `load_state_dict(base_state)` 使模型权重每集回到同一起点。未注册和非持久对象需另审。因此这是分集适配证据，无法从中推出跨集保留或跨语料的泛化。偏移大也不自动保证文档去重。
2. **保护与评估。** 验证流在 `_eval_stream_ppl` 从 0 开始。校准取前 12 或 20 批，保护评分仍取前 20 批。批位置重叠分别为 60% 或 100%（无回绕时），前者还抽稀隐藏向量。二审提出的增量 (9,−3,−3,−3) 在现有 `max(0,mean(post)-pre)` 下为 0，平均正部为 2.25，最大为 9。PPL 使用指数截顶 20，极端失败还应保留原始 NLL。
3. **前缀检验。** `evolvable_core.py:162–179` 的全批惊奇度 top-k 让未来位置参与当前选择。真实 `EvolvedTensegrityMoE` 的 16 步小例固定前 8 步，后缀由重复改为强扰动，88% 跳过时前缀最大绝对差 **0.97049**，关闭跳过后为 0。它还导入 [同一版本的 DeltaNet](https://github.com/makai891124-prog/das-tensegrity-os/blob/0d88c9b9fa94240b89a9b249d025d8e9ed2f1b48/python/tensegrity_lm.py)，第二块起应排查整块均值。方向适配器 `forward_delta_logits` 也对整个窗口求均值。固定首位隐藏量为零，第二位分别取 $\pm e_1$，设方向 $e_1$、保护基 $e_2$、阈值基数 0.2、快速偏置 1，首位 logit 增量实测相差 1。这是构造的合法参数状态，没有估计既有权重的影响量。

## 决策复算

`results/results.tsv` 中 G9→G10，验证 PPL 下降 0.59，测试 PPL **上升 7.06**，适配后 loss 下降 0.3975，遗忘增加 0.025 PPL，Rust 吞吐降低 611.6 token/s。门控采用复合目标可以接受这种取舍，不能据此认为所有维度均改善。未重训。以同一验证集演化后，须独立核验最终候选。参见 [How Reusable Are Benchmarks with Richer Feedback?](https://arxiv.org/abs/2609.32109) 对自适应多指标反馈的最坏情形分析，其样本界不能直接套用到四个剧集。

## 可以验证的新约束

设 $P=I-QQ^\top$，$Q$ 列正交，残差 $r=P(h-\mu)$，增量 $\delta=g(r)(BA r+b)$，$0\le g\le1$。若 $r=0$，有偏置时仍需 $g(0)b=0$。若独立锚上 $\|r\|_2\le\rho$ 且门值至多 $\gamma$，则

$$ |\Delta\mathrm{NLL}|\le 2\|\delta\|_\infty\le 2\gamma(\|B\|_{2\to\infty}\|A\|_2\rho+\|b\|_\infty). $$

第一步因 log-sum-exp 的梯度为概率向量且真类坐标变化也至多为无穷范数。平均此上界再取指数可界 PPL 比值。该式只针对相同隐藏量上的附加头。若主干也更新需另计漂移。方向门应改为前缀累计均值，同时按前缀长度重新校准最大值。先冻结同规模校准、选择、最终测试三组文档，在克隆起点和跨集连续两种协议下做 2×2 消融（因果跳过开关、前缀方向门开关）。若因果修复后收益消失，撤回当前在线适配外推。

## 复核入口

在仓库根目录，使用 Python 3.10 运行 `python -B research/math-audit-2026-12-16/check.py`。另运行 `python -B research/math-audit-2026-12-16/check.py . --moe` 复核模块，需 PyTorch、NumPy 与相邻的 das-tensegrity-os 项目。
