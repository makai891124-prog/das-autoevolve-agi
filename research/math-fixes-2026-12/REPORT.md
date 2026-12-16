# 自进化模型的前缀约束和留出评估

**结论**　已修复逐词主干、稀疏门和方向适配器的后缀依赖。补充按窗口校准且与评分位置分离的独立评估。现有 G0–G10 记录未经这套协议复验，不能据此判断新版本有同等适配收益或零遗忘。

[原审计](../math-audit-2026-12-16/REPORT.md) 的反例脚本故意检查旧行为。复现时请配对 [本库旧版](https://github.com/makai891124-prog/das-autoevolve-agi/tree/20243bed0d5d38cafc0210b676f35fca1658fe18) 和 [主干旧版](https://github.com/makai891124-prog/das-tensegrity-os/tree/89fe526ee37e5940a46bbd302a4688aeb90c6174)。

## 修复路径

1. [evolvable_core.py](../../das_autoevolve/evolvable_core.py) 导入相邻 [das-tensegrity-os 修复版](https://github.com/makai891124-prog/das-tensegrity-os/tree/2e6d38d71e6b62deea61ee579286ff5fed522048/research/math-fixes-2026-12)。逐词衰减的 DeltaNet 替代读取整块均值的旧入口，注意力保留因果掩码。低精度或 AMP 训练保留每块输入，FP32 仍可逆向重构。此处没有逐字节 KV 缓存或任意精度下完全一致的承诺。
2. `EvolvedTensegrityMoE` 用单样本最近 32 个惊奇度的秩作阈值。短序列从第一位执行同一规则。得分并列取最低秩，专家并列按编号选择。跳过率为 0、1 时，不再受深度调整影响。真实激活数取决于数据和层深。
3. 固定已完成的支持段、投影 $P=I-QQ^T$ 与中心 $\mu$，令 $r_i=P(h_i-\mu)$。方向门使用 $c_t=(\sum_{i\le t}r_i)/t$ 代替全窗均值，计算与支持方向的归一化内积。零前缀的归一化向量按实现取零。适配只应对之后的独立查询评分。支持词标签参与更新，故不能回头把支持段损失计作未见样本的预测。
4. 二审指出若仍以完整窗口均值定阈值，短前缀的余弦分布就不匹配。接受。`calibrate_anchor_subspace` 接受 `(B,T,D)`，跨所有词拟合 PCA，每个窗口单独从首位开始累计，取所有校准前缀的最大方向余弦。`(N,D)` 视作 N 个独立单词，不猜测序列长度。含填充时应按真实长度分组，当前接口不会自动排除填充位置。固定校准样本的上界不代表留出分布的上界。

## 分集保护协议 v2

[heldout_v2.py](../../das_autoevolve/heldout_v2.py) 提供训练结束后的独立入口。保留 `immutable_eval_harness.py`、自进化门禁和历史结果原状。旧入口仍复用部分校准位置，且会压平窗口，**新结论需另跑 v2**。v2 不写入演化档案，不改变门禁决策。

- 输入预留的一维整数 anchor 流和若干独立的域外流。窗口长 $L$、校准与评分窗口数 $C,E$ 时，anchor 至少需 $(C+E)L+2$ 个词元。校准使用含末目标的 $[0,CL]$，评分从 $CL+1$ 起。长度不够直接报错。域外流沿用旧的 support/query 区间构造，每条至少 $8L+3$ 个词元。支持段有 6 个窗口、4 个不同位置。**不同输入文档之间的重叠、预训练污染和选模泄漏需另作独立核查。**
- 各集用全新模型副本，重算方向、投影和快权重。以未截顶 NLL 返回适配前后查询与保护评分，记录均值与最坏的逐集正部回退。若损失变化为 $(9,-3,-3,-3)$，先平均再截断得到 0，先算正部则均值为 2.25，最坏为 9。口径为 NLL，不能直接套用旧 PPL 门限。此协议检验分集适配，尚未测跨集累积遗忘。

在项目根目录使用已留出的词元和待验模型对象调用

```python
from das_autoevolve.heldout_v2 import evaluate_heldout_v2
result = evaluate_heldout_v2(
    model, reserved_anchor_ids, independent_episode_ids,
    length=128, calibration=20, evaluation=20, batch_size=4,
)
print(result)
```

## 复核结果

令本库与新版 `das-tensegrity-os` 并列，在本库根目录运行

```sh
python -B -m unittest discover -s tests -v
lean +leanprover/lean4:v4.36.0 -DwarningAsError=true research/math-fixes-2026-12/Proof.lean
```

Python 3.10、PyTorch 2.5.1+cu121、CPU 与 RTX 4070 Ti SUPER，10 项测试通过。新增 [test_causal_core.py](../../tests/test_causal_core.py) 使用种子 73，三层宽 32、三元 Engram、Walsh 谱滤波、两头和 88% 跳过参数。保留 1、2、3、4、31、32、33、63、64、65 个输入，分别截短、替换后缀并替换批伙伴。比较第一行的全部前缀 logits，最大绝对差如下。

|路径|CPU|CUDA|
|---|---:|---:|
|适配前|3.13e−7|3.46e−7|
|两步适配后|2.87e−7|5.07e−7|

前缀为零、第二位取相反方向的构造，第一位增量均为零，第二位增量差大于 0.99，排除了“直接关门”的伪修复。长度 1、7、64、128 的校准方向与显式前缀均值相符。另验证反向有限、原先冻结的主干参数仍冻结、v2 拒绝长度不足和不污染原模型。硬路由边界仍可能放大浮点舍入差异。随机小例的分数不能代替历史模型复训。

[Proof.lean](Proof.lean) 使用 Lean Core。`cumulativeOnPrefix`、`adapterOnPrefix` 对任意加法聚合和固定读出证明前缀不变，无公理依赖。`envelopeBounds` 和 `calibratedSilence` 用整数定点模型证明正下限、101% 阈值下校准分数经过零点为零的门后，即使有偏置也无增量。`separatedAnchors` 和 `noCancellation` 证明区间分离及正部总和不小于总和正部。后四条用 Lean 标准公理，具体依赖由 `#print axioms` 输出。这些证明未封装 CUDA、余弦误差、数据来源或泛化假设。

下一轮应在冻结的校准、开发和最终评估文档上以相同预算重训，分别消融历史路由和方向门。记录逐集 NLL、门激活率和未见文档的最坏回退，再讨论是否保留旧冠军。
