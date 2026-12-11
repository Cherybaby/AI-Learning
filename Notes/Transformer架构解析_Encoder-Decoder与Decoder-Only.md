# Transformer 架构解析：Encoder-Decoder 与 Decoder-Only

> 本文系统梳理 Encoder-Decoder（如 T5/BART）与 Decoder-Only（如 GPT/LLaMA/Qwen）两类架构的核心机制，
> 重点回答：QKV 如何工作、Mask 遮在哪里、KV Cache 如何更新、训练与推理的区别、以及两者为何各自成立。

---

## 目录

1. [两类架构概览与取舍](#1-两类架构概览与取舍)
2. [QKV 矩阵：是什么、怎么被训练](#2-qkv-矩阵是什么怎么被训练)
3. [Causal Mask：到底遮在哪里](#3-causal-mask到底遮在哪里)
4. [预测下一个 token 时的 Q/K/V 困惑](#4-预测下一个-token-时的-qkv-困惑)
5. [KV Cache：更新机制与常见误解](#5-kv-cache更新机制与常见误解)
6. [Encoder-Decoder 详解](#6-encoder-decoder-详解)
7. [Decoder-Only 详解](#7-decoder-only-详解)
8. [训练 vs 推理：两种范式的本质区别](#8-训练-vs-推理两种范式的本质区别)
9. [关键结论速查表](#9-关键结论速查表)

---

## 1. 两类架构概览与取舍

### 1.1 结构差异

| | Decoder-Only（GPT/LLaMA/Qwen） | Encoder-Decoder（T5/BART） |
|--|-------------------------------|---------------------------|
| **注意力** | 单向因果（Causal Mask） | Encoder 双向 + Decoder 因果 + Cross-Attention |
| **核心任务** | 通用生成（对话/代码/写作/推理） | 序列到序列（翻译/摘要/改写） |
| **原文处理** | 放在前缀里，Self-Attn 一并处理 | Encoder 单独双向编码 |
| **典型代表** | GPT、LLaMA、Qwen、DeepSeek | T5、BART、早期翻译模型 |

### 1.2 Decoder-Only 为何成为主流

- **架构极简**：只有一套参数，无 Cross-Attention，分布式训练与部署简单。
- **预训练目标统一**：预测下一个 token（NTP），数据利用率高，Scaling Law 稳定。
- **推理高效**：天然契合 KV-Cache，Decode 阶段只算新 token。
- **通用性强**：理解/翻译/摘要/分类统一为"上文预测下文"，靠 Prompt 零样本泛化。

### 1.3 Decoder-Only 的劣势

- **单向注意力**：原生"理解力"弱于双向 Encoder，小模型上明显。
- **信息过压缩**：长序列早期信息在单向传递中易被覆盖。
- **序列转换未必最优**：翻译/长摘要等"理解→生成"任务，同等算力下 Encoder-Decoder 常更精准。
- **逐字串行**：生成慢，KV-Cache 显存随上下文线性增长。

### 1.4 一句话结论

> Decoder-Only 靠"把原文放前缀 + 大模型 + 大数据"，让 Decoder 自己同时承担理解与生成，用规模弥补单向缺陷。
> 小模型上 Encoder-Decoder 更优（双向理解 + 解耦），大模型上 Decoder-Only 更简单高效。

---

## 2. QKV 矩阵：是什么、怎么被训练

### 2.1 为什么需要训练 QKV

没有 QKV 时只有原始词向量点乘，相似度固定，无法区分同一词在不同语境下的角色。
`W_Q / W_K / W_V` 是三块**可学习的"透镜"**，把输入投影到适合计算注意力的空间：

- **Q（Query）**：这个位置"想找什么信息"
- **K（Key）**：这个位置"亮出什么标签供人查找"
- **V（Value）**：这个位置"实际携带什么内容"

### 2.2 怎么被训练出来

标准深度学习流程：**前向 → 算 Loss → 反向传播 → 梯度下降**。

```
Loss → Softmax → Q·K^T → Q → W_Q   （梯度路径）
W_Q ← W_Q - lr × ∂Loss/∂W_Q
```

`W_K / W_V` 完全同理，只是梯度流经不同分支。经海量文本迭代，三者被训练成能捕捉复杂语言规律的矩阵。

### 2.3 为什么是三个矩阵

- 只有一个矩阵（Q=K=V=X）：无可学习参数，表达力极弱。
- 只有 Q、K 没有 V：能算"谁关注谁"，但取不到"关注后的内容"。
- 解耦成三个：**路由（Q/K 匹配）+ 传递（V）**，表达力最大化。

多头注意力 = 多组独立 QKV，各自学不同的注意力模式（句法/指代/位置等），最后拼接。

---

## 3. Causal Mask：到底遮在哪里

### 3.1 遮的是哪个矩阵

```
Q·K^T → Scores 矩阵 → 【在这里 Mask】 → Softmax → 加权 V
```

Mask **只作用于 Scores（注意力分数矩阵）**，不作用于 Q/K/V 本身，也不作用于最终输出。

### 3.2 遮的是哪个位置

Scores 矩阵：行 i = Query（我在哪），列 j = Key（我能看谁）。Causal Mask 遮掉 **j > i**（右上三角）：

```
        k0   k1   k2   k3
q0  [  0   -∞   -∞   -∞  ]
q1  [  0    0   -∞   -∞  ]
q2  [  0    0    0   -∞  ]
q3  [  0    0    0    0   ]
```

被遮位置设为 `-∞`（极大负数），Softmax 后权重变为 0。

### 3.3 代码实现

```python
scores = Q @ K.transpose(-2, -1) / sqrt(d_k)   # [seq_len, seq_len]
mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
scores.masked_fill_(mask, float('-inf'))        # "遮"这个动作
weights = softmax(scores, dim=-1)
```

### 3.4 常见混淆澄清

- ❌ "Mask 遮的是 K/V 矩阵" → K/V 仍完整计算，只是未来位置权重变 0，其 V 不被取到。
- ❌ "Mask 遮的是输入 token" → 所有 token 都参与 QKV 计算，只是在"投票"时剥夺未来 token 投票权。
- ❌ "整列切掉" → 是按行逐格判断 j > i，越往下的行能看的列越多。

> **一句话**：Mask 遮 Scores 矩阵右上三角（j > i），设为 -∞ 让 Softmax 后未来权重为 0，强制模型只看过去。

---

## 4. 预测下一个 token 时的 Q/K/V 困惑

### 4.1 "下一个字不知道，Q/K/V 从哪来？"

关键：**Q/K/V 是同一句话里所有 token 同时算出来的**（并行）。

- **训练时**：模型一眼看完整个句子，未来 token 的 K/V **其实已算出**，但 Causal Mask 强行切断连线，假装没看到。
- **推理时**：下一个 token 还没生成，其 K/V **物理上不存在**，Q 只能和历史的 K 做点积。

### 4.2 为什么训练要"给答案再遮住"（Teacher Forcing）

- **效率**：一个字一个字生成要循环 N 次；并行算 + Mask 让 GPU 一次算完。
- **一致性**：保证训练与推理行为一致（都只看过去）。

> 训练时"戴着遮眼罩看全文"，推理时"真的只看了前文"，二者通过 Causal Mask 统一。

### 4.3 为什么遮右上而不是删除右侧列

核心：**保形状**（并行计算 + KV Cache 友好）。

- **训练**：Teacher Forcing 需保留完整 N×N 方阵，GPU 才能统一矩阵乘法并行；删列会变成参差不齐的变长计算。
- **推理**：序列动态增长，预分配最大长度 KV Cache，未来区天然被 Mask 遮住；生成新词时填入 Cache，Mask 自动放行。
- **算子**：标准的 `Softmax(Scores)·V` 要求 Scores 为规整方阵，删列无法用标准矩阵乘法。

> 不是"不知道 V 所以删列"，而是"为并行 + Cache，保留完整方阵，用 Mask 逻辑屏蔽未来"。

---

## 5. KV Cache：更新机制与常见误解

### 5.1 没有 "QV Cache"，只有 KV Cache

| 矩阵 | 是否缓存 | 原因 |
|------|----------|------|
| **K** | ✅ | 未来 token 的 Q 要和历史 K 点积 |
| **V** | ✅ | Softmax 权重要乘历史 V 取值 |
| **Q** | ❌ | 新 token 只需自己的 Q，历史 Q 永不再用 |

Q 是"我现在想问什么"，每个位置只问一次；K/V 是"我携带的信息"，会被后来者反复查阅。

### 5.2 更新方式：往右追加，不往左移

```
生成第1词: Cache = [K₀,V₀]
生成第2词: Cache = [K₀,V₀, K₁,V₁]   ← append
生成第3词: Cache = [K₀,V₀, K₁,V₁, K₂,V₂]
```

历史 K/V 永远留在原位，新 K/V 追加到末尾。预分配最大长度（如 4096），未填充区即"未来"，被 Mask 遮住。

### 5.3 "往左移"的混淆来源

- **滑动窗口注意力**（Mistral 等）：只保留最近 W 个 token，旧 KV 从左边丢弃——这是**主动截断省显存**，不是移动。
- **误以为 Q 也缓存**：Q 不缓存，所以不存在"左移腾位置"。

### 5.4 显存视角

```
每 token KV 大小 = 2 × num_layers × num_heads × head_dim × dtype_bytes
```

KV Cache 是推理显存大头，故有 **GQA / MQA / MLA** 等压缩手段（核心都是压缩 KV Cache 大小，而非改变更新方式）。

---

## 6. Encoder-Decoder 详解

### 6.1 Encoder 输出到 Decoder 的是什么

Encoder 输出一个矩阵 `H_enc`，形状 `[输入长度, d_model]`——每个位置是**双向深度编码后的上下文表示**（不是词向量，不是 logits）。

它在 Decoder 的 **Cross-Attention** 中作为 **K/V 的来源**：

```
Q = Decoder状态 · W_Q_cross    ← 来自 Decoder（"我需要什么原文信息"）
K = H_enc · W_K_cross          ← 来自 Encoder
V = H_enc · W_V_cross          ← 来自 Encoder
Cross_Attention = softmax(Q·K^T/√d) · V
```

注意：`H_enc` 不是直接当 K/V，而是经 Cross-Attn 的 `W_K / W_V` 变换后才成为 K/V。Cross-Attention **无 Causal Mask**（原文全部可见）。

### 6.2 为什么还需要 Encoder

你说得对：Decoder-Only 就是"从一开始用 Decoder 的 Q"。区别在于：

- **Encoder 是双向的**：每个词看到全句，表示完整编码全局语义；Decoder 是单向的（只看过去）。
- **两级检索设计**：
  - Self-Attention 先搞清"我生成到哪了"（译文上下文状态）；
  - Cross-Attention 带着这个状态去 H_enc 查原文。
- **参数解耦**：Encoder 专学"理解输入"，Decoder 专学"生成输出"，小数据下效率更高。

> Decoder-Only 不是"不需要 Encoder"，而是**用规模换架构**——靠大模型 + 大数据让 Decoder 自己同时承担理解与生成，代价是单向理解的缺陷。

### 6.3 Decoder 单层内部数据流

```
Decoder 层输入 X_dec
   │
   ▼ Self-Attention（Causal Mask）
SA_out → + Add & Norm → Y      ← Y 就是 Cross-Attention 的输入
   │
   ▼ Cross-Attention（Q=Y·W_Qc, K/V=H_enc·W_Kc/W_Vc）
CA_out → + Add & Norm
   │
   ▼ FFN → + Add & Norm
   │
   ▼ Decoder 层输出 → 下一层 / LM Head
```

**Self-Attention 的输出（过 Add & Norm 后）就是 Cross-Attention 的输入**；微观上这个输入经 `W_Q_cross` 投影成 Q。

### 6.4 三组 W_Q/K/V 全部独立

| 注意力类型 | Q 输入 | K/V 输入 | 学到的技能 |
|-----------|--------|----------|-----------|
| Encoder Self-Attn | X_enc | X_enc | 双向理解原文 |
| Decoder Self-Attn | X_dec | X_dec | 译文内部连贯（单向） |
| Decoder Cross-Attn | X_dec | H_enc | 原文-译文对齐 |

三者输入分布不同、任务不同，**参数互不共享**，从同一个 Loss 沿不同梯度路径同时更新、自动协商配合。

### 6.5 只有 1 个 token 时维度怎么匹配

`[1, d_model] × [d_model, d_model] = [1, d_model]`——完全合法。

- Q/K/V 都是 `[1, d_model]`，Scores = `[1, 1]`，Self-Attn ≈ "自己看自己"，输出约等于 V。
- 真正的"信息混合"从第 2 个 token 开始，随 KV Cache 增长才发挥作用。

### 6.6 Encoder 在推理时工作吗

**工作，但只跑一次。** Encoder 在第一步把输入编码成 H_enc 并缓存，之后生成每个 token 时 Encoder 不再计算，Decoder 通过 Cross-Attention 反复读取同一份 H_enc。

---

## 7. Decoder-Only 详解

### 7.1 结构

没有 Encoder、没有 Cross-Attention，**只有一层层 Self-Attention（Causal Mask）+ FFN**。原文与输出拼成一个序列，原文放前缀。

### 7.2 训练（Teacher Forcing，并行）

```
输入: [t₀, t₁, ..., tₙ]  （完整序列，前缀+目标）
  → Embedding → N 层 Self-Attention（Causal Mask）→ Logits [seq, vocab]
Loss: 每个位置预测下一个 token，全部位置同时算 Loss、同时更新

Attention 矩阵 = [seq_len, seq_len] 方阵
```

### 7.3 推理（自回归，串行）

```
前缀跑一次 → K/V 入 Cache → 预测第一个 token
之后每步：只算新 token 的 Q（[1,·]），读 Cache 里的 K/V，追加新 K/V
Attention = [1, cache_len]，不是方阵
```

### 7.4 与 Encoder-Decoder Decoder 的对比

| | Decoder-Only | Encoder-Decoder 的 Decoder |
|--|-------------|---------------------------|
| Self-Attention | ✅ 唯一注意力 | ✅ 有 |
| Cross-Attention | ❌ | ✅ 读 Encoder |
| Encoder | ❌ | ✅ 跑一次 |
| 原文处理 | 放前缀，Self-Attn 处理 | Encoder 单独编码 |
| KV Cache 内容 | 前缀 + 已生成全部 token | 已生成 token（Encoder 输出单独缓存） |

> Decoder-Only 的 Self-Attention 同时承担了 Encoder-Decoder 中 **Encoder Self-Attn + Decoder Self-Attn + Cross-Attn** 三个角色的功能。

---

## 8. 训练 vs 推理：两种范式的本质区别

> 核心不是"某个模块（如 Mask）不同"，而是**整个 Decoder 的运行范式不同**。

### 8.1 差异全览

| 维度 | 训练 | 推理 | 是否由 Mask 导致 |
|------|------|------|----------------|
| Decoder 输入 | 完整序列（Teacher Forcing） | 逐 token 自回归拼接 | ❌ |
| 并行性 | 所有位置同时算 | 串行循环 | ❌ |
| Causal Mask | ✅（未来 token 存在但被遮） | ✅（未来 token 物理不存在） | ✅ 表面体现 |
| KV Cache | ❌ 不用 | ✅ 必须用 | ❌（串行导致） |
| Attention 形状 | `[seq, seq]` 方阵 | `[1, cache_len]` | ❌ |
| Loss | ✅ 每位置有标签 | ❌ 无 | ❌ |
| 梯度/参数更新 | ✅ 反向传播 | ❌ 冻结 | ❌ |
| Dropout | ✅ 开启 | ❌ 关闭 | ❌ |
| 解码策略 | 不需要 | 贪心/Beam/采样 | ❌ |
| Exposure Bias | 看真实前文 | 看自己可能出错的前文 | ❌（Teacher Forcing 导致） |

### 8.2 根因：Teacher Forcing vs 自回归

- **训练**：有正确答案 → 可并行 → 需 Causal Mask 防止作弊。
- **推理**：无正确答案 → 必须串行 → 天然单向（不需 Mask 但需 KV Cache）。

### 8.3 训练为何不用自回归

自回归训练一个 N token 序列要 N 次前向、每次仅 1 个位置 Loss，效率降低数倍；Teacher Forcing 一次前向、全位置算 Loss，梯度信号丰富。

### 8.4 Exposure Bias

训练永远看正确的 Ground Truth，推理看自己可能出错的输出 → 分布不一致 → 错误累积。
缓解：Scheduled Sampling、Beam Search、RLHF 等。

---

## 9. 关键结论速查表

| 问题 | 结论 |
|------|------|
| QKV 是什么 | 三个可学习线性变换矩阵，把输入投影到适合注意力的空间 |
| 怎么训练 | 同一 Loss 反向传播，各组矩阵沿不同路径同时更新 |
| Mask 遮哪 | Scores 矩阵右上三角（j>i），设 -∞，Softmax 后权重为 0 |
| 预测时 Q/K/V 哪来 | 训练时并行全算出（Mask 遮未来）；推理时 K/V 从 Cache 读、Q 只算当前 |
| 为何遮而非删 | 保完整方阵，兼顾 GPU 并行与 KV Cache 追加 |
| KV Cache 怎么更新 | 往右 append，不左移；Q 不缓存 |
| Encoder 输出什么 | H_enc `[输入长度, d_model]`，作 Cross-Attn 的 K/V 来源 |
| 为何还要 Encoder | 双向深度理解 + 与生成解耦；Decoder-Only 用规模弥补 |
| Self/Cross-Attn 关系 | Self-Attn 输出（过 Add&Norm）即 Cross-Attn 的输入 |
| 三组 W_Q/K/V | Encoder Self、Decoder Self、Cross 三者独立、各学各的 |
| 1 token 维度 | `[1,d]×[d,d]=[1,d]` 合法，Self-Attn ≈ 自己看自己 |
| 训练 vs 推理 | 本质是 Teacher Forcing 并行 vs 自回归串行，Mask 只是表象 |

---

*本文档由系列问答整理而成，用于梳理 Encoder-Decoder 与 Decoder-Only 的核心机制与区别。*
