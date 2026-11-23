# Attention (Seq2Seq Transformer Encoder-Decoder) 网络架构说明

> 对应代码：`Suspension_AI_Design/训练推理/Attention/train_nn_attention.py`
> 本文档描述的所有维度、参数量、指标均来自**已训练模型的真实 checkpoint**
> （`nn_out_attention/model.pt` 的 `ckpt['arch']` + 重建模型后 `named_parameters()`
> 的真实 shape，以及 `nn_out_attention/metrics.json` 的真实训练结果），非凭空推算。
>
> ⚠️ 代码中定义了两套架构（`Seq2SeqAttnKC`=v1、`Seq2SeqAttnKC_V2`=v2），
> **当前 checkpoint 实际保存的是 v1**（`arch_version='v1'`），本文档以 v1 为主，
> 第7节单独说明 v2 的差异。

## 1. 任务定义

用 33 维硬点坐标 + 完整的 101 步 `wc_stroke` 序列，**一次性并行**预测 8 条运动学
曲线（每条曲线 101 个点），是序列到序列（Seq2Seq）任务，不是逐行独立回归——
这是与 MLP 版本（`train_nn.py`）最本质的区别。

| 项目 | 值 |
|---|---|
| 硬点输入维度 | 33（Encoder输入） |
| stroke 序列长度 T | 101（范围 [-50, 50] mm） |
| 输出维度 | 8 条曲线 × 101 个点 |
| 样本粒度 | 每条几何是一个样本（不是每个 stroke 点） |
| 训练样本数 | 1896 条几何曲线（异常过滤后，原始1963条剔除67条） |
| 模型类型 | `Seq2SeqAttnKC`（v1，当前 checkpoint 实际使用的版本） |
| 集成 | 无（单模型，不同于 MLP 版本的5模型集成） |

## 2. 输入构成

### 2.1 硬点坐标（33维，Encoder输入）

与 MLP 版本相同的 11 硬点 × 3 坐标结构，但 Attention 版本**不做逐点分组编码**，
33维直接整体送入 Encoder（两层普通 Linear，非 PointMLP 式的逐点独立权重）：

| 硬点分组 | 坐标名 |
|---|---|
| O1~O4, S1~S2, U1~U4, R0 | 共11个硬点 × (x,y,z) = 33维 |

### 2.2 stroke 序列（101维，Decoder的query序列来源）

`wc_stroke` 的完整采样网格（50~150或等效地[-50,50]，101个点），作为 Decoder
每个 query 位置的"位置编码依据"——**用 stroke 的数值本身做 sin/cos 位置编码**，
而不是用序列下标，因为 stroke 数值在这个任务里才是有物理意义的"位置"。

## 3. 输出（8维 × 101步）

与 MLP 版本相同的 8 个运动学量：

| 输出量 | 说明 |
|---|---|
| toe | 前束角 (°) |
| camber | 外倾角 (°) |
| caster | 后倾角 (°) |
| caster_arm | 后倾拖距 (mm) |
| scrub_radius | 主销偏移距 (mm) |
| tire_con_point_x/y/z | 接地点 X/Y/Z (mm) |

区别在于：MLP 每次前向只输出某一个 stroke 点的 8 个值；Attention 版本一次
前向输出整条曲线（101个点 × 8个量）。

## 4. 网络结构（`Seq2SeqAttnKC`，v1，真实训练超参）

来自 `model.pt` 的 `ckpt['arch']`：

```
n_hp      = 33
n_out     = 8
hidden    = 128      # d_model
n_layers  = 2         # TransformerDecoder 层数
n_heads   = 4         # 多头注意力头数
n_ctx     = 8         # memory token 数量
p_drop    = 0.1
```

### 4.1 Encoder：33维硬点 → 8个 memory token

| 层 | 维度变换 | 参数量 |
|---|---|---|
| encoder.0（Linear+ReLU+Dropout） | 33 → 128 | weight 4,224 + bias 128 = 4,352 |
| encoder.3（Linear+ReLU+Dropout） | 128 → 128 | weight 16,384 + bias 128 = 16,512 |
| ctx_proj（Linear） | 128 → 1024 | weight 131,072 + bias 1,024 = 132,096 |

`ctx_proj` 输出的 1024 维立即 `.view(B, 8, 128)` 拆成 **8 个 128 维的 memory
token**（这里的 1024 = `n_ctx × hidden = 8 × 128`，只是一次线性变换同时算出
8个token的实现技巧，1024这个扁平形态不参与后续任何计算）。

memory token 是**输入相关的**：不同的33维硬点会算出不同的8个token，每次前向
都重新计算，不是训练完固化下来的查表向量。

### 4.2 stroke 位置编码（Decoder输入的构造）

| 层 | 维度变换 | 参数量 |
|---|---|---|
| sin/cos 数值位置编码 | 1 → 64（`2×n_freq`, `n_freq=hidden/4=32`） | 0（无可学习参数） |
| pe_proj（Linear） | 64 → 128 | weight 8,192 + bias 128 = 8,320 |

每个标准化后的 stroke 标量值，先乘以32个不同频率（`torch.exp(torch.linspace(0,4,32))`），
分别取 sin 和 cos 拼成64维，再线性投影到128维，得到 `tgt`（decoder输入，形状
`(B, 101, 128)`）。v1 版本**没有**额外的可学习 position embedding（这是 v2 独有的，
见第7节）。

### 4.3 TransformerDecoder（2层，Post-LN）

```python
nn.TransformerDecoderLayer(d_model=128, nhead=4, dim_feedforward=512,
                            dropout=0.1, batch_first=True, activation="relu")
# 未传 norm_first，默认 norm_first=False，即 Post-LN 结构
```

每层内部三个子层，**Post-LN**（先算子层输出，再做残差+LayerNorm）：

```
Self-Attn:  tgt2 = norm1(tgt  + dropout(SelfAttn(tgt, tgt, tgt)))
Cross-Attn: tgt3 = norm2(tgt2 + dropout(CrossAttn(tgt2, memory, memory)))
FFN:        out  = norm3(tgt3 + dropout(FFN(tgt3)))
```

| 子模块 | 参数 | 形状 | 参数量 |
|---|---|---|---|
| self_attn.in_proj（Q/K/V合并） | weight+bias | (384,128)+(384,) | 49,152+384=49,536 |
| self_attn.out_proj | weight+bias | (128,128)+(128,) | 16,384+128=16,512 |
| multihead_attn.in_proj（cross-attn的Q/K/V） | weight+bias | (384,128)+(384,) | 49,152+384=49,536 |
| multihead_attn.out_proj | weight+bias | (128,128)+(128,) | 16,384+128=16,512 |
| linear1（FFN第一层） | weight+bias | (512,128)+(512,) | 65,536+512=66,048 |
| linear2（FFN第二层） | weight+bias | (128,512)+(128,) | 65,536+128=65,664 |
| norm1/norm2/norm3（LayerNorm ×3） | weight+bias | (128,)×2 ×3 | 128×2×3=768 |
| **单层小计** | | | **264,576** |
| **2层总计** | | | **529,152** |

Self-Attention：101个stroke点互相看（双向，无因果mask，因为整条曲线一次性给定，
不是自回归生成）。Cross-Attention：101个query分别查询8个memory token，注意力
矩阵形状 `(B, 4头, 101, 8)`，最后一维=8正是memory的长度。

### 4.4 输出头

| 层 | 维度变换 | 参数量 |
|---|---|---|
| out_proj（单层Linear） | 128 → 8 | weight 1,024 + bias 8 = 1,032 |

v1 版本输出头是单层 Linear（v2 是两层MLP，见第7节）。

### 4.5 参数量汇总

| 模块 | 参数量 |
|---|---|
| Encoder（两层Linear+ctx_proj） | 152,960 |
| stroke位置编码（pe_proj） | 8,320 |
| TransformerDecoder（2层） | 529,152 |
| 输出头 | 1,032 |
| Positional encoding的sin/cos（无参数） | 0 |
| **总计** | **691,464** |

### 4.6 完整前向数据流

```
33维硬点 hp                          101个stroke值 stroke_seq
    │                                        │
encoder(2层Linear)                    sin/cos位置编码 + pe_proj
    │ (B,128)                                │ (B,101,128) = tgt
ctx_proj + view                              │
    │                                        │
memory (B,8,128)  ──────┐                    │
                         │                    │
              ┌──────────┴────────────────────┴──────┐
              │  DecoderLayer[0]:                      │
              │   Self-Attn(tgt,tgt,tgt) + norm1       │
              │   Cross-Attn(tgt2,memory,memory)+norm2 │
              │   FFN + norm3                           │
              └──────────────────┬────────────────────┘
                                  │ (B,101,128)
              ┌───────────────────┴────────────────────┐
              │  DecoderLayer[1]: 同上结构（复用同一份memory） │
              └───────────────────┬────────────────────┘
                                  │ (B,101,128)
                            out_proj(128→8)
                                  │
                        输出 (B,101,8)：8条曲线，每条101步
```

memory（8个token）在2层decoder中保持不变、被反复查询，不会随层数变化而更新。

## 5. 训练配置

| 项 | 值 |
|---|---|
| 优化器 | Adam，lr=1.5e-3（v1默认），weight_decay=2e-4 |
| 学习率调度 | `ReduceLROnPlateau`（验证集平均R²不提升时衰减0.5，patience=4） |
| 损失函数 | MSE（标准化空间，对整条曲线所有点、所有量整体计算） |
| 批大小 | 64（按几何计，每条完整曲线是一个样本） |
| 数据切分 | 按几何编号切分 train/val/test = 8:1:1（与MLP版本切分逻辑一致，但用的是`split_geo`而非`split_by_group`，因为数据已重组为规整序列） |
| 标准化 | 硬点(xs)、输出(ys)、stroke(ss) 三套独立的z-score标准化器 |
| 早停 | 按验证集平均R²早停，patience=25 |
| 随机种子 | 42 |
| 训练方式 | 整条曲线一次性并行前向，**不需要 teacher forcing**（区别于早期 GRU 版本需要逐步自回归） |

## 6. 真实训练结果（来自 `nn_out_attention/metrics.json`）

| 数据集切分 | 平均 R² |
|---|---|
| 训练集 | 0.9714 |
| 验证集 | 0.9550 |
| 测试集 | 0.9479 |

判据：测试集平均 R² ≥ 0.98 → **⚠️ 未达标**（`passed: false`），低于 MLP 版本
（测试集R²=0.9828，见 `MLP/ARCHITECTURE.md`）。

此外，经排查（详见前序对话分析），该模型的 Cross-Attention 在部分测试样例上
呈现**权重完全均匀分布**的现象（各头对8个memory token的权重严格等于1/8），
即模型未学到对不同memory token的区分性查询，这可能是测试集R²低于MLP版本的
原因之一。

## 7. v2 架构（`Seq2SeqAttnKC_V2`，代码中已定义但当前checkpoint未使用）

v2 相对 v1 的差异（"方案B"，更大容量+更标准的深层Transformer配方）：

| 超参 | v1（当前使用） | v2 |
|---|---|---|
| hidden (d_model) | 128 | 256 |
| n_layers | 2 | 4 |
| n_heads | 4 | 8 |
| n_ctx（memory token数） | 8 | 4 |
| norm结构 | Post-LN（默认，未传norm_first） | Pre-LN（显式`norm_first=True`） |
| 输出头 | 单层Linear | 两层MLP（128→256→8，带ReLU+Dropout） |
| 额外位置编码 | 无 | 叠加可学习 `pos_query`（按序列下标索引，形状`(101,256)`） |
| 总参数量 | 691,464 | 4,745,992 |

v2 是否比 v1 效果更好，代码注释中明确说明"需要实测（同数据/同预算对比R²/MAE）"，
未给出严格结论。当前保存的 checkpoint 是 v1，若切换到 v2 需用 `--arch v2` 参数
重新训练。

## 8. 与 MLP 版本（`train_nn.py`）的关键差异

| 对比项 | Attention（本文档） | MLP（PointMLP，5模型集成） |
|---|---|---|
| 样本粒度 | 整条曲线（101点一起并行预测） | 逐行独立（每个stroke点是独立样本） |
| 硬点利用方式 | 整体33维直接过2层Linear，压缩成8个memory token | 每个硬点独立小MLP编码后拼接（保留点的身份） |
| 序列结构建模 | 有（self-attention让曲线内部各点互相感知） | 无（stroke当作普通特征输入） |
| 集成 | 无（单模型） | 5个PointMLP取平均 |
| 总参数量 | 691,464 | 1,797,640（5个成员合计） |
| 测试集平均R² | 0.9479（未达标） | 0.9828（达标） |

## 9. 核心概念详解（位置编码 / memory token / Post-LN vs Pre-LN）

> 本节是对前文几个关键概念的展开说明，补充 §4.2（stroke 位置编码）、§4.1（memory token）、
> §4.3（Post-LN）的推导细节，帮助理解 101×128 的 tgt 是怎么来的、8 个 memory token
> 在模型中扮演什么角色、norm_first 参数到底改了什么东西。

### 9.1 stroke 位置编码：101×128 是怎么来的

`tgt` 的形状 (B, 101, 128) 中，**101 是 stroke 采样点数 T，128 是隐藏维度 hidden**，
两条维度来源完全不同，不是 stroke 数据"直接变成"的，而是经过 4 步变换：

| 步骤 | 形状变化 | 说明 |
|---|---|---|
| 输入 stroke_seq | (B, 101) | 标准化（z-score）后的 stroke 值 |
| unsqueeze(-1) | (B, 101, 1) | 增加特征维 |
| × 32 个频率 | (B, 101, 32) | 每个 stroke 值乘 32 个不同频率（相位因子） |
| sin/cos 拼接 | (B, 101, 64) | 每频率两路投影，32 sin + 32 cos |
| pe_proj 线性层 | (B, 101, 128) | 可学习投影 64 → 128（d_model） |

#### 为什么是"乘 32 个频率"（相位因子）

每个 stroke 值 s 与第 i 个频率的乘积 θᵢ = ωᵢ·s 是**相位角**——s 在频率 ωᵢ 这条波上
走了多远，等价于把一维标量 s 用一组不同频率的正弦基展开（Fourier 特征编码）。

频率取 `torch.exp(torch.linspace(0, 4, 32))`（约 1.0 ~ 54.6，**对数等距、多尺度覆盖**）：
- 低频率（≈1）：对 stroke 变化不敏感，刻画曲线的全局形态（整体趋势）；
- 高频率（≈54.6）：相位随 stroke 变化极快，能分辨小尺度行程差对应的局部细节（拐点位置）。

与原始 Transformer 的 1/10000^(2i/d) 位置编码、NeRF 的 Fourier feature 是同一思路
（都是对数等距的多频带），区别只是本实现频率取递增方向。

#### 为什么每频率要 sin 和 cos 两路投影

- **单位圆表示**：(cos θ, sin θ) 是单位圆上角度为 θ 的点，相位 θ 被完整编码进 2D
  向量的方向，圆上点与 θ（模 2π）一一对应——这就是"完整保留相位"的含义；
- **单用 sin 的缺陷**：sin θ 有歧义（sin θ = sin(π−θ)，且相差 2π 无法区分），且
  θ≈π/2 处导数趋 0（梯度消失区，微小行程差无法分辨）；sin/cos 成对时
  (d sin/dθ)² + (d cos/dθ)² = cos²θ + sin²θ = 1，**任何相位下至少一个分量梯度不退化**；
- **对注意力最友好**：同一频率上两个 stroke 点 s₁、s₂ 的编码点积
  [sin θ₁, cos θ₁]·[sin θ₂, cos θ₂] = cos(ω(s₁ − s₂))，**只依赖行程差值**（平移不变）。
  Attention 的 Q·K 点积因此天然成为"基于行程距离的相似度函数"：两点越近，各频率
  上点积越接近 1，注意力权重越高；越远则高频项衰减越快。

最后 pe_proj（64→128）是可学习线性混合层，让模型自行决定每个输出维关注哪些频段。

#### 与序列下标位置编码的本质区别

传统 Transformer 编码下标 p∈{0,…,100}（人为约定的顺序）；这里编码的是**标准化后的
物理行程值 s（mm）**——模型知道"这是第几毫米的采样"而非"第几个采样点"。且连续函数
编码对任意 T 有效：采样网格加密（如 201 点）或插值仍可编码，下标编码则完全失效。

### 9.2 memory token 详解

**定义**：Encoder 把 33 维硬点压缩成的 n_ctx=8 个 128 维 token，作为 Decoder
Cross-Attention 的 K/V，是"这组硬点几何"信息在整条曲线生成过程中的载体。

**生成**（一次线性变换同时算出 8 份，view 只是拆形状）：

```
encoder(hp): (B, 33) → (B, 128)     两层 Linear+ReLU+Dropout
ctx_proj:    (B, 128) → (B, 1024)   1024 = n_ctx × hidden = 8 × 128
view:        (B, 1024) → (B, 8, 128)  拆成 8 个 token（扁平形态不参与计算）
```

**设计动机**：8 个 token 是「11 硬点 × 3 坐标」分组结构的推广——每个 token 由
ctx_proj 中一组独立线性权重抽取硬点向量的不同子结构（例如某 token 侧重定位角相关
硬点、另一 token 侧重接地点），等价于让模型自由学习 8 种"关注视角"。

**关键性质**：
- **输入相关**：每次 forward 按当前 33 维硬点动态计算，不是训练完固化的查表向量，
  输入几何变则 8 个 token 随之改变；
- **跨层不变**：2 层 decoder 复用同一份 memory，被反复查询、不随层数更新（见 §4.6 数据流图）；
- **Cross-Attention 形状 (B, 4 头, 101, 8)**：Q = 101 个 stroke 点，K/V = 8 个 token，
  每个行程位置自行决定"从硬点的哪个槽位取多少信息"。

**已知现象**（详见 §6）：部分测试样例上 cross-attention 权重完全均匀（各头对 8 个
token 严格等于 1/8），模型未学到对槽位的区分性查询——8 个槽位可能只被当成
"平均信息的备份"，这是测试集 R²（0.9479）低于 MLP 版（0.9828）的疑似原因之一。

**v2 差异**：n_ctx 由 8 → 4（hidden 128 → 256），槽位更少、每槽容量更大，属容量
配比调整（见 §7 对比表）。

### 9.3 Post-LN vs Pre-LN（norm_first 参数）

指 **LayerNorm 与残差连接的位置关系**：每个子层（self-attn / cross-attn / FFN）都是
`Sublayer + 残差 + LayerNorm` 的组合，区别只在 norm 放在残差加法的前还是后。
对应 PyTorch `nn.TransformerDecoderLayer` 构造器的 `norm_first` 开关（默认 False）：

| 结构 | norm_first | 每子层计算顺序 |
|---|---|---|
| Post-LN（v1） | False（默认） | norm(x + Sublayer(x))：先算子层、加残差、最后归一化 |
| Pre-LN（v2） | True | x + Sublayer(norm(x))：先归一化输入、算子层、只加残差 |

即 Post-LN = norm(x + f(x))（《Attention Is All You Need》原始写法），
Pre-LN = x + f(norm(x))（GPT-2 写法）。

**为什么位置如此重要（梯度通路）**：
- **Post-LN**：梯度要穿过 norm(x + f(x))。LayerNorm 的缩放因子 1/σ（该 token 向量
  标准差的倒数）随层数累积，浅层梯度易爆炸/消失——深度 Transformer 难训的经典根因，
  通常需要学习率 warmup 压制初期梯度；
- **Pre-LN**：残差是纯恒等捷径（导数恒为 1，类似 ResNet 的 identity shortcut），
  梯度从输出直通输入、路径上无归一化层，训练稳定、可用更大学习率、通常免 warmup。

**本项目的选择**：v1 只有 2 层，Post-LN 足够（原始 Transformer 同深度量级）；
v2 加深到 4 层后显式切 Pre-LN（代码注释："Pre-LN，深层(4层)训练更稳定"，见
`Seq2SeqAttnKC_V2` 构造器）。

**Pre-LN 的代价**：
- 最后一层输出不再归一化（残差加完直接进 out_proj），输出范数随层数增长，标准
  Pre-LN 配方通常在末尾补一个 final LayerNorm，本项目 v2 未补（简化版）；
- 经验上浅层/小模型场景 Post-LN + warmup 有时精度略高，Pre-LN 优势主要在训练
  稳定性而非上限精度——v2 是否更好需实测（§7 已注明）。

**补充细节**：Pre-LN 的 cross-attn 只对 query 一侧（stroke 点）做 norm2，memory
（K/V，8 个硬点 token）不做——memory 来自另一条信息流，保持自身尺度。两种结构
**参数量完全相同**（每层 3 个 LayerNorm，各 128×2 参数，见 §4.3 参数表），变的
只是计算顺序。
