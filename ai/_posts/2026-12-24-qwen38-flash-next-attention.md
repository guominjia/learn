---
layout: post
title: "Qwen3.8 Flash Next Attention"
date: 2026-12-24
---

**Qwen3.8-Flash-Next ** 是 Qwen4 架构的实验预览版。

## Qwen3.8-Flash-Next 官方规格（HuggingFace 模型卡）

| 项目 | 数值 |
|---|---|
| **总参数量** | **125B**（语言模型）+ **51B n-gram embedding** + **4B MTP** = 模型卡标注 **180B params**（BF16 文件大小） |
| **激活参数量** | **6B** |
| **上下文长度** | **262,144（256K）原生**，YaRN 可扩展到 **1,000,000（1M）** |
| **MoE** | **512 专家**，10 routed + 1 shared（和 Qwen3-Next 相同） |
| **注意力** | Gated DeltaNet + **Qwen Sparse Attention (QSA)** 混合（QSA 替代了原来的 Gated Attention，微块级稀疏） |
| **层结构** | 48 层，`12 × (3 × (Gated DeltaNet → MoE) → 1 × (QSA → MoE))`，即 75% 线性注意力 + 25% 稀疏注意力 |
| **新增特性** | Gated Residual、N-gram Embedding（20M bigram/trigram）、MTP 投机解码 |
| **隐藏维度** | 2560 |
| **视觉** | 带 Vision Encoder（Image-Text-to-Text） |

## 前面讨论过的两种注意力

| | Softmax Attention（MHA/GQA） | Gated DeltaNet（线性注意力） |
|---|---|---|
| 核心操作 | $o_t=\sum_{i\le t}\text{softmax}(q_tk_i^\top)v_i$ | $S_t=\alpha_tS_{t-1}+\beta_t(v_t-\alpha_tS_{t-1}k_t)k_t^\top$ |
| 复杂度 | $O(T^2)$ | $O(T)$ |
| 记忆方式 | KV cache（随 T 增长） | 固定状态矩阵 $S$ |
| 强项 | 精确召回 | 长上下文、低成本 |
| 弱项 | 长序列贵 | 召回弱、容量有限 |

Qwen3.8-Flash-Next 的 48 层里，**75% 的层（36 层）用 Gated DeltaNet**——就是我们前面手写、推导 chunkwise 并行、用 Triton 优化的那个东西。这部分没有新东西。

## 新东西：Qwen Sparse Attention（QSA）

剩下 25% 的层（12 层）不用标准 softmax attention，也不用线性注意力，而是用 **QSA**——第三种路线：**稀疏注意力**。

### QSA 的核心思想

> 不是所有历史 token 都重要。先用一个轻量"索引器"选出重要的 key 块，只对这些块做标准 attention。

模型卡里的关键参数：

| QSA 组件 | 配置 |
|---|---|
| 注意力头 | 24 个 Q 头，2 个 KV 头（GQA 结构） |
| 头维度 | 256 |
| **Indexer** | MQA：4 个 query 头 + 1 个共享 key 头 |
| Indexer 头维度 | 128 |
| **Budget** | 512 个块 或 2048 个 token |

### 工作流程

```text
输入 query
  │
  ├─ ① Indexer（轻量 MQA）：
  │     用 4 个 query 头对历史 key 块打分
  │     → 选出 top-k 个相关块（预算 512 块 / 2048 token）
  │
  └─ ② 只对选中的块做标准 attention：
         Q[24头] × K/V[2头]（GQA），头维度 256
```

关键点：**QSA 在"微块"级别选择，不是 token 级别**。一次选一个块（如 4 个 token），而不是逐个 token 选。这大幅降低了索引器的开销。

## 三种注意力对比

| | Softmax Attention | Gated DeltaNet | QSA |
|---|---|---|---|
| 复杂度 | $O(T^2)$ | $O(T)$ | $O(T \times \text{budget})$，预算固定 |
| 记忆 | 全部历史 KV | 压缩状态 $S$ | 选中的块 KV |
| 召回能力 | 最强 | 弱 | 强（选中的块内精确） |
| 长上下文 | 贵 | 便宜 | 便宜（预算固定） |
| 选择机制 | 无（全看） | 无（全压缩） | **有（索引器选块）** |

## 为什么这样组合

这正好回应了我们前面讨论的 Gated DeltaNet 的弱点：

> **线性注意力状态容量有限，精确召回弱**（前面说过"大海捞针"类任务不行）。

Qwen 的解法不是把 25% 的层换成普通 softmax attention（那样长上下文又贵了），而是换成 **QSA**：

- **Gated DeltaNet（75%）**：低成本维护长期状态，处理大部分上下文；
- **QSA（25%）**：用索引器"按需精确召回"——需要精确信息时，只对相关块做标准 attention，成本固定（预算 2048 token），不随上下文增长。

对比 Qwen3-Next（上一代）用的是 **Gated Attention**（标准 attention + output gate），Qwen3.8-Flash-Next 把它换成了 QSA，因为：

> 模型卡原文："Rather than selecting individual tokens for processing, QSA operates at the micro-block level. This cuts long-context latency significantly."

## 和前面讨论的 FlashAttention 的关系

QSA 选中的块内，**仍然用标准 attention 计算**（GQA + 头维度 256），所以：

- 块内计算可以用 FlashAttention 那套融合 kernel（online softmax、分块）；
- 但外层多了一个"索引器选块"的步骤，这是 FlashAttention 没有的；
- 索引器本身是 MQA，计算量很小（4 头 vs 24 头）。
