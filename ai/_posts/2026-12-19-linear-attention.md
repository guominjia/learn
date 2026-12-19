---
layout: post
title: "Linear Attention"
date: 2026-12-19
---

# 线性注意力

## 1. 从 Softmax Attention 出发

因果 softmax attention 的第 $t$ 个输出是：

$$
o_t=\frac{\sum_{i\le t}\exp(q_t^\top k_i)\,v_i}{\sum_{i\le t}\exp(q_t^\top k_i)}
$$

每个 query 都要和所有历史 key 计算相似度。因此：

- 训练成本是 $O(T^2d)$；
- 推理时要保存随序列增长的 KV cache。

## 2. 核心技巧：去掉 softmax，利用乘法结合律

把 $\exp(q^\top k)$ 换成一个可分解的核函数 $\phi(q)^\top\phi(k)$。下面先省略 $\phi$ 和分母：

$$
O=(QK^\top)V\quad\Longrightarrow\quad O=Q(K^\top V)
$$

| 计算顺序 | 中间结果 | 复杂度 |
|---|---|---|
| $(QK^\top)V$ | $T\times T$ 注意力矩阵 | $O(T^2d)$ |
| $Q(K^\top V)$ | $d\times d$ 矩阵 | $O(Td^2)$ |

softmax 是逐行的非线性运算，所以不能交换计算顺序。去掉 softmax 后，计算顺序可以自由交换，这就是“线性”名字的来源。

## 3. 因果版本就是 RNN

加上因果 mask 后，$K^\top V$ 变成前缀和：

$$
S_t=S_{t-1}+v_tk_t^\top,\qquad o_t=S_tq_t
$$

$S_t\in\mathbb R^{d_v\times d_k}$ 是固定大小的状态，可以理解为“KV cache 被压缩成了一个矩阵”。这也是论文 *Transformers are RNNs*（Katharopoulos et al., 2020）的结论。

## 4. 同一个模型有三种等价计算形式

```python
import torch

def parallel_form(q, k, v):                  # 训练：O(T²d)，全是 matmul
    return (q @ k.T).tril() @ v

def recurrent_form(q, k, v):                 # 推理：每步 O(d²)，状态固定
    S = q.new_zeros(v.shape[1], k.shape[1])
    out = []
    for t in range(q.shape[0]):
        S = S + torch.outer(v[t], k[t])
        out.append(S @ q[t])
    return torch.stack(out)

def chunk_form(q, k, v, C=16):               # 训练实际使用：块内并行，块间递推
    S = q.new_zeros(v.shape[1], k.shape[1])
    out = []
    for s in range(0, q.shape[0], C):
        qc, kc, vc = q[s:s+C], k[s:s+C], v[s:s+C]
        out.append(qc @ S.T + (qc @ kc.T).tril() @ vc)   # 历史块 + 当前块
        S = S + vc.T @ kc
    return torch.cat(out)
```

在 `q, k, v: [T, d]` 的情况下，这三个函数在浮点误差范围内应该输出相同结果。这段示例代码我没有实际运行。chunkwise 形式在块内和块之间分别使用矩阵乘与短递推，计算复杂度为 $O(TCd+Td^2)$。它兼顾了 GPU 并行和线性复杂度，所以现代 kernel（如 FLA）都采用这种形式。

## 5. 朴素线性注意力的问题

| 问题 | 原因 | 后续改进 |
|---|---|---|
| 效果明显不如 softmax | $\phi$ 不够“尖锐”，注意力分布过于平均 | 选择更合适的特征映射，或者直接用 $\phi=$ 恒等/SiLU 再配合 L2 norm |
| 数值不稳定 | 分母 $\phi(q)^\top\sum\phi(k)$ 可能非常小 | 去掉分母，在输出端改用 RMSNorm/GroupNorm |
| 只能不断累加，无法遗忘 | $S_t=S_{t-1}+\dots$ 会持续堆积历史信息 | 衰减或门控 |
| 记忆容量有限且会互相干扰 | $d_k$ 维 key 空间最多只能精确存约 $d_k$ 组正交的 KV 对 | Delta rule：写入前先擦除旧值 |

## 6. 演进路线：本质都是在改状态更新规则

| 模型 | 状态更新 | 新增能力 |
|---|---|---|
| Linear Attention | $S_t=S_{t-1}+v_tk_t^\top$ | 基础形式 |
| RetNet | $S_t=\gamma S_{t-1}+v_tk_t^\top$ | 固定衰减 |
| Mamba2 | $S_t=\alpha_tS_{t-1}+v_tk_t^\top$ | 由输入决定的标量遗忘 |
| GLA | $S_t=S_{t-1}\operatorname{diag}(\alpha_t)+v_tk_t^\top$ | 逐通道遗忘 |
| DeltaNet | $S_t=S_{t-1}(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top$ | 按 key 精准覆盖 |
| Gated DeltaNet | $S_t=\alpha_tS_{t-1}(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top$ | 全局遗忘 + 精准覆盖 |
| KDA（Kimi Linear） | 逐通道门控 + delta rule | 更细粒度的遗忘 |

可以把它们统一看成：

$$
S_t=S_{t-1}M_t+(\text{写入项})
$$

不同模型的区别主要在于转移矩阵 $M_t$ 的形式：

- 单位阵：只能累加；
- 标量或对角阵：可以衰减或遗忘；
- 单位阵减去秩 1 矩阵：可以擦除特定 key 对应的旧值。

$M_t$ 越复杂，表达能力越强，但 chunkwise 并行的推导也越困难。例如 DeltaNet 需要使用 WY 表示。

## 7. 现状：主流是混合架构

线性注意力使用固定大小的状态，因此**精确召回能力**弱于 softmax attention，例如“大海捞针”、长文本复制这类任务。目前的主流做法是让大部分层使用线性注意力，少量层保留完整注意力：

- **Qwen3-Next：** Gated DeltaNet 与 gated attention 约按 3:1 混合；
- **Kimi Linear：** KDA 与 MLA 约按 3:1 混合；
- **MiniMax-01：** Lightning Attention 与 softmax attention 混合。

这里的模型实例和混合比例是根据我已有的知识整理的，这次没有逐一查证来源。

线性层负责低成本地维护长期状态，softmax 层负责精确检索。这样在长上下文场景下，KV cache 和计算量可以降到原来的几分之一，同时效果接近纯 attention 模型。

**参考论文：**

- Katharopoulos et al., *Transformers are RNNs* (2020)
- Sun et al., *RetNet* (2023)
- Yang et al., *GLA* (2023)
- Dao & Gu, *Mamba-2/SSD* (2024)
- Yang et al., *DeltaNet* (NeurIPS 2024)
- Yang et al., *Gated DeltaNet* (ICLR 2025)