---
layout: post
title: "Flash attention example"
date: 2026-12-26
---

## 第 1 步：一行 query 的完整计算

对第 $i$ 个 query，softmax attention 要做三件事：

$$
s_{ij}=\frac{q_i^\top k_j}{\sqrt d}\quad(\text{对所有 }j\le i)
$$

$$
p_{ij}=\frac{e^{s_{ij}-m_i}}{\sum_j e^{s_{ij}-m_i}},\quad m_i=\max_j s_{ij}
$$

$$
o_i=\sum_j p_{ij}v_j
$$

**关键点：分母 $\sum_j e^{s_{ij}-m_i}$ 需要整行 $s_{i1}\dots s_{iT}$ 都算出来才能得到。** 这就是朴素实现必须先生成完整 $T\times T$ scores 矩阵的原因——softmax 是"行级"操作。

## 第 2 步：FlashAttention 的问题拆解

FlashAttention 想分块处理，但遇到一个矛盾：

- 块太小放不下整行 → 算不了分母；
- 但整行又太大，放不进 SRAM。

**online softmax 的解法：不一次性算分母，而是边扫边维护三个运行统计量。**

处理完前 $t$ 个 key 后，维护：

| 变量 | 含义 |
|---|---|
| $m$ | 目前见过的最大分数 |
| $\ell$ | 目前见过的 $\sum e^{s-m}$（相对当前 $m$） |
| $o$ | 目前见过的 $\sum e^{s-m}v$（未归一化输出） |

来了一个新块，块内最大分数是 $m'$，则：

$$
\alpha=e^{m-m'},\qquad
\ell\leftarrow \ell\cdot\alpha+\sum_{\text{块内}}e^{s-m'},\qquad
o\leftarrow o\cdot\alpha+\sum_{\text{块内}}e^{s-m'}v
$$

**为什么这样是对的：** 旧统计量是以旧最大值 $m$ 为基准的，现在最大值变成了 $m'$，所以旧部分整体乘 $\alpha=e^{m-m'}$ 就换算到新基准了。扫完所有块后，$o/\ell$ 就是正确答案。

## 第 3 步：小例子手算

设 $T=4$，块大小 $2\times2$，忽略 $\sqrt d$。数据：

```text
q1=[1,0]  q2=[0,1]  q3=[1,1]  q4=[1,-1]
k1=[1,0]  k2=[0,1]  k3=[1,1]  k4=[1,-1]
v1=[1,2]  v2=[3,4]  v3=[5,6]  v4=[7,8]
```

scores（causal 下可见部分）：

```text
        k1    k2    k3    k4
q1      1     -     -     -
q2      0     1     -     -
q3      1     1     2     -
q4      1    -1     0     2
```

**Program 0 负责 q1、q2（第 0 个 query 块）：**

循环只跑一次（`start_n=0`，key 块是 k1、k2）：

```text
s 块 = [[1, -inf],        ← q1 只能看 k1
        [0,  1  ]]        ← q2 能看 k1、k2

m_new = [1, 1]            ← 每行最大值
p = exp(s - m_new) = [[1, 0], [0.368, 1]]
alpha = exp(-inf - 1) = 0   ← 初始 m_i = -inf，旧统计量为 0

l = [1, 1.368]
acc = p @ [[1,2],[3,4]] = [[1, 2], [3.368, 4.736]]
```

输出：`acc / l`：

```text
q1: [1, 2] / 1      = [1, 2]        ✓（只有 k1，就是 v1）
q2: [3.368, 4.736] / 1.368 = [2.462, 3.462]   ✓
```

**Program 1 负责 q3、q4（第 1 个 query 块）：**

循环跑两次。

第一次（`start_n=0`，k1、k2）：

```text
s 块 = [[1,  1  ],
        [1, -1  ]]
m_new = [1, 1]
p = [[1, 1], [1, 0.135]]
l = [2, 1.135]
acc = [[4, 6], [1.405, 2.54]]
m_i = [1, 1]
```

第二次（`start_n=2`，k3、k4）：

```text
s 块 = [[2, -inf],        ← q3 只能看 k3
        [0,  2  ]]
m_new = [2, 2]
alpha = exp(1 - 2) = 0.368   ← 旧统计量换算到新基准
p = [[1, 0], [0.135, 1]]
l = [2*0.368 + 1, 1.135*0.368 + 1.135] = [1.736, 1.553]
acc = [4,6]*0.368 + [[5,6],[7,8]] 的加权 = [6.472, 8.208] 和 [8.192, 9.745]
```

输出：

```text
q3: [6.472, 8.208] / 1.736 = [3.728, 4.728]   ✓
q4: [8.192, 9.745] / 1.553 = [5.275, 6.275]   ✓
```

注意第二次循环里 `alpha = exp(1-2)`：**第一次循环攒下的 `acc` 和 `l` 是以最大值 1 为基准的，现在最大值变成 2，所以整体乘 `exp(1-2)` 换算过去。** 这就是 online softmax 的全部秘密。

## 第 4 步：逐行对照 Triton 代码

```python
pid_m = tl.program_id(0)          # 负责第几个 query 块（上面例子里的 Program 0/1）
base = tl.program_id(1) * stride_bh   # 负责哪个 (batch, head)
offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # 本块的行号
offs_n = tl.arange(0, BLOCK_N)                    # key 块内的列号
offs_d = tl.arange(0, D)                          # 特征维

q = tl.load(Q + base + offs_m[:, None] * stride_t + offs_d[None, :])
# 加载本块 query，例如 q1、q2

m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)   # 初始 m = -inf
l_i = tl.zeros([BLOCK_M], tl.float32)                 # 初始 l = 0
acc = tl.zeros([BLOCK_M, D], tl.float32)              # 初始 o = 0
```

这三行就是第 2 步里的三个运行统计量。

```python
for start_n in range(0, (pid_m + 1) * BLOCK_M, BLOCK_N):
```

**causal 的体现：** 第 `pid_m` 个 query 块最多只能看到第 `(pid_m+1)*BLOCK_M` 个 key。Program 0 只循环 1 次，Program 1 循环 2 次——和手算例子完全一致。

```python
    k = tl.load(K + base + kv_offs)
    v = tl.load(V + base + kv_offs)

    s = tl.dot(q, tl.trans(k)) * scale     # ① QKᵀ + /√d
    s = tl.where(offs_m[:, None] >= (start_n + offs_n)[None, :], s, float("-inf"))
                                           # ② causal mask
```

`tl.dot` 算的是**当前块**的 $2\times2$（或 $64\times64$）scores，不是整个 $T\times T$。`tl.where` 把被 mask 的位置设成 `-inf`，对应手算里的 `-`。

```python
    m_new = tl.maximum(m_i, tl.max(s, 1))  # ③ 新最大值
    p = tl.exp(s - m_new[:, None])         # ④ 块内 exp
    alpha = tl.exp(m_i - m_new)            # ⑤ 旧统计量换算系数
    l_i = l_i * alpha + tl.sum(p, 1)       # ⑥ 更新 l
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)   # ⑦ 更新 o
    m_i = m_new                            # ⑧ 更新 m
```

这六行就是第 2 步的 online softmax 更新公式，一行不多一行不少：

| 代码 | 公式 |
|---|---|
| ③ | $m'\leftarrow\max(m,\max_{\text{块}}s)$ |
| ④ | $e^{s-m'}$ |
| ⑤ | $\alpha=e^{m-m'}$ |
| ⑥ | $\ell\leftarrow\ell\alpha+\sum e^{s-m'}$ |
| ⑦ | $o\leftarrow o\alpha+\sum e^{s-m'}v$ |
| ⑧ | $m\leftarrow m'$ |

```python
tl.store(O + ..., (acc / l_i[:, None]).to(tl.float16))
```

循环结束后，`acc / l_i` 就是归一化输出，对应手算里的最后一步除法。

## 第 5 步：和 naive 实现的对应关系

| naive 的独立 kernel | Triton 中的位置 | 数据在哪 |
|---|---|---|
| GEMM $QK^\top$ | `tl.dot(q, tl.trans(k))` | 寄存器 |
| `/√d` | `* scale` | 寄存器 |
| `masked_fill` | `tl.where` | 寄存器 |
| softmax | ③④⑤⑥⑧ | 寄存器 |
| GEMM $PV$ | `tl.dot(p, v)` 累加进 `acc` | 寄存器 |

**唯一的区别：** naive 的 softmax 一次看到整行，Triton 的 softmax 分块看到行。前者需要把整行 scores 写进显存，后者让 scores 块在寄存器里算完就丢。数学结果完全一样——这正是你前面验证过的 `max error = 0.0010`（fp16 舍入误差）。

## 一句话总结

> FlashAttention = 把"整行 softmax"拆成"分块 online softmax"，让 $T\times T$ 的 scores 永远只存在于寄存器里，从不落显存。Triton 代码里的 `m_i/l_i/acc` 三个变量，就是"拆"的载体。