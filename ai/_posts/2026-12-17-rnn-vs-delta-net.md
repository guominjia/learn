---
layout: post
title: "RNN vs DeltaNet"
date: 2026-12-17
---

DeltaNet 可以并行训练，关键是它的**状态更新对 $S$ 是线性的**。经典 RNN 不是：

$$
\text{RNN:}\quad h_t=\tanh(Wh_{t-1}+Ux_t)
$$

$$
\text{DeltaNet:}\quad S_t=S_{t-1}(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top
$$

两点不同：

1. **门控只依赖输入。** $q_t,k_t,v_t,\alpha_t,\beta_t$ 都由 $x_t$ 投影得到，不依赖 $S_{t-1}$。所以它们可以对整个序列一次算完，就像 Transformer 的 QKV 投影。
2. **递推中没有非线性。** 每一步都是“矩阵乘一个变换，再加一项”。多步可以合并成一个闭式表达式，由矩阵乘完成，而 `tanh` 递推没有这种性质。

## 第 1 步：改写成“带伪 value 的线性注意力”

定义伪 value：

$$
u_t=\beta_t(v_t-S_{t-1}k_t)
$$

于是 $S_t=S_{t-1}+u_tk_t^\top$，展开后：

$$
S_t=S_0+\sum_{i\le t}u_ik_i^\top,\qquad
o_t=S_tq_t=S_0q_t+\sum_{i\le t}(k_i^\top q_t)\,u_i
$$

这就是**普通线性注意力**，只是 value 从 $v$ 换成了 $u$。

## 第 2 步：$u$ 是一个三角线性方程组

把 $S_{t-1}$ 代入 $u_t$ 的定义：

$$
u_t=\beta_t\Big(v_t-S_0k_t-\sum_{i<t}(k_t^\top k_i)\,u_i\Big)
$$

$u_t$ 只依赖更早的 $u_i$，所以按行堆叠后（$K\in\mathbb R^{C\times d_k}$、$V,U\in\mathbb R^{C\times d_v}$）可以写成：

$$
\underbrace{\big(I+\operatorname{tril}_{-1}(\operatorname{diag}(\beta)KK^\top)\big)}_{A:\ \text{单位下三角}}\,U
=\operatorname{diag}(\beta)\,(V-KS_0^\top)
$$

$A$ 只有 $C\times C$。一次三角求解就能得到所有 $u_t$，不需要逐 token 循环。论文把这个技巧叫作 **WY representation / UT transform**：一串广义 Householder 矩阵 $\prod_i(I-\beta_ik_ik_i^\top)$ 可以压缩成 $I-\sum_i w_ik_i^\top$ 的形式。

## 第 3 步：Chunkwise 并行

把长度为 $T$ 的序列切成大小为 $C$ 的块（例如 64）：

```text
块内（并行，全是 matmul）：
    A = I + strict_tril(diag(β) K Kᵀ)
    U = A⁻¹ diag(β)(V − K S₀ᵀ)          # 三角求解
    O = Q S₀ᵀ + tril(Q Kᵀ) U              # 块间 + 块内贡献
块间（串行，只有 T/C 步）：
    S_C = S₀ + Uᵀ K
```

| | RNN | DeltaNet 逐 token | DeltaNet chunkwise | Softmax Attention |
|---|---|---|---|---|
| 串行步数 | $T$ | $T$ | $T/C$ | 1 |
| 计算量 | $O(Td^2)$ | $O(Td^2)$ | $O(TCd+Td^2)$ | $O(T^2d)$ |
| 主要算子 | 小 matmul | 外积 | 大 matmul，适合 Tensor Core | 大 matmul |

训练时用 chunkwise；推理生成时退回逐 token 递推，每步 $O(d^2)$，状态大小固定。

## 加上 Gated DeltaNet 的 $\alpha$

令块内累积衰减 $\gamma_t=\prod_{j\le t}\alpha_j$，衰减矩阵 $\Gamma_{ti}=\gamma_t/\gamma_i$（只对 $i\le t$ 生效）。公式只需要把衰减乘进去：

$$
A=I+\operatorname{tril}_{-1}\big(\operatorname{diag}(\beta)(KK^\top\odot\Gamma)\big),\quad
U=A^{-1}\operatorname{diag}(\beta)\big(V-\operatorname{diag}(\gamma)KS_0^\top\big)
$$

$$
O=\operatorname{diag}(\gamma)QS_0^\top+\operatorname{tril}(QK^\top\odot\Gamma)\,U,\quad
S_C=\gamma_CS_0+\sum_i\tfrac{\gamma_C}{\gamma_i}u_ik_i^\top
$$

这里 $\alpha$ 同样进入了 delta 的预测项（$\gamma_t S_0 k_t$ 和 $\Gamma$），和上一次的修正一致。

## PyTorch 参考实现

布局与你的代码相同：`q,k: [B,H,T,Dk]`，`v: [B,H,T,Dv]`，`alpha,beta: [B,H,T]`，`S: [B,H,Dv,Dk]`。

```python
def chunk_gated_delta_rule(q, k, v, alpha, beta, chunk_size=64, state=None):
    B, H, T, Dk = k.shape
    C = chunk_size
    assert T % C == 0
    S = q.new_zeros(B, H, v.shape[-1], Dk) if state is None else state
    strict = torch.ones(C, C, dtype=torch.bool, device=q.device).tril(-1)
    incl = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    eye = torch.eye(C, dtype=q.dtype, device=q.device)

    outputs = []
    for s in range(0, T, C):
        qc, kc, vc = q[:, :, s:s+C], k[:, :, s:s+C], v[:, :, s:s+C]
        bc = beta[:, :, s:s+C]

        log_g = alpha[:, :, s:s+C].log().cumsum(-1)              # log γ_t
        g = log_g.exp()
        # Mask before exp so the upper triangle cannot overflow.
        decay = (log_g.unsqueeze(-1) - log_g.unsqueeze(-2)).masked_fill(~incl, float("-inf")).exp()

        A = eye + (bc.unsqueeze(-1) * (kc @ kc.transpose(-1, -2)) * decay).masked_fill(~strict, 0)
        rhs = bc.unsqueeze(-1) * (vc - g.unsqueeze(-1) * (kc @ S.transpose(-1, -2)))
        u = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)

        o = g.unsqueeze(-1) * (qc @ S.transpose(-1, -2)) + ((qc @ kc.transpose(-1, -2)) * decay) @ u
        outputs.append(o)

        S = g[..., -1, None, None] * S + (decay[..., -1, :].unsqueeze(-1) * u).transpose(-1, -2) @ kc

    return torch.cat(outputs, dim=2), S
```

建议用 `float64` 输入和你的逐 token 版本对比，`out` 与 `state` 的最大误差应在 `1e-10` 量级；`alpha=1` 时应退化为普通 DeltaNet。

和官方 FLA 实现相比，主要差异有：

- 官方直接参数化 $\log\alpha$，而不是先取 sigmoid 再求 `log`。
- 官方先求出 $T=A^{-1}$，再计算 $W=T\operatorname{diag}(\beta)K$ 和 $U=T\operatorname{diag}(\beta)V$，块间状态只需要组合这两个结果。
- 块内计算融合成 Triton kernel，并在 SRAM 中完成。

**为什么不用 Mamba 的 parallel scan？** Mamba 的状态转移是对角矩阵，结合两步只需要逐元素相乘。DeltaNet 的转移 $I-\beta kk^\top$ 是稠密的 $d_k\times d_k$ 矩阵，scan 每次结合要做 $O(d^3)$ 的矩阵乘，还得存中间矩阵，代价太高。所以 DeltaNet 改用“块内 WY 表示 + 块间短递推”。

参考：Yang et al., *Parallelizing Linear Transformers with the Delta Rule over Sequence Length* (NeurIPS 2024)；Yang et al., *Gated Delta Networks* (ICLR 2025)；FLA 仓库 `fla/ops/gated_delta_rule/chunk.py`。

```python
import torch
import torch.nn.functional as F

def recurrent_gdn(q, k, v, alpha, beta):
    B, H, T, Dk = k.shape
    S = q.new_zeros(B, H, v.shape[-1], Dk)
    out = []
    for t in range(T):
        S = alpha[:, :, t, None, None] * S
        u = beta[:, :, t, None] * (v[:, :, t] - torch.einsum("bhvk,bhk->bhv", S, k[:, :, t]))
        S = S + u.unsqueeze(-1) * k[:, :, t].unsqueeze(-2)
        out.append(torch.einsum("bhvk,bhk->bhv", S, q[:, :, t]))
    return torch.stack(out, dim=2), S

def chunk_gdn(q, k, v, alpha, beta, C=16):
    B, H, T, Dk = k.shape
    S = q.new_zeros(B, H, v.shape[-1], Dk)
    strict = torch.ones(C, C, dtype=torch.bool).tril(-1)
    incl = torch.ones(C, C, dtype=torch.bool).tril()
    eye = torch.eye(C, dtype=q.dtype)
    out = []
    for s in range(0, T, C):
        qc, kc, vc, bc = q[:, :, s:s+C], k[:, :, s:s+C], v[:, :, s:s+C], beta[:, :, s:s+C]
        log_g = alpha[:, :, s:s+C].log().cumsum(-1)
        g = log_g.exp()
        decay = (log_g.unsqueeze(-1) - log_g.unsqueeze(-2)).masked_fill(~incl, float("-inf")).exp()
        A = eye + (bc.unsqueeze(-1) * (kc @ kc.transpose(-1, -2)) * decay).masked_fill(~strict, 0)
        rhs = bc.unsqueeze(-1) * (vc - g.unsqueeze(-1) * (kc @ S.transpose(-1, -2)))
        u = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)
        o = g.unsqueeze(-1) * (qc @ S.transpose(-1, -2)) + ((qc @ kc.transpose(-1, -2)) * decay) @ u
        out.append(o)
        S = g[..., -1, None, None] * S + (decay[..., -1, :].unsqueeze(-1) * u).transpose(-1, -2) @ kc
    return torch.cat(out, dim=2), S

torch.manual_seed(0)
B, H, T, Dk, Dv = 2, 3, 64, 16, 8
q = F.normalize(torch.randn(B, H, T, Dk, dtype=torch.float64), dim=-1)
k = F.normalize(torch.randn(B, H, T, Dk, dtype=torch.float64), dim=-1)
v = torch.randn(B, H, T, Dv, dtype=torch.float64)
alpha = torch.rand(B, H, T, dtype=torch.float64) * 0.5 + 0.5
beta = torch.rand(B, H, T, dtype=torch.float64)
o1, S1 = recurrent_gdn(q, k, v, alpha, beta)
o2, S2 = chunk_gdn(q, k, v, alpha, beta)
print("gated  out diff", (o1 - o2).abs().max().item(), "state diff", (S1 - S2).abs().max().item())
one = torch.ones_like(alpha)
o1, S1 = recurrent_gdn(q, k, v, one, beta)
o2, S2 = chunk_gdn(q, k, v, one, beta)
print("deltanet out diff", (o1 - o2).abs().max().item(), "state diff", (S1 - S2).abs().max().item())
```