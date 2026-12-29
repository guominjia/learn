---
layout: post
title: "Positional Encoding to RoPE"
date: 2026-12-29
---

## 0. 替换点对照

| | 原版（正弦 PE） | RoPE |
|---|---|---|
| 位置注入位置 | `x = emb + pe` | attention 内部 |
| 作用对象 | hidden states | 只作用于 Q、K |
| 额外参数 | 无 | 无（只有 buffer） |
| 相对位置 | 靠模型学 | 数学上天然成立 |

## 1. 原来的做法（要删掉的部分）

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):          # [B, L, D]
        return x + self.pe[: x.size(1)]
```

## 2. RoPE 核心（三个函数）

```python
def build_cos_sin(head_dim: int, max_len: int, base: float = 10000.0,
                  device=None, dtype=torch.float32):
    """预计算 cos/sin 表，形状 [max_len, head_dim]，half-split 布局。"""
    assert head_dim % 2 == 0
    # theta_i = base^(-2i/head_dim), i = 0 .. head_dim/2-1
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device,
                                            dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)              # [L, Dh/2]
    emb = torch.cat([freqs, freqs], dim=-1)       # [L, Dh]  <- 前后两半同角度
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x):
    """[x0..x_{d/2-1}, x_{d/2}..x_{d-1}] -> [-x_{d/2}.., x0..]"""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def rope(x, cos, sin):
    """x: [B, H, L, Dh]; cos/sin: [B, 1, L, Dh] 或 [1, 1, L, Dh]"""
    return x * cos + rotate_half(x) * sin
```

`rotate_half` 把第 $i$ 维和第 $i+d/2$ 维配成一对，等价于在 $d/2$ 个二维平面里各转一个角度：

$$
x_i' = x_i\cos(m\theta_i) - x_{i+d/2}\sin(m\theta_i),\quad
x_{i+d/2}' = x_{i+d/2}\cos(m\theta_i) + x_i\sin(m\theta_i)
$$

## 3. 完整 Attention 模块（drop-in 替换）

```python
class RoPEAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_len: int = 4096,
                 base: float = 10000.0, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

        cos, sin = build_cos_sin(self.head_dim, max_len, base)
        self.register_buffer("cos", cos, persistent=False)   # [max_len, Dh]
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x, position_ids=None, attn_mask=None):
        B, L, _ = x.shape
        # 注意：这里不再有 x = x + pe
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        if position_ids is None:
            cos = self.cos[:L].view(1, 1, L, -1)
            sin = self.sin[:L].view(1, 1, L, -1)
        else:                                   # 增量解码 / packed 序列
            cos = self.cos[position_ids].unsqueeze(1)   # [B,1,L,Dh]
            sin = self.sin[position_ids].unsqueeze(1)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)

        q = rope(q, cos, sin)
        k = rope(k, cos, sin)                   # V 不旋转

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=attn_mask is None,
        )
        out = out.transpose(1, 2).reshape(B, L, -1)
        return self.o_proj(out)
```

## 4. 验证相对位置性质

```python
torch.manual_seed(0)
cos, sin = build_cos_sin(head_dim=8, max_len=64)
q = torch.randn(1, 1, 1, 8)
k = torch.randn(1, 1, 1, 8)

def score(m, n):
    qm = rope(q, cos[m:m+1].view(1, 1, 1, -1), sin[m:m+1].view(1, 1, 1, -1))
    kn = rope(k, cos[n:n+1].view(1, 1, 1, -1), sin[n:n+1].view(1, 1, 1, -1))
    return (qm * kn).sum().item()

print(score(3, 5), score(10, 12), score(100, 102))   # 三者相等
```

因为 $(R_m q)^T(R_n k) = q^T R_{n-m} k$，分数只依赖 $n-m$。

## 5. 几个容易踩的坑

- **布局必须和 checkpoint 一致**。上面是 Llama/HF 的 half-split（`rotate_half` 前后分半）。GPT-NeoX / GLM 用的是 interleaved（`x[..., 0::2]` 与 `x[..., 1::2]` 配对），两者只差一个维度置换，但混用会直接训崩。
- **`head_dim` 必须是偶数**，且 `cos/sin` 的最后一维要等于 `head_dim`。
- **dtype**：`cos/sin` 用 fp32 算，再 `.to(q.dtype)`；直接 bf16 算 `base ** (...)` 精度不够。
- **KV cache**：只对新 token 的 q/k 用它的**绝对位置**旋转，历史 k 已经旋转过，不要重复旋转。
- **长上下文外推**：改 `inv_freq` 即可，例如线性缩放 `inv_freq / scale`、NTK-aware 或 YaRN，接口不用动。
- **不要同时保留 PE**：RoPE 和 `x + pe` 叠加会破坏相对位置性质。

需要的话我可以把这份代码整理成 `ai/dl/rope.py`，或者写成一篇带公式推导的博客（现有 `2026-07-03-transformer-rope-attention.md` 只讲了 HF 三个模型的实现对比，没有可运行的独立实现）。