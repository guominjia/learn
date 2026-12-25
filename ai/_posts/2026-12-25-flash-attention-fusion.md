---
layout: post
title: "Flash Attention Fusion"
date: 2026-12-25
---

融合的关键是：**把整条计算链写在同一个 kernel 中，让 `s` 只存在于寄存器里。** 下面按实用程度给出三种方法。

## 方法 1：直接使用现成的融合实现（推荐）

```python
out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.1)
```

这就是你前面测得只需要 24 ms 的 Flash kernel。

## 方法 2：使用 `torch.compile`，让编译器自动融合

```python
naive_compiled = torch.compile(naive)
```

Inductor 会把连续的逐元素操作合并成更少的 kernel。部分版本还会把标准的 attention 写法识别出来，并替换成 SDPA。实际是否完全融合取决于 PyTorch 版本，可以用前面的 profiler 看看 kernel 列表是否变短。

## 方法 3：用 Triton 手写，以便理解原理

下面是一个简化版的 FlashAttention 前向 kernel，只处理 causal attention，不包含 dropout 和反向传播：

```python
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def attn_fwd(Q, K, V, O, stride_bh, stride_t, scale,
             D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)                      # 第几个 query 块
    base = tl.program_id(1) * stride_bh           # 第几个 (batch, head)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)

    q = tl.load(Q + base + offs_m[:, None] * stride_t + offs_d[None, :])

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    # causal：只遍历对角线及其左侧的 key 块
    for start_n in range(0, (pid_m + 1) * BLOCK_M, BLOCK_N):
        kv_offs = (start_n + offs_n)[:, None] * stride_t + offs_d[None, :]
        k = tl.load(K + base + kv_offs)
        v = tl.load(V + base + kv_offs)

        s = tl.dot(q, tl.trans(k)) * scale                                  # QKᵀ、/√d
        s = tl.where(offs_m[:, None] >= (start_n + offs_n)[None, :], s,
                     float("-inf"))                                         # mask

        m_new = tl.maximum(m_i, tl.max(s, 1))                               # online softmax
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)            # @V
        m_i = m_new

    tl.store(O + base + offs_m[:, None] * stride_t + offs_d[None, :],
             (acc / l_i[:, None]).to(tl.float16))


def flash_attn(q, k, v, block=64):
    B, H, T, D = q.shape
    assert T % block == 0
    q, k, v = (x.reshape(B * H, T, D).contiguous() for x in (q, k, v))
    o = torch.empty_like(q)
    attn_fwd[(T // block, B * H)](
        q, k, v, o, q.stride(0), q.stride(1), D ** -0.5,
        D=D, BLOCK_M=block, BLOCK_N=block, num_warps=4, num_stages=2,
    )
    return o.view(B, H, T, D)


B, H, T, D = 4, 32, 4096, 128
q, k, v = (torch.randn(B, H, T, D, device="cuda", dtype=torch.float16) for _ in range(3))
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print((flash_attn(q, k, v) - ref).abs().max())
```

### 原来的 naive kernel 都融合到了哪里

| naive 中的独立 kernel | 在融合 kernel 中的位置 | `s` 所在位置 |
|---|---|---|
| GEMM $QK^\top$ | `tl.dot(q, tl.trans(k))` | 寄存器 |
| `/√d` | `* scale` | 寄存器 |
| `masked_fill` | `tl.where(...)` | 寄存器 |
| softmax | `m_i`、`l_i`、`alpha` 组成的 online softmax | 寄存器 |
| GEMM $PV$ | `tl.dot(p, v)` 累加到 `acc` | 寄存器 |

整个 kernel 只访问 4 次 DRAM：

- 读取 Q 块；
- 读取 K 块；
- 读取 V 块；
- 写出 O 块。

grid 中的每个 program 负责一个 $64\times128$ 的 Q 块。它循环读取 K/V 块；每次循环中，大小为 $64\times64$ 的 `s` 只存在于寄存器中，用完后就丢弃。

### 这个简化版还缺少什么

- **dropout：** 可以在 kernel 内用 `tl.rand(seed, offsets)` 生成随机数，不保存 mask；反向传播时使用相同的 seed 重新生成。
- **反向传播：** 需要保存每行的 $\text{LSE}=m_i+\log l_i$。反向传播时，再按块重新计算 $P=\exp(S-\text{LSE})$。
- **任意长度 $T$：** 当前代码要求 $T$ 能被块大小整除。处理任意长度时，`tl.load` 和 `tl.store` 需要加上 `mask=` 边界判断。

## 1. 不用 `torch.compile` 时，PyTorch 不会自动融合

PyTorch 默认使用 **eager 模式**：Python 每执行一行代码，就立即启动对应的 GPU kernel，并返回一个完整的 Tensor。

```python
s = q @ k.transpose(-2, -1)   # kernel 1：结果 s[4,32,4096,4096] 写入显存
s = s / D ** 0.5              # kernel 2：读取 s，计算后写回显存
```

执行第一行时，PyTorch 不知道下一行要做什么。下一行也许是除法，也可能是 `print(s)` 或者 `torch.save(s)`。因此，`s` 必须先被完整写入显存，才能作为一个真实存在的 Tensor 供后续代码使用。

eager 模式下也有融合，但前提是**直接调用一个已经写成融合 kernel 的算子**，例如：

- `F.scaled_dot_product_attention`
- `F.layer_norm`
- `torch.optim.AdamW(fused=True)`
- `torch.baddbmm(..., alpha=)`

这些融合都是开发者事先写好的，不是 PyTorch 根据你的代码自动生成的。

`torch.compile` 会先把整段代码捕获成计算图，因此能看到 `matmul → div → masked_fill → softmax` 这条完整链路，然后再决定如何融合。即便如此，普通编译器通常也不会自己推导出 online softmax 这种数学改写。要把这条链融合成 FlashAttention，通常还需要模式匹配把它替换成 SDPA。

## 2. 写法看起来一样，但含义完全不同

| | PyTorch eager：`s = q @ k.T * scale` | Triton：`s = tl.dot(q, tl.trans(k)) * scale` |
|---|---|---|
| `q`、`k` 是什么 | 显存中的完整 Tensor | 当前 program 已经 `tl.load` 进来的**小块数据**，例如 $64\times128$ |
| `s` 是什么 | 完整的 $[4,32,4096,4096]$ Tensor，大小 4 GiB | 当前块的 $64\times64$ 数据，大小 8 KB |
| `@` 和 `*` 会做什么 | 各自启动一个 kernel | 只在 kernel 内部生成计算指令，不启动新的 kernel |
| 什么时候访问显存 | 每个算子都要读写一次 | **只有显式调用 `tl.load` 和 `tl.store` 时才访问** |

Triton 中整个 `@triton.jit` 函数会被编译成**一个 kernel**。函数里的 `q`、`k`、`s`、`p` 和 `acc` 相当于这个 kernel 内部的局部变量，就像 C 函数中的局部变量一样，由编译器分配到寄存器或 shared memory 中。

PyTorch 中的每一行代码，则更像是调用一个独立函数，并把结果写回全局显存。

## 3. 更正：`s` 主要在寄存器中，而不是 shared memory

在 Ampere GPU 上，Triton 通常这样处理：

- `tl.dot` 的输入 `q`、`k` 和 `v` 块，会经过 shared memory 中转，再交给 Tensor Core 指令 `mma.sync`；
- `tl.dot` 的结果 `s`，以及后面的 `p`、`m_i`、`l_i` 和 `acc`，直接存放在**寄存器**中。

如果 `p` 要作为下一次 `tl.dot` 的输入，编译器可能会进行寄存器布局转换，必要时也会经过 shared memory。

前面我说“`s` 只存在于寄存器或 shared memory”，这个说法没有错；更准确地说，`s` 主要位于寄存器中。

## 4. 如何验证

可以检查 Triton 编译后的代码：

```python
kernel = attn_fwd(T // 64, B * H)   # 参数与前面相同
ptx = kernel.asm["ptx"]
print("global loads :", ptx.count("ld.global"))
print("global stores:", ptx.count("st.global"))
print("mma          :", ptx.count("mma.sync"))
print("regs/thread  :", kernel.n_regs, " shared bytes:", kernel.metadata.shared)
```

预期结果：

- `st.global` 只出现在最后写出 `O` 的位置；
- `s` 和 `p` 不会产生任何全局显存写入；
- `mma.sync` 对应两次 `tl.dot` 使用的 Tensor Core 指令。

不同 Triton 版本中，返回对象的属性名可能略有差异。如果 `n_regs` 或 `metadata.shared` 不存在，可以先用 `dir(kernel)` 查看可用属性。