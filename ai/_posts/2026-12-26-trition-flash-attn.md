---
layout: post
title: "Trition Flash Attention"
date: 2026-12-26
---

## 差距可能来自哪里

| 问题 | 当前写法 | 优化方法 |
|---|---|---|
| 每个块都执行 mask | 每个 $64\times64$ 块都要执行 `tl.where` | 只有对角线上的块需要 mask，左下方的块完全不需要 |
| 缩放和 `exp` 的开销 | 先算 `* scale`，再算 `tl.exp`；而 `exp` 内部还会再乘一次 $\log_2 e$ | 把 $1/\sqrt d$ 和 $\log_2 e$ 合并成一个系数，然后使用 `tl.exp2` |
| 块大小和配置固定 | `BLOCK_M=BLOCK_N=64`、`num_warps=4`、`num_stages=2` | 用 autotune 搜索配置；更大的 `BLOCK_M` 可以减少 K/V 重复读取 |
| causal 负载不均衡 | 越靠后的 Q 块，工作量越大 | 先启动工作量最大的块，减少最后少数 program 拖尾的时间 |

## 改进版本

```python
import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _attn_inner(acc, l_i, m_i, q, K, V, base, stride_t, offs_m, offs_n, offs_d,
                lo, hi, qk_scale, BLOCK_N: tl.constexpr, CAUSAL_MASK: tl.constexpr):
    for start_n in range(lo, hi, BLOCK_N):
        kv = (start_n + offs_n)[:, None] * stride_t + offs_d[None, :]
        k = tl.load(K + base + kv)
        v = tl.load(V + base + kv)
        s = tl.dot(q, tl.trans(k)) * qk_scale          # 已换算到 log2 域
        if CAUSAL_MASK:
            s = tl.where(offs_m[:, None] >= (start_n + offs_n)[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m_i = m_new
    return acc, l_i, m_i


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=w, num_stages=s)
        for bm in (64, 128) for bn in (32, 64) for w in (4, 8) for s in (2, 3)
    ],
    key=["T", "D"],
)
@triton.jit
def attn_fwd_v2(Q, K, V, O, stride_bh, stride_t, T, qk_scale,
                D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.num_programs(0) - 1 - tl.program_id(0)    # 先启动工作量最大的 causal 块
    base = tl.program_id(1) * stride_bh
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)

    q = tl.load(Q + base + offs_m[:, None] * stride_t + offs_d[None, :])
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    diag = pid_m * BLOCK_M
    acc, l_i, m_i = _attn_inner(acc, l_i, m_i, q, K, V, base, stride_t, offs_m, offs_n, offs_d,
                                0, diag, qk_scale, BLOCK_N, False)
    acc, l_i, m_i = _attn_inner(acc, l_i, m_i, q, K, V, base, stride_t, offs_m, offs_n, offs_d,
                                diag, diag + BLOCK_M, qk_scale, BLOCK_N, True)

    tl.store(O + base + offs_m[:, None] * stride_t + offs_d[None, :],
             (acc / l_i[:, None]).to(tl.float16))


def flash_attn_v2(q, k, v):
    B, H, T, D = q.shape
    q, k, v = (x.reshape(B * H, T, D).contiguous() for x in (q, k, v))
    o = torch.empty_like(q)
    grid = lambda meta: (triton.cdiv(T, meta["BLOCK_M"]), B * H)
    attn_fwd_v2[grid](q, k, v, o, q.stride(0), q.stride(1), T, D ** -0.5 * LOG2E, D=D)
    return o.view(B, H, T, D)
```

### 关键改动

- **只对对角线块做 mask：** 循环被拆成两段。
  - `[0, diag)` 中的块完全位于对角线左下方，不需要 mask；
  - `[diag, diag+BLOCK_M)` 是对角线块，才需要 mask。

  `CAUSAL_MASK` 是 `constexpr`，所以编译器会生成两份循环代码，不会在每个循环迭代中额外判断是否需要 mask。

- **使用 `exp2`：** 因为

  $$
  e^{x}=2^{x\log_2 e}
  $$

  所以可以把 $\log_2 e$ 合并进 `qk_scale`。这样，对每个元素只需要乘一次系数，再执行 `exp2`。GPU 上的 `ex2.approx` 指令本身就是以 2 为底的指数运算。

- **autotune：** 第一次调用时会测试 16 种配置，然后缓存最快的那一种。超出 shared memory 限制的配置会被跳过，例如 `BLOCK_M=128` 配合 `num_stages=3`。

这个实现要求 `BLOCK_M` 能被 `BLOCK_N` 整除，并且 $T$ 能被 `BLOCK_M` 整除。上面的候选配置都满足第一个条件，$T=4096$ 也满足第二个条件。

## 测试方法

先调用一次 `flash_attn_v2(q, k, v)` 完成 autotune，再检查误差并测速：

```python
out = flash_attn_v2(q, k, v)
print((out - ref).abs().max())
print(attn_fwd_v2.best_config)
```

然后把 `flash_attn_v2` 加进之前的 `do_bench` 循环中，与原来的 Triton 版本和 SDPA 一起比较。

最好每次只打开一项优化：

1. 只拆分 mask 循环；
2. 加上 `exp2`；
3. 加上 autotune；
4. 加上反转 `pid_m`。

这样可以分别测出每项改动的收益。即使所有优化都生效，它也大概率仍然比 SDPA 慢，因为 PyTorch 使用的 FlashAttention-2 是用 CUTLASS 手工调优的。它会更细致地安排 warp 之间的分工、软件流水线和寄存器布局，这些在 Triton 中较难精确控制。