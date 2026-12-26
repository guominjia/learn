---
layout: post
title: "Triton VS Cuda"
date: 2026-12-26
---

`attn_fwd[(T // block, B * H)](...)` 里的 `(T // block, B * H)` 是 **grid**，它决定了有多少个独立的工作单元（program）可以并行跑。

## 用你的实际参数拆解

```python
attn_fwd[(T // block, B * H)](...)   # T=4096, block=64, B=4, H=32
```

```text
grid = (4096 // 64, 4 * 32) = (64, 128) = 8192 个 program
```

每个 program 负责**一个 (query 块, batch-head) 组合**：

- `pid_m`（0–63）：负责哪 64 行 query；
- `pid_bh`（0–127）：负责哪个 (batch, head)。

这 8192 个 program 之间**完全独立**，互不通信，所以可以同时执行。

## 三层并行结构

| 层次 | 数量 | 谁在并行 | 对应代码 |
|---|---|---|---|
| ① Program（线程块） | 8192 个 | 分布在 84 个 SM 上并行 | grid 的 `(64, 128)` |
| ② Warp（线程束） | 每个 program 4 个 warp = 128 线程 | 在同一个 SM 内协作 | `num_warps=4` |
| ③ 线程（SIMD 通道） | 每个 warp 32 个线程 | 同一指令处理不同数据 | 硬件自动 |

## ① Program 层：谁在并行

A6000 有 84 个 SM。8192 个 program 的调度方式是：

```text
SM 0: program 0, 1, 2, ...   ← 每个 SM 同时驻留多个 program（occupancy）
SM 1: program 4, 5, 6, ...
...
SM 83: program ...
```

- 每个 SM 同时驻留的 program 数量由寄存器/shared memory 占用决定，通常几个到十几个；
- 一个 program 的 `for start_n` 循环是**串行**的，但 8192 个 program 的循环是**并行**的；
- 某个 program 在等显存数据时，SM 会切换到其他 program 继续算——这就是前面说的"用并行掩盖延迟"。

## ② Warp 层：一个 program 内部怎么协作

`num_warps=4` 表示每个 program 有 4 个 warp（128 个线程），它们**合作处理同一个 64×128 的 query 块**：

```text
program 负责的 q 块 [64, 128]
        ↓ 分给 4 个 warp
warp 0: 处理其中 16 行
warp 1: 处理其中 16 行
warp 2: 处理其中 16 行
warp 3: 处理其中 16 行
```

`tl.dot(q, tl.trans(k))` 这个矩阵乘，就是由 4 个 warp 的 Tensor Core 指令（`mma.sync`）协作完成的——每个 warp 算输出矩阵的一部分，结果通过 shared memory 汇总。

## ③ 线程层：SIMD

每个 warp 的 32 个线程执行**同一条指令、处理不同数据**。例如 `s * scale` 这条指令，32 个线程同时算 32 个不同的元素。

## 串行部分在哪

每个 program 内部，`for start_n` 循环是串行的：

```python
for start_n in range(0, (pid_m + 1) * BLOCK_M, BLOCK_N):
    # 加载 k/v 块 → 算 s → online softmax → 累加 acc
```

但注意：**这个串行循环在 8192 个 program 里是同时进行的**。Program 0 在算它的第 3 个 key 块时，Program 5000 可能正在算它的第 1 个 key 块，互不干扰。

## 和 CPU 多线程的类比

| | CPU 多线程 | GPU program |
|---|---|---|
| 线程数 | 几十个 | 数千到数万个 |
| 线程间通信 | 共享内存/锁 | 同一 program 内用 shared memory，program 间不通信 |
| 调度 | 操作系统 | 硬件调度器 |
| 切换开销 | 高（保存上下文） | 极低（硬件自动切换 warp） |

## 验证方法

在 kernel 里加一行，把 program 编号写进输出，就能看到并行效果：

```python
tl.store(O + base + offs_m[:, None] * stride_t + offs_d[None, :],
         (acc / l_i[:, None]).to(tl.float16))
```

每个 program 只写自己负责的那 64 行，8192 个 program 各写各的，最后拼成完整的 `[B*H, T, D]` 输出。这就是"grid 并行"的直观体现——**每个 program 是输出矩阵的一个切片**。

**总结：** `(T // block, B * H)` 定义的是第一层并行（8192 个独立 program），`num_warps=4` 定义第二层（每个 program 内 128 线程协作），第三层是 warp 内的 SIMD。三层加起来，一次 kernel 调用实际有约 8192 × 128 = 100 万个线程在跑。

**同一个 program 内不会重复加载，但跨 program 确实会重复加载。** 这正是之前 ncu 测到 Flash 前向读 3.12 GB 的原因。

## 层面 1：单个 program 内——读一次，用 64 次

每个 program 的循环里，V 块只加载一次：

```python
v = tl.load(V + ...)          # 加载 [64, 128] 的 V 块
acc = acc * alpha + tl.dot(p, v)   # 只用这一次
```

但这一次 `tl.dot(p, v)` 里，**每个 v 元素被乘了 64 次**：

```text
p: [64, 64]  ×  v: [64, 128]  →  acc: [64, 128]
```

v 的每个元素（共 64×128 个）要和 p 的 64 个不同元素相乘。所以：

> 从显存读 1 个 v 元素 → 参与 64 次乘加 → 这就是"读一次用多次"。

这正是矩阵乘法高效的原因，也是它和逐元素运算的本质区别。

## 层面 2：跨 program——确实重复加载，你担心得对

不同 query 块的 program 需要**相同的 K/V 块**：

```text
program 0（query 行 0-63）  → 读 K/V 块 0
program 1（query 行 64-127）→ 读 K/V 块 0, 1
program 2（query 行 128-191）→ 读 K/V 块 0, 1, 2
...
program 63（query 行 4032-4095）→ 读 K/V 块 0~63
```

K/V 块 0 被 64 个 program 各读一遍，K/V 块 63 只被 1 个 program 读。**这就是重复加载。**

## 重复加载的量有多大

每个 K/V 块 = 64×128×2 B × 2 = 32 KB。总加载次数：

$$
\sum_{p=0}^{63}(p+1)\times B\cdot H=2080\times128=266{,}240\ \text{次}
$$

$$
266{,}240\times32\ \text{KB}\approx8.5\ \text{GB}
$$

**没有 L2 缓存时，Flash 前向要读 8.5 GB。** 你实测是 3.12 GB，说明 L2 吸收了约 63% 的重复读取——相邻时间运行的 program 共享了 L2 里的 K/V 块。

## 为什么不能避免

- program 之间**无法共享寄存器或 shared memory**（它们是独立的线程块，互不通信）；
- 跨 program 唯一的共享缓存就是 L2；
- 这是 FlashAttention 论文里 IO 复杂度 $\Theta(T^2d^2/M)$ 的来源——$T^2$ 就来自"每个 query 块都要重读 K/V"。

## 和 naive 实现的对比

| | 重复读什么 | 总量 |
|---|---|---|
| naive | 完整的 $T^2$ scores 张量，读写约 25 遍 | 约 110 GB |
| Flash | K/V 块被不同 program 重读 | 8.5 GB（L2 命中后 3.12 GB） |

这就是你测到 24 倍流量差距的来源。

## 顺带解释：为什么 autotune 喜欢大 BLOCK_M

`BLOCK_M=128` 时 query 块减半，K/V 重读总量：

$$
\sum_{p=0}^{31}(p+1)\times128\times32\ \text{KB}\approx2.2\ \text{GB}
$$

比 `BLOCK_M=64` 的 8.5 GB 少了约 4 倍。**BLOCK_M 越大，K/V 重读越少**，但 shared memory 占用和寄存器压力也越大，所以 autotune 要在两者之间找平衡。