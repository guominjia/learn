---
layout: post
title: "Attention Compile"
date: 2026-12-26
---

两者都使用 Python 语法，但**执行方式完全不同**。

## PyTorch eager：Python 只负责在 CPU 上逐行发出调用

```python
s = q @ k.transpose(-2, -1)    # CPU 上的 Python 解释器执行这一行
s = s / D ** 0.5               # 再执行下一行
```

执行流程是：

```text
Python 解释器（CPU）
  └─ torch.matmul(...) → C++ ATen → 启动 libtorch 中预先编译好的 GEMM kernel
  └─ torch.div(...)    → C++ ATen → 启动预先编译好的除法 kernel
```

这些 Python 代码本身**从来不会在 GPU 上运行**。每个算子都对应一个由 PyTorch 开发者事先写好并编译进 `libtorch_cuda.so` 的独立 kernel。Python 只是按顺序调用它们，所以：

- 一个算子对应一个 kernel；
- kernel 之间只能通过显存中的完整 Tensor 传递数据。

可以把它类比成 shell 脚本：

```bash
matmul q k > tmp1     # 每个命令都是一个独立程序
div tmp1   > tmp2     # 中间结果只能通过文件传递，文件相当于 DRAM
softmax tmp2 > tmp3
```

## Triton：整个函数被编译成一个 GPU 程序

```python
@triton.jit
def attn_fwd(...):
    ...
```

`@triton.jit` 修饰的函数体**不会被 Python 解释器执行**。Triton 会读取这个函数的源码，把它当作一种使用 Python 语法的 GPU 语言，然后整体编译：

```text
Python 源码 → AST → Triton IR → TritonGPU IR → LLVM IR → PTX → cubin（1 个 kernel）
```

运行时，GPU 上的每个 program（thread block）都会从头到尾执行这一段编译后的代码：

- `q`、`s` 和 `p` 是 kernel 内部的局部变量，大小只有一个块；
- `for` 会编译成 GPU 上的循环；
- `*`、`tl.exp` 会编译成普通 GPU 指令；
- `tl.dot` 会编译成 Tensor Core 指令。

类比来说，这相当于用 C 写了一个完整程序。所有中间变量都在内存中，不需要写入临时文件。

它其实更接近 CUDA C 中的 `__global__` 函数，只是用 Python 语法来写。

## 两者对比

| | PyTorch eager | `@triton.jit` |
|---|---|---|
| 谁执行这段 Python 代码 | CPU 上的 Python 解释器 | 不执行，而是先编译成 GPU 机器码 |
| kernel 来源 | libtorch 中预先编译好的大量独立 kernel | 根据这个函数现场编译出的一个 kernel |
| kernel 边界由谁决定 | 每个算子调用都是一个边界 | 整个函数就是一个 kernel |
| 变量代表什么 | 显存中的完整 Tensor | 寄存器中的一个小数据块 |
| 能否使用任意 Python 功能 | 可以，例如 `print`、`if` 和 numpy | 不能，只支持 `tl.*` 和受限的控制流 |

最后一项也可以证明 Triton 函数体不是由 Python 解释器执行的：如果在 `@triton.jit` 函数中调用 `numpy`，或者用 `print` 打印一个 Tensor，都会报编译错误，因为 GPU 无法执行这些 Python 功能。

## `torch.compile` 介于两者之间

`torch.compile` 会先用 TorchDynamo 捕获多行 PyTorch 代码，形成一个计算图。接着，Inductor 根据完整计算图**自动生成 Triton kernel**，所以能把多行代码融合成更少的 kernel。

因此，kernel 的数量不取决于代码是不是用 Python 写的，而取决于**谁来决定 kernel 的边界**：

- eager 模式只能逐个算子执行；
- 编译器可以看到整段代码，再统一决定如何拆分或融合 kernel。

## Triton 通常会随 PyTorch 一起安装

在 Linux x86_64 上安装 CUDA 版 PyTorch wheel 时，`pip` 或 `uv` 会把对应版本的 `triton` 作为依赖一起安装。

```bash
uv pip show triton
python -c "import triton; print(triton.__version__, triton.__file__)"
```

## LLVM 和 `ptxas` 都在 Triton 包内

Triton 编译 kernel 时需要用到下面这些组件：

| 环节 | 所用组件 | 来源 |
|---|---|---|
| Python → Triton IR → LLVM IR | MLIR 和 LLVM | **静态链接在 `libtriton.so` 中**，不依赖系统里的 LLVM |
| LLVM IR → PTX | LLVM 的 NVPTX 后端 | 同上 |
| PTX → cubin | NVIDIA `ptxas` | **随 Triton wheel 提供**，通常位于 `triton/backends/nvidia/bin/` |
| 加载并运行 kernel | NVIDIA 驱动中的 `libcuda.so` | 系统中已安装的 NVIDIA 驱动 |

可以这样查看 Triton 自带的 `ptxas`：

```bash
ls "$(python -c 'import triton, os; print(os.path.dirname(triton.__file__))')/backends/nvidia/bin"
```

## 仍然需要的系统组件

**1. NVIDIA 驱动。** 前面已经能在 GPU 上运行 PyTorch，说明驱动没有问题。

**2. C 编译器，例如 `gcc`。** Triton 第一次运行时，会用系统中的 C 编译器生成一个很小的 launcher 扩展模块。如果系统没有 C 编译器，会报类似 `Failed to find C compiler` 的错误。可以用下面的命令检查：

```bash
which gcc cc
```

如果提示缺少 `Python.h`，还需要安装对应 Python 版本的开发头文件。uv 管理的 Python 一般已经包含这些头文件。

编译后的 kernel 会缓存到 `~/.triton/cache`，之后第二次运行时会直接使用缓存。

## Windows 的情况不同

Windows 版 PyTorch wheel 通常不自带 Triton。如果要在 Windows 上使用 Triton，需要单独安装社区维护的 `triton-windows`。

## 为什么误差正好在 0.001 左右

fp16 只有 10 位尾数。在 $[1,2)$ 范围内，相邻两个可表示数之间的间隔，也就是 1 ulp，是：

$$
2^{-10}\approx 0.000977
$$

attention 的输出是对 $v\sim\mathcal N(0,1)$ 的加权平均，所以很多输出值都落在 $[1,2)$ 这个范围内。最大误差约为 0.001，说明 Triton 版本和 SDPA 的结果最多只相差约 1 个 ulp。

产生这点差异的原因包括：

- 两个实现按不同的块大小和顺序累加结果；
- 两个实现计算 `exp` 的具体指令可能不同；
- `p` 转成 fp16 再参与 `tl.dot` 时，会产生舍入误差。

FlashAttention 也会把 `p` 转成 fp16 再参与矩阵乘，所以这类差异在两种实现中都会出现。

## 更严格的检查：都和 fp32 结果比较

只和 SDPA 比较，只能说明两个实现的结果很接近。更好的做法是，用 fp32 计算一个参考结果，再看两个 fp16 实现分别和它差多少：

```python
q1, k1, v1 = q[:1], k[:1], v[:1]
ref32 = F.scaled_dot_product_attention(q1.float(), k1.float(), v1.float(), is_causal=True)
out = flash_attn(q1, k1, v1)
sdpa = F.scaled_dot_product_attention(q1, k1, v1, is_causal=True)
print("triton vs fp32:", (out.float() - ref32).abs().max().item())
print("sdpa   vs fp32:", (sdpa.float() - ref32).abs().max().item())
```

这里只取 `B=1`，是为了避免 fp32 的 math backend 生成很大的 $T^2$ 张量而占用过多显存。如果两个误差处于同一数量级，就说明 Triton 版本的精度和 PyTorch 官方实现相当。

## 测速度

```python
import triton.testing

flops = 4 * B * H * T * T * D / 2   # 两次 GEMM，causal 只算一半
for name, fn in [("triton", lambda: flash_attn(q, k, v)),
                 ("sdpa", lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))]:
    ms = triton.testing.do_bench(fn)
    print(f"{name:6s} {ms:6.2f} ms  {flops / ms / 1e9:6.1f} TFLOPS")
```

这里的 FLOPs 公式，就是前面计算 Flash 前向 kernel 时使用的 $5.5\times10^{11}$ FLOP。

前面 ncu 测得 PyTorch Flash 前向 kernel 带 dropout 时为 6.42 ms，约 86 TFLOPS。这个简化版 Triton kernel 还没有做以下优化：

- autotune 块大小；
- 把完全不需要 mask 的块和对角线块分开处理；
- 使用 `exp2`。

所以它可能会慢一些。如果能达到 PyTorch Flash 速度的 60%–100%，就说明 kernel 融合本身已经发挥了主要作用。