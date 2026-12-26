---
layout: post
title: "Triton VS Cuda"
date: 2026-12-26
---

## 1. PyTorch 为什么选择 Triton

这里的 PyTorch 主要指 `torch.compile` 背后的 **Inductor 编译器**。eager 模式调用的仍然是 libtorch 中预先编译好的 CUDA kernel，不会经过 Triton。

Inductor 的任务是：

> 把任意一段 PyTorch 计算图，**自动生成**为融合后的 GPU kernel。

如果让 Inductor 直接生成高性能 CUDA C++，就必须处理很多底层细节，例如：

- 线程索引；
- shared memory 分配；
- 合并访存；
- bank conflict；
- Tensor Core 的寄存器片段布局；
- 异步拷贝和软件流水线；
- 不同 GPU 架构之间的差异。

这对程序员来说已经很难，对自动代码生成器来说更难。Triton 把编程单位从“线程”提高到了“数据块”：

```text
Inductor 只需要生成：加载一个块 → 计算 → 存储一个块
Triton 编译器负责：  线程分工、shared memory、Tensor Core 指令、流水线、向量化
```

除此之外，Triton 还有几个现实优势：

| 原因 | 说明 |
|---|---|
| 生成的代码可读 | Inductor 输出的是 Python 形式的 Triton 代码，可以用 `TORCH_LOGS=output_code` 直接查看和调试 |
| 运行时不依赖 `nvcc` | Triton 自带 LLVM 和 `ptxas`，可以在运行时 JIT 编译，这正是前面讨论过的情况 |
| 支持多家硬件 | 同一种 Triton 代码可以面向 NVIDIA、AMD ROCm 和 Intel XPU 后端 |
| 自带 autotune | 适合编译器自动搜索块大小等配置 |
| 开源且使用 Python | 与 PyTorch 生态衔接自然 |

Inductor 并不是所有地方都使用 Triton：

- 大型 GEMM 仍然可能调用 cuBLAS 或 CUTLASS 模板；
- CPU 后端会生成 C++/OpenMP 代码；
- Triton 主要用于融合后的逐元素运算、归约运算，以及部分矩阵乘法模板。

## 2. Triton 和 CUDA 的编程模型

| | CUDA | Triton |
|---|---|---|
| 编程单位 | **单个线程**（SIMT） | **一个 program 处理一个数据块** |
| 线程分工、索引 | 手动编写 | 编译器自动完成 |
| shared memory 分配、swizzle、同步 | 手动编写 | 编译器自动完成 |
| Tensor Core | 手写 `mma.sync`/`ldmatrix`，或使用 CUTLASS/CuTe | 写 `tl.dot` |
| 异步拷贝、多级流水线 | 手写 `cp.async`、TMA 和双缓冲 | 设置 `num_stages` |
| 分块策略和算法设计 | 自己负责 | **仍然要自己负责**，例如 online softmax 和块大小选择 |
| warp 级精细控制 | 完全可控 | 很难控制 |
| 不规则算法，例如排序、哈希、图算法 | 适合 | 不太适合 |

### 同样写矩阵乘法的内层循环

Triton 的写法基本就是：

```python
for k in range(0, K, BK):
    acc += tl.dot(tl.load(a_ptrs), tl.load(b_ptrs))
    a_ptrs += BK
    b_ptrs += BK * stride_bk
```

CUDA 中最基础的分块矩阵乘法则要手动处理 shared memory 和同步：

```cuda
__shared__ half As[TILE][TILE], Bs[TILE][TILE];
for (int t = 0; t < N; t += TILE) {
    As[threadIdx.y][threadIdx.x] = A[row * N + t + threadIdx.x];
    Bs[threadIdx.y][threadIdx.x] = B[(t + threadIdx.y) * N + col];
    __syncthreads();
    for (int k = 0; k < TILE; ++k)
        acc += __half2float(As[threadIdx.y][k]) * __half2float(Bs[k][threadIdx.x]);
    __syncthreads();
}
```

而且这个 CUDA 版本距离硬件峰值还很远：它没有使用 Tensor Core，没有寄存器分块，没有处理 bank conflict，也没有双缓冲。要达到接近 cuBLAS 的性能，通常还要写几百行代码。

## 3. 两者的效率差异

### 开发效率

| | 代码规模 | 开发周期 |
|---|---|---|
| 你写的 Triton FlashAttention 前向 kernel | 约 50 行 | 以天计 |
| FlashAttention-2 的 CUDA/CUTLASS 实现 | 数千行模板代码 | 以月计，需要专家级经验 |

### 运行效率

| kernel 类型 | Triton 相比手写 CUDA |
|---|---|
| 逐元素运算、归约运算等受带宽限制的 kernel | 基本相当，因为性能主要取决于能否用满显存带宽 |
| GEMM、attention | 在 Ampere 上，充分调优后通常能达到 CUTLASS/FA2 性能的较高比例；你的最简版 kernel 目前约为 SDPA 的 59% |
| Hopper/Blackwell 上的新特性，例如 TMA、wgmma、warp specialization 和 FP8 | Triton 在持续支持，但最前沿的 kernel 往往仍然先由 CUDA、CUTLASS 或 CuTe 手写实现，例如 FlashAttention-3 |

简单来说：

- **Triton** 用较少的代码，就能获得相当高比例的硬件性能，适合快速实现大部分 kernel；
- **CUDA** 能控制更多底层细节，适合追求最后一部分性能，但开发难度也高得多。

## 4. 实际选择

| 场景 | 选择 |
|---|---|
| 融合算子、研究新的 attention 或线性注意力 kernel | Triton。例如 FLA 中的 DeltaNet 和 Gated DeltaNet 主要用 Triton 实现 |
| 已有成熟库可用 | 直接调用 cuBLAS、cuDNN 或 FlashAttention |
| 线上核心算子需要极致性能，或者需要使用新架构特性 | CUDA、CUTLASS 或 CuTe |
| 不规则并行算法 | CUDA |

近年来还出现了一些介于两者之间的工具，例如 CuTe DSL、TileLang 和 ThunderKittens。它们的目标是保留块级编程的便利，同时开放更多底层控制。

## 什么是预先装好的，什么是运行时生成的

| | 内容 | 来源 |
|---|---|---|
| 预先安装 | Triton 编译器本身，即 `libtriton.so` 中的 MLIR 和 LLVM | `pip` 安装的 Triton wheel |
| | `ptxas`、`libdevice` 数学库，以及各硬件后端插件 | 同上 |
| | 用于启动 kernel 的 C 代码 | 首次使用时由 `gcc` 编译 |
| **运行时生成** | **你写的 kernel 对应的 GPU 机器码** | 第一次调用 `kernel[grid](...)` 时现场编译 |

## 第一次调用时发生了什么

```text
attn_fwd[grid](q, k, v, ...)
  │
  ├─ 1. 根据参数生成“特化签名”
  │      包括 dtype、constexpr 值、整数是否能被 16 整除、指针是否 16 字节对齐、
  │      num_warps、num_stages 和 GPU 架构
  │
  ├─ 2. 用签名和源码计算 hash，并检查 ~/.triton/cache
  │      ├─ 命中：直接读取 cubin
  │      └─ 未命中：开始编译
  │
  ├─ 3. 编译
  │      Python AST → TTIR → TTGIR → LLVM IR ─┬→ PTX → ptxas → cubin       （NVIDIA）
  │                                            ├→ AMDGCN → hsaco            （AMD）
  │                                            └→ SPIR-V → 驱动再编译成本机 ISA（Intel XPU）
  │
  └─ 4. 通过驱动 API 加载并启动 kernel
         NVIDIA 使用 cuModuleLoadData 和 cuLaunchKernel
         Intel 使用 Level Zero 的 zeModuleCreate
```

所以，Triton 不会生成 CUDA C 再交给 `nvcc`。它和 CUDA C 在 **PTX** 这一层汇合：

```text
CUDA C → nvcc       → PTX → ptxas → SASS
Triton → MLIR/LLVM  → PTX → ptxas → SASS
```

对于 Intel GPU，Triton 通常生成 SPIR-V，再由 Level Zero 驱动中的 IGC 编译为 Xe ISA。

## 怎么观察这个过程

- **首次调用较慢。** 第一次调用通常需要几百毫秒到几秒；之后调用只需要几毫秒。你前面使用 autotune 时，第一次调用较慢，就是因为要逐个编译 16 种配置。
- **查看缓存。** 每个 kernel 的缓存目录中会保存各个编译阶段的产物：

```bash
ls ~/.triton/cache/*/
# *.ttir  *.ttgir  *.llir  *.ptx  *.cubin  *.json
```

- **常用环境变量：**
  - `TRITON_CACHE_DIR`：指定缓存目录；
  - `TRITON_ALWAYS_COMPILE=1`：忽略缓存，强制重新编译；
  - `MLIR_ENABLE_DUMP=1`：打印每个 MLIR 编译 pass 的结果。

如果输入特征改变，Triton 可能会重新编译。例如，`T` 从 4096 变成 4095 后，它不再能被 16 整除，特化签名也随之改变，所以会生成另一份 kernel。

## 如果不希望在生产环境中实时编译

| 方案 | 说明 |
|---|---|
| 预热缓存 | 部署前先运行一遍，然后把 `~/.triton/cache` 一起打包 |
| Triton AOT | 使用 `triton/tools/compile.py` 把 kernel 预先编译成 cubin，并生成 C 启动代码 |
| AOTInductor | 用于 `torch.compile` 的场景；先导出模型，把生成的 kernel 和 cubin 一起打包为 `.so`，运行时不需要 Python 或 Triton JIT |

## `nvcc` 实际包含多个编译阶段

`nvcc` 不是一个单独的编译器，而是一个编译驱动程序。它会调用多个工具：

```text
CUDA C++ 源码
  ├─ 主机代码 ─────────────→ gcc/cl.exe
  └─ 设备代码 → cicc（NVIDIA 的 NVVM，基于 LLVM） → PTX → ptxas → SASS → fatbinary
```

Triton 替换的只是“源码 → PTX”这一段：

| 阶段 | CUDA C++ | Triton |
|---|---|---|
| 前端 | NVIDIA 的 C++ 前端 | Python AST 解析 |
| 优化和生成 PTX | `cicc`（NVIDIA 闭源的 NVVM） | MLIR + 开源 LLVM 的 NVPTX 后端 |
| PTX → SASS | **`ptxas`** | **`ptxas`**，与 CUDA 相同，随 Triton wheel 提供 |
| 主机代码 | `gcc` | Python，加上一段很小的 C 启动代码 |
| 编译时机 | 构建时（AOT） | 运行时（JIT） |

## 为什么 `ptxas` 不能省

- SASS 是 NVIDIA GPU 的真实机器码，NVIDIA 没有公开它的完整指令编码；
- 也没有官方提供的 SASS 汇编器；
- 第三方编译器最低只能生成 PTX，然后交给 NVIDIA 的 `ptxas` 或驱动内置的 PTX JIT 编译成 SASS。

Clang 编译 CUDA 也是这样的流程：使用 LLVM 的 NVPTX 后端生成 PTX，再调用 `ptxas`。

## 在 PyTorch 生态中，`nvcc` 仍然不可或缺

| 组件 | 编译方式 |
|---|---|
| libtorch 中的 eager kernel，例如 `masked_fill` 和 softmax | 构建 PyTorch 时用 `nvcc` 编译 |
| cuBLAS、cuDNN、NCCL | NVIDIA 预先编译好的库 |
| SDPA 中的 FlashAttention-2 kernel | 构建时用 `nvcc` 编译 CUTLASS 代码 |
| 你自己写的 CUDA 扩展 | 用 `nvcc`，或通过 `torch.utils.cpp_extension` 调用 `nvcc` |
| `torch.compile` 生成的 kernel，以及你自己的 `@triton.jit` kernel | **Triton 在运行时编译，不需要 `nvcc`** |

**总结：** Triton 用自己的“Python 语法 + MLIR/LLVM”流程，替代了 `nvcc` 中把 CUDA C++ 转成 PTX 的部分。它仍然要依赖 NVIDIA 的 `ptxas`，把 PTX 编译成真实的 GPU 机器码。整个 CUDA 生态仍然以 `nvcc` 和 NVIDIA 预编译库为基础，Triton 只是新增了一条编译路径。
