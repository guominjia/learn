---
layout: post
title: "Nvidia Amd Intel GPU"
date: 2026-12-26
---

## 三家 GPU 的情况不同

| | 原生指令集文档 | 生成原生代码的编译器 | Triton 的编译路径 |
|---|---|---|---|
| **NVIDIA** | SASS **没有公开完整编码** | `ptxas` 闭源 | LLVM NVPTX → PTX → **必须调用 `ptxas`** |
| **AMD** | 公开 RDNA/CDNA ISA 参考手册 | LLVM 上游的 AMDGPU 后端，开源 | LLVM 直接生成 AMDGCN 机器码 → `hsaco`，**不依赖闭源汇编器** |
| **Intel** | 公开 PRM，其中包含 EU/Xe 指令编码 | IGC 开源；Mesa 的 brw 编译器也可以独立生成原生指令 | 生成 SPIR-V → 由 IGC 编译成原生指令 |

因此，“第三方编译器只能生成到 PTX 为止”是 NVIDIA 特有的限制。对 AMD 和 Intel 来说，编译器在技术上可以直接生成原生机器码：

- AMD 的 LLVM 后端就是这样做的；
- Mesa 编译 Intel GPU 的图形和计算 shader 时，也会直接生成原生指令。

## 既然 Intel 公开了 ISA，Triton 为什么还要先生成 SPIR-V

这是**工程上的取舍**，不是因为 Triton 拿不到 Intel 的指令编码：

- **复用成熟的后端优化。** 寄存器分配、指令调度和 GRF 模式选择等工作都很复杂，IGC 已经为每一代 Xe 架构调优过。如果 Triton 自己重新实现，成本会很高。
- **使用稳定的接口。** SPIR-V 是 Khronos 标准，Level Zero 和 OpenCL 都可以直接接收。这样，Xe-HPG、Xe-HPC 和 Xe2 等不同架构都可以共用同一个 Triton 前端。
- **整体结构和 NVIDIA 路径类似。** 两者都先生成一种虚拟 ISA，再交给厂商的后端编译器：

  ```text
  NVIDIA：PTX    → ptxas → SASS
  Intel： SPIR-V → IGC   → 原生指令
  ```

  区别在于，IGC 是开源的。必要时可以修改或调试 IGC；也可以在 Triton kernel 中嵌入 IGC 的 vISA 汇编。

`ptxas` 虽然叫“汇编器”，实际做的事情**更像编译器后端**：PTX 和 SASS 之间不是一条指令对应一条机器码。

## PTX 是虚拟 ISA，不是真实机器指令

| | PTX | SASS（真实机器码） |
|---|---|---|
| 寄存器 | 不限数量的虚拟寄存器，例如 `%r1` 到 `%r9999` | 每个线程最多 255 个物理寄存器，例如 `R0`–`R254` |
| 是否绑定 GPU 架构 | 不绑定，同一份 PTX 可以用于多代 GPU | 每一代架构都有不同的编码 |
| 指令调度 | 不包含 | 每条指令都带有控制位，例如停顿周期、yield，以及读写依赖屏障编号 |

因此，`ptxas` 需要完成：

- **寄存器分配：** 把虚拟寄存器映射到物理寄存器；放不下时溢出到 local memory。寄存器数量还会直接影响 occupancy。
- **指令选择：**
  - 一条 PTX 指令可能变成多条 SASS 指令，例如 `div.rn.f32` 会展开成倒数近似、牛顿迭代和慢路径分支；
  - 多条 PTX 指令也可能合并成一条 SASS 指令，例如 `mul` + `add` 合并为 `FFMA`。
- **指令调度：** 重新排列指令以隐藏访存延迟，并为每条指令计算控制位。
- **常规优化：** 例如死代码删除和常量传播。

一个示意例子：

```text
PTX:   div.rn.f32 %f3, %f1, %f2;

SASS（示意）:
       MUFU.RCP R4, R2           ; 近似倒数
       FFMA     R5, -R2, R4, 1   ; 牛顿迭代
       FFMA     R5, R4, R5, R4
       FFMA     R6, R0, R5, RZ
       FFMA     R7, -R2, R6, R0
       FFMA     R6, R5, R7, R6
       FCHK     P0, R0, R2       ; 检查是否需要走慢路径
  @P0  BRA      slow_path
```

## 与 x86 和 Intel GPU 对比

**x86 汇编器（GAS/NASM/MASM）** 基本上是一条助记符对应一种编码。它只需要处理少量选择，例如短跳转和长跳转、多个等价编码之间的取舍。复杂的翻译和调度工作由 **CPU 硬件**在运行时完成：

```text
x86 指令 → 硬件译码器拆成 μop → 寄存器重命名 → 乱序调度
```

GPU 为了节省芯片面积和功耗，通常没有乱序执行，也没有寄存器重命名。所以这部分工作被移到了**编译阶段**，由 `ptxas` 静态完成。

**Intel GPU** 的对应关系更清楚，因为 Intel 把两层工具分开了：

| 层次 | NVIDIA | Intel GPU |
|---|---|---|
| 虚拟 ISA | PTX | vISA |
| 虚拟 ISA → 原生 ISA：寄存器分配和调度 | `ptxas` | IGC 的 vISA finalizer |
| 原生汇编文本 ↔ 二进制，一一对应 | **没有公开工具**；`nvdisasm` 只能反汇编 | **IGA**（Intel Graphics Assembler），开源 |

所以，`ptxas` 对应的是 Intel 的 vISA finalizer，而不是 IGA。NVIDIA 没有提供 IGA 那种一一对应的官方 SASS 汇编器。社区里有一些逆向工程实现，例如 maxas 和 CuAssembler，但它们只支持特定的 GPU 架构。

## 实际对比方法

你的 Triton 缓存中已经保存了编译前后的两种文件：

```bash
cd ~/.triton/cache/<某个 hash>/
less attn_fwd.ptx                    # 虚拟寄存器 %r、%f
cuobjdump -sass attn_fwd.cubin       # 真实寄存器 R0、R1，以及 HMMA.16816 等指令
```

对比这两个文件，可以直接看到：

- PTX 中的 `mma.sync` 被编译成 `HMMA`；
- `ex2.approx` 被编译成 `MUFU.EX2`；
- 寄存器数量从 PTX 中的上千个虚拟寄存器，被分配到 255 个以内的物理寄存器。
