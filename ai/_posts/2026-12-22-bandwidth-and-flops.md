---
layout: post
title: "Bandwidth and FLOPS"
date: 2026-12-22
---

RTX A6000 的显存带宽是 **768 GB/s**。它使用 48 GB GDDR6 显存，位宽为 384-bit，单引脚速率为 16 Gbps：

$$
\frac{384}{8}\ \text{B}\times 16\ \text{Gbps}=48\times16=768\ \text{GB/s}
$$

RTX A6000 的算力峰值，按约 1.8 GHz 的加速频率计算：

| 精度 | 峰值 | 计算方式 |
|---|---|---|
| FP32（CUDA Core） | **38.7 TFLOPS** | 10752 个 CUDA Core × 2 FLOP × 1.8 GHz |
| FP16 / BF16（Tensor Core，稠密） | **154.8 TFLOPS** | 336 个 Tensor Core × 128 FMA × 2 FLOP × 1.8 GHz |
| FP16 / BF16（Tensor Core，2:4 稀疏） | 309.7 TFLOPS | 数据表中常见的“Tensor 309.7 TFLOPS”就是这个稀疏值 |
| TF32（Tensor Core，稠密） | 约 77.4 TFLOPS | FP16 的一半 |
| INT8（Tensor Core，稠密） | 约 309.7 TOPS | FP16 的两倍 |

## 和你的测量结果对照

| Kernel | 实测 | 占 FP16 稠密峰值 |
|---|---|---|
| naive GEMM $QK^\top$ | 69 TFLOPS | 约 45% |
| Flash 前向（causal，$5.5\times10^{11}$ FLOP / 6.42 ms） | 约 86 TFLOPS | 约 55% |
| Flash 反向主 kernel | 约 79 TFLOPS | 约 51% |

Roofline 的转折点约为：

$$
\frac{154.8\ \text{TFLOPS}}{768\ \text{GB/s}}\approx 200\ \text{FLOP/B}
$$

前面估算 naive $QK^\top$ 的运算强度约为 120 FLOP/B，低于这个转折点，所以它会受到带宽限制。逐元素操作的运算强度不到 1 FLOP/B，因此完全受带宽限制。

实测只达到峰值的 50%–55%，主要原因有两个：

- 300 W 功耗墙通常无法让 GPU 一直保持 1.8 GHz 的加速频率；
- FlashAttention 中 softmax 的 `exp`、`max` 和 `sum` 等操作不在 Tensor Core 上执行。

FlashAttention-2 论文在 A100 上报告的利用率约为 50%–73%，与这里的结果属于同一量级。
