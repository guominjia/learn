---
layout: post
title: "Nvidia TFLOPS"
date: 2026-12-26
---

| | 怎么计算 | 统计的是什么 |
|---|---|---|
| **峰值 TFLOPS**，例如 A6000 的 154.8 | 运算单元数量 × 每周期运算次数 × 频率 | **硬件执行指令的能力**。你说得对，它对应 SASS 层面，例如每条 `FFMA` 计为 2 FLOP，以及 Tensor Core 执行 `HMMA` 的吞吐 |
| **实测 TFLOPS**，例如前面算出的 57.1 和 96.3 | **算法要求的 FLOP** ÷ 时间 | **有用计算量**，例如 GEMM 的 $2MNK$。它和实际生成了多少条 SASS 指令无关 |

论文、MFU 以及前面的计算，使用的都是第二种：用算法 FLOP 除以时间，再与峰值相比。这表示有多少硬件能力被转化成了**有用计算**。

## 两种计数方式会有差异

| 情况 | 算法 FLOP | SASS 实际执行的 FLOP |
|---|---|---|
| `div.rn.f32` | 1 | 约 10，因为包含 `MUFU` 和多条 `FFMA` |
| `exp` | 通常计为 1，或者不计入 | `MUFU.EX2` 不在 FMA 单元执行，通常不计入 FFMA 吞吐 |
| Flash 反向传播中重新计算 $S$ | 严格按 MFU 统计时不计入 | 计入 |
| causal mask 下对角线块中被屏蔽的一半 | 不计入 | Tensor Core 实际执行了 |
| 为了 padding 而多计算的部分 | 不计入 | 计入 |

因此，PaLM 论文区分了：

- **MFU**（Model FLOPs Utilization）：只统计模型需要的 FLOP；
- **HFU**（Hardware FLOPs Utilization）：统计硬件实际执行的 FLOP，包括重计算。

前面计算 Flash 反向传播时，我把重新计算 $S$ 的那次 GEMM 也算进去了，所以那个 79 TFLOPS 更接近 HFU。FlashAttention 论文的 benchmark 也采用这种计数方式。不同论文和工具的统计口径并不统一，比较结果时要先确认口径。

## 用 ncu 统计 SASS 层面的 FLOP

```bash
sudo env "PATH=$PATH" "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" ncu -k regex:attn_fwd --launch-count 1 \
  --metrics sm__inst_executed_pipe_tensor_op_hmma.sum,\
sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,\
sm__sass_thread_inst_executed_op_ffma_pred_on.sum,\
gpu__time_duration.sum \
  python your_triton_test.py
```

这些指标的含义如下：

- `pipe_tensor_op_hmma_cycles_active ... pct`：**Tensor Core 的实际忙碌比例**。这是最接近“SASS 层面利用率”的指标。
- `inst_executed_pipe_tensor_op_hmma` × 每条指令的 FLOP，可以得到 Tensor Core 实际执行的 FLOP。
  - 例如，在 sm80/86 上，一条 `HMMA.16816` 计算 $16\times8\times16$ 次乘加，共 4096 FLOP。
  - 具体倍率要根据 `cuobjdump -sass` 中实际出现的 `HMMA` 形状确定。
- `ffma_pred_on` × 2：CUDA Core 上实际执行的 FMA FLOP，只统计谓词条件为真的线程。

不同 ncu 版本的指标名称可能略有差异。可以先用下面的命令确认：

```bash
ncu --query-metrics | grep -i tensor
```

把这里得到的 SASS 层面 FLOP，与你用 $4BHT^2d/2$ 算出的算法 FLOP 对比，就能看出 kernel 执行了多少额外计算。对你的 Triton kernel 来说，额外计算主要来自对角线块中被屏蔽的那一半。