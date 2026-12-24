---
layout: post
title: "vLLM Attention"
date: 2026-12-24
---

vLLM 的注意力是**可插拔的 backend 架构**，FlashAttention 只是其中一种，而且主要用在 **prefill** 阶段。**decode 阶段用的是 vLLM 自己写的 PagedAttention kernel。**

## vLLM 的 attention backend 架构

```text
vLLM 模型层
  └─ Attention 抽象层（vllm.attention.backends）
       ├─ FLASH_ATTN      ← NVIDIA 默认
       ├─ FLASHINFER      ← 越来越常用
       ├─ VLLM_FLASH_ATTN ← vLLM 自己的 Triton 实现
       ├─ XFORMERS
       ├─ TORCH_SDPA
       └─ ROCM_FLASH / OPENVINO / ...
```

通过环境变量选择：

```bash
VLLM_ATTENTION_BACKEND=FLASH_ATTN python -m vllm.entrypoints.openai.api_server ...
```

## 为什么 decode 不用 FlashAttention

| | Prefill | Decode |
|---|---|---|
| 形状 | $T_q = T_k = T$（大矩阵乘） | $T_q = 1$（GEMV，带宽受限） |
| 瓶颈 | 计算 | 显存带宽 |
| FlashAttention 适合？ | ✅ 是 | ❌ 不是最优 |

更关键的是：**FlashAttention 不支持 vLLM 的分页 KV cache。**

vLLM 的核心创新是 **PagedAttention**：KV cache 按固定大小的 block 分配（如 16 个 token/block），不要求物理连续。而 flash-attn 库的 kernel 假设 KV 是连续内存，无法直接处理"逻辑连续、物理分散"的 block 布局。

所以 vLLM 自己写了 PagedAttention kernel：

```text
decode 时：
  query（1 个 token）→ 遍历它对应的 KV block 列表
  → 每个 block 内做 attention
  → 跨 block 累加（online softmax）
```

## 实际分工

| 阶段 | 用的 kernel | 原因 |
|---|---|---|
| Prefill | FlashAttention（flash-attn 库） | 大矩阵乘，FA 最优；KV 连续，无分页问题 |
| Decode | vLLM 自己的 PagedAttention | 分页 KV cache + GEMV 形状 |
| 混合（chunked prefill） | 两者切换 | 长 prompt 切成块，块内 prefill、块间 decode |

## 其他值得知道的点

- **VLLM_FLASH_ATTN**：vLLM 用 Triton 写的 FA 实现，支持 flash-attn 库不支持的特性（如 sliding window、cross-attention），速度略慢但更灵活。
- **FlashInfer**：伯克利出的库，同时支持分页 KV cache 和 prefill/decode，正在成为 vLLM 的默认选择之一。
- **验证当前用的 backend**：启动时日志会打印 `Using default backend: FlashAttention` 之类的信息，或者用 `VLLM_ATTENTION_BACKEND` 强制指定。

**总结：** vLLM 的 prefill 用 FlashAttention，decode 用自研的 PagedAttention（因为分页 KV cache + GEMV 形状），整体是一个可插拔架构，FlashInfer 等新 backend 也在逐步替代 flash-attn。