---
layout: post
title: "MHA Efficiency"
date: 2026-12-20
---

## 1. 理论推导：算一下访存量和计算量

以 H100 为例，取 $B=4,\ H=32,\ T=4096,\ d=128$，使用 fp16：

| 量 | 计算 | 结果 |
|---|---|---|
| 每个 $T\times T$ 张量（`scores` 或 `probs`） | $BHT^2\times 2\,\text{B}=2^{31}\times 2$ | **4 GiB** |
| Q / K / V 各自大小 | $BHTd\times 2\,\text{B}$ | 128 MiB，比 scores 小 $T/d=32$ 倍 |
| 两次 matmul 的总 FLOPs | $4BHT^2d$ | $\approx 1.1\times10^{12}$ |
| 按 ~990 TFLOPS 计算的理想计算时间 | | **约 1.1 ms** |

你的实现中，前向传播会反复读写 $T\times T$ 张量。下面以 HBM 中一次完整读或写为单位计数：

```text
QKᵀ          写 1 次
/ √d         读 1 + 写 1
masked_fill  读 1 + 写 1
softmax      读 1 + 写 1   （实际可能还要多读一次）
dropout      读 1 + 写 1 + 写 0.5 次（bool mask）
@ V          读 1 次
≈ 10.5 次 × 4 GiB ≈ 45 GB
```

按 3.35 TB/s 的 HBM 带宽计算，仅这部分访存就需要**约 13 ms**。而真正的矩阵计算理想上只需要约 1 ms，所以这段代码主要受访存限制。

用 roofline 模型也能得到同样的结论：

- 逐元素操作每读写 4 字节，大约只做 1 次运算，运算强度约为 0.25 FLOP/Byte；
- H100 达到计算峰值所需的强度约为 $990/3.35\approx 295$ FLOP/Byte；
- 两者相差三个数量级，因此这些逐元素操作只能跑在带宽上限附近。

训练时还要额外保存反向传播所需的中间结果：

- `softmax` 输出；
- dropout 后的 `probs`；
- dropout mask。

这些张量约为 2.5 个 $T^2$ 张量，**每层约 10 GiB**；反向传播还会再完整读写几遍。

FlashAttention 不会把 $T\times T$ 矩阵写回 HBM：

- 前向传播只需要额外保存 $O$ 和每行的 logsumexp，大小为 $O(BHT)$；
- 按论文的分析，HBM 访问量从 $\Theta(Td+T^2)$ 降为 $\Theta(T^2d^2/M)$，其中 $M$ 是 SRAM 大小；
- 在 causal 场景中，完全被屏蔽的块可以直接跳过，因此计算量也约减少一半。

## 2. 实测：时间、峰值显存和 kernel 列表

把下面的代码保存为 `bench_attn.py`，在 GPU 机器上运行。如果显存小于 40 GB，请把 `B` 改成 1。

```python
import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity

B, H, T, D = 4, 32, 4096, 128
dev, dt = "cuda", torch.float16
q, k, v = (torch.randn(B, H, T, D, device=dev, dtype=dt, requires_grad=True) for _ in range(3))
causal = torch.ones(T, T, dtype=torch.bool, device=dev).tril()


def naive(q, k, v):
    s = q @ k.transpose(-2, -1) / D ** 0.5
    s = s.masked_fill(~causal, float("-inf"))
    p = F.dropout(torch.softmax(s, dim=-1), 0.1)
    return p @ v


def sdpa(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.1)


def bench(fn, iters=20):
    for _ in range(3):
        fn(q, k, v).sum().backward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn(q, k, v).sum().backward()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters, (torch.cuda.max_memory_allocated() - base) / 2**30


for name, fn in [("naive", naive), ("sdpa", sdpa)]:
    ms, gib = bench(fn)
    print(f"{name:6s} fwd+bwd {ms:8.2f} ms   peak extra {gib:6.2f} GiB")

for name, fn in [("naive", naive), ("sdpa", sdpa)]:
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn(q, k, v).sum().backward()
        torch.cuda.synchronize()
    print(f"\n== {name} ==")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12))
```

如果你的 PyTorch 版本不支持 `sort_by="cuda_time_total"`，可以改成 `"device_time_total"`。

**预期结果**（以下是推导出的预测，不是实测数据）：

- `naive` 的峰值额外显存应达到 10 GiB 以上，`sdpa` 应只有几百 MiB 量级。
- `naive` 的 kernel 列表中，除了两个 GEMM，还会有 `div`、`masked_fill`、`softmax`、`dropout` 等逐元素 kernel，并且它们会占据相当大比例的耗时。
- `sdpa` 的前向传播应只有一个 `flash` 或 `efficient_attention` kernel。
- 总耗时应有数倍差距。

## 3. 直接测每个 kernel 读写了多少 HBM

最直接的证据是用 Nsight Compute 读取硬件计数器：

```bash
ncu --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum \
    --launch-count 30 python bench_attn.py
```

`--launch-count` 用来限制采样的 kernel 数量，否则 Nsight Compute 会非常慢。

**判断方法：**

- 如果访存假设成立，`naive` 中每个逐元素 kernel 的 `dram__bytes` 应约为 4 GiB 或 8 GiB，也就是 $T^2$ 张量的 1–2 倍；
- 同时，这些 kernel 的耗时 ÷ 字节数应接近 HBM 峰值带宽；
- 如果 `naive` 的总耗时接近 FLOPs ÷ 算力峰值，或者逐元素 kernel 的 DRAM 读写量远小于 $T^2$ 张量大小，就说明前面的“访存瓶颈”分析不成立。

脚本和 `ncu` 命令都还没有在本机运行，因为这里没有安装 PyTorch，也无法确认是否有可用 GPU。

```text
python bench_attn.py
naive  fwd+bwd   204.94 ms   peak extra  16.02 GiB
sdpa   fwd+bwd    24.16 ms   peak extra   1.00 GiB == naive ==
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------
                                                   Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------
void at::native::elementwise_kernel<128, 4, at::nati...         0.00%       0.000us         0.00%       0.000us       0.000us      29.484ms        14.37%      29.484ms       7.371ms             4
void at::native::vectorized_elementwise_kernel<4, at...         0.00%       0.000us         0.00%       0.000us       0.000us      23.855ms        11.63%      23.855ms       5.964ms             4
                         Memcpy DtoD (Device -> Device)         0.00%       0.000us         0.00%       0.000us       0.000us      23.810ms        11.61%      23.810ms      11.905ms             2
void at::native::(anonymous namespace)::cunn_SoftMax...         0.00%       0.000us         0.00%       0.000us       0.000us      19.290ms         9.40%      19.290ms      19.290ms             1
void at::native::(anonymous namespace)::cunn_SoftMax...         0.00%       0.000us         0.00%       0.000us       0.000us      17.888ms         8.72%      17.888ms      17.888ms             1
void at::native::vectorized_elementwise_kernel<4, at...         0.00%       0.000us         0.00%       0.000us       0.000us      17.798ms         8.68%      17.798ms       8.899ms             2
void at::native::(anonymous namespace)::fused_dropou...         0.00%       0.000us         0.00%       0.000us       0.000us      15.459ms         7.54%      15.459ms      15.459ms             1
void at::native::vectorized_elementwise_kernel<4, at...         0.00%       0.000us         0.00%       0.000us       0.000us      14.891ms         7.26%      14.891ms       7.445ms             2
ampere_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32...         0.00%       0.000us         0.00%       0.000us       0.000us      14.217ms         6.93%      14.217ms       7.108ms             2
void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816...         0.00%       0.000us         0.00%       0.000us       0.000us      12.972ms         6.32%      12.972ms       6.486ms             2
ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_6...         0.00%       0.000us         0.00%       0.000us       0.000us       6.537ms         3.19%       6.537ms       6.537ms             1
void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816...         0.00%       0.000us         0.00%       0.000us       0.000us       6.185ms         3.01%       6.185ms       6.185ms             1
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------
Self CPU time total: 203.567ms
Self CUDA time total: 205.134ms


== sdpa ==
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------
                                                   Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------
void pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_par...         0.00%       0.000us         0.00%       0.000us       0.000us      13.235ms        59.33%      13.235ms      13.235ms             1
void pytorch_flash::flash_fwd_kernel<Flash_fwd_kerne...         0.00%       0.000us         0.00%       0.000us       0.000us       5.296ms        23.74%       5.296ms       5.296ms             1
void at::native::vectorized_elementwise_kernel<4, at...         0.00%       0.000us         0.00%       0.000us       0.000us       1.685ms         7.55%       1.685ms     561.614us             3
void pytorch_flash::flash_bwd_dot_do_o_kernel<true, ...         0.00%       0.000us         0.00%       0.000us       0.000us     762.454us         3.42%     762.454us     762.454us             1
void at::native::elementwise_kernel<128, 4, at::nati...         0.00%       0.000us         0.00%       0.000us       0.000us     567.255us         2.54%     567.255us     283.628us             2
void pytorch_flash::flash_bwd_convert_dq_kernel<Flas...         0.00%       0.000us         0.00%       0.000us       0.000us     564.151us         2.53%     564.151us     564.151us             1
void at::native::reduce_kernel<512, 1, at::native::R...         0.00%       0.000us         0.00%       0.000us       0.000us     193.726us         0.87%     193.726us     193.726us             1
void at::native::vectorized_elementwise_kernel<4, at...         0.00%       0.000us         0.00%       0.000us       0.000us       1.568us         0.01%       1.568us       1.568us             1
                                        Memset (Device)         0.00%       0.000us         0.00%       0.000us       0.000us       1.344us         0.01%       1.344us       1.344us             1
                                  cudaStreamIsCapturing         0.04%       8.144us         0.04%       8.144us       4.072us       0.000us         0.00%       0.000us       0.000us             2
                                Activity Buffer Request         8.09%       1.844ms         8.09%       1.844ms       1.844ms       0.000us         0.00%       0.000us       0.000us             1
                                 cudaDeviceGetAttribute         0.03%       6.012us         0.03%       6.012us       2.004us       0.000us         0.00%       0.000us       0.000us             3
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------
Self CPU time total: 22.779ms
Self CUDA time total: 22.307ms ncu --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum \
    --launch-count 30 python bench_attn.py
==PROF== Connected to process 1651267 ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM
naive  fwd+bwd   204.92 ms   peak extra  16.02 GiB
sdpa   fwd+bwd    24.38 ms   peak extra   1.00 GiB torch/profiler/profiler.py:224: UserWarning: Warning: Profiler clears events at the end of each cycle.Only events from the current cycle will be reported.To keep events across cycles, set acc_events=True.
  _warn_once(
WARNING:2026-10-12 19:08:27 1651267:1651267 init.cpp:116] function cbapi->getCuptiStatus() failed with error CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED (39)
WARNING:2026-10-12 19:08:27 1651267:1651267 init.cpp:117] CUPTI initialization failed - CUDA profiler activities will be missing
INFO:2026-10-12 19:08:27 1651267:1651267 init.cpp:119] If you see CUPTI_ERROR_INSUFFICIENT_PRIVILEGES, refer to https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-cupti
```

你的实测结果验证了前面的结论：naive 实现的大部分时间都花在读写 $T\times T$ 中间张量上，而不是矩阵乘法。

## 1. 时间：80% 花在几乎不贡献 FLOPs 的 kernel 上

把 naive 的 profiler 结果分成两类：

| 类别 | Kernel | CUDA 时间 | 占比 |
|---|---|---|---|
| GEMM（真正的计算） | `ampere_*gemm` + `cutlass_80_tensorop` × 6 次调用 | 39.9 ms | 19.5% |
| 逐元素、softmax、dropout、内存拷贝 | 其余所有 kernel | 约 165 ms | 80.5% |

6 次 GEMM 的总计算量是 $6\times 2BHT^2d\approx 3.3\times10^{12}$ FLOP，39.9 ms 内完成，相当于约 83 TFLOPS。

另外约 165 ms 的 kernel 几乎不做有用计算，主要工作就是把 4 GiB 的 $T^2$ 张量从 HBM 读入、再写回。**即使 GEMM 的耗时变成 0，naive 至少也需要 165 ms**，所以它主要受访存限制，而不是计算限制。

SDPA 的总耗时为 24 ms，比 naive 快约 8.5 倍：

- 4 个 Flash kernel 共耗时约 19.9 ms，比 naive 仅 GEMM 部分的 39.9 ms 还少；
- Flash 的反向传播需要重新计算注意力矩阵 $P$，但它跳过了 causal mask 屏蔽的一半块；
- 中间结果始终留在 SRAM 中，不会写回 HBM。

## 2. 显存：16.02 GiB 正好是 4 个 $T^2$ 张量

每个 $T^2$ 张量的大小是 $BHT^2\times 2\text{ B}=4\text{ GiB}$，因此：

$$
16.02\text{ GiB}\approx 4\times 4\text{ GiB}
$$

这些张量包括：

- 前向传播保存的 softmax 输出、dropout 后的 `probs` 和 dropout mask；
- 反向传播中临时创建的梯度张量，例如 `dP`、`dS`。

SDPA 的额外显存为 1.00 GiB，全部是 $O(BHTd)$ 级别的张量：

- `dq` 的 fp32 累加 buffer；
- `O` 和 `dO`；
- logsumexp。

其中没有任何 $T^2$ 张量，这验证了 FlashAttention 的显存复杂度是 $O(T)$。

## 3. 表中的 `Memcpy DtoD` 来自 `masked_fill`

`Memcpy DtoD` 共有 2 次，耗时 23.8 ms。原因是 `s.masked_fill(...)` 是非原地操作，它的实际执行流程是：

```text
clone()      # 完整复制 4 GiB
masked_fill_()
```

前向传播和反向传播中各执行一次，所以出现了 2 次完整的 4 GiB 拷贝。

把它改成原地操作 `s.masked_fill_(~causal, float("-inf"))` 可以省掉这两次拷贝。这里可以安全使用原地操作，因为 `s` 是 `div` 产生的新 Tensor，而且除以标量的反向传播不需要保存它的输出。不过，改完后仍然无法解决 $T^2$ 张量反复读写 HBM 的根本问题。

## 4. `ncu` 失败的原因

**`ERR_NVGPUCTRPERM`：** 当前用户没有访问 GPU 性能计数器的权限，需要管理员权限才能处理。可选方法：

- 使用 `sudo ncu ...` 运行；
- 让管理员开启 `NVreg_RestrictProfilingToAdminUsers=0`，然后重新加载驱动；
- 如果是共享集群，联系集群管理员。

这需要提升权限，我不会代你执行。

**`CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED`：** 脚本中的 `torch.profiler` 和 `ncu` 同时使用了 CUPTI，因此产生冲突。在 `ncu` 下运行时，应删掉 profiler 部分，并只采集目标 kernel：

```bash
sudo ncu --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum \
    -k regex:"elementwise|SoftMax|dropout|gemm|flash" --launch-count 20 \
    python bench_attn.py
```

按前面的推导，naive 中每个逐元素 kernel 的 `dram__bytes_read + write` 应约为 4–8 GiB；Flash kernel 的 DRAM 读写量应只有几百 MiB 量级。目前能确定 GPU 是 Ampere 架构，因为 kernel 名中包含 `ampere_*` 和 `cutlass_80`。具体型号和 HBM 峰值带宽可以用 `nvidia-smi -q` 查看；有了峰值带宽，就能计算每个 kernel 的带宽利用率。