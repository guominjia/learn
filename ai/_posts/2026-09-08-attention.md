---
layout: post
title: "Attention"
date: 2026-09-04
---

## Gated DeltaNet
门控遗忘 + delta 定向写入
Mamba 是 selective SSM，不能把它当成 Gated DeltaNet 的同义词。

`DeltaNet`、`Gated DeltaNet` 是相邻但不同的线性递归注意力路线
```text
Linear Attention
    -> DeltaNet
        -> Gated DeltaNet
            -> Gated DeltaNet + MoE FFN
                -> chunkwise / Triton / CUDA 优化
```

| 模型 | 状态更新 | 主要能力 |
|---|---|---|
| Linear Attention | $S_t=S_{t-1}+v_tk_t^\top$ | 累积 key-value 记忆 |
| DeltaNet | $S_t=S_{t-1}(I-\beta_t k_tk_t^\top)+\beta_t v_tk_t^\top$ | 定向修改某个 key 对应的记忆 |
| Gated DeltaNet | $S_t=\alpha_t S_{t-1}(I-\beta_t k_tk_t^\top)+\beta_t v_tk_t^\top$ | $\alpha_t$ 快速遗忘，$\beta_t$ 定向写入 |
| Mamba / Mamba-2 | selective SSM / gated SSM | 向量或结构化状态的选择性传播 |

## 1. 最小数学形式

每个 head 维护一个矩阵状态：

$$
S_t \in \mathbb{R}^{d_v \times d_k}
$$

输入经过投影得到：

$$
q_t, k_t \in \mathbb{R}^{d_k}, \qquad
v_t \in \mathbb{R}^{d_v}
$$

先对 query 和 key 做 L2 normalization：

$$
q_t \leftarrow \frac{\operatorname{SiLU}(q_t)}
{\|\operatorname{SiLU}(q_t)\|_2+\epsilon}
$$

$$
k_t \leftarrow \frac{\operatorname{SiLU}(k_t)}
{\|\operatorname{SiLU}(k_t)\|_2+\epsilon}
$$

然后计算：

$$
\hat v_t = S_{t-1} k_t
$$

这里 $\hat v_t$ 是旧记忆对当前 key 的预测值。

Delta update 为：

$$
S_t
=
S_{t-1}
-
\beta_t(\hat v_t-v_t)k_t^\top
$$

展开后：

$$
S_t
=
S_{t-1}(I-\beta_t k_t k_t^\top)
+
\beta_t v_t k_t^\top
$$

Gated DeltaNet 再对旧状态施加衰减：

$$
S_t
=
\alpha_t S_{t-1}(I-\beta_t k_t k_t^\top)
+
\beta_t v_t k_t^\top
$$

最后读取状态：

$$
o_t=S_tq_t
$$

这两个系数的含义不同：

- $\alpha_t$：旧状态整体保留多少；
- $\beta_t$：当前 key-value 关联写入多少。

第一版可以使用：

$$
\alpha_t=\sigma(a_t), \qquad
\beta_t=\sigma(b_t)
$$

官方实现通常使用更接近 log-domain 的 gate 参数化，便于长序列和 chunkwise kernel。手写版本先用 sigmoid 更容易验证。

## 2. 最小纯 PyTorch Gated DeltaNet

下面这个版本只实现核心 recurrence，不包含短卷积、复杂 gate、chunk scan 或 Triton。它的优点是每一步都能直接对应论文公式。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedDeltaRule(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        head_dim: int,
        value_dim: int | None = None,
    ):
        super().__init__()

        if value_dim is None:
            value_dim = head_dim

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.value_dim = value_dim

        total_key_dim = num_heads * head_dim
        total_value_dim = num_heads * value_dim

        self.q_proj = nn.Linear(d_model, total_key_dim, bias=False)
        self.k_proj = nn.Linear(d_model, total_key_dim, bias=False)
        self.v_proj = nn.Linear(d_model, total_value_dim, bias=False)

        self.alpha_proj = nn.Linear(d_model, num_heads)
        self.beta_proj = nn.Linear(d_model, num_heads)

        self.out_proj = nn.Linear(total_value_dim, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x:
            [batch, seq_len, d_model]

        state:
            [batch, heads, value_dim, head_dim]

        returns:
            output:
                [batch, seq_len, d_model]

            final_state:
                [batch, heads, value_dim, head_dim]
        """
        batch_size, seq_len, _ = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

        k = k.view(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

        v = v.view(
            batch_size,
            seq_len,
            self.num_heads,
            self.value_dim,
        ).transpose(1, 2)

        # Normalization is performed in fp32 for recurrence stability.
        q = F.normalize(q.float(), dim=-1)
        k = F.normalize(k.float(), dim=-1)
        v = v.float()

        alpha = torch.sigmoid(self.alpha_proj(x).float())
        beta = torch.sigmoid(self.beta_proj(x).float())

        alpha = alpha.transpose(1, 2)
        beta = beta.transpose(1, 2)

        if state is None:
            state = x.new_zeros(
                batch_size,
                self.num_heads,
                self.value_dim,
                self.head_dim,
                dtype=torch.float32,
            )
        else:
            state = state.float()

        outputs = []

        for time_index in range(seq_len):
            q_t = q[:, :, time_index, :]
            k_t = k[:, :, time_index, :]
            v_t = v[:, :, time_index, :]

            alpha_t = alpha[:, :, time_index].unsqueeze(-1).unsqueeze(-1)
            beta_t = beta[:, :, time_index].unsqueeze(-1).unsqueeze(-1)

            # Old memory prediction: [batch, heads, value_dim]
            old_value = torch.einsum(
                "bhvk,bhk->bhv",
                state,
                k_t,
            )

            prediction_error = v_t - old_value

            # Delta write:
            # state += beta * (v - state @ k) outer_product k
            delta = prediction_error.unsqueeze(-1) * k_t.unsqueeze(-2)

            # Gated DeltaNet recurrence.
            state = alpha_t * state + beta_t * delta

            output_t = torch.einsum(
                "bhvk,bhk->bhv",
                state,
                q_t,
            )

            outputs.append(output_t)

        output = torch.stack(outputs, dim=2)

        output = output.transpose(1, 2).contiguous()
        output = output.view(
            batch_size,
            seq_len,
            self.num_heads * self.value_dim,
        )

        output = self.out_proj(output.to(x.dtype))

        return output, state
```

核心更新部分实际上就是：

```python
old_value = torch.einsum("bhvk,bhk->bhv", state, k_t)
prediction_error = v_t - old_value
delta = prediction_error.unsqueeze(-1) * k_t.unsqueeze(-2)
state = alpha_t * state + beta_t * delta
```

这里没有显式构造 $I-\beta kk^\top$，因为：

$$
S_{t-1}(I-\beta_t k_tk_t^\top)+\beta_t v_tk_t^\top
=
S_{t-1}+\beta_t(v_t-S_{t-1}k_t)k_t^\top
$$

这种写法计算量更低，也更适合写成 recurrence。

## 3. 加上短卷积和输出 gate

接近官方 Gated DeltaNet 的 block，可以按下面的顺序增加组件：

```text
x
|
+-- q_proj -> depthwise short conv -> SiLU -> L2 norm --+
+-- k_proj -> depthwise short conv -> SiLU -> L2 norm --+--> gated delta rule
+-- v_proj -> depthwise short conv -> SiLU -------------+
+-- alpha_proj -----------------------------------------+
+-- beta_proj ------------------------------------------+
|
+-- RMSNorm
+-- output_gate = SiLU(g_proj(x))
+-- output * output_gate
+-- o_proj
```

对应公式为：

$$
q_t = \operatorname{L2Norm}(\operatorname{SiLU}(\operatorname{Conv}_{dw}(W_qx_t)))
$$

$$
k_t = \operatorname{L2Norm}(\operatorname{SiLU}(\operatorname{Conv}_{dw}(W_kx_t)))
$$

$$
v_t = \operatorname{SiLU}(\operatorname{Conv}_{dw}(W_vx_t))
$$

$$
o_t \leftarrow \operatorname{RMSNorm}(o_t)
\odot \operatorname{SiLU}(W_gx_t)
$$

第一版建议暂时不加 convolution。先验证 recurrence，再加卷积，否则一旦结果不对，定位会比较痛苦。

- <https://arxiv.org/abs/2312.00752>
- <https://arxiv.org/abs/2406.06484>
- [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)
- <https://arxiv.org/abs/2405.21060>
- <https://arxiv.org/abs/1709.07871>
- <https://arxiv.org/abs/2101.03961>
- <https://arxiv.org/abs/2401.04088>
- <https://arxiv.org/abs/2412.19437>
- <https://github.com/NVlabs/GatedDeltaNet>
- <https://github.com/fla-org/flash-linear-attention>
- <https://github.com/state-spaces/mamba>

## MoE
MoE 路由又是另一条正交模块

## 1. 手写 Top-k MoE

MoE FFN 的核心结构是：

$$
r_t=W_rx_t
$$

$$
p_t=\operatorname{softmax}(r_t)
$$

取 top-$k$ 专家：

$$
\mathcal{T}_t=\operatorname{TopK}(r_t,k)
$$

然后：

$$
y_t=\sum_{i\in\mathcal{T}_t}p_{t,i}E_i(x_t)
$$

Mixtral 使用的就是这种“对 router logits 做 top-k，再对选中的 logits 做 softmax”的形式。

下面是一个教学版 top-k MoE。它为了可读性逐专家执行，速度不是最终版本的重点。

```python
class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()

        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(x))
        value = self.up_proj(x)
        return self.down_proj(gate * value)


class TopKMoE(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int,
        top_k: int = 2,
    ):
        super().__init__()

        if top_k > num_experts:
            raise ValueError("top_k cannot exceed num_experts")

        self.num_experts = num_experts
        self.top_k = top_k

        self.router = nn.Linear(
            d_model,
            num_experts,
            bias=False,
        )

        self.experts = nn.ModuleList(
            [
                SwiGLUExpert(d_model, d_ff)
                for _ in range(num_experts)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x:
            [batch, seq_len, d_model]

        returns:
            output:
                [batch, seq_len, d_model]

            aux_loss:
                scalar load-balancing loss
        """
        batch_size, seq_len, d_model = x.shape
        flat_x = x.reshape(-1, d_model)
        num_tokens = flat_x.shape[0]

        # Router calculations should stay in fp32.
        router_logits = self.router(flat_x.float())
        router_probs = F.softmax(router_logits, dim=-1)

        topk_probs, topk_indices = torch.topk(
            router_probs,
            k=self.top_k,
            dim=-1,
        )

        # Normalize selected probabilities.
        topk_probs = topk_probs / (
            topk_probs.sum(dim=-1, keepdim=True) + 1e-9
        )

        output = torch.zeros_like(flat_x)

        for expert_index, expert in enumerate(self.experts):
            token_indices, choice_indices = torch.where(
                topk_indices == expert_index
            )

            if token_indices.numel() == 0:
                continue

            expert_input = flat_x[token_indices]
            expert_output = expert(expert_input)

            expert_weight = topk_probs[
                token_indices,
                choice_indices,
            ].unsqueeze(-1)

            output.index_add_(
                0,
                token_indices,
                expert_output * expert_weight,
            )

        # Switch-style auxiliary load-balancing loss.
        top1_indices = topk_indices[:, 0]
        hard_assignment = F.one_hot(
            top1_indices,
            num_classes=self.num_experts,
        ).float()

        token_fraction = hard_assignment.mean(dim=0)
        probability_fraction = router_probs.mean(dim=0)

        aux_loss = (
            self.num_experts
            * (token_fraction * probability_fraction).sum()
        )

        output = output.view(batch_size, seq_len, d_model)

        return output, aux_loss
```

训练时：

```python
sequence_loss = language_model_loss
moe_loss = sum(all_moe_aux_losses)

loss = sequence_loss + 1e-2 * moe_loss
```

这里的 `1e-2` 只是 Switch Transformer 风格的起始值，不是固定答案。小模型可以尝试：

```text
1e-3
3e-3
1e-2
```

观察：

```text
expert token counts
router entropy
main language-model loss
dropped-token ratio
```

## 5. 组合成一个 Block

最简单的 block 是：

```python
class GatedDeltaMoEBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        head_dim: int,
        d_ff: int,
        num_experts: int,
        top_k: int = 2,
    ):
        super().__init__()

        self.norm_mixer = nn.RMSNorm(d_model)
        self.mixer = GatedDeltaRule(
            d_model=d_model,
            num_heads=num_heads,
            head_dim=head_dim,
        )

        self.norm_moe = nn.RMSNorm(d_model)
        self.moe = TopKMoE(
            d_model=d_model,
            d_ff=d_ff,
            num_experts=num_experts,
            top_k=top_k,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: torch.Tensor | None = None,
    ):
        mixer_output, state = self.mixer(
            self.norm_mixer(x),
            state=state,
        )
        x = x + mixer_output

        moe_output, aux_loss = self.moe(
            self.norm_moe(x),
        )
        x = x + moe_output

        return x, state, aux_loss
```

结构就是：

```text
x
|
+-- RMSNorm -> Gated DeltaNet -> residual
|
+-- RMSNorm -> Top-k MoE FFN -> residual
|
output
```

建议不要一开始就把 MoE 放进 recurrence 内部。Gated DeltaNet 负责 token mixing，MoE 负责 channel mixing，这样更容易分别测试。

## 6. 最小验证脚本

先做 shape、梯度和 streaming 验证：

```python
def test_gated_delta_rule():
    torch.manual_seed(0)

    model = GatedDeltaRule(
        d_model=32,
        num_heads=2,
        head_dim=8,
    )

    x = torch.randn(2, 16, 32, requires_grad=True)

    output, state = model(x)

    assert output.shape == (2, 16, 32)
    assert state.shape == (2, 2, 8, 8)
    assert torch.isfinite(output).all()
    assert torch.isfinite(state).all()

    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_streaming_equivalence():
    torch.manual_seed(0)

    model = GatedDeltaRule(
        d_model=32,
        num_heads=2,
        head_dim=8,
    ).eval()

    x = torch.randn(2, 16, 32)

    full_output, full_state = model(x)

    state = None
    pieces = []

    for time_index in range(x.shape[1]):
        output, state = model(
            x[:, time_index : time_index + 1],
            state=state,
        )
        pieces.append(output)

    streaming_output = torch.cat(pieces, dim=1)

    torch.testing.assert_close(
        full_output,
        streaming_output,
        rtol=1e-5,
        atol=1e-5,
    )

    torch.testing.assert_close(
        full_state,
        state,
        rtol=1e-5,
        atol=1e-5,
    )


def test_moe():
    torch.manual_seed(0)

    moe = TopKMoE(
        d_model=32,
        d_ff=64,
        num_experts=4,
        top_k=2,
    )

    x = torch.randn(2, 16, 32, requires_grad=True)

    output, aux_loss = moe(x)

    assert output.shape == x.shape
    assert aux_loss.ndim == 0
    assert torch.isfinite(output).all()
    assert torch.isfinite(aux_loss)

    loss = output.square().mean() + aux_loss
    loss.backward()

    assert x.grad is not None
```

最关键的测试是 `test_streaming_equivalence()`：

```text
整段序列一次 forward
        ==
每次输入一个 token，并携带 recurrent state
```

如果这两个结果不一致，通常是：

1. state 的 head/value/key 维度弄反；
2. 当前 token 的输出读的是更新前的 state；
3. gate 的 broadcast 维度错误；
4. chunk 分段时 state 没有正确传递。

## 7. 推荐实现顺序

不要同时写所有东西，按下面顺序推进：

1. **普通 Linear Attention**
   ```python
   state = state + v_t[..., :, None] * k_t[..., None, :]
   output = state @ q_t
   ```

2. **DeltaNet**
   ```python
   old_value = state @ k_t
   state += beta * (v_t - old_value) outer k_t
   ```

3. **Gated DeltaNet**
   ```python
   state = alpha * state
   state += beta * (v_t - state @ k_t) outer k_t
   ```

4. **多头和投影层**

5. **短卷积**

6. **RMSNorm 和 output gate**

7. **Top-1 MoE**

8. **Top-2 MoE**

9. **capacity 和 token dropping**

10. **chunkwise training**

11. **Triton / FLA 数值对照**

第一版推荐配置：

```text
batch       = 2
seq_len     = 16
d_model     = 32
num_heads   = 2
head_dim    = 8
num_experts = 4
top_k       = 2
dtype       = float32
```

先在 CPU 上跑通，再迁移到 GPU 和 `bfloat16`。递归状态、router logits、normalization 和 gate 建议暂时保留 `float32`。

## 8. 容量限制放到第二版

Switch 的 expert capacity 大致为：

$$
C=
\left\lceil
\frac{T}{N_{\text{experts}}}
\cdot
\text{capacity\_factor}
\right\rceil
$$

其中：

- $T$ 是 token 数；
- $N_{\text{experts}}$ 是专家数；
- `capacity_factor` 通常从 `1.0` 或 `1.25` 开始。

第一版可以允许每个专家处理任意数量的 token。确认路由和梯度正确后，再添加：

```text
token -> expert
position_in_expert
capacity mask
overflow token
residual fallback
```

这样可以避免把“路由数学错误”和“capacity dispatch 错误”混在一起。

## 参考资料

- [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/html/2412.06464v3)
- [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/html/2406.06484v6)
- [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)
- [Transformers are SSMs: Structured State Space Duality](https://arxiv.org/abs/2405.21060)
- [Switch Transformers](https://arxiv.org/html/2101.03961v3)
- [Mixtral of Experts](https://arxiv.org/html/2401.04088v1)
- [DeepSeek-V3 Technical Report](https://arxiv.org/html/2412.19437v2)
- [NVIDIA GatedDeltaNet](https://github.com/NVlabs/GatedDeltaNet)
- [Flash-Linear-Attention](https://github.com/fla-org/flash-linear-attention)

最值得先写的是上面的 `GatedDeltaRule` 和三个测试。等它通过 streaming equivalence，再接 MoE；否则直接复刻官方的 chunkwise kernel，会把最核心的 recurrence 藏在优化细节里。

User: 如果展开，\alpha_t应该要在delta里面才对

GitHub Copilot: Compacted conversation对，你指出得对。按论文公式展开后，$\alpha_t$ 必须进入 delta 的旧记忆预测项。之前那版代码漏掉了这一点。

原式：

$$
S_t
=
\alpha_t S_{t-1}(I-\beta_t k_t k_t^\top)
+
\beta_t v_t k_t^\top
$$

展开：

$$
\begin{aligned}
S_t
&=
\alpha_t S_{t-1}
-\alpha_t\beta_t(S_{t-1}k_t)k_t^\top
+\beta_t v_t k_t^\top \\
&=
\alpha_t S_{t-1}
+
\beta_t\left(v_t-\alpha_t S_{t-1}k_t\right)k_t^\top
\end{aligned}
$$

因此：

$$
\delta_t
=
\beta_t
\left(v_t-\alpha_t S_{t-1}k_t\right)k_t^\top
$$

正确实现应该是：

```python
prev_state = state

# 先衰减旧记忆
decayed_state = alpha_t * prev_state

# 使用衰减后的记忆计算预测值
old_value = decayed_state @ k_t

# delta rule 的预测误差
prediction_error = v_t - old_value

delta = prediction_error.unsqueeze(-1) * k_t.unsqueeze(-2)

# 写回状态
state = decayed_state + beta_t * delta
```

等价地，也可以直接写成：

```python
old_value = alpha_t * (state @ k_t)
prediction_error = v_t - old_value

state = (
    alpha_t * state
    + beta_t
    * prediction_error.unsqueeze(-1)
    * k_t.unsqueeze(-2)
)
```

之前错误的形式是：

```python
old_value = state @ k_t
state = alpha_t * state + beta_t * (v_t - old_value) outer k_t
```

它计算的是 $v_t-S_{t-1}k_t$，而不是正确的 $v_t-\alpha_tS_{t-1}k_t$。

几个退化情况也能验证这个结论：

- $\alpha_t=1$：退化为普通 DeltaNet；
- $\beta_t=0$：没有 delta 更新，$S_t=\alpha_tS_{t-1}$；
- $\alpha_t=1,\beta_t=1$：

$$
S_t=S_{t-1}+(v_t-S_{t-1}k_t)k_t^\top
$$

所以后续实现应以“先 decay，再计算 old value，再构造 delta”为准。

User: 这个是目前Qwen/DeepSeek/Glm都在用的注意力机制？它如何减少参数量？又为何会比MHA效果更好？

GitHub Copilot: 我先把这段代码和几类模型的注意力机制对齐：关键是区分“减少参数”“减少 KV cache/计算量”和“提升效果”，这三件事并不等价。然后我会用参数公式说明这份实现本身到底有没有省参数。

不是。你这段代码实现的是 **Gated DeltaNet**，属于线性递归注意力；Qwen、DeepSeek、GLM 的不同版本使用的机制并不完全一样。

**大致可以这样区分：**

| 模型/系列 | 常见注意力机制 |
|---|---|
| Qwen2/Qwen2.5 | GQA |
| Qwen3 | 主要仍是 GQA；部分较新的混合架构可能加入线性注意力 |
| DeepSeek-V2/V3 | MLA，另外使用 MoE |
| GLM-4 系列 | 主要是 MHA/GQA 变体，具体取决于版本 |
| 你这段代码 | Gated DeltaNet |

所以不能说“Qwen、DeepSeek、GLM 都在用这套 Gated DeltaNet”。它们都在解决长上下文、推理显存和计算效率问题，但技术路线不同。

## 这段代码如何减少参数？

严格来说，**目前这段代码没有减少参数**。

你的投影层是：

```python
self.q_proj = nn.Linear(d_model, num_heads * head_dim)
self.k_proj = nn.Linear(d_model, num_heads * head_dim)
self.v_proj = nn.Linear(d_model, num_heads * value_dim)
self.out_proj = nn.Linear(num_heads * value_dim, d_model)
```

如果：

```python
head_dim == value_dim == d_model / num_heads
```

那么：

```text
q_proj:   d_model^2
k_proj:   d_model^2
v_proj:   d_model^2
out_proj: d_model^2
```

总共大约是：

$$
4d_{\text{model}}^2
$$

这和标准 MHA 的四个投影矩阵基本一样。

`alpha_proj` 和 `beta_proj` 还额外增加了：

$$
2d_{\text{model}}H
$$

个左右的参数。因此这份代码的参数量甚至会比最简单的 MHA 略多。

换句话说：

> Gated DeltaNet 的主要优势不是减少模型参数，而是减少序列相关的计算量和推理缓存。

## 它减少了什么？

### 1. 不需要保存整个 KV cache

标准自回归 MHA 推理时，需要缓存历史的 K、V：

```text
K cache: [batch, seq_len, heads, head_dim]
V cache: [batch, seq_len, heads, value_dim]
```

序列越长，缓存越大。

而你的代码只需要保存：

```text
state: [batch, heads, value_dim, head_dim]
```

它的大小与 `seq_len` 无关。

对于每个 head：

$$
S_t \in \mathbb{R}^{d_v \times d_k}
$$

每来一个 token，就把历史信息压缩更新进 $S_t$：

$$
S_t
=
\alpha_t S_{t-1}
+
\beta_t
\left(
v_t-\alpha_t S_{t-1}k_t
\right)k_t^\top
$$

因此，推理时不需要重新访问所有历史 token。

### 2. 把二次复杂度变成近似线性复杂度

标准 MHA 对长度为 $T$ 的序列需要计算：

$$
QK^\top \in \mathbb{R}^{T \times T}
$$

所以注意力部分的复杂度大致是：

$$
O(T^2 d)
$$

你的递归实现每个 token 只更新一次状态，复杂度大致为：

$$
O(T H d_v d_k)
$$

当 $T$ 很长时，它对序列长度是线性的。

不过当前代码使用 Python `for` 循环：

```python
for time_index in range(seq_len):
```

这会牺牲训练阶段的并行性。实际实现通常会使用：

- chunkwise recurrence
- fused CUDA kernel
- Triton kernel
- FLA 一类的并行线性注意力实现

否则理论上是线性的，实际速度却可能不如高度优化的 FlashAttention。

## GQA 为什么能减少参数？

GQA 和你的代码不是同一个东西。

标准 MHA 通常有：

```text
Q heads = H
K heads = H
V heads = H
```

GQA 则是：

```text
Q heads = Hq
K heads = Hkv
V heads = Hkv
```

其中：

```text
Hkv < Hq
```

例如：

```text
Q: 32 个 head
K/V: 8 个 head
```

这意味着 K、V 投影的参数从：

$$
2d_{\text{model}}^2
$$

减少到：

$$
2d_{\text{model}}H_{kv}d_h
$$

如果 $H_{kv}=H_q/4$，K/V 投影部分大约变成原来的四分之一。

GQA 同时还减少 KV cache：

```text
MHA: K/V 缓存 32 组
GQA: K/V 缓存 8 组
```

这对推理非常重要。

你的代码目前是：

```python
q_proj: num_heads * head_dim
k_proj: num_heads * head_dim
v_proj: num_heads * value_dim
```

也就是说 Q、K、V 都使用了相同数量的 head，并没有 GQA 的 K/V 共享。

## DeepSeek MLA 减少的重点是什么？

DeepSeek-V2/V3 使用的是 **Multi-head Latent Attention，MLA**。

它不是简单地为每个历史 token 保存完整的 K、V，而是先把历史信息压缩成较小的 latent 表示，再从 latent 中恢复或计算注意力所需的信息。

因此 MLA 的核心收益是：

```text
减少 KV cache
降低长上下文推理显存
```

它不一定意味着所有投影层的参数量都更少，因为压缩和解压本身也需要额外投影层。它的主要目标仍然是 **降低推理时的缓存成本**。

## 为什么 Gated DeltaNet 可能比 MHA 效果好？

这里需要谨慎：

> Gated DeltaNet 并不在数学上保证比 MHA 效果更好。

它可能在某些长上下文、流式建模和高吞吐场景中表现更好，但这依赖于：

- 训练数据
- 层数和隐藏维度
- 初始化
- 归一化
- gate 的设计
- 是否与标准 attention 混合
- chunkwise kernel 的实现
- 训练目标和训练规模

它的优势主要来自更强的递归记忆结构。

### 1. MHA 主要是“查询历史”

标准 MHA 可以写成：

$$
o_t
=
\sum_{i=1}^{t}
\operatorname{softmax}(q_t k_i^\top)v_i
$$

当前 query 会重新查看所有历史 token。

优点是精确，能够直接找到任意历史位置。缺点是：

- 长序列计算昂贵
- KV cache 随序列增长
- 每个新 token 都要处理历史缓存

### 2. DeltaNet 维护“可写记忆”

你的代码不是简单地累加 $v_tk_t^\top$，而是先预测当前 value：

```python
old_value = decayed_state @ k_t
prediction_error = v_t - old_value
```

然后只把预测误差写入记忆：

```python
state = decayed_state + beta_t * delta
```

其中：

```python
alpha_t
```

负责旧记忆衰减：

$$
S_{t-1} \rightarrow \alpha_t S_{t-1}
$$

而：

```python
beta_t
```

负责当前信息写入强度：

$$
\text{new information} \rightarrow \beta_t
$$

这使得模型可以学习：

- 哪些历史信息应该保留；
- 哪些历史信息应该遗忘；
- 当前 token 是否应该覆盖旧记忆；
- 哪些 key-value 关系值得写入状态。

因此它比普通线性注意力的固定累加：

$$
S_t=S_{t-1}+v_tk_t^\top
$$

更灵活。

### 3. 它具有一定的“擦除和覆盖”能力

普通线性注意力如果只是累加，旧信息会不断叠加：

$$
S_t = \sum_{i=1}^{t}v_i k_i^\top
$$

时间长了容易混入大量无关历史。

Delta rule 会根据预测误差更新：

$$
v_t-S_{t-1}k_t
$$

如果当前记忆已经能正确预测 $v_t$，误差就小，更新也小。

如果预测错误，模型就会明显修改相关方向的记忆。这类似于一种在线纠错机制。

### 4. Gated DeltaNet 允许记忆按 token 衰减

加入 $\alpha_t$ 后：

$$
S_t
=
\alpha_tS_{t-1}
+
\beta_t
\left(
v_t-\alpha_tS_{t-1}k_t
\right)k_t^\top
$$

它可以根据 token 内容动态调整记忆寿命：

- $\alpha_t$ 接近 1：保留更多旧记忆；
- $\alpha_t$ 较小：快速遗忘旧记忆；
- $\beta_t$ 较大：强力写入当前信息；
- $\beta_t$ 较小：弱写入，避免破坏已有记忆。

这对流式数据和长上下文尤其有用。

## 但它也有明显限制

Gated DeltaNet 的状态是一个固定大小的矩阵：

```text
[value_dim, head_dim]
```

因此它不能像 MHA 一样无限精确地保存每一个历史 token。

对于下面这类任务，标准 MHA 可能更有优势：

```text
“请准确找出 50,000 个 token 之前出现的某个字符串”
“比较两个相距很远的精确位置”
“复制一个很长的原文片段”
```

这也是为什么实际模型常采用混合架构：

```text
局部/部分层：Gated DeltaNet 或其他线性注意力
关键层：标准 MHA、GQA 或 MLA
```

线性注意力负责高效维护长期状态，标准注意力负责精确检索。两者组合通常比单独使用一种机制更稳妥。

## 最后区分三种“省”

| 机制 | 主要节省 |
|---|---|
| GQA/MQA | K/V 投影参数、KV cache |
| MLA | KV cache，尤其是长上下文推理显存 |
| Gated DeltaNet | 序列长度相关的计算量和 KV cache |
| MoE | 每个 token 的激活计算量，不一定减少总参数 |

所以针对你当前这份实现，最准确的结论是：

> 它本身没有通过 `q_proj/k_proj/v_proj` 减少参数；它通过固定大小的递归状态，避免保存随序列增长的 KV cache，并把注意力计算从二次序列复杂度变成近似线性。它可能比 MHA 更适合长上下文和流式场景，但不是所有任务上的效果都必然更好。

再逐步加入 RoPE、RMSNorm、SwiGLU、GQA/MLA，以及最后的 MoE。