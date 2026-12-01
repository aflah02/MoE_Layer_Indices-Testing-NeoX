# GPT-NeoX issue drafts

## MoE layers silently skip post-attention normalization when `te_layernorm_mlp` is enabled

When `te_layernorm_mlp: true`, the transformer delegates post-attention normalization to the MLP. The dense Transformer Engine MLP includes a LayerNorm. The dropless MoE block has no internal LayerNorm, so its router and experts receive the raw post-attention residual. Training still produces finite losses. This forward path is present in upstream `main` at `84d34eb`. [Upstream transformer forward pass](https://github.com/EleutherAI/gpt-neox/blob/84d34eb23b10cc41d36524cc6b0931d9adadc6f6/megatron/model/transformer.py#L1520-L1534)

**Reproduction.** Run a four-layer BF16 model with the following settings. On its first forward pass, capture the input to each MoE router and compare it with both the raw post-attention residual and an independent LayerNorm of that residual. The interval selector places experts at layers 0 and 2.

```yaml
moe_num_experts: 2
moe_expert_interval: 2
te_layernorm_mlp: true
gpt_j_residual: false
norm: layernorm
```

**Expected behavior.** Each MoE router receives the normalized residual. Dense layers continue to use their fused LayerNormMLP.

**Observed behavior.** On H100, the maximum absolute difference between each router input and its raw residual was exactly zero. Both routers failed the independent LayerNorm comparison. Both optimizer steps completed with finite losses. The legacy interval selector reproduces this with `moe_layer_indices` omitted. [Resolved YAML](https://github.com/aflah02/MoE_Layer_Indices-Testing-NeoX/blob/a656b09c741380407dcb55a37e4a282ddcf8a5c6/runs/20261201T211629Z-XoIYS0/te_interval.yml) · [Router measurements](https://github.com/aflah02/MoE_Layer_Indices-Testing-NeoX/blob/a656b09c741380407dcb55a37e4a282ddcf8a5c6/runs/20261201T211629Z-XoIYS0/te_interval-rank0.json)

## GMLP slices its causal gate using microbatch size instead of sequence length

`SpatialGatingUnit.forward` receives a tensor shaped `[sequence, batch, hidden]`. It reads `x.shape[1]` before transposing the tensor and uses that value to slice the sequence projection. When the microbatch is smaller than the sequence length, the gate is too small and the first forward pass fails. This code is present in upstream `main` at `84d34eb`. [Upstream spatial gating unit](https://github.com/EleutherAI/gpt-neox/blob/84d34eb23b10cc41d36524cc6b0931d9adadc6f6/megatron/model/gmlp.py#L73-L86)

**Reproduction.** Run one training step with a GMLP block, a 16-token sequence, and a microbatch of two. This reproduces with MoE disabled.

```yaml
num_layers: 4
hidden_size: 64
attention_config: [global, gmlp, global, global]
seq_length: 16
train_micro_batch_size_per_gpu: 2
partition_activations: false
moe_num_experts: 1
```

**Expected behavior.** The causal gate uses the 16-token sequence dimension. The forward pass succeeds with a microbatch of two.

**Observed behavior.** The gate is sliced to `2 × 2`. The call to `F.linear` raises `RuntimeError: mat1 and mat2 shapes cannot be multiplied (512x16 and 2x2)`. A mixed MoE/GMLP model reproduced the same error, then completed two updates when both microbatch size and sequence length were set to 16. [Dense reproduction and traceback](https://github.com/aflah02/MoE_Layer_Indices-Testing-NeoX/blob/a656b09c741380407dcb55a37e4a282ddcf8a5c6/runs/20261201T211629Z-XoIYS0/hybrid_dense.log) · [Equal-dimension control](https://github.com/aflah02/MoE_Layer_Indices-Testing-NeoX/blob/a656b09c741380407dcb55a37e4a282ddcf8a5c6/runs/20261201T211629Z-XoIYS0/hybrid_equal_axes-rank0.json)
