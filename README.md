# MoE layer placement

This suite checks `aflah02:moe_layer_indices` at local revision `d471846`. The two feature patches from `e481e19` were rebased onto EleutherAI `main` at `84d34eb`. The suite exercises the YAML loader, the launcher-to-worker argument round trip, construction of real decoder blocks, and two optimizer updates on synthetic tokens. [Published feature source](https://github.com/aflah02/gpt-neox/tree/e481e1902d51eaa54a9032dec9e05f42206f43b1) · [Upstream base](https://github.com/EleutherAI/gpt-neox/tree/84d34eb23b10cc41d36524cc6b0931d9adadc6f6)

## H100 results

Seven of eleven GPU cases passed every assertion, and the interval parity check passed. Two Transformer Engine cases completed training but failed the router-input check. Two GMLP cases failed during the forward pass. The configuration suite passed 31 of 34 tests. The full runner exits with status 1 on this revision. [Case summary](runs/20261201T211629Z-XoIYS0/summary.tsv) · [Configuration results](runs/20261201T211629Z-XoIYS0/config.xml)

Explicit placement worked in the four-layer test model. With `moe_expert_interval: 2` and `moe_layer_indices: [3, 0]`, layers 0 and 3 contained real dropless expert MLPs and both received optimizer updates. Layers 1 and 2 contained dense MLPs. With one expert, all four layers stayed dense even with a stale index of 99. [Explicit model](runs/20261201T211629Z-XoIYS0/explicit-rank0.json) · [Dense model](runs/20261201T211629Z-XoIYS0/dense-rank0.json)

With two pipeline stages, stage 0 owned decoder layers 0–2 and trained the expert at 0. Stage 1 owned decoder layer 3 and trained its expert. With two tensor-parallel ranks, both ranks built experts at 0 and 3 and updated their local expert weights. [Pipeline stage 0](runs/20261201T211629Z-XoIYS0/pp2-rank0.json) · [Pipeline stage 1](runs/20261201T211629Z-XoIYS0/pp2-rank1.json) · [Tensor rank 0](runs/20261201T211629Z-XoIYS0/tp2-rank0.json) · [Tensor rank 1](runs/20261201T211629Z-XoIYS0/tp2-rank1.json)

The legacy interval of two and the equivalent explicit list `[2, 0]` produced exactly the same two losses and final parameter digest. The run used synthetic data on H100 PCIe GPUs, with PyTorch `2.3.0a0+ebedce2` and DeepSpeed `0.16.5+0c91f204`. [Parity check](runs/20261201T211629Z-XoIYS0/parity.log) · [All case exit codes](runs/20261201T211629Z-XoIYS0/summary.tsv) · [Image ID](runs/20261201T211629Z-XoIYS0/image.txt)

## Review findings

**Transformer Engine skips post-attention normalization in selected expert layers.** On a sequential-residual model with `te_layernorm_mlp: true`, each selected layer sends the raw residual to its router. Dense layers use a fused MLP that owns a LayerNorm. The expert MLP has no internal norm, and the transformer skips its separate LayerNorm whenever the global TE flag is set. Training still produces finite losses. The same failure occurs with the older interval selector, and the faulty normalization path is present on upstream `main`. Choosing the fused path per layer would preserve normalization when the actual MLP is an expert block. [Explicit-list measurements](runs/20261201T211629Z-XoIYS0/te_explicit-rank0.json) · [Interval control](runs/20261201T211629Z-XoIYS0/te_interval-rank0.json) · [Native control](runs/20261201T211629Z-XoIYS0/explicit-rank0.json) · [Upstream forward pass](https://github.com/EleutherAI/gpt-neox/blob/84d34eb23b10cc41d36524cc6b0931d9adadc6f6/megatron/model/transformer.py#L1521)

**Malformed YAML produces an internal exception.** Setting `moe_layer_indices` to the integer `1`, the string `"1,3"`, or the mapping `{1: 3}` raises `AttributeError: type object 'list' has no attribute '__origin__'`. The generic type checker inspects `list.__origin__` before the field validator runs. Guarding that lookup with `typing.get_origin` and reporting the field name and expected type would give users an actionable error. All 20 tests in the branch's argument-loading file passed, including the five for this feature. Of the 14 added YAML checks, 11 passed and these three failed. [Pytest results and tracebacks](runs/20261201T211629Z-XoIYS0/config.log)

**The hybrid GMLP forward pass fails when the test microbatch is smaller than the sequence length.** The model correctly built decoder positions 0–3 as MoE, GMLP, dense, MoE. The GMLP then tried to multiply a `512 × 16` input with a `2 × 2` gate. Its spatial gating unit reads the batch axis before transposing the input and uses that value to slice its sequence projection. Disabling MoE entirely reproduced the same error with a microbatch of two and sequence length 16. This code is present in upstream `main`. [Mixed model traceback](runs/20261201T211629Z-XoIYS0/hybrid.log) · [Dense control](runs/20261201T211629Z-XoIYS0/hybrid_dense.log) · [Upstream GMLP](https://github.com/EleutherAI/gpt-neox/blob/84d34eb23b10cc41d36524cc6b0931d9adadc6f6/megatron/model/gmlp.py#L74)

With both microbatch size and sequence length set to 16, the same mixed model completed two updates and both selected expert weights changed. [Equal-dimension GMLP control](runs/20261201T211629Z-XoIYS0/hybrid_equal_axes-rank0.json)

**The project README omits the expert-count prerequisite.** Its example sets `moe_num_experts: 1`, then the new paragraph says every layer uses MoE by default. The default count is one and the selector returns immediately in that case. The default interval selects every eligible transformer layer once the expert count exceeds one. [Project README](https://github.com/aflah02/gpt-neox/blob/e481e1902d51eaa54a9032dec9e05f42206f43b1/README.md#mixture-of-experts) · [Selector](https://github.com/aflah02/gpt-neox/blob/e481e1902d51eaa54a9032dec9e05f42206f43b1/megatron/model/transformer.py#L1265)

## How layer selection works

The decoder enumerates layers from zero before DeepSpeed partitions the pipeline. Each transformer block receives that global index. With more than one expert, an explicit list selects exactly its members. Omitting the list or setting it to YAML `null` uses `moe_expert_interval`, starting at index zero. With one expert, transformer layers use dense MLPs. In a hybrid model the index still counts every decoder position, including non-transformer blocks. [Decoder construction](https://github.com/aflah02/gpt-neox/blob/e481e1902d51eaa54a9032dec9e05f42206f43b1/megatron/model/gpt2_model.py#L270) · [Configuration validation](https://github.com/aflah02/gpt-neox/blob/e481e1902d51eaa54a9032dec9e05f42206f43b1/megatron/neox_arguments/arguments.py#L216)

For example, these settings select the first and last layers of a four-layer model. The default for `moe_num_experts` is one, so a model using just the index list and the defaults is dense.

```yaml
num_layers: 4
moe_num_experts: 2
moe_layer_indices: [3, 0]
```

## Running the checks

Run from the GPT-NeoX checkout containing the feature. If installing the suite there for the first time, clone it into the path used by the launcher.

```bash
git clone https://github.com/aflah02/MoE_Layer_Indices-Testing-NeoX logs/moe_layer_indices_testing
```

The full run uses two CUDA GPUs, Docker with NVIDIA support, and the local `gpt-neox:te` image. The image or a `moe_packages/` directory in this suite must provide compatible MegaBlocks, grouped GEMM, and STK extensions. The launcher also searches the neighboring `weight_decay_exclude_testing/moe_packages/` directory. The recorded run used those extensions, built for H100 and Python 3.10. [MoE dependency build instructions](https://github.com/aflah02/Granular_Weight_Decay_Testing-NeoX/blob/a4675c79aec453efde6bef9e7ae8fcb3421ce682/README.md#running-the-suite)

```bash
bash logs/moe_layer_indices_testing/run.sh
```

Pass case names to run a subset. For example, the first command checks configuration, and the second compares equivalent placements on physical GPU 1.

```bash
bash logs/moe_layer_indices_testing/run.sh config
GPU_DEVICES=1 bash logs/moe_layer_indices_testing/run.sh interval equivalent
```

The launcher prints a fresh directory under `runs/`. Each invocation records the checkout revision, GPU information, per-case exit codes, and raw logs. Configuration tests also produce JUnit XML. Training cases save the YAML and each rank's decoder layout, losses, expert-weight changes, router-input measurements, and final parameter digest. A failed assertion gives the runner a nonzero exit status after the remaining cases finish.

## What the checks measure

| Cases | Assertion |
| --- | --- |
| `config` | Runs the branch's full argument-loading test file. Additional YAML tests cover invalid entries, duplicates, both boundaries, malformed containers, and all four unsupported hybrid layer types. |
| `explicit`, `dense`, `hybrid` | Checks actual MLP classes with an unsorted index list, a dense model with a stale index, and a GMLP interleaved with transformers. |
| `hybrid_dense`, `hybrid_equal_axes` | Repeats the GMLP case with all experts disabled and with the explicit selector at equal sequence length and microbatch size. |
| `interval`, `equivalent` | Compares interval 2 with explicit indices `[2, 0]` using identical seeds and batches. Both losses and the SHA-256 digest of the final named parameters must match exactly. |
| `pp2`, `tp2` | Checks disjoint global decoder positions across two pipeline stages and the full placement on both tensor-parallel ranks. Expert weights must change on each owning rank. |
| `te_explicit`, `te_interval` | Checks the actual input of each Sinkhorn router with fused Transformer Engine LayerNormMLP enabled. The interval case exercises the pre-existing selection path. |

Every training case uses a four-layer BF16 model with hidden size 64, two microbatches per update, zero dropout, and zero weight decay. The tests check that both updates finish with finite loss and that every selected layer's local expert input-weight matrix changes. On its first forward pass, each router is compared with an independent LayerNorm of the reconstructed post-attention residual, before any parameter update. [Base configuration](base.yml) · [GPU checks](train_check.py) · [YAML checks](test_config.py)
