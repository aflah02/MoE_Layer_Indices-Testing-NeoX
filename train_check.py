"""Run a four-layer language model through the NeoX training step under torchrun."""

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import deepspeed
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml

from megatron import training
from megatron.initialize import initialize_megatron
from megatron.model.gmlp import GMLPBlock
from megatron.model.moe import ParallelDroplessMoE
from megatron.model.transformer import ParallelMLP, ParallelTransformerLayer
from megatron.neox_arguments import NeoXArgs
from megatron.utils import Timers


BASE = Path(__file__).with_name("base.yml")
RESULTS = Path("/results")
EXPLICIT = {"moe_layer_indices": [3, 0]}
HYBRID = {"attention_config": ["global", "gmlp", "global", "global"]}
# Expected module positions are independent of the implementation's selector.
CASES = {
    "explicit": (EXPLICIT, [0, 3]),
    "interval": ({}, [0, 2]),
    "equivalent": ({"moe_layer_indices": [2, 0]}, [0, 2]),
    "dense": ({"moe_layer_indices": [99], "moe_num_experts": 1}, []),
    "hybrid": ({**EXPLICIT, **HYBRID}, [0, 3]),
    "hybrid_dense": ({**HYBRID, "moe_num_experts": 1}, []),
    "hybrid_equal_axes": (
        {**EXPLICIT, **HYBRID, "train_micro_batch_size_per_gpu": 16},
        [0, 3],
    ),
    "pp2": ({**EXPLICIT, "pipe_parallel_size": 2}, [0, 3]),
    "tp2": ({**EXPLICIT, "model_parallel_size": 2}, [0, 3]),
    "te_explicit": ({**EXPLICIT, "te_layernorm_mlp": True}, [0, 3]),
    "te_interval": ({"te_layernorm_mlp": True}, [0, 2]),
}


def load_args(case, changes, rank):
    config = yaml.safe_load(BASE.read_text())
    config.update(changes, global_num_gpus=int(os.environ["WORLD_SIZE"]))
    serialized = yaml.safe_dump(config)
    if rank == 0:
        (RESULTS / f"{case}.yml").write_text(serialized)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.yml"
        path.write_text(serialized)
        launcher = NeoXArgs.from_ymls([str(path)])
    args = NeoXArgs.consume_neox_args(input_args=launcher.get_deepspeed_main_args())
    assert args.moe_layer_indices == config.get("moe_layer_indices")
    args.configure_distributed_args()
    args.build_tokenizer()
    return args


def observe_router_input(layer, result, eps):
    """Reconstruct the first post-attention residual with dropout off and initial LN weights."""
    captured = {}

    def block_input(module, inputs):
        if not result:
            captured["residual"] = inputs[0][0].detach()

    def attention_output(module, inputs, output):
        if not result:
            activation, bias = output
            captured["branch"] = (
                activation.detach() if bias is None else (activation + bias).detach()
            )

    def router_input(module, inputs):
        if not result:
            raw = (captured["residual"] + captured["branch"]).float()
            observed = inputs[0].detach().float()
            normalized = F.layer_norm(raw, (raw.size(-1),), eps=eps)
            result.update(
                raw_max_error=(observed - raw).abs().max().item(),
                normalized_max_error=(observed - normalized).abs().max().item(),
                matches_layernorm=torch.allclose(
                    observed, normalized, atol=0.02, rtol=0.01
                ),
            )
            captured.clear()

    layer.register_forward_pre_hook(block_input)
    layer.attention.register_forward_hook(attention_output)
    layer.mlp.router.register_forward_pre_hook(router_input)


def batches(args, step):
    rng = torch.Generator().manual_seed(4830 + step)
    for _ in range(args.gradient_accumulation_steps):
        shape = (args.train_micro_batch_size_per_gpu, args.seq_length + 1)
        yield {"text": torch.randint(2, 510, shape, generator=rng)}


def model_digest(model):
    digest = hashlib.sha256()
    for name, weight in model.named_parameters():
        digest.update(name.encode())
        digest.update(
            weight.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        )
    return digest.hexdigest()


def main(case):
    changes, expected = CASES[case]
    rank = int(os.environ["RANK"])
    args = load_args(case, changes, rank)
    initialize_megatron(args)
    engine, opt, sched = training.setup_model_and_optimizer(args)[:3]
    engine.train()
    layout, probes, tracked = {}, {}, {}
    for layer in engine.module.modules():
        if isinstance(layer, GMLPBlock):
            layout[layer.layer_number] = "GMLPBlock"
            continue
        if not isinstance(layer, ParallelTransformerLayer):
            continue
        index = layer.layer_number
        mlp = layer.mlp
        layout[index] = type(mlp).__name__
        if isinstance(mlp, ParallelDroplessMoE):
            assert layer.num_experts == 2
            weight = mlp.experts.mlp.w1
            tracked[index] = (weight, weight.detach().clone())
            probes[index] = {}
            observe_router_input(layer, probes[index], args.layernorm_epsilon)
        elif not args.te_layernorm_mlp:
            assert isinstance(mlp, ParallelMLP)

    by_rank = [None] * dist.get_world_size()
    dist.all_gather_object(by_rank, layout)
    if args.pipe_parallel_size == 2:
        indices = [index for stage in by_rank for index in stage]
        assert indices == list(range(args.num_layers)), by_rank
        assert all(set(stage).intersection(expected) for stage in by_rank), by_rank
    else:
        assert all(
            list(stage) == list(range(args.num_layers)) for stage in by_rank
        ), by_rank
    for stage in by_rank:
        for index, kind in stage.items():
            wanted = "ParallelMLP"
            if index in expected:
                wanted = "ParallelDroplessMoE"
            elif args.attention_config[index] == "gmlp":
                wanted = "GMLPBlock"
            elif args.te_layernorm_mlp:
                wanted = "TELayerNormMLP"
            assert kind == wanted, (rank, index, kind, wanted)
    if rank == 0:
        print(f"Verified per-rank decoder layouts: {by_rank}", flush=True)

    losses = []
    for step in (1, 2):
        args.iteration = step - 1
        metrics, skipped = training.train_step(
            args, Timers(False, None, None), batches(args, step), engine, opt, sched
        )
        loss = metrics["lm_loss"].item()
        assert not skipped and math.isfinite(loss) and engine.global_steps == step
        losses.append(loss)

    deltas = {
        i: (weight - before).abs().max().item()
        for i, (weight, before) in tracked.items()
    }
    report = dict(
        case=case,
        rank=rank,
        layout=layout,
        expected_moe=expected,
        losses=losses,
        expert_weight_max_updates=deltas,
        first_router_inputs=probes,
        model_digest=model_digest(engine.module),
        torch=torch.__version__,
        deepspeed=deepspeed.__version__,
        gpu=torch.cuda.get_device_name(),
    )
    (RESULTS / f"{case}-rank{rank}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    assert all(math.isfinite(delta) and delta > 0 for delta in deltas.values()), deltas
    assert all(probe["matches_layernorm"] for probe in probes.values()), probes
    dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1])
