from pathlib import Path

import pytest
import yaml

from megatron.neox_arguments import NeoXArgs


def load(tmp_path, **changes):
    config = yaml.safe_load(Path(__file__).with_name("base.yml").read_text())
    config.update(global_num_gpus=1, **changes)
    path = tmp_path / "model.yml"
    path.write_text(yaml.safe_dump(config))
    return NeoXArgs.from_ymls([str(path)])


@pytest.mark.parametrize(
    "indices, message",
    [
        ([], "empty"),
        ([-1], "out of range"),
        ([4], "out of range"),
        ([1, 3, 1], "more than once"),
        ([True], "must contain integers"),
        ([1.0], "must contain integers"),
        (["1"], "must contain integers"),
    ],
)
def test_invalid_list(tmp_path, indices, message):
    with pytest.raises(ValueError, match=message):
        load(tmp_path, moe_layer_indices=indices)


@pytest.mark.parametrize("kind", ["amlp", "gmlp", "rwkv", "mamba"])
def test_hybrid_indices(tmp_path, kind):
    changes = {"attention_config": [[["global", kind], 2]]}
    args = load(tmp_path, moe_layer_indices=[2, 0], **changes)
    assert args.attention_config == ["global", kind, "global", kind]
    with pytest.raises(ValueError, match=rf"3 \({kind}\)"):
        load(tmp_path, moe_layer_indices=[0, 3], **changes)


@pytest.mark.parametrize("indices", [1, "1,3", {1: 3}])
def test_wrong_container_reports_config_error(tmp_path, indices):
    with pytest.raises((ValueError, TypeError)):
        load(tmp_path, moe_layer_indices=indices)
