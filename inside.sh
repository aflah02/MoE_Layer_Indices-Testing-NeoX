#!/usr/bin/env bash
set -euo pipefail
suite=/checkout/logs/moe_layer_indices_testing
cd "$(mktemp -d)"
cp -a /checkout/megatron .
ln -s /checkout/{configs,tests,train.py,eval_tasks,tools} .
export PYTHONPATH="$PWD:$suite/moe_packages:/checkout/logs/weight_decay_exclude_testing/moe_packages:/checkout"
export GIT_DIR=/checkout/.git GIT_WORK_TREE=/checkout
mkdir -p /tmp/.triton/autotune
nvidia-smi --query-gpu=name,driver_version --format=csv > /results/gpus.csv
cases=("$@")
if (( ${#cases[@]} == 0 )); then
    cases=(config explicit interval equivalent dense hybrid pp2 tp2 te_explicit te_interval hybrid_dense hybrid_equal_axes)
fi
failed=0
printf 'case\texit_code\n' > /results/summary.tsv
for name in "${cases[@]}"; do
    code=0
    if [[ $name == config ]]; then
        python -m pytest -c /checkout/tests/pytest.ini --rootdir=/checkout -p no:cacheprovider \
            /checkout/tests/neox_args/test_neoxargs_load.py "$suite/test_config.py" \
            --junitxml=/results/config.xml -q > /results/config.log 2>&1 || code=$?
    else
        ranks=1
        if [[ $name == pp2 || $name == tp2 ]]; then ranks=2; fi
        torchrun --master-addr=127.0.0.1 --master-port=29500 --nproc-per-node="$ranks" "$suite/train_check.py" "$name" \
            > "/results/$name.log" 2>&1 || code=$?
    fi
    printf '%s\t%s\n' "$name" "$code" | tee -a /results/summary.tsv
    if (( code )); then failed=1; fi
done
if [[ -f /results/interval-rank0.json && -f /results/equivalent-rank0.json ]]; then
    code=0
    python "$suite/check_parity.py" /results > /results/parity.log 2>&1 || code=$?
    printf 'interval_parity\t%s\n' "$code" | tee -a /results/summary.tsv
    if (( code )); then failed=1; fi
fi
exit "$failed"
