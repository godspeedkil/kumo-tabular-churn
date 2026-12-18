#!/usr/bin/env bash
# Runs every serving configuration, each in its own process.
set -u

MODE=${1:-full}
CPU_MODELS="logistic-regression lgbm-default lgbm-10 lgbm-100"

serve() {
    local model=$1 device=$2 run=$3
    shift 3

    echo "=== $(date '+%F %T') ${model} ${device} run ${run}"
    if [ "$device" = "cpu" ]; then
        # An empty CUDA_VISIBLE_DEVICES hides the GPU from the process.
        CUDA_VISIBLE_DEVICES="" python -m scripts.serve \
            --model "$model" --device cpu --run "$run" "$@"
    else
        python -m scripts.serve --model "$model" --device cuda --run "$run" "$@"
    fi || echo "FAILED: ${model} ${device} run ${run}"
}

if [ "$MODE" = "smoke" ]; then
    for model in $CPU_MODELS; do
        serve "$model" cpu 0 --smoke
    done
    serve kumo-l cuda 0 --smoke
    serve causilo cuda 0 --smoke
    serve causilo cpu 0 --smoke
    serve kumo-l cpu 0 --smoke
    exit 0
fi

for run in 0 1 2; do
    for model in $CPU_MODELS; do
        serve "$model" cpu "$run"
    done
    serve kumo-l cuda "$run"
    serve causilo cuda "$run"
done

# The foundation models on CPU are the slow runs, so they go last, on
# the test-split batch only.
for run in 0 1 2; do
    serve causilo cpu "$run" --batch-repeats 2 --large-batch-rows 0
    serve kumo-l cpu "$run" --batch-repeats 2 --large-batch-rows 0
done

echo "=== $(date '+%F %T') done"