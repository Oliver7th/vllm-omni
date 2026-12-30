#!/usr/bin/env bash
# Launch one configuration at a time with the PR checkout and the released weights.
set -euo pipefail
mode=${1:?Usage: MODEL_PATH=/path/to/MAGI-2 bash tools/serve.sh bf16|mxfp8|mixed}
: "${MODEL_PATH:?Point MODEL_PATH at the MAGI-2 root, including the text encoder and VAEs}"
opts=()
case "$mode" in
  bf16)
    opts=(--custom-pipeline-args '{"magi2_dlo_cache_gib":16}') ;;
  mxfp8)
    opts=(--diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}') ;;
  mixed)
    opts=(--diffusion-quantization-config '{"transformer":{"method":"mxfp4"},"transformer.shared_experts":{"method":"mxfp8"}}') ;;
  *) echo 'Expected bf16, mxfp8 or mixed' >&2; exit 2 ;;
esac

export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_TARGET_DEVICE=npu
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200 VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=7200
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200 HCCL_CONNECT_TIMEOUT=600
vllm serve "$MODEL_PATH" \
  --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port "${PORT:-8000}" --max-num-seqs 1 \
  --diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"precision":"mix","sparsity":0.8}}}' \
  --num-gpus 4 --dtype bfloat16 --enforce-eager \
  --tensor-parallel-size 1 --ulysses-degree 4 --ring-degree 1 \
  --text-encoder-tp-size 4 --vae-patch-parallel-size 4 --vae-parallel-mode tile --vae-use-tiling \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather --dlo-resident-layers 0 \
  "${opts[@]}" \
  --init-timeout 7200 --stage-init-timeout 7200
