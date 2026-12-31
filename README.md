# MAGI-2 on Ascend 950PR

[Community PR #13429](https://github.com/vllm-project/vllm-omni/pull/13429) · [Tested production code](https://github.com/Oliver7th/vllm-omni/tree/44bc8899cf50f489efd48fab8d333d4183e575c9) · [Updated tests](https://github.com/Oliver7th/vllm-omni/tree/3170a1addbe335aaa940a8b236b280c6f44b0d58/tests/diffusion/models/magi2)

These samples use the [released MAGI-2 Base BF16 checkpoint](https://huggingface.co/sand-ai/MAGI-2/tree/b2622a9d6c127c66ca73d28a73fdd7050f9e171c). The weight index matches Git object `17c9f38160774cc9c1908d04f560f42f1cbf78c9`. Each run generates 10 seconds of video and stereo audio on the same four Ascend 950PR devices. Subsequent test-only revisions leave the production code unchanged.

> A red fox walks through fresh snow while wind moves the pine branches.

## Timed requests

| Video + audio | Startup (s) | Warmup (s) | Timed request (s) | Denoising (s) | Peak allocated (GiB) | Request speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [BF16](video/bf16.mp4) | 108 | 857.41 | 663.23 | 652.57 | 40.14 | 1.00× |
| [MXFP8](video/mxfp8.mp4) | 2581 | 296.32 | 270.14 | 260.23 | 37.28 | 2.46× |
| [Mixed](video/mixed.mp4) | 646 | 266.61 | 255.25 | 244.29 | 34.28 | 2.60× |

A fresh server handled one warmup and one measured request per mode, in the order MXFP8, mixed and BF16. Startup spans the serve command to the first healthy response. Request time spans the local HTTP call through MP4 delivery. Warmup also includes collecting rank-0 input hashes and saving the final latents. Denoising includes entry and exit of the layer residency context and takes the slowest of four synchronized ranks. Peak allocation is the largest PyTorch NPU allocation peak on any rank during denoising. The request speedup divides the BF16 request time by each mode's request time.

The benchmark used TP1, Ulysses 4, text encoder TP4, tiled VAE parallelism 4 and rank-local distributed layerwise offload with zero resident layers and no weight AllGather. BF16 used memory-mapped checkpoint files with a pinned host cache budget of 16 GiB per rank. Each rank cached 4 of the 40 DiT blocks (13.71 GiB). Both MX runs prepacked all 40 blocks into pinned host memory. No blocks stayed resident on the NPU. Storage contention and cache state varied, particularly during the first server startup. These figures compare the complete serving configurations on one input. Startup includes checkpoint I/O and the full model initialization.

## Decoded media versus BF16

| Per-frame data | Video PSNR (dB) | Video SSIM | Audio cosine | Audio relative L2 |
| --- | ---: | ---: | ---: | ---: |
| [MXFP8](data/mxfp8-vs-bf16.csv) | 20.23 | 0.7523 | 0.9852 | 0.2290 |
| [Mixed](data/mixed-vs-bf16.csv) | 20.33 | 0.7518 | 0.9934 | 0.1218 |

FFmpeg 9.0.2 compared corresponding decoded frames in YUV 4:2:0. Audio metrics compare the decoded stereo PCM samples at the same timestamps. A change of gait, framing or audio phase can change these numbers substantially. They measure similarity to a seeded reference. Assess perceptual quality with the linked videos.

The runs used 1280 × 720 at 25 fps, 16 steps, seed 42 and RainFusion rf_v3 with mix precision and 0.8 sparsity throughout. Each input contained 227,247 valid tokens, padded to 227,248. All 36 MHMoE layers selected MindIE-SD. MXFP8 quantized the routed, shared and modality experts plus QKV and output projections. Mixed changed only the routed experts to MXFP4. Router parameters stayed FP32. Both quantized modes used BF16 split and merge weights.

## Evidence

- [Request measurements and hashes](data/performance.csv), with rank-level records for [BF16](data/bf16.json), [MXFP8](data/mxfp8.json) and [mixed](data/mixed.json). The noise and text hashes came from the warmup. The rank records report the source of each layer's weights as `backing`. The `pinned` flag also covers the staging buffers on the mmap path. Each `step_ms` value measures the corresponding Euler update, including its model call, with a pair of NPU events.
- [Warmup latent comparison](data/latent.json) before decoding, using the final audio and video latents from rank 0.
- [Decoded media checks](data/media.json), including stream durations, continuity, timestamps, format and audio energy.
- [MHMoE layer replay](data/mhmoe.csv). A separate four-rank test sent fixed BF16 red-fox activations through two independently loaded expert layers. The four local video/audio/text counts were (256,0,0), (268,61,0), (283,0,7) and (317,83,10). Rebinding layer 2 to layer 3 and back reproduced each standalone result exactly in 24/24 comparisons. Shifting input batches to their neighboring ranks and restoring the original order also reproduced all 24 outputs exactly. The CSV uses FP64 reductions over saved BF16 output tensors.

## Four-rank MHMoE replay

[Replay script](tools/mhmoe_hp4.py) · [Seed 42 results](data/mhmoe-seed42.csv) · [Captured red fox results](data/mhmoe.csv)

Use a separate installation of [the PR checkout at a78086b](https://github.com/Oliver7th/vllm-omni/tree/a78086b0c2e6251c3931144556d82d8b0a153cf6) with MindIE-SD D512 support for all three modes. Run from the evidence checkout on one host with four available Ascend 950 devices. Set `MODEL_PATH` to the released checkpoint directory containing `base/model.safetensors.index.json`. Each invocation needs a fresh output directory shared by the four local processes.

```bash
export VLLM_TARGET_DEVICE=npu OMP_NUM_THREADS=4 HCCL_CONNECT_TIMEOUT=180
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
torchrun --nproc-per-node=4 --master-addr=127.0.0.1 --master-port=37859 \
  tools/mhmoe_hp4.py --model "$MODEL_PATH" --out ./out/hp4-seed42
```

The script runs BF16, MXFP8 and mixed sequentially on the same inputs. It loads the two MHMoE layers independently from the released weights. Each of the four ranks owns four MHMoE heads. The production [MHMoE path](https://github.com/Oliver7th/vllm-omni/blob/a78086b0c2e6251c3931144556d82d8b0a153cf6/vllm_omni/diffusion/models/magi2/layers/npu/mh_moe.py#L284-L353) calls MindIE-SD `prepare_mhmoe_weights` and `fused_mhmoe`. The test isolates the fused call. It does not time DLO transfers or run the full transformer.

| Rank | Video | Audio | Text | Total |
| --- | ---: | ---: | ---: | ---: |
| 0 | 256 | 0 | 0 | 256 |
| 1 | 268 | 61 | 0 | 329 |
| 2 | 283 | 0 | 7 | 290 |
| 3 | 317 | 83 | 10 | 410 |

The script checks two invariants for each of the 24 mode, layer and rank combinations.

1. Bind layer 2 to layer 3's parameters and buffers, including the packed weights and scales. Check the result against layer 3, restore the original bindings and check against layer 2.
2. Rotate the batches and split sizes by one rank, gather outputs and undo the permutation. Check each result against its original rank.

Both checks require exact equality within each mode. A failed assertion makes the run fail. Rank 0 writes `mhmoe.csv` alongside four JSON files containing metrics and hashes. Cross-precision columns use FP64 reductions against the same layer and rank in BF16. These describe numerical differences without imposing a quality threshold.

The default uses CPU-generated Gaussian inputs with seed 42, cast to BF16. This path needs only the released weights. The original red fox comparison used separate captured hidden states. To test a capture, append `--input /path/to/capture.safetensors` and choose a new `--out`. The file must contain BF16 `x` of shape `[1285, 6144]` grouped by video, audio and text, plus `sizes` equal to `[1124, 144, 17]`. The original capture is excluded. Compare input hashes before comparing output hashes across runs.

We ran both input paths on four Ascend 950PR devices with vLLM 0.35.0, PyTorch 2.13.0+cpu, torch_npu 2.13.0.post1 and MindIE-SD D512. Each input passed 24/24 rebinding checks and 24/24 rank rotation checks. The captured-input rerun on `a78086b` matched all 24 input and output hashes in the original [red fox CSV](data/mhmoe.csv). The maximum difference in reported cosine similarity was below 2.3 × 10⁻¹⁶.

| Input | Mode | Minimum cosine vs BF16 | Maximum relative L2 |
| --- | --- | ---: | ---: |
| Seed 42 | MXFP8 | 0.999135 | 0.041685 |
| Seed 42 | Mixed | 0.990186 | 0.143439 |
| Red fox | MXFP8 | 0.999006 | 0.044639 |
| Red fox | Mixed | 0.992697 | 0.121365 |

## Reproduce

The generation environment used Python 3.12.13, vLLM 0.36.0, vllm-ascend 0.30.0.post2.dev535+gd1b0a62c8.d20261217, PyTorch 2.13.0+cpu, torch_npu 2.13.0.post1+dev20261216, Transformers 5.19.0 and MindIE-SD with D512 and RainFusion kernels. The four ranks passed AllReduce and AllToAll checks before the run. One device reported a degraded interconnect lane. Absolute timings can vary.

To identify the MindIE-SD build used for generation, the SHA-256 digests of `mindiesd/layers/fused_mhmoe.py` and `libcust_opapi.so` were `13b3f4ef29ac7d260ba6fb56d2b10d6f2c37d29ec9a3fe085308984bd0b0368c` and `b1e554114ad789635b2db808af8f207152d08c3e8452c8eb941f49308b7c012f`. The exact package revision was unavailable.

With the selected Omni checkout and the matching MindIE-SD operators installed, set `MODEL_PATH` to the released checkpoint directory. Run the following from this evidence branch. Replace `mxfp8` with `mixed` or `bf16` for each subsequent launch. Stop the server after each pair of requests. Allow up to 7,200 seconds for a cold start and each request. The example sets the worker timeout as well as the HTTP timeouts.

```bash
bash tools/serve.sh mxfp8
# In a second terminal after the server becomes healthy
bash tools/request.sh ./out/mxfp8
```

To recompute the media metrics with Python 3.10+ and FFmpeg 6+ on PATH, run

```bash
python tools/metrics.py --bf16 video/bf16.mp4 --mxfp8 video/mxfp8.mp4 --mixed video/mixed.mp4 --out ./metrics
```

The commands reproduce the input and HTTP timing. The supplied rank timings and input hashes also used an external observer at denoising boundaries. The published data excludes model weights, activation tensors and server logs.
