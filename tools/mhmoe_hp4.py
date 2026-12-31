"""Run with torchrun on four Ascend 950 devices. See README.md for the input contract."""

import argparse
import csv
import gc
import hashlib
import json
import os
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch import nn

MODALITIES = ((256, 0, 0), (268, 61, 0), (283, 0, 7), (317, 83, 10))
SPLITS = list(map(sum, MODALITIES))
WORLD = len(SPLITS)
WIDTH = 6144
MODES = {
    "bf16": None,
    "mxfp8": {"transformer": {"method": "mxfp8"}},
    "mixed": {"transformer": {"method": "mxfp4"}, "transformer.shared_experts": {"method": "mxfp8"}},
}


def make_pools(capture):
    sizes = list(map(sum, zip(*MODALITIES)))
    if capture is None:
        rng = torch.Generator().manual_seed(42)
        return [torch.randn(n, WIDTH, generator=rng, dtype=torch.float32) for n in sizes]
    with safe_open(capture, framework="pt", device="cpu") as reader:
        x = reader.get_tensor("x")
        assert reader.get_tensor("sizes").tolist() == sizes
        assert x.dtype == torch.bfloat16 and x.shape == (sum(sizes), WIDTH)
        assert torch.isfinite(x).all()
        return x.split(sizes)


def batch(pools, rank, shift, device):
    from vllm_omni.diffusion.models.magi2.modeling import ForwardContext

    src = (rank + shift) % WORLD
    parts = []
    for k, count in enumerate(MODALITIES[src]):
        start = sum(row[k] for row in MODALITIES[:src])
        parts.append(pools[k][start : start + count])
    x = torch.cat(parts).bfloat16().contiguous()
    modality = torch.arange(3).repeat_interleave(torch.tensor(MODALITIES[src])).to(device)
    split = SPLITS[shift:] + SPLITS[:shift]
    ctx = ForwardContext(modality, sum(split), split)
    assert list(ctx.sizes) == list(MODALITIES[src]) and len(x) == split[rank]
    return x.to(device), ctx


def load_pair(base, mode, rank, device):
    from vllm_omni.diffusion.models.magi2 import modeling as mo
    from vllm_omni.diffusion.models.magi2.configuration import Magi2Config
    from vllm_omni.diffusion.models.magi2.layers.npu import mh_moe
    from vllm_omni.diffusion.models.magi2.layers.npu.mh_moe_quant import finalize_mhmoe_weights
    from vllm_omni.diffusion.models.magi2.weight_loading import _online_experts
    from vllm_omni.quantization import build_quant_config

    class Pair(mo.Magi2Transformer):
        def __init__(self):
            nn.Module.__init__(self)
            cfg = Magi2Config()
            spec = MODES[mode]
            mx = _online_experts(build_quant_config(spec)) if spec else None
            assert mx == {"bf16": None, "mxfp8": "mxfp8", "mixed": "mxfp4_mxfp8"}[mode]
            self.config = replace(cfg, moe=replace(cfg.moe, npu_precision_mode=mx))
            hp = mo.Magi2ParallelGroup(dist.group.WORLD, WORLD, rank)
            self.layout = mo.BaseParallel(hp, hp)
            self.block = nn.Module()
            self.block.layers = nn.ModuleList(nn.Module() for _ in range(4))
            for i, block in enumerate(self.layers):
                block.mlp = mo.Magi2MoELayer(self.config, self.layout) if i >= 2 else None

    model = Pair().eval().requires_grad_(False)
    mh_moe.enable_mhmoe_if_available(model)
    names = set(model.state_dict())
    ordinary = sorted(names - set(model.expert_weight_names()))
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]

    def weights():
        for name in ordinary:
            with safe_open(base / index[name], framework="pt", device="cpu") as reader:
                yield name, reader.get_tensor(name)

    loaded = model.load_weights(weights(), expert_checkpoint_dir=str(base))
    assert loaded == names
    finalize_mhmoe_weights(model)
    model.to(device)
    pair = [model.layers[i].mlp for i in (2, 3)]
    for layer in pair:
        assert layer.use_mhmoe
        assert (layer.moe_mlp.head_start, layer.moe_mlp.local_heads) == (rank * 4, 4)
        if mode != "bf16":
            for key in ("gate", "up", "down", "fc1", "fc2"):
                assert getattr(layer, key).numel() and getattr(layer, key + "_scale").numel()
    return pair


def routed(layer, inputs):
    from vllm_omni.diffusion.models.magi2.layers.npu import mh_moe

    x, ctx = inputs
    assert layer.use_mhmoe and layer.moe_mlp._use_npu_experts(x)
    y = mh_moe.fused_mhmoe(layer, x, ctx)
    assert y.shape == x.shape and y.dtype == torch.bfloat16
    return y.cpu().contiguous()


def undo_rotation(layer, rotated, rank, device):
    shifted = routed(layer, rotated)
    pad = torch.zeros(max(SPLITS), WIDTH, device=device, dtype=torch.float32)
    pad[: len(shifted)].copy_(shifted.float())
    gathered = [torch.empty_like(pad) for _ in SPLITS]
    dist.all_gather(gathered, pad)
    return gathered[(rank - 1) % WORLD][: SPLITS[rank]].cpu().bfloat16().contiguous()


def tensors(layer):
    return {**dict(layer.named_parameters()), **dict(layer.named_buffers())}


def bind(layer, source):
    target = tensors(layer)
    assert target.keys() == source.keys()
    for name, dst in target.items():
        src = source[name]
        assert dst.shape == src.shape and dst.dtype == src.dtype and dst.data_ptr() != src.data_ptr()
        dst.data = src
        assert dst.data_ptr() == src.data_ptr()


def digest(x):
    return hashlib.sha256(x.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def metrics(result, ref):
    a, b = result.double().flatten(), ref.double().flatten()
    assert torch.isfinite(a).all() and torch.isfinite(b).all() and a.norm() > 0 and b.norm() > 0
    diff = a - b
    return {
        "cosine_vs_bf16": min(1.0, (a.dot(b) / (a.norm() * b.norm())).item()),
        "relative_l2_vs_bf16": (diff.norm() / b.norm()).item(),
        "mae_vs_bf16": diff.abs().mean().item(),
        "peak_abs_vs_bf16": diff.abs().max().item(),
    }


def replay(base, mode, rank, device, primary, rotated, baseline):
    a, b = load_pair(base, mode, rank, device)
    original = {key: value.detach() for key, value in tensors(a).items()}
    y2, y3 = routed(a, primary), routed(b, primary)
    assert not torch.equal(y2, y3), "The two reference layers must produce distinct outputs"
    bind(a, tensors(b))
    rebound = routed(a, primary)
    bind(a, original)
    restored = routed(a, primary)
    if mode == "bf16":
        baseline.update({2: y2, 3: y3})
    rows = []
    for i, layer, result, check in ((2, a, y2, restored), (3, b, y3, rebound)):
        shifted = undo_rotation(layer, rotated, rank, device)
        row = dict(
            mode=mode,
            rank=rank,
            layer=i,
            rows=len(result),
            rebound_exact=torch.equal(check, result),
            rotated_exact=torch.equal(shifted, result),
            **metrics(result, baseline[i]),
            input_sha256=digest(primary[0]),
            output_sha256=digest(result),
        )
        assert row["rebound_exact"] and row["rotated_exact"], row
        rows.append(row)
    return rows


def summarize(out):
    rows = []
    for rank in range(WORLD):
        part = json.loads((out / f"rank{rank}.json").read_text())
        assert [(r["mode"], r["layer"]) for r in part] == [(mode, i) for mode in MODES for i in (2, 3)]
        assert all(r["rank"] == rank and r["rows"] == SPLITS[rank] for r in part)
        assert len({r["input_sha256"] for r in part}) == 1
        assert all(r["rebound_exact"] and r["rotated_exact"] for r in part)
        rows.extend(part)
    with (out / "mhmoe.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Rebinding {len(rows)}/{len(rows)} exact. Rank rotation {len(rows)}/{len(rows)} exact.")
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode]
        print(
            mode,
            "min cosine",
            min(r["cosine_vs_bf16"] for r in group),
            "max relative L2",
            max(r["relative_l2_vs_bf16"] for r in group),
        )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Released MAGI-2 directory containing base/")
    parser.add_argument("--input", type=Path, help="Optional BF16 capture. Defaults to seeded synthetic rows.")
    parser.add_argument("--out", type=Path, required=True, help="New output directory shared by the four local ranks")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O so that all checks are active.")
    if not (args.model / "base/model.safetensors.index.json").is_file():
        parser.error("Expected base/model.safetensors.index.json under --model")
    if int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != WORLD or int(os.environ.get("WORLD_SIZE", 0)) != WORLD:
        parser.error("Use torchrun --standalone --nproc-per-node=4 on a single node")
    import torch_npu

    os.umask(0o077)
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "4")))
    device = torch.device("npu", rank)
    dist.init_process_group("hccl", timeout=timedelta(minutes=12))
    try:
        assert dist.get_world_size() == WORLD and dist.get_rank() == rank
        if rank == 0:
            args.out.mkdir(parents=True, exist_ok=False)
            print(torch.__version__, torch_npu.__version__, torch.npu.get_device_name(rank))
            print("Input", "capture" if args.input else "synthetic seed 42", flush=True)
        dist.barrier()
        pools = make_pools(args.input)
        primary, rotated = (batch(pools, rank, shift, device) for shift in (0, 1))
        baseline, rows = {}, []
        for mode in MODES:
            rows.extend(replay(args.model / "base", mode, rank, device, primary, rotated, baseline))
            gc.collect()
            torch.npu.synchronize()
            torch.npu.empty_cache()
            dist.barrier()
        (args.out / f"rank{rank}.json").write_text(json.dumps(rows, allow_nan=False))
        dist.barrier()
        if rank == 0:
            summarize(args.out)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
