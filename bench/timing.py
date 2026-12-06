#!/usr/bin/env python3
"""Standalone timing & profiling runner for fastMRI E2E-VarNet on 1x A800-80GB."""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stanford_knee_data import StanfordKneeVarNetDataset


def _math_mode_snapshot() -> dict:
    b = torch.backends
    out = {}
    for k, fn in (
        ("matmul.allow_tf32", lambda: b.cuda.matmul.allow_tf32),
        ("cudnn.allow_tf32", lambda: b.cudnn.allow_tf32),
        ("float32_matmul_precision", torch.get_float32_matmul_precision),
        ("cudnn.deterministic", lambda: b.cudnn.deterministic),
        ("cudnn.benchmark", lambda: b.cudnn.benchmark),
        ("deterministic_algorithms", torch.are_deterministic_algorithms_enabled),
    ):
        try:
            out[k] = fn()
        except Exception:
            pass
    return out


def _dynamo_frames_total() -> int:
    try:
        import torch._dynamo.utils as du
        return int(du.counters.get("frames", {}).get("total", 0))
    except Exception:
        return 0


def _collate_varnet(samples):
    masked_kspace = torch.stack([x.masked_kspace for x in samples], dim=0).contiguous()
    mask = torch.stack([x.mask for x in samples], dim=0).contiguous()
    num_low_freqs = torch.tensor([int(x.num_low_frequencies) for x in samples], dtype=torch.long)
    target = torch.stack([x.target for x in samples], dim=0).contiguous()
    max_value = torch.tensor([float(x.max_value) for x in samples], dtype=torch.float32)
    return masked_kspace, mask, num_low_freqs, target, max_value


def _collect_fingerprint(args, cand_env: dict) -> dict:
    gpu_uuid = None
    gpu_name = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        gpu_uuid = str(getattr(props, "uuid", ""))
    return {
        "dataset_name": "MRIData-Stanford-Knee-3D-FSE",
        "model_variant": args.model_variant,
        "num_cascades": int(args.num_cascades),
        "chans": int(args.chans),
        "sens_chans": int(args.sens_chans),
        "batch_size": int(args.batch_size),
        "warmup": int(args.warmup),
        "window": int(args.window),
        "repeats": int(args.repeats),
        "mode": args.mode,
        "gpu_name": gpu_name,
        "gpu_uuid": gpu_uuid,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "python": platform.python_version(),
        "math_mode": _math_mode_snapshot(),
        "candidate_environment": dict(sorted(cand_env.items())),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--model-variant", default="E2E-VarNet-12")
    p.add_argument("--num-cascades", type=int, default=12)
    p.add_argument("--pools", type=int, default=4)
    p.add_argument("--chans", type=int, default=18)
    p.add_argument("--sens-pools", type=int, default=4)
    p.add_argument("--sens-chans", type=int, default=8)
    p.add_argument("--mask-type", default="equispaced_fraction")
    p.add_argument("--center-fractions", nargs="+", type=float, default=[0.08])
    p.add_argument("--accelerations", nargs="+", type=int, default=[4])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--mode", choices=("time", "profile", "nsys"), default="time")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--profile-iters", type=int, default=5)
    p.add_argument("--out-json", required=True)
    p.add_argument("--trace-out", default="")
    p.add_argument("--ops-out", default="")
    p.add_argument("--cand-env-json", default="{}")
    p.add_argument("--allow-partial", action="store_true")
    args = p.parse_args()

    t_proc_start = time.perf_counter()
    cand_env = json.loads(args.cand_env_json)

    repo_str = str(Path(args.repo).resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    import fastmri
    from fastmri.data.subsample import create_mask_for_mask_type
    from fastmri.data.transforms import VarNetDataTransform, center_crop_to_smallest
    from fastmri.models import VarNet

    torch.manual_seed(0)
    np.random.seed(0)

    model = VarNet(
        num_cascades=args.num_cascades,
        sens_chans=args.sens_chans,
        sens_pools=args.sens_pools,
        chans=args.chans,
        pools=args.pools,
        mask_center=True,
    ).cuda()
    criterion = fastmri.SSIMLoss().cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    mask_func = create_mask_for_mask_type(args.mask_type, args.center_fractions, args.accelerations)
    mask_func.rng = np.random.RandomState(0)
    tf = VarNetDataTransform(mask_func=mask_func, use_seed=False)
    ds = StanfordKneeVarNetDataset(
        data_root=args.data_root,
        split=args.split,
        transform=tf,
        allow_partial=bool(args.allow_partial),
    )

    gen = torch.Generator()
    gen.manual_seed(0)
    train_loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=_collate_varnet,
        generator=gen,
    )

    def infinite_batches():
        while True:
            for b in train_loader:
                yield b

    dl = infinite_batches()

    def run_step(batch):
        model.train()
        masked_kspace, mask, num_low_freqs, target, max_value = batch
        masked_kspace = masked_kspace.cuda(non_blocking=True)
        mask = mask.cuda(non_blocking=True)
        num_low_freqs_val = int(num_low_freqs[0].item()) if torch.is_tensor(num_low_freqs) else int(num_low_freqs)
        target = target.cuda(non_blocking=True)
        max_value = max_value.cuda(non_blocking=True)

        optimizer.zero_grad()
        output = model(masked_kspace, mask, num_low_freqs_val)
        tgt, out = center_crop_to_smallest(target, output)
        loss = criterion(out.unsqueeze(1), tgt.unsqueeze(1), data_range=max_value)
        loss.backward()
        optimizer.step()
        return loss

    # Warmup
    t_first_step = None
    for i in range(args.warmup):
        batch = next(dl)
        _ = run_step(batch)
        if i == 0:
            torch.cuda.synchronize()
            t_first_step = time.perf_counter() - t_proc_start
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    frames_before_windows = _dynamo_frames_total()
    window_s = []
    dl_wait_s = []
    iter_s = []

    if args.mode == "time":
        for _rep in range(args.repeats):
            torch.cuda.synchronize()
            w_start = time.perf_counter()
            w_dl = 0.0
            for _step in range(args.window):
                t0 = time.perf_counter()
                batch = next(dl)
                t1 = time.perf_counter()
                w_dl += (t1 - t0)
                _ = run_step(batch)
            torch.cuda.synchronize()
            w_end = time.perf_counter()
            window_s.append(round(w_end - w_start, 6))
            dl_wait_s.append(round(w_dl, 6))
    elif args.mode == "profile":
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        ) as prof:
            for _step in range(args.profile_iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                batch = next(dl)
                _ = run_step(batch)
                torch.cuda.synchronize()
                iter_s.append(round(time.perf_counter() - t0, 6))
                prof.step()
        if args.trace_out:
            prof.export_chrome_trace(args.trace_out)
        if args.ops_out:
            tbl = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
            Path(args.ops_out).write_text(tbl + "\n")
    elif args.mode == "nsys":
        torch.cuda.cudart().cudaProfilerStart()
        for step in range(args.profile_iters):
            torch.cuda.nvtx.range_push(f"iter_{step}")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            batch = next(dl)
            _ = run_step(batch)
            torch.cuda.synchronize()
            iter_s.append(round(time.perf_counter() - t0, 6))
            torch.cuda.nvtx.range_pop()
        torch.cuda.cudart().cudaProfilerStop()

    frames_after_windows = _dynamo_frames_total()
    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_resv = int(torch.cuda.max_memory_reserved())
    wall_s = time.perf_counter() - t_proc_start

    result = {
        "status": "ok",
        "mode": args.mode,
        "window_s": window_s,
        "dl_wait_s": dl_wait_s,
        "total_s": round(sum(window_s), 6) if window_s else round(sum(iter_s), 6),
        "iterations_timed": int(args.window * args.repeats) if args.mode == "time" else int(args.profile_iters),
        "s_per_iteration": (
            round(sum(window_s) / (args.window * args.repeats), 6)
            if window_s
            else (round(sum(iter_s) / max(len(iter_s), 1), 6) if iter_s else None)
        ),
        "iter_s": iter_s,
        "dynamo_frames_before": frames_before_windows,
        "dynamo_frames_after": frames_after_windows,
        "recompiled_in_window": bool(frames_after_windows > frames_before_windows),
        "peak_memory_allocated_gib": round(peak_alloc / (1024**3), 3),
        "peak_memory_reserved_gib": round(peak_resv / (1024**3), 3),
        "startup_to_first_iteration_s": round(t_first_step or 0.0, 2),
        "process_wall_s": round(wall_s, 2),
        "fingerprint": _collect_fingerprint(args, cand_env),
    }
    Path(args.out_json).write_text(json.dumps(result, indent=1) + "\n")
    ds.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
