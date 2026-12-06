"""numerics adapter for fastMRI E2E-VarNet multi-coil knee MRI reconstruction.

Loads the candidate tree's `fastmri` package (`fastmri.models.VarNet`, `fastmri.SSIMLoss`,
`fastmri.data.subsample.create_mask_for_mask_type`, `fastmri.data.transforms.VarNetDataTransform`,
`fastmri.data.transforms.center_crop_to_smallest`), pre-draws deterministic real multi-coil
k-space batches from MRIData-Stanford-Knee-3D-FSE under an isolated RNG stream, and executes
the exact upstream VarNetModule training step (VarNet -> center_crop -> SSIMLoss -> Adam).
"""

import hashlib
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

from bench.stanford_knee_data import StanfordKneeVarNetDataset
from numerics.adapter import Adapter, Objects

WRAPPER_PREFIXES = ("module.", "_orig_mod.", "_checkpoint_wrapped_module.")


def _strip_wrappers(name: str) -> str:
    for p in WRAPPER_PREFIXES:
        name = name.replace(p, "")
    return name


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    while hasattr(model, "_orig_mod") or hasattr(model, "module"):
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
        elif hasattr(model, "module"):
            model = model.module
    return model


def _digest_tensor(t: torch.Tensor) -> bytes:
    arr = t.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(arr)).digest()


def _digest_batch(masked_kspace: torch.Tensor, mask: torch.Tensor, target: torch.Tensor, max_value: torch.Tensor) -> str:
    h = hashlib.sha256()
    for tag, t in (
        (b"k", masked_kspace),
        (b"m", mask),
        (b"t", target),
        (b"v", max_value),
    ):
        h.update(tag)
        h.update(str(t.dtype).encode() + str(tuple(t.shape)).encode())
        h.update(_digest_tensor(t))
    return h.hexdigest()[:16]


def _save_rng_state():
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else None,
    )


def _restore_rng_state(state):
    py_s, np_s, th_s, cu_s = state
    random.setstate(py_s)
    np.random.set_state(np_s)
    torch.set_rng_state(th_s)
    if cu_s is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.set_rng_state_all(cu_s)


def _seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FastMRIAdapter(Adapter):
    name = "fastmri_varnet_stanford_knee"

    def __init__(
        self,
        repo,
        data_root="",
        split="train",
        num_cascades=12,
        pools=4,
        chans=18,
        sens_pools=4,
        sens_chans=8,
        mask_type="equispaced_fraction",
        center_fractions=(0.08,),
        accelerations=(4,),
        batch_size=8,
        lr=3e-4,
        lr_step_size=40,
        lr_gamma=0.1,
        weight_decay=0.0,
        scratch="/tmp",
        variant=None,
        losses_only=False,
        allow_partial=False,
    ):
        self.repo = Path(repo).resolve()
        self.data_root = Path(data_root).resolve()
        self.split = str(split)
        self.num_cascades = int(num_cascades)
        self.pools = int(pools)
        self.chans = int(chans)
        self.sens_pools = int(sens_pools)
        self.sens_chans = int(sens_chans)
        self.mask_type = str(mask_type)
        self.center_fractions = [float(x) for x in center_fractions]
        self.accelerations = [int(x) for x in accelerations]
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.lr_step_size = int(lr_step_size)
        self.lr_gamma = float(lr_gamma)
        self.weight_decay = float(weight_decay)
        self.scratch = Path(scratch)
        if variant not in (None, "tf32_on", "cudnn_bench", "compile_on", "bf16_amp", "lr102"):
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.losses_only = bool(losses_only)
        self.allow_partial = bool(allow_partial)

        self.case = {}
        self.model = None
        self.criterion = None
        self.optimizer = None
        self.scheduler = None
        self.center_crop_fn = None
        self.current_epoch = 0
        self._batches = []
        self._batch_digests = []
        self._last_batch_digest = ""
        self._init_params = None
        self._prev_params = None
        self._last_grad_norm = 0.0
        self._grad_hook_handle = None

    def configure(self, case):
        self.case = dict(case or {})

    def _cleanup_prev(self):
        if self._grad_hook_handle is not None:
            try:
                self._grad_hook_handle.remove()
            except Exception:
                pass
            self._grad_hook_handle = None
        self.model = None
        self.criterion = None
        self.optimizer = None
        self.scheduler = None

    def build(self, seed, golden=False):
        self._cleanup_prev()
        if golden:
            raise NotImplementedError("fp64 golden mode is not used for fastMRI E2E-VarNet")

        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        if torch.are_deterministic_algorithms_enabled():
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        if self.variant == "tf32_on":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        elif self.variant == "cudnn_bench":
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True

        repo_str = str(self.repo)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        import fastmri
        from fastmri.data.subsample import create_mask_for_mask_type
        from fastmri.data.transforms import VarNetDataTransform, center_crop_to_smallest
        from fastmri.models import VarNet

        self.center_crop_fn = center_crop_to_smallest
        self.current_epoch = int(self.case.get("start_epoch", 0))

        _seed_all(seed)
        model = VarNet(
            num_cascades=self.num_cascades,
            sens_chans=self.sens_chans,
            sens_pools=self.sens_pools,
            chans=self.chans,
            pools=self.pools,
            mask_center=True,
        ).cuda()
        if self.variant == "compile_on":
            model = torch.compile(model)
        self.model = model
        self.criterion = fastmri.SSIMLoss().cuda()
        eff_lr = self.lr * (1.02 if self.variant == "lr102" else 1.0)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=eff_lr,
            weight_decay=self.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=self.lr_step_size,
            gamma=self.lr_gamma,
        )

        # Pre-draw deterministic real multi-coil k-space batches under an isolated RNG stream
        saved_rng = _save_rng_state()
        prev_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            data_seed = seed * 100003 + 17
            _seed_all(data_seed)
            mask_func = create_mask_for_mask_type(
                self.mask_type,
                self.center_fractions,
                self.accelerations,
            )
            mask_func.rng = np.random.RandomState(data_seed % (2**32))
            tf = VarNetDataTransform(mask_func=mask_func, use_seed=False)
            ds = StanfordKneeVarNetDataset(
                data_root=self.data_root,
                split=self.split,
                transform=tf,
                allow_partial=self.allow_partial,
            )
            num_steps = int(self.case.get("steps", 2))
            order = list(range(len(ds)))
            random.shuffle(order)
            self._batches = []
            self._batch_digests = []
            cursor = 0
            try:
                for _s in range(num_steps):
                    samples = []
                    for _b in range(self.batch_size):
                        samples.append(ds[order[cursor % len(order)]])
                        cursor += 1
                    masked_kspace = torch.stack([x.masked_kspace for x in samples], dim=0).contiguous()
                    mask = torch.stack([x.mask for x in samples], dim=0).contiguous()
                    num_low_freqs = torch.tensor([int(x.num_low_frequencies) for x in samples], dtype=torch.long)
                    target = torch.stack([x.target for x in samples], dim=0).contiguous()
                    max_value = torch.tensor([float(x.max_value) for x in samples], dtype=torch.float32)
                    self._batches.append((masked_kspace, mask, num_low_freqs, target, max_value))
                    self._batch_digests.append(_digest_batch(masked_kspace, mask, target, max_value))
            finally:
                ds.close()
        finally:
            torch.set_num_threads(prev_threads)
            _restore_rng_state(saved_rng)

        self.model.train()

        if self.losses_only:
            raw_net = _unwrap_model(self.model)
            self._init_params = [p.detach().float().clone() for p in raw_net.parameters()]
            self._prev_params = [p.detach().float().clone() for p in raw_net.parameters()]

            def _pre_opt_hook(opt, *_):
                sq = torch.zeros((), dtype=torch.float64, device="cuda")
                for g in opt.param_groups:
                    for p in g["params"]:
                        if p.grad is not None:
                            gn = p.grad.detach().double()
                            sq = sq + (gn * gn).sum()
                self._last_grad_norm = float(torch.sqrt(sq).cpu())

            self._grad_hook_handle = self.optimizer.register_step_pre_hook(_pre_opt_hook)

    def objects(self):
        raw_net = _unwrap_model(self.model)
        return Objects(
            models={"network": raw_net},
            optimizers={"adam": self.optimizer},
            sync={"network": "replicated"},
            capture_outputs=(),
            count_forwards=False,
        )

    def phases(self):
        return ["train"]

    def set_phase(self, phase, step):
        epoch_every = int(self.case.get("epoch_every", 0) or 0)
        if epoch_every > 0 and step > 0 and step % epoch_every == 0:
            self.current_epoch += 1
            self.scheduler.step()

    def batch(self, step, rank):
        self._last_batch_digest = self._batch_digests[step]
        return self._batches[step]

    def step(self, step, batch):
        self._last_grad_norm = 0.0
        self.model.train()
        masked_kspace, mask, num_low_freqs, target, max_value = batch
        masked_kspace = masked_kspace.cuda(non_blocking=True)
        mask = mask.cuda(non_blocking=True)
        num_low_freqs_val = int(num_low_freqs[0].item()) if torch.is_tensor(num_low_freqs) else int(num_low_freqs)
        target = target.cuda(non_blocking=True)
        max_value = max_value.cuda(non_blocking=True)

        self.optimizer.zero_grad()
        if self.variant == "bf16_amp":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                output = self.model(masked_kspace, mask, num_low_freqs_val)
            tgt, out = self.center_crop_fn(target, output.float())
            loss = self.criterion(out.unsqueeze(1), tgt.unsqueeze(1), data_range=max_value)
        else:
            output = self.model(masked_kspace, mask, num_low_freqs_val)
            tgt, out = self.center_crop_fn(target, output)
            loss = self.criterion(out.unsqueeze(1), tgt.unsqueeze(1), data_range=max_value)
        loss.backward()
        self.optimizer.step()

        res = {"loss": loss.detach()}

        if self.losses_only:
            raw_net = _unwrap_model(self.model)
            step_sq = torch.zeros((), dtype=torch.float64, device="cuda")
            shift_sq = torch.zeros((), dtype=torch.float64, device="cuda")
            abs_sum = torch.zeros((), dtype=torch.float64, device="cuda")
            total_numel = 0
            max_step = torch.zeros((), dtype=torch.float64, device="cuda")
            abs_deltas = []
            new_prev = []
            for p, prev_p, init_p in zip(raw_net.parameters(), self._prev_params, self._init_params):
                cur = p.detach().float()
                d_step = (cur - prev_p).double()
                d_init = (cur - init_p).double()
                step_sq = step_sq + (d_step * d_step).sum()
                shift_sq = shift_sq + (d_init * d_init).sum()
                if d_step.numel() > 0:
                    ad = d_step.abs()
                    abs_sum = abs_sum + ad.sum()
                    total_numel += d_step.numel()
                    max_step = torch.maximum(max_step, ad.max())
                    abs_deltas.append(ad)
                new_prev.append(cur.clone())
            self._prev_params = new_prev

            def _tail_mean(frac: float) -> float:
                th = max_step * frac
                s_v = torch.zeros((), dtype=torch.float64, device="cuda")
                c_v = torch.zeros((), dtype=torch.int64, device="cuda")
                for ad in abs_deltas:
                    m = ad >= th
                    if m.any():
                        s_v = s_v + ad[m].sum()
                        c_v = c_v + m.sum()
                return float((s_v / c_v.clamp_min(1).double()).cpu())

            step_delta_val = float(torch.sqrt(step_sq).cpu())
            shift_val = float(torch.sqrt(shift_sq).cpu())
            mean_step_val = float((abs_sum / max(total_numel, 1)).cpu())
            res["grad_norm"] = torch.tensor(self._last_grad_norm, dtype=torch.float64)
            res["step_delta_norm"] = torch.tensor(step_delta_val, dtype=torch.float64)
            res["param_shift"] = torch.tensor(shift_val, dtype=torch.float64)
            res["mean_step_delta"] = torch.tensor(mean_step_val, dtype=torch.float64)
            res["step_delta_top998"] = torch.tensor(_tail_mean(0.998), dtype=torch.float64)
        return res

    def invariants(self):
        return {
            "batch_digest": self._last_batch_digest,
            "current_epoch": int(self.current_epoch),
            "batch_size": int(self.batch_size),
            "lr": float(self.optimizer.param_groups[0]["lr"]),
            "num_cascades": int(self.num_cascades),
            "accelerations": list(self.accelerations),
            "ssim_win_size": int(self.criterion.win_size),
            "ssim_k1": float(self.criterion.k1),
            "ssim_k2": float(self.criterion.k2),
        }

    def canonical(self, kind, name, tensor):
        clean = _strip_wrappers(name)
        return {clean: tensor.detach().contiguous()}
