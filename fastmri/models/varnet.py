"""
Copyright (c) Facebook, Inc. and its affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import fastmri
from fastmri import opt_config
from fastmri.data import transforms

from .unet import Unet


_SIGN_CACHE = {}


def _get_checkerboard_sign(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (h, w, device, dtype)
    sign = _SIGN_CACHE.get(key)
    if sign is None:
        sh = torch.where((torch.arange(h, device=device) & 1) == 0, 1.0, -1.0).to(dtype).view(1, 1, h, 1)
        sw = torch.where((torch.arange(w, device=device) & 1) == 0, 1.0, -1.0).to(dtype).view(1, 1, 1, w)
        sign = (sh * sw).contiguous()
        _SIGN_CACHE[key] = sign
    return sign


class _ScaleBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float):
        ctx.scale = scale
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out * ctx.scale, None


class NormUnet(nn.Module):
    """
    Normalized U-Net model.

    This is the same as a regular U-Net, but with normalization applied to the
    input before the U-Net. This keeps the values more numerically stable
    during training.
    """

    def __init__(
        self,
        chans: int,
        num_pools: int,
        in_chans: int = 2,
        out_chans: int = 2,
        drop_prob: float = 0.0,
    ):
        """
        Args:
            chans: Number of output channels of the first convolution layer.
            num_pools: Number of down-sampling and up-sampling layers.
            in_chans: Number of channels in the input to the U-Net model.
            out_chans: Number of channels in the output to the U-Net model.
            drop_prob: Dropout probability.
        """
        super().__init__()

        self.unet = Unet(
            in_chans=in_chans,
            out_chans=out_chans,
            chans=chans,
            num_pool_layers=num_pools,
            drop_prob=drop_prob,
        )
        if opt_config.opt_nhwc() or opt_config.opt_triton_in():
            self.unet.to(memory_format=torch.channels_last)

    def complex_to_chan_dim(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w, two = x.shape
        assert two == 2
        return x.permute(0, 4, 1, 2, 3).reshape(b, 2 * c, h, w)

    def chan_complex_to_last_dim(self, x: torch.Tensor) -> torch.Tensor:
        b, c2, h, w = x.shape
        assert c2 % 2 == 0
        c = c2 // 2
        return x.view(b, 2, c, h, w).permute(0, 2, 3, 4, 1).contiguous()

    def norm(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # group norm
        b, c, h, w = x.shape
        x = x.view(b, 2, c // 2 * h * w)

        mean = x.mean(dim=2).view(b, 2, 1, 1)
        std = x.std(dim=2).view(b, 2, 1, 1)

        x = x.view(b, c, h, w)

        return (x - mean) / std, mean, std

    def unnorm(
        self, x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
    ) -> torch.Tensor:
        return x * std + mean

    def pad(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[List[int], List[int], int, int]]:
        _, _, h, w = x.shape
        w_mult = ((w - 1) | 15) + 1
        h_mult = ((h - 1) | 15) + 1
        w_pad = [math.floor((w_mult - w) / 2), math.ceil((w_mult - w) / 2)]
        h_pad = [math.floor((h_mult - h) / 2), math.ceil((h_mult - h) / 2)]
        # TODO: fix this type when PyTorch fixes theirs
        # the documentation lies - this actually takes a list
        # https://github.com/pytorch/pytorch/blob/master/torch/nn/functional.py#L3457
        # https://github.com/pytorch/pytorch/pull/16949
        x = F.pad(x, w_pad + h_pad)

        return x, (h_pad, w_pad, h_mult, w_mult)

    def unpad(
        self,
        x: torch.Tensor,
        h_pad: List[int],
        w_pad: List[int],
        h_mult: int,
        w_mult: int,
    ) -> torch.Tensor:
        return x[..., h_pad[0] : h_mult - h_pad[1], w_pad[0] : w_mult - w_pad[1]]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.shape[-1] == 2:
            raise ValueError("Last dimension must be 2 for complex.")

        # get shapes for unet and normalize
        x = self.complex_to_chan_dim(x)
        x, mean, std = self.norm(x)
        x, pad_sizes = self.pad(x)

        x = self.unet(x)

        # get shapes back and unnormalize
        x = self.unpad(x, *pad_sizes)
        x = self.unnorm(x, mean, std)
        x = self.chan_complex_to_last_dim(x)

        return x

    def forward_complex(self, x_c: torch.Tensor) -> torch.Tensor:
        """Fast path taking complex64 (N, H, W) and returning complex64 (N, H, W)."""
        if opt_config.opt_triton_in() and x_c.is_cuda:
            # Native NHWC + 8-channel-aligned Triton U-Net path
            # view_as_real: (N, H, W, 2) FP32 contiguous
            xr = torch.view_as_real(x_c)
            std, mean = torch.std_mean(xr, dim=(1, 2), correction=1, keepdim=True)
            x_norm = (xr - mean) / std

            _, h, w, _ = x_norm.shape
            w_mult = ((w - 1) | 15) + 1
            h_mult = ((h - 1) | 15) + 1
            need_pad = (h_mult != h) or (w_mult != w)
            if need_pad:
                w_pad = [math.floor((w_mult - w) / 2), math.ceil((w_mult - w) / 2)]
                h_pad = [math.floor((h_mult - h) / 2), math.ceil((h_mult - h) / 2)]
                x_norm = F.pad(x_norm, (0, 0, w_pad[0], w_pad[1], h_pad[0], h_pad[1]))

            if opt_config.opt_fp16():
                act_dtype = torch.float16
            elif opt_config.opt_bf16():
                act_dtype = torch.bfloat16
            else:
                act_dtype = x_norm.dtype
            # Pad channel dim 2 -> 8 in NHWC (last dim) and permute to channels_last (N, 8, H, W)
            x_in = F.pad(x_norm.to(act_dtype), (0, 6)).permute(0, 3, 1, 2)
            if act_dtype == torch.float16:
                x_in = _ScaleBwdFn.apply(x_in, 1.0 / 8192.0)
            x_out = self.unet.forward_triton_nhwc(x_in)
            if act_dtype == torch.float16:
                x_out = _ScaleBwdFn.apply(x_out, 8192.0)
            x_out = x_out.permute(0, 2, 3, 1).float()

            if need_pad:
                x_out = x_out[:, h_pad[0] : h_mult - h_pad[1], w_pad[0] : w_mult - w_pad[1], :]

            x_out = (x_out * std + mean).contiguous()
            return torch.view_as_complex(x_out)

        # view_as_real: (N, H, W, 2) -> permute to (N, 2, H, W) which is already channels_last!
        use_nhwc = opt_config.opt_nhwc()
        if use_nhwc:
            x = torch.view_as_real(x_c).permute(0, 3, 1, 2)
        else:
            x = torch.view_as_real(x_c).permute(0, 3, 1, 2).contiguous()

        std, mean = torch.std_mean(x, dim=(2, 3), correction=1, keepdim=True)
        x = (x - mean) / std

        _, _, h, w = x.shape
        w_mult = ((w - 1) | 15) + 1
        h_mult = ((h - 1) | 15) + 1
        need_pad = (h_mult != h) or (w_mult != w)
        if need_pad:
            w_pad = [math.floor((w_mult - w) / 2), math.ceil((w_mult - w) / 2)]
            h_pad = [math.floor((h_mult - h) / 2), math.ceil((h_mult - h) / 2)]
            x = F.pad(x, w_pad + h_pad)

        if (opt_config.opt_bf16() or opt_config.opt_fp16()) and x.is_cuda:
            amp_dt = torch.float16 if opt_config.opt_fp16() else torch.bfloat16
            with torch.amp.autocast("cuda", dtype=amp_dt):
                x = self.unet(x)
            x = x.float()
        else:
            x = self.unet(x)

        if need_pad:
            x = x[..., h_pad[0] : h_mult - h_pad[1], w_pad[0] : w_mult - w_pad[1]]

        x = x * std + mean
        return torch.view_as_complex(x.permute(0, 2, 3, 1).contiguous())


class SensitivityModel(nn.Module):
    """
    Model for learning sensitivity estimation from k-space data.

    This model applies an IFFT to multichannel k-space data and then a U-Net
    to the coil images to estimate coil sensitivities. It can be used with the
    end-to-end variational network.
    """

    def __init__(
        self,
        chans: int,
        num_pools: int,
        in_chans: int = 2,
        out_chans: int = 2,
        drop_prob: float = 0.0,
        mask_center: bool = True,
    ):
        """
        Args:
            chans: Number of output channels of the first convolution layer.
            num_pools: Number of down-sampling and up-sampling layers.
            in_chans: Number of channels in the input to the U-Net model.
            out_chans: Number of channels in the output to the U-Net model.
            drop_prob: Dropout probability.
            mask_center: Whether to mask center of k-space for sensitivity map
                calculation.
        """
        super().__init__()
        self.mask_center = mask_center
        self.norm_unet = NormUnet(
            chans,
            num_pools,
            in_chans=in_chans,
            out_chans=out_chans,
            drop_prob=drop_prob,
        )

    def chans_to_batch_dim(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        b, c, h, w, comp = x.shape

        return x.view(b * c, 1, h, w, comp), b

    def batch_chans_to_chan_dim(self, x: torch.Tensor, batch_size: int) -> torch.Tensor:
        bc, _, h, w, comp = x.shape
        c = bc // batch_size

        return x.view(batch_size, c, h, w, comp)

    def divide_root_sum_of_squares(self, x: torch.Tensor) -> torch.Tensor:
        return x / fastmri.rss_complex(x, dim=1).unsqueeze(-1).unsqueeze(1)

    def get_pad_and_num_low_freqs(
        self, mask: torch.Tensor, num_low_frequencies: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if num_low_frequencies is None or num_low_frequencies == 0:
            # get low frequency line locations and mask them out
            squeezed_mask = mask[:, 0, 0, :, 0].to(torch.int8)
            cent = squeezed_mask.shape[1] // 2
            # running argmin returns the first non-zero
            left = torch.argmin(squeezed_mask[:, :cent].flip(1), dim=1)
            right = torch.argmin(squeezed_mask[:, cent:], dim=1)
            num_low_frequencies_tensor = torch.max(
                2 * torch.min(left, right), torch.ones_like(left)
            )  # force a symmetric center unless 1
        else:
            num_low_frequencies_tensor = num_low_frequencies * torch.ones(
                mask.shape[0], dtype=mask.dtype, device=mask.device
            )

        pad = (mask.shape[-2] - num_low_frequencies_tensor + 1) // 2

        return pad.type(torch.long), num_low_frequencies_tensor.type(torch.long)

    def forward(
        self,
        masked_kspace: torch.Tensor,
        mask: torch.Tensor,
        num_low_frequencies: Optional[int] = None,
    ) -> torch.Tensor:
        if self.mask_center:
            pad, num_low_freqs = self.get_pad_and_num_low_freqs(
                mask, num_low_frequencies
            )
            masked_kspace = transforms.batched_mask_center(
                masked_kspace, pad, pad + num_low_freqs
            )

        # convert to image space
        images, batches = self.chans_to_batch_dim(fastmri.ifft2c(masked_kspace))

        # estimate sensitivities
        return self.divide_root_sum_of_squares(
            self.batch_chans_to_chan_dim(self.norm_unet(images), batches)
        )

    def forward_tspace(
        self,
        kspace_t: torch.Tensor,
        mask: torch.Tensor,
        num_low_frequencies: Optional[int] = None,
    ) -> torch.Tensor:
        """T-space fast path: takes complex64 kspace_t (B, C, H, W), returns complex64 sens_maps (B, C, H, W)."""
        b, c, h, w = kspace_t.shape
        if self.mask_center:
            cols = torch.arange(w, device=kspace_t.device).view(1, 1, 1, w)
            if num_low_frequencies is None or num_low_frequencies == 0:
                pad, num_low_freqs = self.get_pad_and_num_low_freqs(mask, num_low_frequencies)
                center_mask = (cols >= pad.view(b, 1, 1, 1)) & (cols < (pad + num_low_freqs).view(b, 1, 1, 1))
            else:
                nlf = int(num_low_frequencies)
                pad_i = (w - nlf + 1) // 2
                center_mask = (cols >= pad_i) & (cols < pad_i + nlf)
            center_mask_u = torch.fft.ifftshift(center_mask, dim=-1).to(kspace_t.real.dtype)
            kspace_t = kspace_t * center_mask_u

        images_c = torch.fft.ifftn(kspace_t, dim=(-2, -1), norm="ortho").reshape(b * c, h, w)
        sens_c = self.norm_unet.forward_complex(images_c).view(b, c, h, w)
        rss = (sens_c.real.square() + sens_c.imag.square()).sum(dim=1, keepdim=True).sqrt()
        return sens_c / rss


class VarNet(nn.Module):
    """
    A full variational network model.

    This model applies a combination of soft data consistency with a U-Net
    regularizer. To use non-U-Net regularizers, use VarNetBlock.
    """

    def __init__(
        self,
        num_cascades: int = 12,
        sens_chans: int = 8,
        sens_pools: int = 4,
        chans: int = 18,
        pools: int = 4,
        mask_center: bool = True,
    ):
        """
        Args:
            num_cascades: Number of cascades (i.e., layers) for variational
                network.
            sens_chans: Number of channels for sensitivity map U-Net.
            sens_pools Number of downsampling and upsampling layers for
                sensitivity map U-Net.
            chans: Number of channels for cascade U-Net.
            pools: Number of downsampling and upsampling layers for cascade
                U-Net.
            mask_center: Whether to mask center of k-space for sensitivity map
                calculation.
        """
        super().__init__()

        self.sens_net = SensitivityModel(
            chans=sens_chans,
            num_pools=sens_pools,
            mask_center=mask_center,
        )
        self.cascades = nn.ModuleList(
            [VarNetBlock(NormUnet(chans, pools)) for _ in range(num_cascades)]
        )
        self._compiled_core = None
        self._compiled_mode = None
        self._graph_cache = {}

    def forward(
        self,
        masked_kspace: torch.Tensor,
        mask: torch.Tensor,
        num_low_frequencies: Optional[int] = None,
    ) -> torch.Tensor:
        if (
            opt_config.opt_kspace()
            and masked_kspace.shape[-3] % 2 == 0
            and masked_kspace.shape[-2] % 2 == 0
        ):
            return self._forward_opt(masked_kspace, mask, num_low_frequencies)

        sens_maps = self.sens_net(masked_kspace, mask, num_low_frequencies)
        kspace_pred = masked_kspace.clone()

        for cascade in self.cascades:
            kspace_pred = cascade(kspace_pred, masked_kspace, mask, sens_maps)

        return fastmri.rss(fastmri.complex_abs(fastmri.ifft2c(kspace_pred)), dim=1)

    def _build_center_mask_u(
        self,
        mask: torch.Tensor,
        num_low_frequencies: Optional[int],
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        if not self.sens_net.mask_center:
            return None
        b, _, _, w, _ = mask.shape
        cols = torch.arange(w, device=mask.device).view(1, 1, 1, w)
        if num_low_frequencies is None or num_low_frequencies == 0:
            pad, num_low_freqs = self.sens_net.get_pad_and_num_low_freqs(mask, num_low_frequencies)
            center_mask = (cols >= pad.view(b, 1, 1, 1)) & (cols < (pad + num_low_freqs).view(b, 1, 1, 1))
        else:
            nlf = int(num_low_frequencies)
            pad_i = (w - nlf + 1) // 2
            center_mask = (cols >= pad_i) & (cols < pad_i + nlf)
        return torch.fft.ifftshift(center_mask, dim=-1).to(dtype)

    def _forward_opt_core(
        self,
        masked_kspace: torch.Tensor,
        mask_u: torch.Tensor,
        center_mask_u: Optional[torch.Tensor],
        sign: torch.Tensor,
    ) -> torch.Tensor:
        ref_kspace_t = torch.fft.ifftshift(
            torch.view_as_complex(masked_kspace.contiguous()), dim=(-2, -1)
        ) * sign

        b, c, h, w = ref_kspace_t.shape
        use_lowp = opt_config.opt_bf16() or opt_config.opt_fp16()
        is_fp16 = opt_config.opt_fp16()
        use_cuda_ks = (
            opt_config.opt_cuda_kspace()
            and opt_config.opt_cuda_unet()
            and use_lowp
            and ref_kspace_t.is_cuda
            and (h % 16 == 0)
            and (w % 16 == 0)
            and (c <= 16)
            and (not masked_kspace.requires_grad)
        )

        if use_cuda_ks:
            from fastmri.cuda_ops import (
                cuda_complex_norm_pad8_nograd,
                cuda_dc_update,
                cuda_final_rss,
                cuda_sens_reduce_norm_pad8,
                cuda_sens_reduce_norm_pad8_chain,
                cuda_sens_unnorm_rss_div,
                cuda_unnorm_sens_expand,
                cuda_unnorm_sens_expand_chain,
            )

            unnorm = opt_config.opt_unnorm_fft()
            ifft_norm = "forward" if unnorm else "ortho"
            fft_norm = "backward" if unnorm else "ortho"
            fft_scale = (1.0 / math.sqrt(h * w)) if unnorm else 1.0

            sens_kspace_t = ref_kspace_t * center_mask_u if center_mask_u is not None else ref_kspace_t
            images_c = torch.fft.ifftn(sens_kspace_t, dim=(-2, -1), norm=ifft_norm).reshape(b * c, h, w)
            x_in_s, mean_s, std_s = cuda_complex_norm_pad8_nograd(images_c, fft_scale, is_fp16)
            x_out_s = self.sens_net.norm_unet.unet.forward_triton_nhwc(x_in_s)
            sens_maps_c = cuda_sens_unnorm_rss_div(x_out_s, mean_s, std_s, b, c)

            kspace_pred_t = ref_kspace_t
            use_dsens_chain = opt_config.opt_dsens_chain()
            if use_dsens_chain:
                sens_chain = sens_maps_c
                for cascade in self.cascades:
                    img_c = torch.fft.ifftn(kspace_pred_t, dim=(-2, -1), norm=ifft_norm)
                    x_in, mean_c, std_c, sens_mid = cuda_sens_reduce_norm_pad8_chain(
                        img_c, sens_chain, fft_scale, is_fp16
                    )
                    x_out = cascade.model.unet.forward_triton_nhwc(x_in)
                    exp_c, sens_chain = cuda_unnorm_sens_expand_chain(
                        x_out, mean_c, std_c, sens_mid, -fft_scale
                    )
                    model_term = torch.fft.fftn(exp_c, dim=(-2, -1), norm=fft_norm)
                    kspace_pred_t = cuda_dc_update(
                        kspace_pred_t, ref_kspace_t, model_term, mask_u, cascade.dc_weight, True
                    )
            else:
                for cascade in self.cascades:
                    img_c = torch.fft.ifftn(kspace_pred_t, dim=(-2, -1), norm=ifft_norm)
                    x_in, mean_c, std_c = cuda_sens_reduce_norm_pad8(img_c, sens_maps_c, fft_scale, is_fp16)
                    x_out = cascade.model.unet.forward_triton_nhwc(x_in)
                    exp_c = cuda_unnorm_sens_expand(x_out, mean_c, std_c, sens_maps_c, fft_scale)
                    model_term = torch.fft.fftn(exp_c, dim=(-2, -1), norm=fft_norm)
                    kspace_pred_t = cuda_dc_update(
                        kspace_pred_t, ref_kspace_t, model_term, mask_u, cascade.dc_weight
                    )

            final_img = torch.fft.ifftn(kspace_pred_t, dim=(-2, -1), norm=ifft_norm)
            return cuda_final_rss(final_img, fft_scale)

        # Sensitivity estimation in T-space
        sens_kspace_t = ref_kspace_t * center_mask_u if center_mask_u is not None else ref_kspace_t
        images_c = torch.fft.ifftn(sens_kspace_t, dim=(-2, -1), norm="ortho").reshape(b * c, h, w)
        sens_c = self.sens_net.norm_unet.forward_complex(images_c).view(b, c, h, w)
        rss = (sens_c.real.square() + sens_c.imag.square()).sum(dim=1, keepdim=True).sqrt()
        sens_maps_c = sens_c / rss
        sens_maps_conj_c = sens_maps_c.conj()

        kspace_pred_t = ref_kspace_t
        for cascade in self.cascades:
            kspace_pred_t = cascade.forward_tspace(
                kspace_pred_t, ref_kspace_t, mask_u, sens_maps_c, sens_maps_conj_c
            )

        final_img = torch.fft.ifftn(kspace_pred_t, dim=(-2, -1), norm="ortho")
        return (final_img.real.square() + final_img.imag.square()).sum(dim=1).sqrt()

    def _forward_opt(
        self,
        masked_kspace: torch.Tensor,
        mask: torch.Tensor,
        num_low_frequencies: Optional[int] = None,
    ) -> torch.Tensor:
        h, w = masked_kspace.shape[-3], masked_kspace.shape[-2]
        sign = _get_checkerboard_sign(h, w, masked_kspace.device, masked_kspace.dtype)
        mask_u = torch.fft.ifftshift(mask.squeeze(-1), dim=-1).to(masked_kspace.dtype)
        center_mask_u = self._build_center_mask_u(mask, num_low_frequencies, masked_kspace.dtype)

        compile_mode = opt_config.opt_compile()
        use_cg = opt_config.opt_cudagraph()
        if (compile_mode or use_cg) and masked_kspace.is_cuda:
            # Avoid poisoning compile/cudagraph when a TorchDispatchMode (e.g., dtype tracer) is active
            in_dispatch = False
            try:
                from torch.utils._python_dispatch import _get_current_dispatch_mode
                in_dispatch = _get_current_dispatch_mode() is not None
            except Exception:
                pass
            if not in_dispatch:
                if use_cg and torch.is_grad_enabled() and not masked_kspace.requires_grad:
                    key = (
                        tuple(masked_kspace.shape),
                        masked_kspace.dtype,
                        tuple(mask_u.shape),
                        None if center_mask_u is None else tuple(center_mask_u.shape),
                        self.training,
                    )
                    graphed_core = self._graph_cache.get(key)
                    if graphed_core is None and center_mask_u is not None:
                        class _CoreWrapper(nn.Module):
                            def __init__(self, sens_net, cascades):
                                super().__init__()
                                self.sens_net = sens_net
                                self.cascades = cascades

                            def forward(self, mk, mu, cmu, sg):
                                return VarNet._forward_opt_core(self, mk, mu, cmu, sg)

                        wrapper = _CoreWrapper(self.sens_net, self.cascades)
                        sample_args = (
                            masked_kspace.detach().clone(),
                            mask_u.detach().clone(),
                            center_mask_u.detach().clone(),
                            sign.detach().clone(),
                        )
                        graphed_core = torch.cuda.make_graphed_callables(
                            wrapper, sample_args, num_warmup_iters=3
                        )
                        self._graph_cache[key] = graphed_core
                    if graphed_core is not None:
                        return graphed_core(masked_kspace, mask_u, center_mask_u, sign)
                elif compile_mode:
                    if self._compiled_core is None or self._compiled_mode != compile_mode:
                        if compile_mode == "reduce-overhead":
                            self._compiled_core = torch.compile(
                                self._forward_opt_core, mode="reduce-overhead"
                            )
                        elif compile_mode == "max-autotune-no-cudagraphs":
                            self._compiled_core = torch.compile(
                                self._forward_opt_core, mode="max-autotune-no-cudagraphs"
                            )
                        else:
                            self._compiled_core = torch.compile(
                                self._forward_opt_core, mode="default"
                            )
                        self._compiled_mode = compile_mode
                    if compile_mode == "reduce-overhead":
                        torch.compiler.cudagraph_mark_step_begin()
                    return self._compiled_core(masked_kspace, mask_u, center_mask_u, sign)

        return self._forward_opt_core(masked_kspace, mask_u, center_mask_u, sign)


class VarNetBlock(nn.Module):
    """
    Model block for end-to-end variational network.

    This model applies a combination of soft data consistency with the input
    model as a regularizer. A series of these blocks can be stacked to form
    the full variational network.
    """

    def __init__(self, model: nn.Module):
        """
        Args:
            model: Module for "regularization" component of variational
                network.
        """
        super().__init__()

        self.model = model
        self.dc_weight = nn.Parameter(torch.ones(1))

    def sens_expand(self, x: torch.Tensor, sens_maps: torch.Tensor) -> torch.Tensor:
        return fastmri.fft2c(fastmri.complex_mul(x, sens_maps))

    def sens_reduce(self, x: torch.Tensor, sens_maps: torch.Tensor) -> torch.Tensor:
        return fastmri.complex_mul(
            fastmri.ifft2c(x), fastmri.complex_conj(sens_maps)
        ).sum(dim=1, keepdim=True)

    def forward(
        self,
        current_kspace: torch.Tensor,
        ref_kspace: torch.Tensor,
        mask: torch.Tensor,
        sens_maps: torch.Tensor,
    ) -> torch.Tensor:
        zero = torch.zeros(1, 1, 1, 1, 1).to(current_kspace)
        soft_dc = torch.where(mask, current_kspace - ref_kspace, zero) * self.dc_weight
        model_term = self.sens_expand(
            self.model(self.sens_reduce(current_kspace, sens_maps)), sens_maps
        )

        return current_kspace - soft_dc - model_term

    def forward_tspace(
        self,
        current_kspace_t: torch.Tensor,
        ref_kspace_t: torch.Tensor,
        mask_u: torch.Tensor,
        sens_maps_c: torch.Tensor,
        sens_maps_conj_c: torch.Tensor,
    ) -> torch.Tensor:
        soft_dc = (current_kspace_t - ref_kspace_t) * (mask_u * self.dc_weight)
        img = torch.fft.ifftn(current_kspace_t, dim=(-2, -1), norm="ortho")
        reduced = (img * sens_maps_conj_c).sum(dim=1)
        u_out = self.model.forward_complex(reduced)
        model_term = torch.fft.fftn(u_out.unsqueeze(1) * sens_maps_c, dim=(-2, -1), norm="ortho")
        return current_kspace_t - soft_dc - model_term
