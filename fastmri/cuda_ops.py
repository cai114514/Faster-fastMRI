"""Compiled 128-bit vectorized CUDA C++ NHWC & K-space kernels for fastMRI E2E-VarNet."""

from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

_EXT = None


def _get_ext():
    global _EXT
    if _EXT is None:
        csrc = Path(__file__).resolve().parent / "csrc"
        _EXT = load(
            name="fastmri_cuda_ops_ext",
            sources=[str(csrc / "fastmri_ext.cpp"), str(csrc / "fastmri_kernels.cu")],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _EXT


# =============================================================================
# 4A: Vectorized NHWC U-Net ops
# =============================================================================

class _CudaNHWCInstanceNormLeakyReLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, c_real: int, eps: float, neg_slope: float):
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        y, rstd = _get_ext().nhwc_in_lrelu_fwd(x, c_real, eps, neg_slope)
        ctx.save_for_backward(y, rstd)
        ctx.c_real = c_real
        ctx.neg_slope = neg_slope
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        y, rstd = ctx.saved_tensors
        if not dy.is_contiguous(memory_format=torch.channels_last):
            dy = dy.contiguous(memory_format=torch.channels_last)
        dx = _get_ext().nhwc_in_lrelu_bwd(y, dy, rstd, ctx.c_real, ctx.neg_slope)
        return dx, None, None, None


def cuda_nhwc_instance_norm_leaky_relu(
    x: torch.Tensor, c_real: int, eps: float = 1e-5, neg_slope: float = 0.2
) -> torch.Tensor:
    return _CudaNHWCInstanceNormLeakyReLUFn.apply(x, c_real, eps, neg_slope)


class _CudaNHWCConv1x1Out2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        c_pad = x.shape[1]
        c_real = weight.shape[1]
        w_f32 = weight.float().reshape(2, c_real)
        if c_pad > c_real:
            w_pad = F.pad(w_f32, (0, c_pad - c_real)).contiguous()
        else:
            w_pad = w_f32.contiguous()
        b_f32 = bias.float().contiguous()
        y = _get_ext().nhwc_conv1x1_out2_fwd(x, w_pad, b_f32, c_real)
        ctx.save_for_backward(x, w_pad)
        ctx.c_real = c_real
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, w_pad = ctx.saved_tensors
        if not dy.is_contiguous(memory_format=torch.channels_last):
            dy = dy.contiguous(memory_format=torch.channels_last)
        dx, dw_pad, db = _get_ext().nhwc_conv1x1_out2_bwd(x, w_pad, dy, ctx.c_real)
        dw = dw_pad[:, : ctx.c_real].contiguous().view(2, ctx.c_real, 1, 1).to(ctx.w_dtype)
        return dx, dw, db.to(ctx.b_dtype)


def cuda_nhwc_conv1x1_out2(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return _CudaNHWCConv1x1Out2Fn.apply(x, weight, bias)


class _CudaNHWCAvgPool2x2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, c_real: int):
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        ctx.c_real = c_real
        return _get_ext().nhwc_avgpool2x2_fwd(x, c_real)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        if not dy.is_contiguous(memory_format=torch.channels_last):
            dy = dy.contiguous(memory_format=torch.channels_last)
        return _get_ext().nhwc_avgpool2x2_bwd(dy, ctx.c_real), None


def cuda_nhwc_avg_pool2x2(x: torch.Tensor, c_real: int = 0) -> torch.Tensor:
    if c_real <= 0:
        c_real = x.shape[1]
    return _CudaNHWCAvgPool2x2Fn.apply(x, c_real)


class _CudaConv3x3Ci2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, co_pad: int):
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        y = _get_ext().conv3x3_ci2_fwd(x, weight, co_pad)
        ctx.save_for_backward(x, weight)
        ctx.co_pad = co_pad
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, weight = ctx.saved_tensors
        if not dy.is_contiguous(memory_format=torch.channels_last):
            dy = dy.contiguous(memory_format=torch.channels_last)
        need_dx = ctx.needs_input_grad[0]
        dx, dw = _get_ext().conv3x3_ci2_bwd(x, weight, dy, ctx.co_pad, need_dx)
        return (dx if need_dx else None), dw, None


def cuda_conv3x3_ci2(x: torch.Tensor, weight: torch.Tensor, co_pad: int) -> torch.Tensor:
    return _CudaConv3x3Ci2Fn.apply(x, weight, co_pad)


class _CudaCastPadWeightFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight: torch.Tensor, d0_pad: int, d1_pad: int, is_fp16: bool):
        ctx.d0_r = weight.shape[0]
        ctx.d1_r = weight.shape[1]
        return _get_ext().cast_pad_weight_fwd(weight, d0_pad, d1_pad, is_fp16)

    @staticmethod
    def backward(ctx, dw_pad: torch.Tensor):
        dw = _get_ext().unpad_cast_unscale_weight_bwd(dw_pad, ctx.d0_r, ctx.d1_r)
        return dw, None, None, None


def cuda_cast_pad_weight(
    weight: torch.Tensor, d0_pad: int, d1_pad: int, is_fp16: bool
) -> torch.Tensor:
    return _CudaCastPadWeightFn.apply(weight, d0_pad, d1_pad, is_fp16)


class _CudaNHWCCatPadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, ca_real: int, cb_real: int, co_pad: int):
        if not a.is_contiguous(memory_format=torch.channels_last):
            a = a.contiguous(memory_format=torch.channels_last)
        if not b.is_contiguous(memory_format=torch.channels_last):
            b = b.contiguous(memory_format=torch.channels_last)
        out = _get_ext().nhwc_cat_pad_fwd(a, b, ca_real, cb_real, co_pad)
        ctx.meta = (a.shape[1], b.shape[1], ca_real, cb_real)
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        ca_pad, cb_pad, ca_real, cb_real = ctx.meta
        if not do.is_contiguous(memory_format=torch.channels_last):
            do = do.contiguous(memory_format=torch.channels_last)
        da, db = _get_ext().nhwc_cat_pad_bwd(do, ca_pad, cb_pad, ca_real, cb_real)
        return da, db, None, None, None


def cuda_nhwc_cat_pad(
    a: torch.Tensor, b: torch.Tensor, ca_real: int, cb_real: int, co_pad: int
) -> torch.Tensor:
    return _CudaNHWCCatPadFn.apply(a, b, ca_real, cb_real, co_pad)


# =============================================================================
# 4B: Fused K-space, Sensitivity, NormUnet & DC Update ops
# =============================================================================

class _CudaSensReduceNormPad8Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, img_c: torch.Tensor, sens_c: torch.Tensor, scale: float, is_fp16: bool):
        img_c = img_c.contiguous()
        sens_c = sens_c.contiguous()
        x_in, mean, st, red_c = _get_ext().sens_reduce_norm_pad8_fwd(img_c, sens_c, scale, is_fp16)
        ctx.save_for_backward(img_c, sens_c, red_c, mean, st)
        ctx.scale = scale
        return x_in, mean, st

    @staticmethod
    def backward(ctx, dx_in: torch.Tensor, d_mean: torch.Tensor, d_std: torch.Tensor):
        img_c, sens_c, red_c, mean, st = ctx.saved_tensors
        if not dx_in.is_contiguous(memory_format=torch.channels_last):
            dx_in = dx_in.contiguous(memory_format=torch.channels_last)
        if d_mean is None:
            d_mean = torch.zeros_like(mean)
        else:
            d_mean = d_mean.contiguous()
        if d_std is None:
            d_std = torch.zeros_like(st)
        else:
            d_std = d_std.contiguous()
        d_img, d_sens = _get_ext().sens_reduce_norm_pad8_bwd(
            img_c, sens_c, red_c, dx_in, mean, st, d_mean, d_std, ctx.scale, None
        )
        return d_img, d_sens, None, None


def cuda_sens_reduce_norm_pad8(
    img_c: torch.Tensor, sens_c: torch.Tensor, scale: float = 1.0, is_fp16: bool = False
):
    return _CudaSensReduceNormPad8Fn.apply(img_c, sens_c, scale, is_fp16)


class _CudaSensReduceNormPad8ChainFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, img_c: torch.Tensor, sens_c: torch.Tensor, scale: float, is_fp16: bool):
        img_c = img_c.contiguous()
        sens_c = sens_c.contiguous()
        x_in, mean, st, red_c = _get_ext().sens_reduce_norm_pad8_fwd(img_c, sens_c, scale, is_fp16)
        ctx.save_for_backward(img_c, sens_c, red_c, mean, st)
        ctx.scale = scale
        return x_in, mean, st, sens_c.view_as(sens_c)

    @staticmethod
    def backward(ctx, dx_in: torch.Tensor, d_mean: torch.Tensor, d_std: torch.Tensor, d_sens_in):
        img_c, sens_c, red_c, mean, st = ctx.saved_tensors
        if not dx_in.is_contiguous(memory_format=torch.channels_last):
            dx_in = dx_in.contiguous(memory_format=torch.channels_last)
        if d_mean is None:
            d_mean = torch.zeros_like(mean)
        else:
            d_mean = d_mean.contiguous()
        if d_std is None:
            d_std = torch.zeros_like(st)
        else:
            d_std = d_std.contiguous()
        d_img, d_sens = _get_ext().sens_reduce_norm_pad8_bwd(
            img_c, sens_c, red_c, dx_in, mean, st, d_mean, d_std, ctx.scale, d_sens_in
        )
        return d_img, d_sens, None, None


def cuda_sens_reduce_norm_pad8_chain(
    img_c: torch.Tensor, sens_c: torch.Tensor, scale: float = 1.0, is_fp16: bool = False
):
    return _CudaSensReduceNormPad8ChainFn.apply(img_c, sens_c, scale, is_fp16)


class _CudaUnnormSensExpandFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_out: torch.Tensor, mean: torch.Tensor, st: torch.Tensor, sens_c: torch.Tensor, scale: float):
        if not x_out.is_contiguous(memory_format=torch.channels_last):
            x_out = x_out.contiguous(memory_format=torch.channels_last)
        mean = mean.contiguous()
        st = st.contiguous()
        sens_c = sens_c.contiguous()
        exp_c = _get_ext().unnorm_sens_expand_fwd(x_out, mean, st, sens_c, scale)
        ctx.save_for_backward(x_out, mean, st, sens_c)
        ctx.scale = scale
        return exp_c

    @staticmethod
    def backward(ctx, d_exp_c: torch.Tensor):
        x_out, mean, st, sens_c = ctx.saved_tensors
        d_exp_c = d_exp_c.contiguous()
        d_x_out, d_mean, d_std, d_sens = _get_ext().unnorm_sens_expand_bwd(
            x_out, mean, st, sens_c, d_exp_c, ctx.scale, None
        )
        return d_x_out, d_mean, d_std, d_sens, None


def cuda_unnorm_sens_expand(
    x_out: torch.Tensor, mean: torch.Tensor, st: torch.Tensor, sens_c: torch.Tensor, scale: float = 1.0
) -> torch.Tensor:
    return _CudaUnnormSensExpandFn.apply(x_out, mean, st, sens_c, scale)


class _CudaUnnormSensExpandChainFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_out: torch.Tensor, mean: torch.Tensor, st: torch.Tensor, sens_c: torch.Tensor, scale: float):
        if not x_out.is_contiguous(memory_format=torch.channels_last):
            x_out = x_out.contiguous(memory_format=torch.channels_last)
        mean = mean.contiguous()
        st = st.contiguous()
        sens_c = sens_c.contiguous()
        exp_c = _get_ext().unnorm_sens_expand_fwd(x_out, mean, st, sens_c, scale)
        ctx.save_for_backward(x_out, mean, st, sens_c)
        ctx.scale = scale
        return exp_c, sens_c.view_as(sens_c)

    @staticmethod
    def backward(ctx, d_exp_c: torch.Tensor, d_sens_in):
        x_out, mean, st, sens_c = ctx.saved_tensors
        d_exp_c = d_exp_c.contiguous()
        d_x_out, d_mean, d_std, d_sens = _get_ext().unnorm_sens_expand_bwd(
            x_out, mean, st, sens_c, d_exp_c, ctx.scale, d_sens_in
        )
        return d_x_out, d_mean, d_std, d_sens, None


def cuda_unnorm_sens_expand_chain(
    x_out: torch.Tensor, mean: torch.Tensor, st: torch.Tensor, sens_c: torch.Tensor, scale: float = 1.0
):
    return _CudaUnnormSensExpandChainFn.apply(x_out, mean, st, sens_c, scale)


class _CudaDCUpdateFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        cur: torch.Tensor,
        ref: torch.Tensor,
        mod: torch.Tensor,
        mask_u: torch.Tensor,
        dc_w: torch.Tensor,
        plus_mod: bool,
    ):
        cur = cur.contiguous()
        ref = ref.contiguous()
        mod = mod.contiguous()
        mask_2d = mask_u.reshape(cur.shape[0], cur.shape[-1]).contiguous()
        out = _get_ext().dc_update_fwd(cur, ref, mod, mask_2d, dc_w, plus_mod)
        ctx.save_for_backward(cur, ref, mask_2d, dc_w)
        ctx.plus_mod = plus_mod
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        cur, ref, mask_2d, dc_w = ctx.saved_tensors
        d_out = d_out.contiguous()
        d_cur, d_mod, d_w = _get_ext().dc_update_bwd(cur, ref, d_out, mask_2d, dc_w, ctx.plus_mod)
        return d_cur, None, d_mod, None, d_w, None


def cuda_dc_update(
    cur: torch.Tensor,
    ref: torch.Tensor,
    mod: torch.Tensor,
    mask_u: torch.Tensor,
    dc_w: torch.Tensor,
    plus_mod: bool = False,
) -> torch.Tensor:
    return _CudaDCUpdateFn.apply(cur, ref, mod, mask_u, dc_w, plus_mod)


def cuda_complex_norm_pad8_nograd(x_c: torch.Tensor, scale: float = 1.0, is_fp16: bool = False):
    return _get_ext().complex_norm_pad8_fwd(x_c.contiguous(), scale, is_fp16)


class _CudaSensUnnormRssDivFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_out: torch.Tensor, mean: torch.Tensor, st: torch.Tensor, b: int, c: int):
        if not x_out.is_contiguous(memory_format=torch.channels_last):
            x_out = x_out.contiguous(memory_format=torch.channels_last)
        mean = mean.contiguous()
        st = st.contiguous()
        sens_c, inv_rss = _get_ext().sens_unnorm_rss_div_fwd(x_out, mean, st, b, c)
        ctx.save_for_backward(sens_c, inv_rss, st)
        ctx.is_fp16 = x_out.dtype == torch.float16
        return sens_c

    @staticmethod
    def backward(ctx, d_sens_c: torch.Tensor):
        sens_c, inv_rss, st = ctx.saved_tensors
        d_x_out = _get_ext().sens_unnorm_rss_div_bwd(
            sens_c, inv_rss, d_sens_c.contiguous(), st, ctx.is_fp16
        )
        return d_x_out, None, None, None, None


def cuda_sens_unnorm_rss_div(
    x_out: torch.Tensor, mean: torch.Tensor, st: torch.Tensor, b: int, c: int
) -> torch.Tensor:
    return _CudaSensUnnormRssDivFn.apply(x_out, mean, st, b, c)


class _CudaFinalRssFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, img_c: torch.Tensor, scale: float):
        img_c = img_c.contiguous()
        rss = _get_ext().final_rss_fwd(img_c, scale)
        ctx.save_for_backward(img_c, rss)
        ctx.scale = scale
        return rss

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        img_c, rss = ctx.saved_tensors
        return _get_ext().final_rss_bwd(img_c, rss, d_out.contiguous(), ctx.scale), None


def cuda_final_rss(img_c: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return _CudaFinalRssFn.apply(img_c, scale)


class _CudaSSIM7LossFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X: torch.Tensor, Y: torch.Tensor, data_range: torch.Tensor, k1: float, k2: float, cov_norm: float):
        X = X.contiguous()
        Y = Y.contiguous()
        dr = data_range.reshape(-1).contiguous()
        loss, G_buf = _get_ext().ssim7_fwd(X, Y, dr, k1, k2, cov_norm)
        ctx.save_for_backward(G_buf, X, Y)
        return loss

    @staticmethod
    def backward(ctx, d_loss: torch.Tensor):
        G_buf, X, Y = ctx.saved_tensors
        dX = _get_ext().ssim7_bwd(G_buf, X, Y, d_loss.contiguous())
        return dX, None, None, None, None, None


def cuda_ssim7_loss(X: torch.Tensor, Y: torch.Tensor, data_range: torch.Tensor, k1: float, k2: float, cov_norm: float) -> torch.Tensor:
    return _CudaSSIM7LossFn.apply(X, Y, data_range, k1, k2, cov_norm)
