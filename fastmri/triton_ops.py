"""Custom Triton NHWC kernels for fastMRI E2E-VarNet U-Nets.

All kernels operate directly on channels_last (NHWC) contiguous tensors with
8-channel alignment padding (padded channels c >= c_real are kept strictly 0.0
in both forward outputs and backward gradients) and are 100% deterministic
(using deterministic split-reduction buffers instead of atomic_add).
"""

import torch
import triton
import triton.language as tl


# =============================================================================
# 1. Fused NHWC InstanceNorm2d (affine=False) + LeakyReLU(negative_slope)
# =============================================================================

@triton.jit
def _in_lrelu_fwd_small_kernel(
    X_ptr, Y_ptr, RSTD_ptr,
    HW, C_pad, c_real,
    eps, neg_slope,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    """Single-kernel NHWC InstanceNorm+LeakyReLU when HW is small (e.g. <= 2048)."""
    pid_n = tl.program_id(0)
    pid_cb = tl.program_id(1)
    offs_c = pid_cb * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < c_real
    mask_cpad = offs_c < C_pad

    base = pid_n * HW * C_pad

    # Pass 1: mean
    sum_x = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for hw_start in range(0, HW, BLOCK_HW):
        offs_hw = hw_start + tl.arange(0, BLOCK_HW)
        m_hw = offs_hw < HW
        ptrs = X_ptr + base + offs_hw[:, None] * C_pad + offs_c[None, :]
        x = tl.load(ptrs, mask=m_hw[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        sum_x += tl.sum(x, axis=0)
    inv_hw = 1.0 / HW
    mean = sum_x * inv_hw

    # Pass 2: variance
    sum_sq = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for hw_start in range(0, HW, BLOCK_HW):
        offs_hw = hw_start + tl.arange(0, BLOCK_HW)
        m_hw = offs_hw < HW
        ptrs = X_ptr + base + offs_hw[:, None] * C_pad + offs_c[None, :]
        x = tl.load(ptrs, mask=m_hw[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        d = tl.where(m_hw[:, None], x - mean[None, :], 0.0)
        sum_sq += tl.sum(d * d, axis=0)
    rstd = tl.rsqrt(sum_sq * inv_hw + eps)
    tl.store(RSTD_ptr + pid_n * C_pad + offs_c, tl.where(mask_c, rstd, 0.0), mask=mask_cpad)

    # Pass 3: normalize + LeakyReLU + zero padded channels
    for hw_start in range(0, HW, BLOCK_HW):
        offs_hw = hw_start + tl.arange(0, BLOCK_HW)
        m_hw = offs_hw < HW
        ptrs_in = X_ptr + base + offs_hw[:, None] * C_pad + offs_c[None, :]
        ptrs_out = Y_ptr + base + offs_hw[:, None] * C_pad + offs_c[None, :]
        x = tl.load(ptrs_in, mask=m_hw[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        z = (x - mean[None, :]) * rstd[None, :]
        y = tl.where(z > 0.0, z, z * neg_slope)
        y = tl.where(mask_c[None, :], y, 0.0)
        tl.store(ptrs_out, y.to(Y_ptr.dtype.element_ty), mask=m_hw[:, None] & mask_cpad[None, :])


@triton.jit
def _in_lrelu_fwd_stats_kernel(
    X_ptr, P_MU_ptr, P_M2_ptr, P_CNT_ptr,
    HW, C_pad, c_real,
    CHUNK_HW,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    """Split-HW shifted single-pass chunk stats (100% deterministic)."""
    pid_n = tl.program_id(0)
    pid_cb = tl.program_id(1)
    pid_s = tl.program_id(2)
    num_s = tl.num_programs(2)

    offs_c = pid_cb * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < c_real

    hw_lo = pid_s * CHUNK_HW
    hw_hi = tl.minimum(hw_lo + CHUNK_HW, HW)
    cnt = tl.maximum(hw_hi - hw_lo, 0)

    base = pid_n * HW * C_pad
    if cnt > 0:
        # Reference shift value from first pixel in chunk to prevent cancellation
        x0 = tl.load(X_ptr + base + hw_lo * C_pad + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        s1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        s2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for hw_start in range(hw_lo, hw_hi, BLOCK_HW):
            offs_hw = hw_start + tl.arange(0, BLOCK_HW)
            m_hw = offs_hw < hw_hi
            ptrs = X_ptr + base + offs_hw[:, None] * C_pad + offs_c[None, :]
            x = tl.load(ptrs, mask=m_hw[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            d = tl.where(m_hw[:, None], x - x0[None, :], 0.0)
            s1 += tl.sum(d, axis=0)
            s2 += tl.sum(d * d, axis=0)
        inv_cnt = 1.0 / cnt
        mu = x0 + s1 * inv_cnt
        m2 = tl.maximum(s2 - (s1 * s1) * inv_cnt, 0.0)
    else:
        mu = tl.zeros((BLOCK_C,), dtype=tl.float32)
        m2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    out_off = (pid_n * num_s + pid_s) * C_pad + offs_c
    tl.store(P_MU_ptr + out_off, mu, mask=mask_c)
    tl.store(P_M2_ptr + out_off, m2, mask=mask_c)
    if pid_cb == 0:
        tl.store(P_CNT_ptr + pid_n * num_s + pid_s, cnt.to(tl.float32))


@triton.jit
def _in_lrelu_fwd_apply_kernel(
    X_ptr, Y_ptr, P_MU_ptr, P_M2_ptr, P_CNT_ptr, RSTD_ptr,
    HW, C_pad, c_real,
    CHUNK_HW, eps, neg_slope,
    NUM_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    """Merge NUM_S chunk stats via Chan's formula, then normalize + LeakyReLU."""
    pid_n = tl.program_id(0)
    pid_cb = tl.program_id(1)
    pid_s = tl.program_id(2)

    offs_c = pid_cb * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < c_real
    mask_cpad = offs_c < C_pad

    # Merge chunk stats deterministically across NUM_S
    offs_s = tl.arange(0, NUM_S)
    cnts = tl.load(P_CNT_ptr + pid_n * NUM_S + offs_s)  # (NUM_S,)
    p_offs = (pid_n * NUM_S + offs_s[:, None]) * C_pad + offs_c[None, :]
    mus = tl.load(P_MU_ptr + p_offs, mask=mask_c[None, :], other=0.0)
    m2s = tl.load(P_M2_ptr + p_offs, mask=mask_c[None, :], other=0.0)

    inv_hw = 1.0 / HW
    mean = tl.sum(cnts[:, None] * mus, axis=0) * inv_hw
    diff = mus - mean[None, :]
    var = tl.sum(m2s + cnts[:, None] * (diff * diff), axis=0) * inv_hw
    rstd = tl.rsqrt(tl.maximum(var, 0.0) + eps)

    if pid_s == 0:
        tl.store(RSTD_ptr + pid_n * C_pad + offs_c, tl.where(mask_c, rstd, 0.0), mask=mask_cpad)

    hw_lo = pid_s * CHUNK_HW
    hw_hi = tl.minimum(hw_lo + CHUNK_HW, HW)
    base = pid_n * HW * C_pad
    for hw_start in range(hw_lo, hw_hi, BLOCK_HW):
        offs_hw = hw_start + tl.arange(0, BLOCK_HW)
        m_hw = offs_hw < hw_hi
        ptrs_in = X_ptr + base + offs_hw[:, None] * C_pad + offs_c[None, :]
        ptrs_out = Y_ptr + base + offs_hw[:, None] * C_pad + offs_c[None, :]
        x = tl.load(ptrs_in, mask=m_hw[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        z = (x - mean[None, :]) * rstd[None, :]
        y = tl.where(z > 0.0, z, z * neg_slope)
        y = tl.where(mask_c[None, :], y, 0.0)
        tl.store(ptrs_out, y.to(Y_ptr.dtype.element_ty), mask=m_hw[:, None] & mask_cpad[None, :])


@triton.jit
def _in_lrelu_bwd_small_kernel(
    Y_ptr, DY_ptr, RSTD_ptr, DX_ptr,
    HW, C_pad, c_real,
    neg_slope, inv_neg_slope,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    """Single-kernel NHWC fused LeakyReLU+InstanceNorm backward for small HW."""
    pid_n = tl.program_id(0)
    pid_cb = tl.program_id(1)
    offs_c = pid_cb * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < c_real
    mask_cpad = offs_c < C_pad

    rstd = tl.load(RSTD_ptr + pid_n * C_pad + offs_c, mask=mask_c, other=0.0)
    base = pid_n * HW * C_pad

    sum_dz = tl.zeros((BLOCK_C,), dtype=tl.float32)
    sum_dz_z = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for hw_start in range(0, HW, BLOCK_HW):
        offs_hw = hw_start + tl.arange(0, BLOCK_HW)
        m_hw = offs_hw < HW
        off = base + offs_hw[:, None] * C_pad + offs_c[None, :]
        y = tl.load(Y_ptr + off, mask=m_hw[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + off, mask=m_hw[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        pos = y > 0.0
        z = tl.where(pos, y, y * inv_neg_slope)
        dz = tl.where(pos, dy, dy * neg_slope)
        dz = tl.where(m_hw[:, None], dz, 0.0)
        sum_dz += tl.sum(dz, axis=0)
        sum_dz_z += tl.sum(dz * z, axis=0)

    inv_hw = 1.0 / HW
    dmean = sum_dz * inv_hw
    ddot = sum_dz_z * inv_hw

    for hw_start in range(0, HW, BLOCK_HW):
        offs_hw = hw_start + tl.arange(0, BLOCK_HW)
        m_hw = offs_hw < HW
        off = base + offs_hw[:, None] * C_pad + offs_c[None, :]
        y = tl.load(Y_ptr + off, mask=m_hw[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + off, mask=m_hw[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        pos = y > 0.0
        z = tl.where(pos, y, y * inv_neg_slope)
        dz = tl.where(pos, dy, dy * neg_slope)
        dx = rstd[None, :] * (dz - dmean[None, :] - z * ddot[None, :])
        dx = tl.where(mask_c[None, :], dx, 0.0)
        tl.store(DX_ptr + off, dx.to(DX_ptr.dtype.element_ty), mask=m_hw[:, None] & mask_cpad[None, :])


@triton.jit
def _in_lrelu_bwd_reduce_kernel(
    Y_ptr, DY_ptr, P_DZ_ptr, P_DZZ_ptr,
    HW, C_pad, c_real,
    CHUNK_HW, neg_slope, inv_neg_slope,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_cb = tl.program_id(1)
    pid_s = tl.program_id(2)
    num_s = tl.num_programs(2)

    offs_c = pid_cb * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < c_real

    hw_lo = pid_s * CHUNK_HW
    hw_hi = tl.minimum(hw_lo + CHUNK_HW, HW)
    base = pid_n * HW * C_pad

    s_dz = tl.zeros((BLOCK_C,), dtype=tl.float32)
    s_dzz = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for hw_start in range(hw_lo, hw_hi, BLOCK_HW):
        offs_hw = hw_start + tl.arange(0, BLOCK_HW)
        m_hw = offs_hw < hw_hi
        off = base + offs_hw[:, None] * C_pad + offs_c[None, :]
        y = tl.load(Y_ptr + off, mask=m_hw[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + off, mask=m_hw[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        pos = y > 0.0
        z = tl.where(pos, y, y * inv_neg_slope)
        dz = tl.where(pos, dy, dy * neg_slope)
        dz = tl.where(m_hw[:, None], dz, 0.0)
        s_dz += tl.sum(dz, axis=0)
        s_dzz += tl.sum(dz * z, axis=0)

    out_off = (pid_n * num_s + pid_s) * C_pad + offs_c
    tl.store(P_DZ_ptr + out_off, s_dz, mask=mask_c)
    tl.store(P_DZZ_ptr + out_off, s_dzz, mask=mask_c)


@triton.jit
def _in_lrelu_bwd_apply_kernel(
    Y_ptr, DY_ptr, P_DZ_ptr, P_DZZ_ptr, RSTD_ptr, DX_ptr,
    HW, C_pad, c_real,
    CHUNK_HW, neg_slope, inv_neg_slope,
    NUM_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_cb = tl.program_id(1)
    pid_s = tl.program_id(2)

    offs_c = pid_cb * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < c_real
    mask_cpad = offs_c < C_pad

    offs_s = tl.arange(0, NUM_S)
    p_offs = (pid_n * NUM_S + offs_s[:, None]) * C_pad + offs_c[None, :]
    s_dz = tl.sum(tl.load(P_DZ_ptr + p_offs, mask=mask_c[None, :], other=0.0), axis=0)
    s_dzz = tl.sum(tl.load(P_DZZ_ptr + p_offs, mask=mask_c[None, :], other=0.0), axis=0)

    inv_hw = 1.0 / HW
    dmean = s_dz * inv_hw
    ddot = s_dzz * inv_hw
    rstd = tl.load(RSTD_ptr + pid_n * C_pad + offs_c, mask=mask_c, other=0.0)

    hw_lo = pid_s * CHUNK_HW
    hw_hi = tl.minimum(hw_lo + CHUNK_HW, HW)
    base = pid_n * HW * C_pad
    for hw_start in range(hw_lo, hw_hi, BLOCK_HW):
        offs_hw = hw_start + tl.arange(0, BLOCK_HW)
        m_hw = offs_hw < hw_hi
        off = base + offs_hw[:, None] * C_pad + offs_c[None, :]
        y = tl.load(Y_ptr + off, mask=m_hw[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + off, mask=m_hw[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        pos = y > 0.0
        z = tl.where(pos, y, y * inv_neg_slope)
        dz = tl.where(pos, dy, dy * neg_slope)
        dx = rstd[None, :] * (dz - dmean[None, :] - z * ddot[None, :])
        dx = tl.where(mask_c[None, :], dx, 0.0)
        tl.store(DX_ptr + off, dx.to(DX_ptr.dtype.element_ty), mask=m_hw[:, None] & mask_cpad[None, :])


def _pick_in_config(N: int, HW: int, C_pad: int):
    if C_pad <= 8:
        BLOCK_C = 8
    elif C_pad <= 16:
        BLOCK_C = 16
    elif C_pad <= 32:
        BLOCK_C = 32
    else:
        BLOCK_C = 64

    if HW <= 2048:
        NUM_S = 1
        BLOCK_HW = 64 if C_pad <= 32 else 32
    elif HW <= 8192:
        NUM_S = 8
        BLOCK_HW = 64
    elif HW <= 25000:
        NUM_S = 16
        BLOCK_HW = 64
    else:
        NUM_S = 32 if N <= 16 else 16
        BLOCK_HW = 64
    return BLOCK_C, BLOCK_HW, NUM_S


class _NHWCInstanceNormLeakyReLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, c_real: int, eps: float, neg_slope: float):
        # x: (N, C_pad, H, W) channels_last
        N, C_pad, H, W = x.shape
        HW = H * W
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)

        y = torch.empty_like(x, memory_format=torch.channels_last)
        rstd = torch.empty((N, C_pad), device=x.device, dtype=torch.float32)

        BLOCK_C, BLOCK_HW, NUM_S = _pick_in_config(N, HW, C_pad)
        n_cb = triton.cdiv(C_pad, BLOCK_C)

        if NUM_S == 1:
            _in_lrelu_fwd_small_kernel[(N, n_cb)](
                x, y, rstd,
                HW, C_pad, c_real,
                eps, neg_slope,
                BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
                num_warps=4,
            )
        else:
            chunk_hw = triton.cdiv(HW, NUM_S)
            p_mu = torch.empty((N, NUM_S, C_pad), device=x.device, dtype=torch.float32)
            p_m2 = torch.empty((N, NUM_S, C_pad), device=x.device, dtype=torch.float32)
            p_cnt = torch.empty((N, NUM_S), device=x.device, dtype=torch.float32)
            _in_lrelu_fwd_stats_kernel[(N, n_cb, NUM_S)](
                x, p_mu, p_m2, p_cnt,
                HW, C_pad, c_real, chunk_hw,
                BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
                num_warps=4,
            )
            _in_lrelu_fwd_apply_kernel[(N, n_cb, NUM_S)](
                x, y, p_mu, p_m2, p_cnt, rstd,
                HW, C_pad, c_real, chunk_hw, eps, neg_slope,
                NUM_S=NUM_S, BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
                num_warps=4,
            )

        ctx.save_for_backward(y, rstd)
        ctx.c_real = c_real
        ctx.neg_slope = neg_slope
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        y, rstd = ctx.saved_tensors
        c_real = ctx.c_real
        neg_slope = ctx.neg_slope
        inv_neg_slope = 1.0 / neg_slope

        N, C_pad, H, W = y.shape
        HW = H * W
        if not dy.is_contiguous(memory_format=torch.channels_last):
            dy = dy.contiguous(memory_format=torch.channels_last)

        dx = torch.empty_like(y, memory_format=torch.channels_last)
        BLOCK_C, BLOCK_HW, NUM_S = _pick_in_config(N, HW, C_pad)
        n_cb = triton.cdiv(C_pad, BLOCK_C)

        if NUM_S == 1:
            _in_lrelu_bwd_small_kernel[(N, n_cb)](
                y, dy, rstd, dx,
                HW, C_pad, c_real,
                neg_slope, inv_neg_slope,
                BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
                num_warps=4,
            )
        else:
            chunk_hw = triton.cdiv(HW, NUM_S)
            p_dz = torch.empty((N, NUM_S, C_pad), device=y.device, dtype=torch.float32)
            p_dzz = torch.empty((N, NUM_S, C_pad), device=y.device, dtype=torch.float32)
            _in_lrelu_bwd_reduce_kernel[(N, n_cb, NUM_S)](
                y, dy, p_dz, p_dzz,
                HW, C_pad, c_real, chunk_hw, neg_slope, inv_neg_slope,
                BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
                num_warps=4,
            )
            _in_lrelu_bwd_apply_kernel[(N, n_cb, NUM_S)](
                y, dy, p_dz, p_dzz, rstd, dx,
                HW, C_pad, c_real, chunk_hw, neg_slope, inv_neg_slope,
                NUM_S=NUM_S, BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
                num_warps=4,
            )

        return dx, None, None, None


def nhwc_instance_norm_leaky_relu(
    x: torch.Tensor, c_real: int, eps: float = 1e-5, neg_slope: float = 0.2
) -> torch.Tensor:
    return _NHWCInstanceNormLeakyReLUFn.apply(x, c_real, eps, neg_slope)


# =============================================================================
# 2. Fused NHWC 1x1 Conv (C_in -> 2) with Split-K deterministic wgrad
# =============================================================================

@triton.jit
def _conv1x1_out2_fwd_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    NHW, C_pad, C_real,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_p = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    m_p = offs_p < NHW
    offs_c = tl.arange(0, BLOCK_C)
    m_c = offs_c < C_real

    w0 = tl.load(W_ptr + offs_c, mask=m_c, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + C_real + offs_c, mask=m_c, other=0.0).to(tl.float32)
    b0 = tl.load(B_ptr + 0).to(tl.float32)
    b1 = tl.load(B_ptr + 1).to(tl.float32)

    x = tl.load(
        X_ptr + offs_p[:, None] * C_pad + offs_c[None, :],
        mask=m_p[:, None] & m_c[None, :],
        other=0.0,
    ).to(tl.float32)

    y0 = tl.sum(x * w0[None, :], axis=1) + b0
    y1 = tl.sum(x * w1[None, :], axis=1) + b1

    tl.store(Y_ptr + offs_p * 2 + 0, y0.to(Y_ptr.dtype.element_ty), mask=m_p)
    tl.store(Y_ptr + offs_p * 2 + 1, y1.to(Y_ptr.dtype.element_ty), mask=m_p)


@triton.jit
def _conv1x1_out2_bwd_kernel(
    X_ptr, W_ptr, DY_ptr, DX_ptr, PW_ptr, PB_ptr,
    NHW, C_pad, C_real,
    CHUNK_P,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    m_c = offs_c < C_real
    m_cpad = offs_c < C_pad

    w0 = tl.load(W_ptr + offs_c, mask=m_c, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + C_real + offs_c, mask=m_c, other=0.0).to(tl.float32)

    p_lo = pid * CHUNK_P
    p_hi = tl.minimum(p_lo + CHUNK_P, NHW)

    dw0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    dw1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    db0 = 0.0
    db1 = 0.0

    for p_start in range(p_lo, p_hi, BLOCK_P):
        offs_p = p_start + tl.arange(0, BLOCK_P)
        m_p = offs_p < p_hi
        dy0 = tl.load(DY_ptr + offs_p * 2 + 0, mask=m_p, other=0.0).to(tl.float32)
        dy1 = tl.load(DY_ptr + offs_p * 2 + 1, mask=m_p, other=0.0).to(tl.float32)
        x = tl.load(
            X_ptr + offs_p[:, None] * C_pad + offs_c[None, :],
            mask=m_p[:, None] & m_c[None, :],
            other=0.0,
        ).to(tl.float32)

        dx = dy0[:, None] * w0[None, :] + dy1[:, None] * w1[None, :]
        dx = tl.where(m_c[None, :], dx, 0.0)
        tl.store(
            DX_ptr + offs_p[:, None] * C_pad + offs_c[None, :],
            dx.to(DX_ptr.dtype.element_ty),
            mask=m_p[:, None] & m_cpad[None, :],
        )

        dw0 += tl.sum(dy0[:, None] * x, axis=0)
        dw1 += tl.sum(dy1[:, None] * x, axis=0)
        db0 += tl.sum(dy0, axis=0)
        db1 += tl.sum(dy1, axis=0)

    tl.store(PW_ptr + (pid * 2 + 0) * C_real + offs_c, dw0, mask=m_c)
    tl.store(PW_ptr + (pid * 2 + 1) * C_real + offs_c, dw1, mask=m_c)
    tl.store(PB_ptr + pid * 2 + 0, db0)
    tl.store(PB_ptr + pid * 2 + 1, db1)


class _NHWCConv1x1Out2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
        # x: (N, C_pad, H, W) channels_last; weight: (2, C_real, 1, 1); bias: (2,)
        N, C_pad, H, W = x.shape
        C_real = weight.shape[1]
        NHW = N * H * W
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        w2 = weight.to(x.dtype).reshape(2, C_real).contiguous()
        b2 = bias.to(x.dtype).contiguous()
        y = torch.empty((N, 2, H, W), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)

        BLOCK_C = triton.next_power_of_2(C_pad)
        BLOCK_P = 256 if BLOCK_C <= 16 else 128
        grid = (triton.cdiv(NHW, BLOCK_P),)
        _conv1x1_out2_fwd_kernel[grid](
            x, w2, b2, y,
            NHW, C_pad, C_real,
            BLOCK_P=BLOCK_P, BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        ctx.save_for_backward(x, w2)
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, w2 = ctx.saved_tensors
        N, C_pad, H, W = x.shape
        C_real = w2.shape[1]
        NHW = N * H * W
        if not dy.is_contiguous(memory_format=torch.channels_last):
            dy = dy.contiguous(memory_format=torch.channels_last)
        dx = torch.empty_like(x, memory_format=torch.channels_last)

        NUM_BLOCKS = 256
        chunk_p = triton.cdiv(NHW, NUM_BLOCKS)
        pw = torch.empty((NUM_BLOCKS, 2, C_real), device=x.device, dtype=torch.float32)
        pb = torch.empty((NUM_BLOCKS, 2), device=x.device, dtype=torch.float32)

        BLOCK_C = triton.next_power_of_2(C_pad)
        BLOCK_P = 128
        _conv1x1_out2_bwd_kernel[(NUM_BLOCKS,)](
            x, w2, dy, dx, pw, pb,
            NHW, C_pad, C_real, chunk_p,
            BLOCK_P=BLOCK_P, BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        dw = pw.sum(dim=0).view(2, C_real, 1, 1).to(ctx.weight_dtype)
        db = pb.sum(dim=0).to(ctx.bias_dtype)
        return dx, dw, db


def nhwc_conv1x1_out2(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return _NHWCConv1x1Out2Fn.apply(x, weight, bias)


# =============================================================================
# 3. Fused NHWC AvgPool2d (kernel_size=2, stride=2)
# =============================================================================

@triton.jit
def _avgpool2x2_nhwc_fwd_kernel(
    X_ptr, Y_ptr,
    N, H_in, W_in, H_out, W_out, C_pad,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_nh = tl.program_id(0)
    pid_wb = tl.program_id(1)
    pid_cb = tl.program_id(2)

    n = pid_nh // H_out
    ho = pid_nh % H_out
    wo = pid_wb * BLOCK_W + tl.arange(0, BLOCK_W)
    c = pid_cb * BLOCK_C + tl.arange(0, BLOCK_C)
    m_w = wo < W_out
    m_c = c < C_pad
    m = m_w[:, None] & m_c[None, :]

    hi = ho * 2
    wi = wo * 2
    row0 = (n * H_in + hi) * W_in
    row1 = (n * H_in + hi + 1) * W_in

    v00 = tl.load(X_ptr + (row0 + wi)[:, None] * C_pad + c[None, :], mask=m, other=0.0).to(tl.float32)
    v01 = tl.load(X_ptr + (row0 + wi + 1)[:, None] * C_pad + c[None, :], mask=m, other=0.0).to(tl.float32)
    v10 = tl.load(X_ptr + (row1 + wi)[:, None] * C_pad + c[None, :], mask=m, other=0.0).to(tl.float32)
    v11 = tl.load(X_ptr + (row1 + wi + 1)[:, None] * C_pad + c[None, :], mask=m, other=0.0).to(tl.float32)

    out = (v00 + v01 + v10 + v11) * 0.25
    out_off = ((n * H_out + ho) * W_out + wo)[:, None] * C_pad + c[None, :]
    tl.store(Y_ptr + out_off, out.to(Y_ptr.dtype.element_ty), mask=m)


@triton.jit
def _avgpool2x2_nhwc_bwd_kernel(
    DY_ptr, DX_ptr,
    N, H_in, W_in, H_out, W_out, C_pad,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_nh = tl.program_id(0)
    pid_wb = tl.program_id(1)
    pid_cb = tl.program_id(2)

    n = pid_nh // H_out
    ho = pid_nh % H_out
    wo = pid_wb * BLOCK_W + tl.arange(0, BLOCK_W)
    c = pid_cb * BLOCK_C + tl.arange(0, BLOCK_C)
    m_w = wo < W_out
    m_c = c < C_pad
    m = m_w[:, None] & m_c[None, :]

    dy_off = ((n * H_out + ho) * W_out + wo)[:, None] * C_pad + c[None, :]
    val = (tl.load(DY_ptr + dy_off, mask=m, other=0.0).to(tl.float32) * 0.25).to(DX_ptr.dtype.element_ty)

    hi = ho * 2
    wi = wo * 2
    row0 = (n * H_in + hi) * W_in
    row1 = (n * H_in + hi + 1) * W_in

    tl.store(DX_ptr + (row0 + wi)[:, None] * C_pad + c[None, :], val, mask=m)
    tl.store(DX_ptr + (row0 + wi + 1)[:, None] * C_pad + c[None, :], val, mask=m)
    tl.store(DX_ptr + (row1 + wi)[:, None] * C_pad + c[None, :], val, mask=m)
    tl.store(DX_ptr + (row1 + wi + 1)[:, None] * C_pad + c[None, :], val, mask=m)


class _NHWCAvgPool2x2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        N, C_pad, H_in, W_in = x.shape
        H_out, W_out = H_in // 2, W_in // 2
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        y = torch.empty((N, C_pad, H_out, W_out), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
        BLOCK_C = min(64, triton.next_power_of_2(C_pad))
        BLOCK_W = 16 if BLOCK_C <= 32 else 8
        grid = (N * H_out, triton.cdiv(W_out, BLOCK_W), triton.cdiv(C_pad, BLOCK_C))
        _avgpool2x2_nhwc_fwd_kernel[grid](
            x, y, N, H_in, W_in, H_out, W_out, C_pad,
            BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=4,
        )
        ctx.in_shape = (N, C_pad, H_in, W_in)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        N, C_pad, H_in, W_in = ctx.in_shape
        H_out, W_out = H_in // 2, W_in // 2
        if not dy.is_contiguous(memory_format=torch.channels_last):
            dy = dy.contiguous(memory_format=torch.channels_last)
        dx = torch.empty((N, C_pad, H_in, W_in), device=dy.device, dtype=dy.dtype, memory_format=torch.channels_last)
        BLOCK_C = min(64, triton.next_power_of_2(C_pad))
        BLOCK_W = 16 if BLOCK_C <= 32 else 8
        grid = (N * H_out, triton.cdiv(W_out, BLOCK_W), triton.cdiv(C_pad, BLOCK_C))
        _avgpool2x2_nhwc_bwd_kernel[grid](
            dy, dx, N, H_in, W_in, H_out, W_out, C_pad,
            BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=4,
        )
        return dx


def nhwc_avg_pool2x2(x: torch.Tensor) -> torch.Tensor:
    return _NHWCAvgPool2x2Fn.apply(x)


# =============================================================================
# 4. Fused NHWC Cat + 8-Channel Align Pad ([a_real, b_real, 0_pad])
# =============================================================================

@triton.jit
def _nhwc_cat_pad_fwd_kernel(
    A_ptr, B_ptr, O_ptr,
    NHW, CA_pad, CB_pad, CO_pad,
    CA_real, CB_real,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_p = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    m_p = offs_p < NHW
    m_co = offs_c < CO_pad

    is_a = offs_c < CA_real
    is_b = (offs_c >= CA_real) & (offs_c < CA_real + CB_real)
    c_b = offs_c - CA_real

    va = tl.load(A_ptr + offs_p[:, None] * CA_pad + offs_c[None, :], mask=m_p[:, None] & is_a[None, :], other=0.0)
    vb = tl.load(B_ptr + offs_p[:, None] * CB_pad + c_b[None, :], mask=m_p[:, None] & is_b[None, :], other=0.0)
    out = tl.where(is_a[None, :], va, tl.where(is_b[None, :], vb, 0.0))
    tl.store(O_ptr + offs_p[:, None] * CO_pad + offs_c[None, :], out, mask=m_p[:, None] & m_co[None, :])


@triton.jit
def _nhwc_cat_pad_bwd_kernel(
    DO_ptr, DA_ptr, DB_ptr,
    NHW, CA_pad, CB_pad, CO_pad,
    CA_real, CB_real,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_p = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    m_p = offs_p < NHW

    # Write DA (CA_pad channels, zeroing >= CA_real)
    m_ca_pad = offs_c < CA_pad
    m_ca_real = offs_c < CA_real
    da = tl.load(DO_ptr + offs_p[:, None] * CO_pad + offs_c[None, :], mask=m_p[:, None] & m_ca_real[None, :], other=0.0)
    tl.store(DA_ptr + offs_p[:, None] * CA_pad + offs_c[None, :], da, mask=m_p[:, None] & m_ca_pad[None, :])

    # Write DB (CB_pad channels, zeroing >= CB_real)
    m_cb_pad = offs_c < CB_pad
    m_cb_real = offs_c < CB_real
    db = tl.load(DO_ptr + offs_p[:, None] * CO_pad + (offs_c + CA_real)[None, :], mask=m_p[:, None] & m_cb_real[None, :], other=0.0)
    tl.store(DB_ptr + offs_p[:, None] * CB_pad + offs_c[None, :], db, mask=m_p[:, None] & m_cb_pad[None, :])


class _NHWCCatPadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, ca_real: int, cb_real: int, co_pad: int):
        N, CA_pad, H, W = a.shape
        CB_pad = b.shape[1]
        NHW = N * H * W
        if not a.is_contiguous(memory_format=torch.channels_last):
            a = a.contiguous(memory_format=torch.channels_last)
        if not b.is_contiguous(memory_format=torch.channels_last):
            b = b.contiguous(memory_format=torch.channels_last)
        out = torch.empty((N, co_pad, H, W), device=a.device, dtype=a.dtype, memory_format=torch.channels_last)

        BLOCK_C = min(64, triton.next_power_of_2(co_pad))
        BLOCK_P = 64 if BLOCK_C <= 32 else 32
        grid = (triton.cdiv(NHW, BLOCK_P), triton.cdiv(co_pad, BLOCK_C))
        _nhwc_cat_pad_fwd_kernel[grid](
            a, b, out,
            NHW, CA_pad, CB_pad, co_pad, ca_real, cb_real,
            BLOCK_P=BLOCK_P, BLOCK_C=BLOCK_C, num_warps=4,
        )
        ctx.meta = (N, H, W, CA_pad, CB_pad, co_pad, ca_real, cb_real)
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        N, H, W, CA_pad, CB_pad, co_pad, ca_real, cb_real = ctx.meta
        NHW = N * H * W
        if not do.is_contiguous(memory_format=torch.channels_last):
            do = do.contiguous(memory_format=torch.channels_last)
        da = torch.empty((N, CA_pad, H, W), device=do.device, dtype=do.dtype, memory_format=torch.channels_last)
        db = torch.empty((N, CB_pad, H, W), device=do.device, dtype=do.dtype, memory_format=torch.channels_last)

        max_c = max(CA_pad, CB_pad)
        BLOCK_C = min(64, triton.next_power_of_2(max_c))
        BLOCK_P = 64 if BLOCK_C <= 32 else 32
        grid = (triton.cdiv(NHW, BLOCK_P), triton.cdiv(max_c, BLOCK_C))
        _nhwc_cat_pad_bwd_kernel[grid](
            do, da, db,
            NHW, CA_pad, CB_pad, co_pad, ca_real, cb_real,
            BLOCK_P=BLOCK_P, BLOCK_C=BLOCK_C, num_warps=4,
        )
        return da, db, None, None, None


def nhwc_cat_pad(a: torch.Tensor, b: torch.Tensor, ca_real: int, cb_real: int, co_pad: int) -> torch.Tensor:
    return _NHWCCatPadFn.apply(a, b, ca_real, cb_real, co_pad)
