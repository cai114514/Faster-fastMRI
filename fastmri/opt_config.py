"""Environment-controlled optimization switches for fastMRI E2E-VarNet.

All switches default to OFF ("0") so running without a config file matches
the unmodified upstream baseline identically.
"""

import os


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def opt_kspace() -> bool:
    """Round 1: T-space unshifted FFTs, native complex ops, sync/pad cleanup."""
    return _env_flag("FASTMRI_OPT_KSPACE")


def opt_bf16() -> bool:
    """Round 2: BF16 autocast inside U-Net (master weights & optimizer stay FP32)."""
    return _env_flag("FASTMRI_OPT_BF16")


def opt_fp16() -> bool:
    """Round 5B: FP16 activations/convs inside U-Net (master weights, k-space, FFT, stats, SSIM, Adam stay FP32)."""
    return _env_flag("FASTMRI_OPT_FP16")


def opt_cuda_conv3x3() -> bool:
    """Round 5B: Direct shared-memory 3x3 CUDA conv for Ci_real=2 (sens_net 2->8 & cascade 2->18)."""
    return _env_flag("FASTMRI_OPT_CUDA_CONV3X3")


def opt_dsens_chain() -> bool:
    """Round 6A: Linear in-place d_sens gradient accumulation across cascades."""
    return _env_flag("FASTMRI_OPT_DSENS_CHAIN")


def opt_cuda_weight() -> bool:
    """Round 6B: Single-kernel fused weight cast+pad (fwd) and unpad+cast+unscale (bwd)."""
    return _env_flag("FASTMRI_OPT_CUDA_WEIGHT")


def opt_nhwc() -> bool:
    """Round 2: channels_last (NHWC) memory format inside U-Net."""
    return _env_flag("FASTMRI_OPT_NHWC")


def opt_compile() -> str:
    """Round 3: torch.compile mode ('0'/'' = off, else mode/strategy string)."""
    val = os.environ.get("FASTMRI_OPT_COMPILE", "0").strip()
    return "" if val in ("0", "", "false", "no", "off") else val


def opt_triton_in() -> bool:
    """Round 3: Custom Triton NHWC + 8-channel-aligned U-Net ops."""
    return _env_flag("FASTMRI_OPT_TRITON_IN")


def opt_cudagraph() -> bool:
    """Round 3: CUDA graph capture (make_graphed_callables) for VarNet core."""
    return _env_flag("FASTMRI_OPT_CUDAGRAPH")


def opt_cuda_unet() -> bool:
    """Round 4A: 128-bit vectorized CUDA C++ NHWC U-Net kernels."""
    return _env_flag("FASTMRI_OPT_CUDA_UNET")


def opt_cuda_kspace() -> bool:
    """Round 4B: Fused CUDA C++ k-space, sensitivity, NormUnet & DC kernels."""
    return _env_flag("FASTMRI_OPT_CUDA_KSPACE")


def opt_pad32() -> bool:
    """Round 5A: Pad chans=18 to 32 (instead of 24) for faster cuDNN Tensor Core tiles."""
    return _env_flag("FASTMRI_OPT_PAD32")


def opt_cuda_ssim() -> bool:
    """Round 5A: Fused separable 7x7 box-filter CUDA SSIMLoss."""
    return _env_flag("FASTMRI_OPT_CUDA_SSIM")


def opt_unnorm_fft() -> bool:
    """Round 5A: Unnormalized cuFFT + fused 1/sqrt(HW) scaling in CUDA kernels."""
    return _env_flag("FASTMRI_OPT_UNNORM_FFT")


def opt_triton_ssim() -> bool:
    """Round 4: Custom Triton fused SSIMLoss."""
    return _env_flag("FASTMRI_OPT_TRITON_SSIM")


def opt_zero_copy_transform() -> bool:
    """Optional: zero-copy complex64 -> float32 view in to_tensor."""
    return _env_flag("FASTMRI_OPT_ZEROCOPY_DATA")
