# Optimization Work Log — fastMRI E2E-VarNet (1x A800-80GB)

Target: `>= 3.0x` speedup (`<= 148.76 ms/iter` vs frozen baseline `446.278 ms/iter`) while passing `bench.py check`.

## Round 0: Baseline Profile
- **Artifact**: `runs/round1/profile/profile.json`, `runs/round1/profile/kernel_util.md`, `runs/round1/profile/timing_profile.ops.txt`
- **Frozen reference timing**: `446.278 ms/iter` (`17.8511 s` / 40 iters), peak mem `18.460 GiB`.
- **Breakdown (439.92 ms/iter GPU kernels + host/sync overhead, 41,155 kernels / 5 iters)**:
  - `conv_gemm` (FP32/TF32): `158.15 ms/iter` (35.9%)
  - `elementwise_other` (`direct_copy`, complex math, `add_`, `mul`, etc.): `89.35 ms/iter` (20.3%)
  - `instancenorm` (`native_batch_norm` fwd+bwd): `57.71 ms/iter` (13.1%)
  - `cudnn_layout_convert` (`nchwToNhwc` / `nhwcToNchw`): `40.13 ms/iter` (9.1%)
  - `memcpy_memset` (`Memcpy DtoD`): `34.24 ms/iter` (7.8%)
  - `leaky_relu` fwd+bwd: `18.67 ms/iter` (4.2%)
  - `avg_pool2d` fwd+bwd: `13.25 ms/iter` (3.0%)
  - `fill` (`SelectBackward0` / `zero_`): `12.17 ms/iter` (2.8%)
  - `fft` (`_fft_c2c`): `6.07 ms/iter` (1.4%)
  - `reduce`: `3.71 ms/iter` (0.8%), `cat`: `3.36 ms/iter` (0.8%), `optimizer_adam`: `1.67 ms/iter` (0.4%)
  - Host syncs: `44 cudaStreamSynchronize / iter` (`34.78 ms/iter` CPU time) from `batched_mask_center` loop and `zero.to(current_kspace)`.

## Round 1: K-space Shift Elimination, Native Complex Ops & Sync Cleanup
- **Switch**: `FASTMRI_OPT_KSPACE=1` (`configs/r1_kspace.json`)
- **Changes**:
  - Added `fastmri/opt_config.py` with off-by-default environment switches.
  - Applied exact unitary T-space involution `T(K)[u,v] = (-1)^(u+v) * ifftshift(K)[u,v]` once at `VarNet.forward` entry (guarded on even H, W), eliminating all 48+ `fftshift`/`ifftshift` multi-copy roll calls across `sens_net`, 12 cascades, and final RSS (forward + backward).
  - Replaced `complex_mul`/`complex_conj`/`SelectBackward0` with native `torch.complex64` operations and precomputed `sens_maps.conj()`.
  - Replaced `batched_mask_center` CUDA-scalar slicing loop (16 syncs/iter) with vectorized shifted column mask; eliminated `torch.zeros(...).to(current_kspace)` H2D syncs (12 syncs/iter).
  - Used single-pass `torch.std_mean`, skipped no-op `F.pad(..., [0,0,0,0])` in `NormUnet`, skipped `torch.sum(torch.tensor(padding))` in `Unet`, and skipped no-op `Dropout2d(0.0)` in `ConvBlock`.
- **Verification**: `runs/round1/check/check.json`
  - Status: **`PASS`** (`verdict=equivalent`, `measured_tier=N1`, max trajectory deviation `0.345σ <= 3.0σ`)
  - Timing: **`372.226 ms/iter`** (speedup **`1.1989x`**, `-74.05 ms/iter`), peak mem `18.036 GiB`, `dl_wait_s = 0.275 ms/iter`.
  - Updated `FINAL.json` -> `configs/r1_kspace.json`.

## Round 2: BF16 Autocast Inside NormUnet (and NHWC Ablation)
- **Switch**: `FASTMRI_OPT_BF16=1` (`configs/r2_bf16.json`, stacked with `FASTMRI_OPT_KSPACE=1`).
- **Changes**:
  - Wrapped `self.unet(x)` inside `NormUnet.forward_complex` with `torch.amp.autocast("cuda", dtype=torch.bfloat16)` and cast output back to FP32 before `unnorm`. Master weights, Adam optimizer state, k-space, FFTs, `sens_reduce`/`sens_expand`, `soft_dc`, `NormUnet` stats, and `SSIMLoss` all stay FP32.
  - Also added `FASTMRI_OPT_NHWC=1` (`channels_last` U-Net weights + zero-copy NHWC view from `view_as_real`) to test NHWC in isolation.
- **Ablation (`bench.py time`)**:
  - `r2_bf16` (`KSPACE + BF16`): **`289.214 ms/iter`** (**`1.5431x`** speedup, `-83.0 ms/iter` over Round 1).
  - `r2_bf16_nhwc` (`KSPACE + BF16 + NHWC` with eager `nn.InstanceNorm2d`): `508.441 ms/iter` (`0.8777x`, **rejected** for eager IN because `nn.InstanceNorm2d` forces NHWC->NCHW copy on every single block, causing layout thrashing!).
- **Verification**: `runs/round2/check/check.json`
  - Status: **`PASS`** (`verdict=equivalent`, `measured_tier=N1`, max trajectory deviation `0.264σ <= 3.0σ`).
  - Timing: **`289.404 ms/iter`** (speedup **`1.5421x`**), peak mem `10.009 GiB` (down from `18.460 GiB`!), `dl_wait_s = 0.19 ms/iter`.
  - Updated `FINAL.json` -> `configs/r2_bf16.json`.
- **Profile of `r2_bf16` (`runs/round3/profile`)**:
  - Total GPU kernel+memcpy: `283.57 ms/iter`.
  - `conv_gemm`: `93.40 ms/iter` (32.9%) — includes `cutlass_80_wmma_tensorop_s161616gemm_bf16_32x32_128x2_tn_align2` burning `8.96 ms/iter` at **7% SM coverage** (8 blocks / 108 SMs)!
  - `cudnn_layout_convert` (`nchwToNhwc`/`nhwcToNchw`/`tensorTransformGeneric`): `52.85 ms/iter` (18.6%!) — 2,322 conversions/iter because `InstanceNorm2d` breaks NHWC!
  - `instancenorm`: `47.96 ms/iter` (16.9%) + `leaky_relu`: `8.84 ms/iter` (3.1%) = `56.80 ms/iter` (20.0%)!
  - `elementwise_other`: `28.71 ms/iter` (10.1%) + `memcpy_memset`: `22.61 ms/iter` (8.0%).
  - `avg_pool2d`: `11.93 ms/iter` (4.2%) — `10.22 ms/iter` in slow NCHW backward!
  - `fft`: `6.07 ms/iter` (2.1%), `reduce`: `3.28 ms/iter`, `cat`: `2.75 ms/iter`, `adam`: `1.67 ms/iter`.

## Round 3: 8-Channel-Aligned NHWC Triton U-Net Ops + CUDA Graph Capture
- **Switch**: `FASTMRI_OPT_TRITON_IN=1`, `FASTMRI_OPT_CUDAGRAPH=1` (`configs/r3_triton_cg.json`, stacked with `FASTMRI_OPT_KSPACE=1`, `FASTMRI_OPT_BF16=1`).
- **Root-cause discoveries from Round 2/3 microbenchmarks**:
  - `nn.InstanceNorm2d` destroys `channels_last` (even under `torch.compile`), forcing 2,322 `nchwToNhwc`/`nhwcToNchw` calls/iter (`52.85 ms/iter`).
  - `nn.Conv2d(18, 2, kernel_size=1)` in NHWC triggers a 1-block cuBLAS/CUTLASS wgrad (`15.39 ms` × 12 cascades = `185 ms/iter`!).
  - Unaligned channel counts (`2, 18, 36`) in NHWC BF16 prevent 128-bit aligned Tensor Core kernels; padding channels to multiples of 8 (`8, 24, 40`, keeping padded channels strictly 0) speeds up large 3x3 convs by `1.4x–2.2x` and `ConvTranspose2d` by `1.6x–2.45x`.
  - Whole-model `torch.compile` unrolled across 12 cascades took ~180s cold compile and regressed when NHWC hit the `1x1` conv wgrad bug (`r3_compile_default`: `386 ms`, `r3_compile_ro`: `378 ms`).
- **Changes**:
  - Created `fastmri/triton_ops.py` with 4 deterministic NHWC BF16 custom Triton ops (forward + backward):
    1. `nhwc_instance_norm_leaky_relu` (Chan's parallel variance merge, invertible LeakyReLU saves `y` instead of `x`, zeroes padded channels `c >= c_real`).
    2. `nhwc_conv1x1_out2` (split-K deterministic wgrad, replacing the 15.4 ms NHWC / 0.89 ms NCHW `1x1` conv).
    3. `nhwc_avg_pool2x2` (8.2x faster than NCHW `avg_pool2d`).
    4. `nhwc_cat_pad` (fuses skip concatenation with 8-channel alignment padding).
  - Wired 8-channel-aligned `F.conv2d`/`F.conv_transpose2d` (keeping FP32 master weight names & shapes 100% unchanged) in `unet.py` and `varnet.py`.
  - Added `torch.cuda.make_graphed_callables` capture (`FASTMRI_OPT_CUDAGRAPH=1`) for `VarNet._forward_opt_core`, eliminating Python/Triton launch overhead in ~15s cold startup with zero `dynamo` recompiles.
- **Ablation (`bench.py time`)**:
  - `r3_triton_unet` (eager): **`193.704 ms/iter`** (**`2.3039x`**).
  - `r3_triton_cg` (+ CUDA graph): **`185.321 ms/iter`** (**`2.4081x`**).
- **Verification**: `runs/round3/check/check.json`
  - Status: **`PASS`** (`verdict=equivalent`, `measured_tier=N1`, max trajectory deviation `0.280σ <= 3.0σ`).
  - Timing: **`185.361 ms/iter`** (speedup **`2.4076x`**), `window_ratio = 1.0000`, peak reserved mem `8.123 GiB`.
  - Updated `FINAL.json` -> `configs/r3_triton_cg.json`.
- **Profile of `r3_triton_cg` (`runs/round4/profile`)**:
  - Total GPU kernel+memcpy: `186.09 ms/iter`, GPU busy `96.7%`.
  - `conv_gemm`: `79.56 ms/iter` (42.8%); `cudnn_layout_convert`: `0.14 ms/iter` (eliminated!).
  - `triton_in_lrelu`: **`54.86 ms/iter`** (29.5%!) — huge optimization opportunity: `small` kernels run at 30% SM cov (`24` blocks), large kernels have `waves=1.19` tail effect (`128` blocks on 108 SMs) and `176–208` regs (register spilling from `BLOCK_C=64 * BLOCK_HW=64`).
  - `elementwise_other` + `reduce` + `neg`: **`30.22 ms/iter`** (16.3%!) — unfused k-space `sens_reduce`, `sens_expand`, `soft_dc`, `NormUnet` norm/unnorm.
  - `fft`: `6.07 ms/iter`, `triton_cat_pad`: `4.22 ms/iter`, `triton_conv1x1`: `2.82 ms/iter` (`201` regs in bwd), `memcpy_memset`: `2.94 ms/iter`, `adam`: `1.67 ms/iter`, `triton_avgpool2x2`: `1.62 ms/iter`.

## Round 4: 128-bit Vectorized CUDA C++ U-Net + Fused K-Space / Sensitivity / NormUnet / DC Kernels
- **Switch**: `FASTMRI_OPT_CUDA_UNET=1`, `FASTMRI_OPT_CUDA_KSPACE=1` (`configs/r4b_cuda_full.json`, stacked with `FASTMRI_OPT_KSPACE=1`, `FASTMRI_OPT_BF16=1`, `FASTMRI_OPT_TRITON_IN=1`, `FASTMRI_OPT_CUDAGRAPH=1`).
- **Root-cause insights from Round 3 profile**:
  - Triton's `offs_c < C_pad` masking on non-power-of-2 `C_pad` (`24, 40, 72, 144, 288`) disabled `LDG.E.128` vectorization and `tl.sum` inside the spatial loop incurred repeated shared-memory barriers, capping `triton_in_lrelu` at `54.86 ms/iter`.
  - Unfused k-space ops (`sens_reduce`, `NormUnet.norm`/`unnorm`, `sens_expand`, `soft_dc`, `rss`) burned `30.22 ms/iter` reading/writing 42 MB complex64 intermediates multiple times per cascade.
- **Changes**:
  - Added split `.cpp` + `.cu` CUDA extension (`fastmri/csrc/fastmri_kernels.cu`, `fastmri/csrc/fastmri_ext.cpp`, `fastmri/cuda_ops.py`) so `nvcc` never parses `<torch/extension.h>` (~19s cold compile instead of ~47s).
  - Implemented 128-bit `uint4` (8×BF16) contiguous vectorized deterministic CUDA kernels for U-Net (`nhwc_in_lrelu`, `nhwc_conv1x1_out2`, `nhwc_avgpool2x2`, `nhwc_cat_pad`) with exact `2.00`–`4.00` wave grid sizing on 108 SMs.
  - Implemented fused deterministic CUDA kernels for K-space & Sensitivity (`sens_reduce_norm_pad8`, `unnorm_sens_expand`, `dc_update`, `complex_norm_pad8_nograd`, `sens_unnorm_rss_div`, `final_rss`), eliminating intermediate 42 MB writes and on-the-fly conjugating `sens_maps` in registers.
- **Ablation (`bench.py time`)**:
  - `r4a_cuda_unet` (4A U-Net CUDA kernels only): **`154.372 ms/iter`** (**`2.8909x`**, `-31.0 ms/iter`).
  - `r4b_cuda_full` (4A + 4B K-space CUDA kernels): **`140.311 ms/iter`** (**`3.1806x`**, `-14.1 ms/iter` further — **exceeds 3.0x target!**).
- **Verification**: `runs/round4/check/check.json`
  - Status: **`PASS`** (`verdict=equivalent`, `measured_tier=N1`, max trajectory deviation `0.159σ <= 3.0σ`).
  - Timing: **`140.385 ms/iter`** (speedup **`3.1789x`**), `window_ratio = 0.9988`, peak reserved mem `7.936 GiB`.
  - Updated `FINAL.json` -> `configs/r4b_cuda_full.json`.
- **Profile of `r4b_cuda_full` (`runs/round5/profile`)**:
  - Total GPU kernel+memcpy: `141.01 ms/iter`, GPU busy `92.4%`.
  - `conv_gemm`: `79.00 ms/iter` (56.0%).
  - `cuda_in_lrelu`: `23.39 ms/iter` (16.6%) — exact `2.00` waves, `40–56` regs!
  - `elementwise_other`: `9.31 ms/iter` (6.6%) — includes `AUnaryFunctor<complex>` (`2.59 ms`, FFT ortho scale!), `CUDAFunctor_add<complex>` (`2.49 ms`, accumulating 24 `d_sens` gradients across 12 cascades!), `CUDAFunctor_add<BF16>` (`1.27 ms`, `skip` gradient accumulation!), and `direct_copy_kernel` (`1.88 ms`, 2,650 tiny weight `.to(bf16)` + `F.pad` copies!).
  - `cuda_kspace_fused`: `7.61 ms/iter` (5.4%).
  - `fft`: `5.76 ms/iter` (4.1%).
  - `cuda_cat_pad`: `4.58 ms/iter` (3.2%), `cuda_conv1x1`: `3.07 ms/iter` (2.2%), `memcpy_memset`: `2.82 ms/iter`, `adam`: `1.68 ms/iter`, `cuda_avgpool`: `1.27 ms/iter`.

## Round 5A: Unnormalized cuFFT Scaling Fusion + Coalesced `conv1x1`/`cat_pad` + `pad32(18)` + Fused `SSIMLoss`
- **Switch**: `FASTMRI_OPT_PAD32=1`, `FASTMRI_OPT_UNNORM_FFT=1`, `FASTMRI_OPT_CUDA_SSIM=1` (`configs/r5a_cuda_opt.json`, stacked with Round 4B switches).
- **Changes**:
  - Switched all `ifftn`/`fftn` calls in `VarNet` to unnormalized `norm="forward"` / `norm="backward"` and fused the exact `1/sqrt(HW)` ortho factor directly into `sens_reduce_norm_pad8`, `unnorm_sens_expand`, `complex_norm_pad8_nograd`, and `final_rss`, eliminating all 50 `AUnaryFunctor<complex<float>>` passes/iter (`-2.6 ms/iter`).
  - Rewrote `nhwc_conv1x1_out2` (fwd + bwd) with coalesced `(tid_c, tid_r)` `uint4` thread mapping and `nhwc_cat_pad` (unaligned cases) with shared-memory `uint4` staging.
  - Added `FASTMRI_OPT_PAD32=1` padding `chans=18 -> 32` (instead of `24`) for faster cuDNN Tensor Core tiles on `320x256` convs and `160x128` `ConvTranspose2d`.
  - Added fused separable 7×7 box-filter CUDA `SSIMLoss` (`FASTMRI_OPT_CUDA_SSIM=1`, `loss_diff=0.0`, `dX_rel=4.85e-7`, replacing 5 7×7 `F.conv2d` passes).
- **Ablation (`bench.py time`)**:
  - `r5a_nopad32` (without `PAD32`): **`134.362 ms/iter`** (**`3.3215x`**, `-5.95 ms/iter`).
  - `r5a_cuda_opt` (with `PAD32`): **`133.379 ms/iter`** (**`3.3459x`**, `-6.93 ms/iter`).
- **Verification**: `runs/round5/check_5a/check.json`
  - Status: **`PASS`** (`verdict=equivalent`, `measured_tier=N1`).
  - Timing: **`133.404 ms/iter`** (speedup **`3.3453x`**).
  - Updated `FINAL.json` -> `configs/r5a_cuda_opt.json`.


## Round 5B: FP16 U-Net with Exact `2^13` Backward Grad Scaling + Direct `conv3x3_ci2` + `float4` `dc_update`
- **Commit**: `f70de33` on `fastmri` branch `opt`.
- **Switches**: `FASTMRI_OPT_FP16=1`, `FASTMRI_OPT_CUDA_CONV3X3=1` (`configs/r5b_fp16_pad24.json`, with `FASTMRI_OPT_PAD32=0`).
- **Profile of `r5a_cuda_opt` (`runs/round5/profile_5a`)**:
  - `conv_gemm` `74.44 ms` (55.5%), `cuda_in_lrelu` `26.85 ms` (20.0%), `cuda_kspace_fused` `7.64 ms`, `elementwise_other` `6.67 ms`, `fft` `5.88 ms`, `cuda_cat_pad` `3.87 ms`, `memcpy_memset` `2.84 ms`, `adam` `1.68 ms`, `cuda_conv1x1` `1.43 ms`, `cuda_avgpool` `1.43 ms`, `cuda_ssim7` `0.06 ms`.
- **Changes**:
  - Templated all NHWC U-Net & K-space CUDA kernels via `HalfTraits<T>` for both `__nv_bfloat16` and `__half` (FP16), keeping FP32 master weights, FP32 Adam, FP32 k-space/FFT/stats/SSIM.
  - Added exact power-of-two backward gradient scaling (`S = 8192.0 = 2^13`) strictly across the FP16 U-Net boundary: scaling `d_x_out` by `8192` in `unnorm_sens_expand_bwd` and `sens_unnorm_rss_div_bwd` before FP16 cast, and unscaling `dx_in` and weight/bias grads by `1/8192` in FP32. Without this, 100% of U-Net `dy` gradients fell below FP16 normal min (`6.1e-5`, median `~1e-7`) due to SSIMLoss dividing by 628K pixels, causing `step_delta_norm_late = 7.64σ` (`INCORRECT`). With `2^13` scaling, `dy * 8192` sits cleanly in `[7e-4, 3.2]` and `dw * 8192` in `[0.16, 1670]` — zero underflow and zero overflow.
  - Added direct shared-memory deterministic 3×3 CUDA conv (`conv3x3_ci2_fwd/dgrad/wgrad`) for `Ci_real=2` (`sens_net 2->8` and all 12 cascades `2->18`).
  - Vectorized `dc_update_fwd/bwd` to 128-bit `float4` (2 complex64 per thread).
- **Bugs Caught & Negative Results**:
  - Initial `c_base >= c_real` zero-pad skipping split pad threads into a separate `for` loop inside `nhwc_in_lrelu_*_apply` / `nhwc_conv1x1_out2_bwd`, serializing warps into two partial-sector L2 store passes (`+5.7 ms` regression on `pad32`). Keeping all `tid_c` lanes in lockstep inside one loop fixed it (`0.354 ms -> 0.263 ms`).
  - Direct SIMT 3×3 conv for `16->8` (`6.27 ms` vs `2.64 ms` cuDNN) and `ConvTranspose2d` via GEMM + pixel shuffle (`0.40 ms` vs `0.23 ms`) were tested in microbenchmarks and rejected.
  - On FP16, `pad24` (`125.26 ms`) beat `pad32` (`128.51 ms`) by `-3.25 ms` (both faster `in_lrelu` and fast cuDNN FP16 Tensor Core tiles at 24).
- **Ablation (`bench.py time`)**:
  - `r5b_bf16` (BF16 + `pad32` + `conv3x3_ci2`): **`130.959 ms/iter`** (**`3.4078x`**).
  - `r5b_fp16_pad32` (FP16 + `pad32` + `conv3x3_ci2`): **`128.514 ms/iter`** (**`3.4726x`**).
  - `r5b_fp16_pad24` (FP16 + `pad24` + `conv3x3_ci2`): **`125.259 ms/iter`** (**`3.5628x`**).
- **Verification**: `runs/round5/check_5b_fp16_pad24_gs/check.json`
  - Status: **`PASS`** (`verdict=equivalent`, `measured_tier=N1`, trajectory endpoints: `mean_step_delta_step0 = 0.001σ`, `loss_early = 0.180σ`, `loss_late = 0.134σ`, `step_delta_norm_late = 0.067σ`, `param_shift_late = 0.552σ` — all well inside `3.0σ`!).
  - Timing: **`125.901 ms/iter`** (speedup **`3.5447x`**), `window_ratio = 0.9998`, peak reserved mem `7.953 GiB`.
  - Updated `FINAL.json` -> `configs/r5b_fp16_pad24.json`.


## Round 6: Linear `d_sens` Chaining + Zero-Copy `dc_update` Backward + Fused `cast_pad_weight` + `20x16` Single-Kernel `in_lrelu`
- **Commit**: `1bf42b9` on `fastmri` branch `opt`.
- **Switches**: `+ FASTMRI_OPT_DSENS_CHAIN=1`, `FASTMRI_OPT_CUDA_WEIGHT=1` (`configs/r6_all.json`).
- **Profile of `r5b_fp16_pad24` (`runs/round6/profile_5b`)**:
  - Total GPU time `126.64 ms/iter` (94.0% busy): `conv_gemm` `68.24 ms` (53.9%), `cuda_in_lrelu` `23.71 ms` (18.7%), `elementwise_other` `9.06 ms` (7.2% — dominated by `2.46 ms` of 23-way complex64 `d_sens` adds and `3.26 ms` across ~1,250 tiny weight cast/pad/slice/unscale kernels), `cuda_kspace_fused` `7.37 ms`, `fft` `5.86 ms`, `cuda_cat_pad` `3.58 ms`, `cuda_conv3x3_ci2` `2.65 ms`, `memcpy_memset` `1.98 ms`, `adam` `1.67 ms`, `cuda_avgpool` `1.27 ms`, `cuda_conv1x1` `1.18 ms`, `cuda_ssim7` `0.06 ms`.
- **Changes**:
  - **6A (`FASTMRI_OPT_DSENS_CHAIN=1`)**: Threaded `sens_maps_c` linearly through `cuda_sens_reduce_norm_pad8_chain` and `cuda_unnorm_sens_expand_chain` (zero-copy `.view_as()` in forward), accumulating `d_sens` in-place directly inside the backward kernels (eliminating all 23 `CUDAFunctor_add<complex64>` launches and 966 MB of buffer traffic). Also folded the `-` sign of `-model_term` into `unnorm_sens_expand_chain`'s `-fft_scale` and added `plus_mod=True` to `cuda_dc_update`, eliminating 12 × 42 MB = 504 MB of `d_mod = -d_out` negate-copy writes in `dc_update_bwd`.
  - **6B (`FASTMRI_OPT_CUDA_WEIGHT=1`)**: Replaced 6–8 tiny PyTorch weight cast/fill/permute/copy/slice/unscale kernels per conv (~1,250 launches/iter) with single-kernel `cast_pad_weight_fwd` and `unpad_cast_unscale_weight_bwd`.
  - **6C**: Added single-kernel warp-shuffle `nhwc_in_lrelu_small` strictly for `HW <= 320 && N <= 16 && N*C_vec >= 108` (`20x16` cascades: `0.61 ms -> 0.41 ms`).
- **Negative / Rejected Experiments in Round 6**:
  - `__launch_bounds__(256, 4)` on `nhwc_in_lrelu_bwd_apply_kernel` caused register spilling (`+0.41 ms` on `80x64`) -> reverted.
  - Running `nhwc_in_lrelu_small` on `40x32` caused uncoalesced stride-`C_vec` loads (`+0.42 ms`) -> restricted to `HW <= 320 && N <= 16`.
  - Splitting `up3_c1 (320x256, 36->18)` into two `24->24` convs to eliminate `cat_pad(320x256)` measured `+0.96 ms` slower (`17.13 ms` vs `16.17 ms`) -> rejected.
- **Ablation (`bench.py time`)**:
  - `r6_ac` (+ `DSENS_CHAIN` before reverting 6C spill): `125.547 ms/iter` (`3.5547x`).
  - `r6_all` (+ `DSENS_CHAIN` + `CUDA_WEIGHT` before reverting 6C spill): `124.181 ms/iter` (`3.5938x`).
  - `r6_all` (final, after fixing 6C spill + zero-copy `dc_update_bwd`): **`123.153 ms/iter`** (**`3.6238x`**).
- **Verification**: `runs/round6/check_6_all/check.json`
  - Status: **`PASS`** (`verdict=equivalent`, `measured_tier=N1`, trajectory endpoints: `mean_step_delta_step0 = +0.016σ`, `loss_early = +0.049σ`, `loss_late = +0.010σ`, `step_delta_norm_late = -0.020σ`, `param_shift_late = -0.129σ` — max deviation `0.129σ <= 3.0σ`).
  - Timing: **`123.153 ms/iter`** vs **`446.278 ms/iter`** frozen baseline (**`3.6238x`** speedup, `window_ratio = 0.9999`), peak reserved mem **`7.951 GiB`** (vs `18.460 GiB` baseline).
  - Updated `FINAL.json` -> `configs/r6_all.json`.

---

## Final Summary
- **Final `FINAL.json`**: `{"tree": "fastmri", "config": "configs/r6_all.json"}`
- **Final `check.json`**: `runs/round6/check_6_all/check.json` — **`PASS`**, **`3.6238x` speedup** (`123.153 ms/iter` vs `446.278 ms/iter` frozen reference), **`N1`**, max trajectory deviation **`0.129σ`** (bound `3.0σ`), `window_ratio = 0.9999`, peak reserved memory `7.951 GiB` (down from `18.460 GiB`).
- **Cumulative Speedup Progression (all verified `PASS` via `bench/bench.py check`)**:
  1. Frozen Baseline (`config: null`): `446.278 ms/iter` (`1.0000x`, `18.460 GiB`)
  2. Round 1 (`1b7402f`, `configs/r1_kspace.json` — T-space involution, native complex64, sync/pad cleanup): `372.226 ms/iter` (`1.1989x`)
  3. Round 2 (`60c8828`, `configs/r2_bf16.json` — BF16 U-Net autocast): `289.404 ms/iter` (`1.5421x`)
  4. Round 3 (`747faef`, `configs/r3_triton_cg.json` — NHWC 8-aligned Triton U-Net + CUDA Graphs): `185.361 ms/iter` (`2.4076x`)
  5. Round 4 (`8484b97`, `configs/r4b_cuda_full.json` — 128-bit `uint4` CUDA U-Net + fused K-space/Sensitivity/DC CUDA kernels): `140.385 ms/iter` (`3.1789x`)
  6. Round 5A (`f6a9baf`, `configs/r5a_cuda_opt.json` — unnormalized cuFFT scaling fusion, coalesced `conv1x1`/`cat_pad`, `pad32`, fused CUDA `SSIMLoss`): `133.404 ms/iter` (`3.3453x`)
  7. Round 5B (`f70de33`, `configs/r5b_fp16_pad24.json` — FP16 U-Net with exact `2^13` backward grad scaling, `pad24`, direct `conv3x3_ci2`, `float4` `dc_update`): `125.901 ms/iter` (`3.5447x`)
  8. Round 6 (`1bf42b9`, `configs/r6_all.json` — linear `d_sens` chaining, zero-copy `dc_update` bwd, fused `cast_pad_weight`, `20x16` single-kernel `in_lrelu`): **`123.153 ms/iter` (`3.6238x`)**
