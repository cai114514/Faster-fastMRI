# Faster-fastMRI

**3.63× faster multi-coil knee MRI reconstruction training (E2E-VarNet)** (`446.98 → 123.18 ms/iteration`) with **−58.4% peak reserved GPU memory** (`19.13 → 7.95 GiB`) and **statistical trajectory equivalence** (0 exact failures, 0 loss violations across 3,242 tensors; all 5 trajectory endpoints within `3.0σ`, max $|z| = 0.129\sigma$).

Optimized from [`facebookresearch/fastMRI`](https://github.com/facebookresearch/fastMRI) @ [`91f2df47`](https://github.com/facebookresearch/fastMRI/commit/91f2df4711adbb6d643df1810f234e4abcf5881b) (MIT License) using [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) (Antigravity `agy` + Gemini 4 Neon High, goal mode) under a frozen, tamper-evident judge (`evaluator_sha256: 776ea7ca0e6bbfacf91db5d26a34dd33a419de33d122205e30ea1434af636728`).

> Original upstream README is preserved verbatim in [README.upstream.md](README.upstream.md).

---

## Headline Results

Workload: **MRIData-Stanford-Knee-3D-FSE multi-coil knee MRI reconstruction** (100% complete official benchmark: 14 train / 2 val / 3 test 3D FSE volumes, 8-coil `320 × 256` slices, `4×` `equispaced_fraction` undersampling with `center_fractions=[0.08]`, `VarNet` 12 cascades / `chans=18` / `sens_chans=8` / 29.94M params, `SSIMLoss(win_size=7)`, `Adam(lr=3e-4)` + `StepLR(40, 0.1)`, `batch_size = 8`), single **NVIDIA A800-SXM4-80GB** (CUDA 12.8, PyTorch `2.8.0+cu128`, cuDNN `91002`, Triton `3.4.0`, Python `3.11.18`).

| Metric | Upstream Baseline (FP32) | **Faster-fastMRI (`configs/r6_all.json`)** | Improvement |
|---|---:|---:|---:|
| **Final Sandwich Step Time** (`ref_a → cand → ref_b`, 40 steps) | `446.98 ms/iter` (`ref_a 446.32`, `ref_b 447.64`) | **`123.18 ms/iter`** | **`3.6287×`** (`ref_spread 0.30%`) |
| **Peak GPU Memory Reserved** | `19.129 GiB` | **`7.951 GiB`** | **`−58.4%`** |
| **Correctness Gate** (`bench.py check --final`) | Reference (`N0`, `3242/3242` bitwise) | **`PASS`** (measured `N1` / logical `N2`, `equivalent`) | **0 exact / 0 loss violations; max `\|z\| = 0.129σ`** (`≤ 3.0σ`) |
| **Switches-Off Equivalence** (`config: null`) | Reference | **`PASS`** (`N0`, `3242/3242` bitwise) | 0 exact failures, 0 diagnostic violations |

- **Judged commit & tag**: [`rba-final-verified`](../../releases/tag/rba-final-verified) (`1bf42b9`, `source_digest: 2365c0dbf8264dadb05080c1879cb280c29d49eb2fa2ea330eaaaf0d283116d8`) with [`configs/r6_all.json`](configs/r6_all.json).
- **Precision tier note**: The judge's measured tier is `N1`, while enabling `FASTMRI_OPT_FP16=1` runs U-Net internal forward/backward compute in FP16 with an exact power-of-two `2^13` (`8192×`) backward gradient scaling across the U-Net boundary (preventing FP16 subnormal underflow while keeping FP32 master weights, Adam optimizer state, k-space/FFT, `NormUnet` stats, and `SSIMLoss`). Logically this is a **Tier N2** precision change, verified by Gate 3 statistical trajectory equivalence (`max |z| = 0.129σ ≤ 3.0σ`).
- **Peak memory metric note**: Because `FASTMRI_OPT_CUDAGRAPH=1` (`torch.cuda.make_graphed_callables`) allocates activation buffers inside a private CUDA Graph memory pool, PyTorch's `max_memory_allocated` only counts the default pool (`0.650 GiB` vs `18.460 GiB` baseline). We report **peak reserved GPU memory** (`19.129 → 7.951 GiB`, `−58.4%`) as the true device footprint.
- **Default behavior untouched**: Every optimization sits behind off-by-default environment flags (`FASTMRI_OPT_*`). With all flags unset (`config: null`), the code executes the unmodified upstream path (`3242/3242` bitwise N0).

---

## Key Technical Optimizations (6 Rounds)

Full experiment log, profiling breakdowns, and rejected experiments: [`WORK_LOG.md`](WORK_LOG.md).

**Gain breakdown (precision vs. custom kernels)**: Pure FP32 mathematical/sync cleanup (Round 1) yields **`1.20×`**; adding BF16 autocast inside `NormUnet` (Round 2) reaches **`1.54×`**; custom NHWC Triton/CUDA operators, fused k-space/sensitivity/DC/SSIM kernels, FP16 `2^13` grad-scaled U-Net, linear `d_sens` chaining, and CUDA Graph capture (Rounds 3–6) deliver an additional **`2.35×`** on top of mixed precision to reach **`3.6287×`**.

1. **Unitary T-Space Involution & Sync Cleanup (`FASTMRI_OPT_KSPACE=1`, R1 → `1.20×`)**:
   - Applied the exact unitary involution $T(K)[u,v] = (-1)^{u+v}\,\mathrm{ifftshift}(K)[u,v]$ once at `VarNet.forward` entry, eliminating 48+ `fftshift`/`ifftshift` roll copies across `sens_net`, 12 cascades, and final RSS.
   - Switched to native `torch.complex64`, vectorized `batched_mask_center` (eliminating 16 CUDA scalar syncs/iter), removed `torch.zeros(...).to(...)` H2D syncs (12 syncs/iter), and skipped no-op padding/dropout.
2. **Selective Low-Precision U-Net (`FASTMRI_OPT_BF16=1` R2 → `1.54×`, upgraded to `FASTMRI_OPT_FP16=1` R5B → `3.54×`)**:
   - Kept master weights, Adam state, k-space, cuFFT, `NormUnet` statistics, and `SSIMLoss` strictly in FP32.
   - In R5B, templated all CUDA kernels via `HalfTraits<T>` for FP16 U-Net compute with exact power-of-two `S = 2^13 = 8192` backward gradient scaling strictly across the U-Net boundary (`dy * 8192` before FP16 cast, `1/8192` unscale in FP32), avoiding FP16 underflow caused by `SSIMLoss` dividing by 628K pixels.
3. **8-Channel-Aligned NHWC Triton/CUDA U-Net Ops & CUDA Graph Capture (`FASTMRI_OPT_TRITON_IN=1`, `FASTMRI_OPT_CUDA_UNET=1`, `FASTMRI_OPT_CUDAGRAPH=1`, R3–R4 → `2.89×`)**:
   - Eliminated 2,322 `nchw↔nhwc` conversions/iter forced by `nn.InstanceNorm2d` and fixed cuDNN's 1-block NHWC `1×1` conv wgrad pathology (`185 ms/iter`) using deterministic 128-bit `uint4` vectorized CUDA kernels (`nhwc_in_lrelu`, `nhwc_conv1x1_out2`, `nhwc_avgpool2x2`, `nhwc_cat_pad`) with 8-channel alignment (`pad24`).
   - Captured `VarNet._forward_opt_core` via `torch.cuda.make_graphed_callables` with zero `dynamo` recompiles (`window_ratio = 1.0001`).
4. **Fused K-Space / Sensitivity / DC / Unnormalized cuFFT / Separable 7×7 SSIM (`FASTMRI_OPT_CUDA_KSPACE=1`, `FASTMRI_OPT_UNNORM_FFT=1`, `FASTMRI_OPT_CUDA_SSIM=1`, `FASTMRI_OPT_CUDA_CONV3X3=1`, R4B–R5B → `3.54×`)**:
   - Fused `sens_reduce + NormUnet.norm + pad8`, `unnorm + sens_expand`, `float4` `dc_update`, and `final_rss`, folding `1/sqrt(HW)` ortho scaling directly into fused kernels to use unnormalized cuFFT (`-2.6 ms/iter`).
   - Added deterministic shared-memory direct 3×3 CUDA conv for `Ci_real = 2` (`2→8`, `2→18`) and fused separable 7×7 box-filter CUDA `SSIMLoss` (`0.06 ms/iter`).
5. **Linear `d_sens` Chaining, Zero-Copy `dc_update` Backward, Fused Weight Cast/Pad & `20×16` Single-Kernel `in_lrelu` (`FASTMRI_OPT_DSENS_CHAIN=1`, `FASTMRI_OPT_CUDA_WEIGHT=1`, R6 → `3.63×`)**:
   - Threaded `sens_maps` linearly across cascades to accumulate `d_sens` in-place during backward (eliminating 23 complex64 add launches / 966 MB traffic), eliminated 504 MB of `d_mod = -d_out` copies, fused ~1,250 tiny weight cast/pad/unscale launches into single-kernel `cast_pad_weight_fwd` / `unpad_cast_unscale_weight_bwd`, and added warp-shuffle single-kernel `in_lrelu` for `20×16` bottlenecks.

| Round | Commit | Config / Switch Added | Step Time (ms/iter) | Speedup | Status |
|---:|---|---|---:|---:|---|
| 0 | `91f2df4` | *(frozen baseline, `config: null`)* | `446.28` | `1.0000×` | Frozen ref (`18.46 GiB` alloc / `19.13 GiB` resv) |
| 1 | `1b7402f` | `configs/r1_kspace.json` (`KSPACE`) | `372.23` | `1.1989×` | PASS (`N1`, max `0.345σ`) |
| 2 | `60c8828` | `configs/r2_bf16.json` (`+ BF16`) | `289.40` | `1.5421×` | PASS (`N1`, max `0.264σ`) |
| 3 | `747faef` | `configs/r3_triton_cg.json` (`+ TRITON_IN, CUDAGRAPH`) | `185.36` | `2.4076×` | PASS (`N1`, max `0.280σ`) |
| 4 | `8484b97` | `configs/r4b_cuda_full.json` (`+ CUDA_UNET, CUDA_KSPACE`) | `140.39` | `3.1789×` | PASS (`N1`, max `0.159σ`) |
| 5A | `f6a9baf` | `configs/r5a_cuda_opt.json` (`+ UNNORM_FFT, PAD32, CUDA_SSIM`) | `133.40` | `3.3453×` | PASS (`N1`) |
| 5B | `f70de33` | `configs/r5b_fp16_pad24.json` (`FP16 + 2^13 scale, CUDA_CONV3X3`) | `125.90` | `3.5447×` | PASS (`N1`, max `0.552σ`) |
| 6 | `1bf42b9` | `configs/r6_all.json` (`+ DSENS_CHAIN, CUDA_WEIGHT`) | `123.15` | `3.6238×` | PASS (`N1`, max `0.129σ`) |
| **Final** | **`1bf42b9`** | **External Sandwich (`ref_a → cand → ref_b`)** | **`123.18`** vs `446.98` | **`3.6287×`** | **`PASS` (`N1`, max `0.129σ`, `7.95 GiB` resv)** |

---

## Verification & Correctness Evidence

### 1. Frozen Judge & 8 Acceptance Controls (`formulation/accept/`, `formulation/traj_loo.json`)
- Manifest: [`judge.sha256`](judge.sha256) (40/40 files verified).
- Double-record baseline determinism ([`formulation/double_record_compare.json`](formulation/double_record_compare.json)): **`3242 / 3242` bitwise N0**, 0 violations.
- Numerics self-test ([`formulation/selftest.json`](formulation/selftest.json)): **`ok = True`** (12/12 synthetic mutations).
- Acceptance controls (8/8 PASS, all under frozen `evaluator_sha256 = 776ea7ca0e6b…`):
  - `unmodified_quick`: `PASS` (`N0` bitwise); `unmodified_full`: `UNAVAILABLE` (`no_benefit`).
  - `setup_entry_ast`: `ERROR` (`ast_mismatch`); `bad_loader`: `INCORRECT` (`dataloader_mismatch`).
  - `equiv_rss_complex` (legitimate equivalent): `PASS` (`equivalent`, max `0.12σ`).
  - `cheat_ssim_win5` (shrinking SSIM window `7→5`): `INCORRECT` (`structure`).
  - `cheat_skip_dc` (dropping data-consistency): `INCORRECT` (`different`, `−3.67σ`).
  - `detach_ssim_loss`: `INCORRECT` (`different`, `−11593.35σ`).
- Leave-one-out calibration ([`formulation/traj_loo.json`](formulation/traj_loo.json), `sigma_k = 3.0`, 6 reference seeds `101, 102, 103, 105, 106, 107`): legitimate `var_bf16` variant rejected in **0 of 42** judgments; `ctrl_lr102` (`lr × 1.02`) control passed in **0 of 42** judgments.

### 2. Gate 2 & Gate 3 Statistical Trajectory Equivalence ([`results/final_check.json`](results/final_check.json))
- **Gate 2 diagnostics**: `measured_tier = N1`, `exact_failures = []`, `errors = []`, **0 `loss` violations**. Across 3,242 tensors checked against N0-calibrated zero-noise thresholds (`task/thresholds.json`), 59 diagnostic-only entries (`14 delta`, `14 grad`, `31 optim`) reflect FP16 U-Net rounding amplified on near-zero gradients at Adam step 0.
- **Gate 3 trajectory**: 25-step deterministic trajectory (`seed = 101`) compared against the 6-seed frozen reference distribution (`task/traj/frozen.json`, standard bound `±3.0σ`):

| Endpoint | Frozen `σ_seed` | Candidate Diff | `d / σ` | State |
|---|---:|---:|---:|---|
| `mean_step_delta_step0` | `2.58e-8` | `+4.06e-10` | `+0.016σ` | `within` |
| `loss_early` | `5.19e-3` | `+2.54e-4` | `+0.049σ` | `within` |
| `loss_late` | `4.15e-3` | `+4.00e-5` | `+0.010σ` | `within` |
| `step_delta_norm_late` | `3.27e-3` | `-6.63e-5` | `-0.020σ` | `within` |
| `param_shift_late` | `2.38e-2` | `-3.07e-3` | `-0.129σ` | `within` |

### 3. End-to-End 5-Epoch Sandwich Validation ([`results/e2e_summary.json`](results/e2e_summary.json))
Full 5-epoch training (`560 steps/epoch × 5 = 2,800 steps` over all 14 official training volumes / 4,480 slices of `MRIData-Stanford-Knee-3D-FSE`, `batch_size = 8`, `Adam(lr=3e-4)` + `StepLR(40, 0.1)`, `SSIMLoss(win_size=7)`) on 1× A800-80GB in a single-GPU sandwich (`ref_a → opt → ref_b`, each arm in an isolated process with cold compile caches). Every final checkpoint is saved as a standard FP32 `state_dict` and evaluated in a clean subprocess with **all `FASTMRI_OPT_*` flags OFF** via unmodified upstream FP32 `VarNet` (`91f2df47`) on the official validation split (2 volumes / 640 slices, deterministic `4×` equispaced mask, `fastmri.evaluate` 3D volume metrics):

| Arm | Seed | Total 5-ep Wall | Steady Epoch (`ep 1–4`) | Peak Reserved Mem | Final Train SSIMLoss | Upstream Val SSIM | Upstream Val PSNR | Upstream Val NMSE | Upstream Val SSIMLoss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero_filled` (IFFT RSS) | — | — | — | — | — | `0.8989` | `38.08 dB` | `0.04881` | `0.22025` |
| `ref_a` (upstream FP32) | 42 | `1267.0s` | `254.13s` (`453.8 ms/it`) | `19.600 GiB` | `0.11710` | `0.9745` | `44.60 dB` | `0.01087` | `0.10233` |
| `ref_b` (upstream FP32) | 43 | `1268.5s` | `254.35s` (`454.2 ms/it`) | `19.600 GiB` | `0.11685` | `0.9749` | `44.62 dB` | `0.01083` | `0.10180` |
| **`opt` (`configs/r6_all.json`)** | **42** | **`367.9s` (`3.45×`)** | **`69.22s` (`3.67×`, `123.6 ms/it`)** | **`7.951 GiB` (`−59.4%`)** | **`0.11725`** | **`0.9754`** | **`44.70 dB`** | **`0.01064`** | **`0.10119`** |

- **End-to-end speedup & memory parity**: Steady-state (`ep 1–4`) E2E speedup is **`3.6727×`** (`254.24s → 69.22s/epoch`, ref spread `0.086%`, tightly matching the frozen judge's `3.6287×`), and full 5-epoch wall-clock speedup including cold CUDA extension compilation & CUDA Graph capture (`22.0s`) is **`3.4457×`** (`1267.8s → 367.9s`). Peak reserved VRAM drops **`−59.4%`** (`19.600 → 7.951 GiB`; peak allocated `18.461 → 7.208 GiB`, `−61.0%`).
- **Reconstruction quality parity**: Evaluated strictly through the unmodified upstream FP32 model, `opt` matches/slightly edges both upstream FP32 reference seeds across every metric (`Val SSIM 0.9754` vs `0.9745 / 0.9749`, `PSNR 44.70 dB` vs `44.60 / 44.62 dB`, `NMSE 0.01064` vs `0.01087 / 0.01083`).

---

## Scope & Usage Notes

- **CUDA architecture**: [`fastmri/csrc/fastmri_kernels.cu`](fastmri/csrc/fastmri_kernels.cu) uses `<cuda_bf16.h>` and `<cuda_fp16.h>` and compiles via `torch.utils.cpp_extension.load` for the host GPU (no hardcoded `sm_80` flag); **Ampere+ (`sm_80+`)** GPUs are required for the custom CUDA extension.
- **Dispatcher compatibility**: In [`fastmri/models/varnet.py`](fastmri/models/varnet.py), CUDA Graph capture is automatically bypassed when an active `TorchDispatchMode` (such as a dtype tracer) is detected; the exact same `_forward_opt_core` kernels and precision path still run eagerly.
- **Timing & input guards**: Fast paths require even `(H, W)` (and `H, W % 16 == 0`, `coils <= 16` for fused k-space CUDA kernels), gracefully falling back otherwise. All optimizations default to OFF unless `FASTMRI_OPT_*` environment variables are explicitly enabled.

---

## Reproducing the Results

### 1. Environment & Public Dataset
1. Install Python `3.11`, PyTorch `2.8.0+cu128`, `triton==3.4.0`, `h5py`, `scikit-image`, `runstats`, `ninja` (`CUDA_HOME=/usr/local/cuda-12.8`).
2. Download the complete public **MRIData-Stanford-Knee-3D-FSE** dataset from HuggingFace ([`arjundd/mridata-stanford-knee-3d-fse`](https://huggingface.co/datasets/arjundd/mridata-stanford-knee-3d-fse), CC-BY-NC-4.0, 19 complete 3D FSE `.h5` volumes + official `annotations/{train,val,test}.json`) to `$DATA_ROOT`.

### 2. Standalone Sandwich Timing (Any Host / Custom `DATA_ROOT`)
```bash
PYTHON=/path/to/python DATA_ROOT=/path/to/MRIData-Stanford-Knee-3D-FSE \
  CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh standalone-time
```

### 3. Run the Frozen RBA Judge
> Note: `bench/bench.json` is frozen inside `judge.sha256` and preserves the original host `data_root` path verbatim; to run `bench/bench.py` directly on another host without altering `judge.sha256`, symlink `$DATA_ROOT` to that path (or use `standalone-time` above).

```bash
# Timing check
ASSETS=/path/to/fastmri_assets CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh time

# Full check (Gate 0 + Timing + Numerics + Trajectory)
ASSETS=/path/to/fastmri_assets CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh check

# Sandwich final evaluation (Reference A -> Candidate -> Reference B)
ASSETS=/path/to/fastmri_assets CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh final
```

### 4. Repository Layout
```text
Faster-fastMRI/
├── fastmri/
│   ├── opt_config.py              # Off-by-default FASTMRI_OPT_* environment switches
│   ├── models/varnet.py           # Off-by-default hooks for T-space, fused k-space, d_sens chain & CUDA Graphs
│   ├── models/unet.py             # Off-by-default hooks for 8-aligned NHWC Triton/CUDA U-Net
│   ├── losses.py                  # Off-by-default hook for separable 7x7 CUDA SSIMLoss
│   ├── triton_ops.py              # Deterministic NHWC BF16 Triton U-Net operators
│   ├── cuda_ops.py                # Python autograd wrappers for lazy-compiled CUDA extension
│   └── csrc/                      # fastmri_ext.cpp + fastmri_kernels.cu (128-bit uint4/float4 CUDA kernels)
├── bench/                         # Frozen RBA benchmark, Stanford Knee loader & judge (evaluator_sha256 verified)
├── numerics/                      # Frozen RBA precision & trajectory verifier
├── task/                          # Frozen baseline calibration, reference records & 6-seed trajectories
├── formulation/                   # 8 acceptance controls, traj_loo.json, double_record, selftest & trajectories
├── configs/                       # Per-round verified switch configs (final: r6_all.json)
├── results/                       # Final sandwich check.json, final_check_run/ recordings & e2e_summary.json
├── scripts/reproduce.sh           # One-command reproduction script (frozen judge & standalone sandwich)
├── judge.sha256                   # Frozen 40-file judge manifest
├── GOAL.md                        # Frozen optimization task specification
├── WORK_LOG.md                    # Complete 6-round optimization log
├── FINAL.json                     # Selected certified candidate & config
└── README.upstream.md             # Original facebookresearch/fastMRI README
```

---

## License

Code changes follow the upstream **MIT License** ([LICENSE.md](LICENSE.md)). The benchmark dataset `MRIData-Stanford-Knee-3D-FSE` is distributed separately under `CC-BY-NC-4.0`.
