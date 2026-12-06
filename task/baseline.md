# Frozen Baseline Summary — fastMRI E2E-VarNet (MRIData-Stanford-Knee-3D-FSE)

- **Upstream repository**: `facebookresearch/fastMRI` @ `91f2df4711adbb6d643df1810f234e4abcf5881b` (MIT License)
- **Hardware**: `1 × NVIDIA A800-SXM4-80GB` (Ampere `sm_80`, 80 GB HBM2e)
- **Software**: Python `3.11.18`, PyTorch `2.8.0+cu128`, CUDA `12.8`, cuDNN `91002`
- **Dataset**: `MRIData-Stanford-Knee-3D-FSE` (official Stanford MIMI `train` split: 14 volumes, 4,480 8-coil `320 × 256` slices; 4× equispaced undersampling with `center_fractions=[0.08]`)
- **Model & Recipe**: `VarNet(num_cascades=12, sens_chans=8, sens_pools=4, chans=18, pools=4, mask_center=True)` (29.94M parameters), `SSIMLoss(win_size=7)`, `Adam(lr=3e-4, weight_decay=0.0)`, `StepLR(step_size=40, gamma=0.1)`, `batch_size = 8`, `num_workers = 4`, `pin_memory = True`

## Frozen Timing (`task/timing_ref.json`, 3 fresh cold-start runs)

| Metric | Value |
| :--- | :---: |
| Reference runs (`2 × 20 = 40` timed steps after 10 warmup) | `17.8725 s`, `17.8607 s`, `17.8202 s` |
| Mean total / per-iteration time | **`17.8511 s`** / **`446.278 ms/iter`** |
| Spread across 3 runs | **`0.29%`** (`0.0029`) |
| Window ratio (`w0 / w1`) | `0.9995` |
| Peak GPU memory allocated | `18.460 GiB` |
| Startup to first iteration | `3.08 s` |
| GPU busy (5-iter Kineto window, 41,155 kernels) | `86.5%` |

## Frozen Correctness & Statistical Calibration

- **Gate 2 double-recording self-check**: `3242 / 3242` bitwise identical (**`N0`**, 0 violations, 0 unresolved).
- **`numerics selftest`**: `ok = True` (12/12 synthetic mutations passed).
- **Gate 3 trajectory calibration (`task/traj/frozen.json`)**: 6 independent reference seeds (`101, 102, 103, 105, 106, 107`), 25 steps each, 5 endpoints (`mean_step_delta_step0`, `loss_early`, `loss_late`, `step_delta_norm_late`, `param_shift_late`), bound `sigma_k = 3.0`.
- **Calibration LOO (`traj-loo`)**: legitimate variant (`bf16_amp`) `0 / 42` false rejections; control arm (`lr × 1.02`) `0 / 42` missed detections (`ok = True`).
