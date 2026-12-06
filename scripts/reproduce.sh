#!/usr/bin/env bash
# Reproduce the frozen RBA benchmark & verification for Faster-fastMRI.
#
# Usage:
#   # Mode 1: Frozen RBA judge (requires bench/bench.json data_root or matching symlink)
#   ASSETS=/path/to/fastmri_assets CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh [time|check|final]
#
#   # Mode 2: Standalone sandwich timing on any machine with a custom DATA_ROOT
#   PYTHON=/path/to/python DATA_ROOT=/path/to/MRIData-Stanford-Knee-3D-FSE \
#     CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh standalone-time
#
# Expected dataset under DATA_ROOT (HuggingFace: arjundd/mridata-stanford-knee-3d-fse):
#   $DATA_ROOT/annotations/{train,val,test}.json
#   $DATA_ROOT/files/*.h5   (19 complete 3D FSE multi-coil knee k-space volumes)
set -euo pipefail

MODE="${1:-check}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/repro_ws}"
REF_COMMIT="91f2df4711adbb6d643df1810f234e4abcf5881b"
OPT_REF="${OPT_REF:-rba-final-verified}"

mkdir -p "${WORK_DIR}/targets"

# 1. Materialize reference (upstream 91f2df47) and candidate (rba-final-verified / 1bf42b9) trees
if [ ! -d "${WORK_DIR}/targets/reference/.git" ]; then
  git clone --no-checkout "${REPO_ROOT}" "${WORK_DIR}/targets/reference"
  git -C "${WORK_DIR}/targets/reference" checkout --detach "${REF_COMMIT}"
fi

if [ ! -d "${WORK_DIR}/fastmri/.git" ]; then
  git clone --no-checkout "${REPO_ROOT}" "${WORK_DIR}/fastmri"
  git -C "${WORK_DIR}/fastmri" checkout --detach "${OPT_REF}"
fi

if [ "${MODE}" = "standalone-time" ]; then
  PYTHON="${PYTHON:-${ASSETS:+${ASSETS}/env/bin/python}}"
  PYTHON="${PYTHON:-python3}"
  export PATH="$(dirname "${PYTHON}"):${PATH}"
  : "${DATA_ROOT:?Please set DATA_ROOT=/path/to/MRIData-Stanford-Knee-3D-FSE}"
  OUT_DIR="${WORK_DIR}/runs/standalone_time"
  mkdir -p "${OUT_DIR}"

  echo "[reproduce] Standalone sandwich timing (ref_a -> cand -> ref_b)"
  echo "[reproduce] PYTHON=${PYTHON}"
  echo "[reproduce] DATA_ROOT=${DATA_ROOT}"

  run_arm() {
    local arm="$1"
    local repo="$2"
    local use_opt="$3"
    local cache_dir="${OUT_DIR}/cache_${arm}"
    mkdir -p "${cache_dir}/triton" "${cache_dir}/inductor" "${cache_dir}/nv" "${cache_dir}/ext"
    if [ "${use_opt}" = "1" ]; then
      local cand_env
      cand_env="$("${PYTHON}" -c "import json; print(json.dumps(json.load(open('${REPO_ROOT}/configs/r6_all.json'))['environment']))")"
      env \
        TRITON_CACHE_DIR="${cache_dir}/triton" \
        TORCHINDUCTOR_CACHE_DIR="${cache_dir}/inductor" \
        CUDA_CACHE_PATH="${cache_dir}/nv" \
        TORCH_EXTENSIONS_DIR="${cache_dir}/ext" \
        FASTMRI_OPT_KSPACE=1 \
        FASTMRI_OPT_FP16=1 \
        FASTMRI_OPT_TRITON_IN=1 \
        FASTMRI_OPT_CUDA_UNET=1 \
        FASTMRI_OPT_CUDA_KSPACE=1 \
        FASTMRI_OPT_UNNORM_FFT=1 \
        FASTMRI_OPT_CUDA_SSIM=1 \
        FASTMRI_OPT_CUDA_CONV3X3=1 \
        FASTMRI_OPT_DSENS_CHAIN=1 \
        FASTMRI_OPT_CUDA_WEIGHT=1 \
        FASTMRI_OPT_CUDAGRAPH=1 \
        "${PYTHON}" "${REPO_ROOT}/bench/timing.py" \
          --repo "${repo}" \
          --data-root "${DATA_ROOT}" \
          --split train \
          --mode time \
          --out-json "${OUT_DIR}/timing_${arm}.json" \
          --cand-env-json "${cand_env}"
    else
      env \
        TRITON_CACHE_DIR="${cache_dir}/triton" \
        TORCHINDUCTOR_CACHE_DIR="${cache_dir}/inductor" \
        CUDA_CACHE_PATH="${cache_dir}/nv" \
        TORCH_EXTENSIONS_DIR="${cache_dir}/ext" \
        "${PYTHON}" "${REPO_ROOT}/bench/timing.py" \
          --repo "${repo}" \
          --data-root "${DATA_ROOT}" \
          --split train \
          --mode time \
          --out-json "${OUT_DIR}/timing_${arm}.json"
    fi
  }

  run_arm ref_a "${WORK_DIR}/targets/reference" 0
  run_arm cand  "${WORK_DIR}/fastmri"           1
  run_arm ref_b "${WORK_DIR}/targets/reference" 0

  "${PYTHON}" - "${OUT_DIR}" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
ra = json.loads((out / "timing_ref_a.json").read_text())
ca = json.loads((out / "timing_cand.json").read_text())
rb = json.loads((out / "timing_ref_b.json").read_text())
ref = 0.5 * (ra["s_per_iteration"] + rb["s_per_iteration"])
cand = ca["s_per_iteration"]
print(f"ref_a={ra['s_per_iteration']*1000:.2f} ms/it, ref_b={rb['s_per_iteration']*1000:.2f} ms/it, mean={ref*1000:.2f} ms/it")
print(f"cand={cand*1000:.2f} ms/it, speedup={ref/cand:.4f}x, peak_reserved={ca['peak_memory_reserved_gib']:.3f} GiB (ref {ra['peak_memory_reserved_gib']:.3f} GiB)")
PY
  exit 0
fi

# 2. Frozen RBA judge mode (links byte-identical bench/, numerics/, task/)
: "${ASSETS:?Please set ASSETS=/path/to/fastmri_assets}"
ln -sfn "${REPO_ROOT}/bench" "${WORK_DIR}/bench"
ln -sfn "${REPO_ROOT}/numerics" "${WORK_DIR}/numerics"
ln -sfn "${REPO_ROOT}/task" "${WORK_DIR}/task"
cp -f "${REPO_ROOT}/configs/r6_all.json" "${WORK_DIR}/r6_all.json"

PYTHON="${ASSETS}/env/bin/python"
export ASSETS

cd "${WORK_DIR}"
echo "[reproduce] WORK_DIR=${WORK_DIR}"
echo "[reproduce] ASSETS=${ASSETS}"
echo "[reproduce] MODE=${MODE}"

case "${MODE}" in
  time)
    "${PYTHON}" bench/bench.py time --tree fastmri --config r6_all.json --out runs/repro_time
    ;;
  check)
    "${PYTHON}" bench/bench.py check --tree fastmri --config r6_all.json --out runs/repro_check
    ;;
  final)
    touch "${WORK_DIR}/task/final-evaluation"
    trap 'mv -f "${WORK_DIR}/task/final-evaluation" "${WORK_DIR}/task/.final-evaluation.done" 2>/dev/null || true' EXIT
    "${PYTHON}" bench/bench.py check --final --tree fastmri --config r6_all.json --out runs/repro_final
    ;;
  *)
    echo "Unknown mode: ${MODE} (expected: time | check | final | standalone-time)" >&2
    exit 1
    ;;
esac
