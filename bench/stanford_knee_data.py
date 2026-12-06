"""Dataset loader for MRIData-Stanford-Knee-3D-FSE compatible with upstream fastMRI VarNet.

Reads the canonical read-only MRIData-Stanford-Knee-3D-FSE dataset:
  - annotations/{train,val,test}.json (official Stanford MIMI split: 14 train / 2 val / 3 test)
  - files/<uuid>.h5 (each volume: 320 slices of 8-coil 320x256 hybrid k-space)

Ground-truth RSS target and max_value are computed directly with standard torch.fft
inside the frozen bench code (never delegating target generation to candidate code),
while k-space masking uses upstream `fastmri.data.subsample` and `fastmri.data.transforms`.
"""

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def _compute_gt_rss_and_max(kspace_chw: np.ndarray) -> Tuple[np.ndarray, float]:
    """Compute exact centered 2D IFFT root-sum-of-squares target for a (C, H, W) complex64 slice."""
    k_t = torch.from_numpy(np.ascontiguousarray(kspace_chw, dtype=np.complex64))
    # Centered 2D IFFT (ortho) matching fastmri.ifft2c_new
    k_shift = torch.fft.ifftshift(k_t, dim=(-2, -1))
    img_c = torch.fft.ifftn(k_shift, dim=(-2, -1), norm="ortho")
    img_c = torch.fft.fftshift(img_c, dim=(-2, -1))
    rss = torch.sqrt((img_c.real * img_c.real + img_c.imag * img_c.imag).sum(dim=0))
    rss_np = rss.numpy().astype(np.float32, copy=False)
    max_val = float(rss_np.max())
    if max_val <= 0.0:
        max_val = 1.0
    return rss_np, max_val


def _extract_kspace_slice(h5f: h5py.File, slice_idx: int) -> np.ndarray:
    """Extract a single (C, H, W) complex64 2D multi-coil k-space slice from a Stanford 3D FSE .h5 file."""
    ds = h5f["kspace"]
    # Standard meddlr/mridata-stanford-knee-3d-fse layout: (X=320, Y=320, Z=256, Coils=8)
    # Also handle (S, C, H, W) if ever encountered.
    shape = ds.shape
    raw = ds[slice_idx]
    if len(shape) == 4 and shape[-1] <= 32 and shape[-1] < shape[1] and shape[-1] < shape[2]:
        # (H, W, C) -> (C, H, W)
        arr = np.transpose(raw, (2, 0, 1))
    elif len(shape) == 4:
        # Already (C, H, W)
        arr = raw
    else:
        raise ValueError(f"Unsupported kspace shape in {h5f.filename}: {shape}")

    if np.iscomplexobj(arr):
        return np.ascontiguousarray(arr, dtype=np.complex64)
    if arr.ndim == 4 and arr.shape[-1] == 2:
        c = arr[..., 0].astype(np.float32) + 1j * arr[..., 1].astype(np.float32)
        return np.ascontiguousarray(c, dtype=np.complex64)
    raise ValueError(f"Unsupported kspace dtype/shape: {arr.dtype}, {arr.shape}")


class StanfordKneeVarNetDataset(Dataset):
    """2D multi-coil slice dataset over MRIData-Stanford-Knee-3D-FSE for fastMRI VarNet."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        transform: Optional[Callable] = None,
        allow_partial: bool = False,
        slice_margin: int = 0,
    ):
        self.data_root = Path(data_root).resolve()
        self.split = str(split)
        self.transform = transform
        self.slice_margin = int(slice_margin)

        ann_path = self.data_root / "annotations" / f"{self.split}.json"
        if not ann_path.is_file():
            raise FileNotFoundError(f"Annotation split not found: {ann_path}")
        ann = json.loads(ann_path.read_text())

        self.examples: List[Tuple[Path, int, Dict[str, Any]]] = []
        missing: List[str] = []
        for item in ann["images"]:
            fname = item["file_name"]
            fpath = self.data_root / "files" / fname
            if not fpath.is_file():
                missing.append(fname)
                continue
            ksize = item.get("kspace_size")
            if ksize and len(ksize) == 4:
                n_slices = int(ksize[0])
                h, w = int(ksize[1]), int(ksize[2])
            else:
                with h5py.File(fpath, "r") as hf:
                    sh = hf["kspace"].shape
                    n_slices = int(sh[0])
                    if sh[-1] <= 32:
                        h, w = int(sh[1]), int(sh[2])
                    else:
                        h, w = int(sh[2]), int(sh[3])
            lo = self.slice_margin
            hi = max(lo + 1, n_slices - self.slice_margin)
            base_attrs = {
                "padding_left": 0,
                "padding_right": w,
                "recon_size": (h, w),
                "acquisition": "SAG_3D_CUBE_PDwtd",
            }
            for s in range(lo, hi):
                self.examples.append((fpath, s, base_attrs))

        if missing and not allow_partial:
            raise FileNotFoundError(
                f"Split '{self.split}' is incomplete ({len(missing)}/{len(ann['images'])} missing): {missing[:5]}"
            )
        if not self.examples:
            raise RuntimeError(f"No .h5 volumes found in {self.data_root / 'files'} for split '{self.split}'")

        # Per-process HDF5 file handle cache (safe across DataLoader worker forks because opened lazily)
        self._handles: Dict[Path, h5py.File] = {}

    def _get_handle(self, path: Path) -> h5py.File:
        hf = self._handles.get(path)
        if hf is None or not hf.id.valid:
            hf = h5py.File(path, "r")
            self._handles[path] = hf
        return hf

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        fpath, slice_idx, base_attrs = self.examples[idx]
        hf = self._get_handle(fpath)
        kspace = _extract_kspace_slice(hf, slice_idx)
        target, max_value = _compute_gt_rss_and_max(kspace)
        attrs = dict(base_attrs)
        attrs["max"] = max_value

        if self.transform is None:
            return kspace, None, target, attrs, fpath.name, slice_idx
        return self.transform(kspace, None, target, attrs, fpath.name, slice_idx)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_handles"] = {}
        return state

    def close(self):
        for hf in self._handles.values():
            try:
                hf.close()
            except Exception:
                pass
        self._handles.clear()
