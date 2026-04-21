#!/usr/bin/env python3
"""Save a color-wheel RGB visualization of a dense flow .npy (HWC or CHW, float)."""

"""
PYTHONNOUSERSITE=1 python /data/workspace/zhangshiqi/laq_flow/tools/visualize_flow_npy.py \
  "/data/shared_workspace/zhangshiqi/uwm_motion_data/laq/data/robocasa/stride_8/flows/flow_000000001.npy" \
  --out "./out.png"
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def _hsv_to_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized HSV→RGB, h,s,v in [0,1]. Returns float array HxWx3 in [0,1]."""
    h = (h % 1.0).astype(np.float64)
    s = np.clip(s.astype(np.float64), 0.0, 1.0)
    v = np.clip(v.astype(np.float64), 0.0, 1.0)
    hh = (h * 6.0) % 6.0
    i = np.floor(hh).astype(np.int64)
    f = hh - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)

    r = np.zeros_like(v)
    g = np.zeros_like(v)
    b = np.zeros_like(v)
    m0 = i == 0
    r = np.where(m0, v, r)
    g = np.where(m0, t, g)
    b = np.where(m0, p, b)
    m1 = i == 1
    r = np.where(m1, q, r)
    g = np.where(m1, v, g)
    b = np.where(m1, p, b)
    m2 = i == 2
    r = np.where(m2, p, r)
    g = np.where(m2, v, g)
    b = np.where(m2, t, b)
    m3 = i == 3
    r = np.where(m3, p, r)
    g = np.where(m3, q, g)
    b = np.where(m3, v, b)
    m4 = i == 4
    r = np.where(m4, t, r)
    g = np.where(m4, p, g)
    b = np.where(m4, v, b)
    m5 = i == 5
    r = np.where(m5, v, r)
    g = np.where(m5, p, g)
    b = np.where(m5, q, b)
    return np.stack([r, g, b], axis=-1)


def flow_to_rgb(flow_chw: np.ndarray) -> np.ndarray:
    """flow_chw: (2, H, W) float."""
    flow_np = np.asarray(flow_chw, dtype=np.float32)
    u, v = flow_np[0], flow_np[1]
    mag = np.sqrt(u * u + v * v)
    ang = np.arctan2(v, u)
    h = (ang + np.pi) / (2 * np.pi)
    s = np.ones_like(h)
    val = mag / (mag.max() + 1e-6)
    rgb = _hsv_to_rgb(h, s, val)
    return (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def load_flow_hwc(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 3:
        raise ValueError(f"expected 3D array, got {arr.shape}")
    if arr.shape[-1] == 2:
        return arr.astype(np.float32)
    if arr.shape[0] == 2:
        return np.transpose(arr, (1, 2, 0)).astype(np.float32)
    raise ValueError(f"expected ...x2 or 2xHxW, got {arr.shape}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("npy", type=str, help="Path to flow .npy")
    p.add_argument(
        "--out",
        type=str,
        default="",
        help="Output PNG path (default: <npy_stem>_vis.png next to file)",
    )
    args = p.parse_args()
    npy_path = Path(args.npy)
    flow_hwc = load_flow_hwc(npy_path)
    chw = np.transpose(flow_hwc, (2, 0, 1))
    rgb = flow_to_rgb(chw)
    out = Path(args.out) if args.out else npy_path.with_name(npy_path.stem + "_vis.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out, format="PNG")
    print(f"Saved {out} (shape {flow_hwc.shape[0]}x{flow_hwc.shape[1]}x2)")


if __name__ == "__main__":
    main()
