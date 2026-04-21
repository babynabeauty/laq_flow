#!/usr/bin/env python3
"""Screen RAFT (or dense) flow .npy files for piecewise-constant / 'blocky' appearance.

For each flow field, we measure how well it is approximated by an 8x8 (or kxk)
cell-wise constant field: avg_pool k -> nearest upsample k. Low relative MSE
means the map looks like a coarse grid of flat tiles (similar to blocky viz).

Optionally joins row index with index_with_flow.jsonl for img_t / img_tp1 paths.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np


def _to_hwc(flow: np.ndarray) -> np.ndarray:
    if flow.ndim != 3:
        raise ValueError(f"expected 3D flow, got shape={flow.shape}")
    if flow.shape[-1] == 2:
        return flow.astype(np.float32)
    if flow.shape[0] == 2:
        return np.transpose(flow, (1, 2, 0)).astype(np.float32)
    raise ValueError(f"cannot interpret shape={flow.shape} as HWx2 or 2xHxW")


def piecewise_const_rel_mse(flow_hwc: np.ndarray, k: int) -> float:
    """Relative MSE between flow and nearest-upsample of kxk average-pooled flow."""
    h, w, _ = flow_hwc.shape
    if h < k or w < k:
        return float("nan")
    h2, w2 = (h // k) * k, (w // k) * k
    f = flow_hwc[:h2, :w2, :]
    # (h2//k, k, w2//k, k, 2) -> mean over k,k
    blocks = f.reshape(h2 // k, k, w2 // k, k, 2).mean(axis=(1, 3))
    up = np.repeat(np.repeat(blocks, k, axis=0), k, axis=1)
    var = float(np.var(f))
    mse = float(np.mean((f - up) ** 2))
    return mse / (var + 1e-8)


def flow_index_from_name(path: Path) -> int | None:
    m = re.match(r"flow_(\d+)\.npy$", path.name)
    return int(m.group(1)) if m else None


def load_jsonl_rows(path: Path, max_rows: int | None) -> list[dict] | None:
    if not path.is_file():
        return None
    rows: list[dict] = []
    with path.open("r") as f:
        for i, line in enumerate(f):
            if max_rows is not None and i >= max_rows:
                break
            rows.append(json.loads(line))
    return rows


def _process_one(
    p: Path,
    ks: tuple[int, ...],
    rows: list[dict] | None,
) -> dict | None:
    idx = flow_index_from_name(p)
    try:
        arr = np.load(p)
        f = _to_hwc(arr)
    except (OSError, ValueError):
        return None
    h, w, c = f.shape
    mag = np.sqrt(np.sum(f**2, axis=-1))
    rec: dict = {
        "file": p.name,
        "row_index": idx if idx is not None else "",
        "h": h,
        "w": w,
        "mean_mag": float(np.mean(mag)),
        "std_mag": float(np.std(mag)),
    }
    for k in ks:
        rec[f"rel_mse_k{k}"] = piecewise_const_rel_mse(f, k)
    k_main = max(ks)
    rec["block_score"] = rec[f"rel_mse_k{k_main}"]
    if rows is not None and idx is not None and 0 <= idx < len(rows):
        row = rows[idx]
        rec["img_t"] = row.get("img_t", "")
        rec["img_tp1"] = row.get("img_tp1", "")
        rec["episode_id"] = row.get("episode_id", "")
        rec["t"] = row.get("t", "")
        rec["flow_key_path"] = row.get("flow", str(p))
    return rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--flow_dir",
        type=str,
        default="/data/shared_workspace/zhangshiqi/uwm_motion_data/laq/data/robocasa/stride_8/flows",
    )
    parser.add_argument(
        "--index_jsonl",
        type=str,
        default="",
        help="Optional: same line order as when flows were built (e.g. index_with_flow.jsonl).",
    )
    parser.add_argument("--ks", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--top", type=int, default=80, help="How many most-blocky files to print")
    parser.add_argument("--max_files", type=int, default=0, help="0 = scan all flow_*.npy")
    parser.add_argument("--workers", type=int, default=16, help="Thread pool size for np.load")
    parser.add_argument(
        "--out_csv",
        type=str,
        default="",
        help="Write full ranking CSV here (default: <flow_dir>/../flow_blockiness_scan.csv)",
    )
    args = parser.parse_args()

    flow_dir = Path(args.flow_dir)
    if not flow_dir.is_dir():
        raise FileNotFoundError(f"flow_dir not found: {flow_dir}")

    paths = sorted(flow_dir.glob("flow_*.npy"), key=lambda p: flow_index_from_name(p) or -1)
    if args.max_files > 0:
        paths = paths[: args.max_files]

    index_path = Path(args.index_jsonl) if args.index_jsonl else flow_dir.parent / "index_with_flow.jsonl"
    rows = load_jsonl_rows(index_path, max_rows=None)
    if rows is None:
        print(f"[warn] no index jsonl at {index_path}; CSV will omit img paths")

    ks_t = tuple(args.ks)
    records: list[dict] = []
    n_done = 0
    n_skip = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(_process_one, p, ks_t, rows): p for p in paths}
        for fut in as_completed(futs):
            rec = fut.result()
            n_done += 1
            if rec is None:
                n_skip += 1
                p = futs[fut]
                print(f"[skip] {p.name}", file=sys.stderr)
                continue
            records.append(rec)
            if n_done % 2000 == 0 or n_done == len(paths):
                print(f"[progress] {n_done}/{len(paths)}", flush=True, file=sys.stderr)

    if not records:
        raise RuntimeError("no valid flow files processed")

    def _sort_key(r: dict) -> tuple[float, float]:
        bs = r["block_score"]
        if isinstance(bs, float) and math.isnan(bs):
            bs = float("inf")
        r8 = r.get("rel_mse_k8", 0.0)
        if isinstance(r8, float) and math.isnan(r8):
            r8 = float("inf")
        return (bs, r8)

    # lower rel_mse => more piecewise-constant / blockier
    records.sort(key=_sort_key)

    out_csv = Path(args.out_csv) if args.out_csv else flow_dir.parent / "flow_blockiness_scan.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(records[0].keys())
    with out_csv.open("w", newline="") as fcsv:
        wcsv = csv.DictWriter(fcsv, fieldnames=fieldnames)
        wcsv.writeheader()
        wcsv.writerows(records)
    print(f"Wrote {len(records)} rows to {out_csv}")

    print(f"\nTop {args.top} most blocky (lowest rel_mse_k{max(args.ks)} = piecewise-{max(args.ks)} constant):")
    for r in records[: args.top]:
        tail = ""
        if r.get("img_t"):
            tail = f"\n    img_t={r['img_t']}\n    img_tp1={r.get('img_tp1','')}"
        print(
            f"  {r['file']} row={r['row_index']} ep={r.get('episode_id','')} t={r.get('t','')} "
            f"shape={r['h']}x{r['w']} mean_mag={r['mean_mag']:.5f} "
            + " ".join(f"rel_mse_k{k}={r.get(f'rel_mse_k{k}', float('nan')):.4e}" for k in args.ks)
            + tail
        )


if __name__ == "__main__":
    main()
