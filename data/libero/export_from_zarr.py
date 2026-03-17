"""Export mini-data directly from LIBERO zarr datasets.

Usage:
  python data/libero/export_from_zarr.py --num_episodes 50 --max_steps 64 --seed 42
"""

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

try:
    import zarr
except ImportError as exc:
    raise ImportError("Please install zarr first: pip install zarr") from exc


DEFAULT_DATASET_DIRS = [
    "/data1/shared_workspace/zhangshiqi/dataset/libero/datasets/libero_10",
    "/data1/shared_workspace/zhangshiqi/dataset/libero/datasets/libero_90"
]
DEFAULT_OUT_ROOT = "/data1/workspace/zhangshiqi/LAPA/data/mini_libero"
DEFAULT_CAMERA_KEY = "obs.agentview_rgb"


def save_img(arr: np.ndarray, path: Path) -> None:
    Image.fromarray(arr).save(path, quality=95)


def discover_zarr_roots(dataset_dirs: List[str]) -> List[Path]:
    roots: List[Path] = []
    for ds in dataset_dirs:
        ds_path = Path(ds)
        if not ds_path.exists():
            continue
        for p in sorted(ds_path.iterdir()):
            if p.is_dir() and p.name.endswith(".zarr"):
                if p.name.endwith(".")
                roots.append(p)
    return roots


def load_episode_ranges(zarr_root: Path) -> List[Tuple[int, int]]:
    z = zarr.open(str(zarr_root), mode="r")
    ends = z["meta"]["episode_ends"][:]
    starts = np.concatenate(([0], ends[:-1]))
    return list(zip(starts.tolist(), ends.tolist()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_root", type=str, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--dataset_dirs", nargs="+", default=DEFAULT_DATASET_DIRS)
    parser.add_argument("--camera_key", type=str, default=DEFAULT_CAMERA_KEY)
    parser.add_argument("--num_episodes", type=int, default=30)
    parser.add_argument("--max_steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frame_stride", type=int, default=1)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out_root = Path(args.out_root)
    (out_root / "episodes").mkdir(parents=True, exist_ok=True)
    index_path = out_root / "index.jsonl"
    import ipdb
    ipdb.set_trace()
    zarr_roots = discover_zarr_roots(args.dataset_dirs)
    if not zarr_roots:
        raise FileNotFoundError("No .zarr directories found under dataset_dirs")
    print("Detected zarr roots:")
    for zr in zarr_roots:
        print(f"  - {zr}")

    all_episodes = []
    for zr in zarr_roots:
        for local_ep_id, (start, end) in enumerate(load_episode_ranges(zr)):
            if end - start >= 2:
                all_episodes.append((zr, local_ep_id, start, end))

    if not all_episodes:
        raise RuntimeError("No valid episodes (len >= 2) found in discovered zarrs")

    rng.shuffle(all_episodes)
    chosen = all_episodes[: min(args.num_episodes, len(all_episodes))]
    total_episodes = len(all_episodes)
    selected_episodes = len(chosen)

    with open(index_path, "w") as f_index:
        for out_ep_id, (zr, src_ep_id, start, end) in enumerate(chosen):
            z = zarr.open(str(zr), mode="r")
            data_grp = z["data"]
            if args.camera_key not in data_grp:
                continue

            camera_arr = data_grp[args.camera_key]
            action_arr = data_grp["action"]

            frame_indices = np.arange(start, end, args.frame_stride, dtype=np.int64)
            frame_indices = frame_indices[: args.max_steps]
            if frame_indices.size < 2:
                continue

            ep_dir = out_root / "episodes" / f"ep_{out_ep_id:06d}"
            ep_dir.mkdir(parents=True, exist_ok=True)

            frames = camera_arr.get_orthogonal_selection(
                (frame_indices, slice(None), slice(None), slice(None))
            )
            actions = action_arr.get_orthogonal_selection((frame_indices[:-1], slice(None)))
            np.save(ep_dir / "actions.npy", actions.astype(np.float32))

            flow_key = None
            if "optical_flow_raft_latent" in data_grp:
                flow_key = "optical_flow_raft_latent"
            elif "motion_vector" in data_grp:
                flow_key = "motion_vector"

            if flow_key is not None:
                flow_arr = data_grp[flow_key]
                flow_latent = flow_arr.get_orthogonal_selection(
                    (frame_indices[:-1],)
                    + tuple(slice(None) for _ in range(flow_arr.ndim - 1))
                )
                np.save(ep_dir / "flow_latent.npy", np.asarray(flow_latent, dtype=np.float32))

            for local_t, frame in enumerate(frames):
                save_img(frame, ep_dir / f"img_{local_t:06d}.jpg")

            meta = {
                "episode_id": out_ep_id,
                "source_zarr": str(zr),
                "source_episode_id": int(src_ep_id),
                "source_start": int(start),
                "source_end": int(end),
                "num_frames": int(frames.shape[0]),
                "camera_key": args.camera_key,
                "action_dim": int(actions.shape[-1]),
                "frame_stride": int(args.frame_stride),
                "flow_latent_key": flow_key,
            }
            with open(ep_dir / "episode_meta.json", "w") as f:
                json.dump(meta, f, indent=2)

            for t in range(frames.shape[0] - 1):
                row = {
                    "episode_id": out_ep_id,
                    "t": t,
                    "img_t": str(ep_dir / f"img_{t:06d}.jpg"),
                    "img_tp1": str(ep_dir / f"img_{t+1:06d}.jpg"),
                    "action_t": str(ep_dir / "actions.npy"),
                    "source_zarr": str(zr),
                    "source_episode_id": int(src_ep_id),
                }
                if flow_key is not None:
                    row["flow_latent_t"] = str(ep_dir / "flow_latent.npy")
                f_index.write(json.dumps(row) + "\n")

    print(f"Done. mini-data at: {out_root}")
    print(f"Index: {index_path}")
    print(f"Total available episodes: {total_episodes}")
    print(f"Selected episodes for export: {selected_episodes}")


if __name__ == "__main__":
    main()
