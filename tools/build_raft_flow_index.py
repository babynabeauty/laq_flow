"""Build RAFT flow files from an image-pair index jsonl.

Input index rows should at least contain:
  - img_t
  - img_tp1

Output:
  - save flow .npy files under --flow_dir
  - write a new jsonl with an added `flow` field
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
from torchvision.transforms import functional as TF
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True


@torch.no_grad()
def predict_flow(model, img1_path: str, img2_path: str, device: str,
                 resize=None):
    img1 = Image.open(img1_path).convert("RGB")
    img2 = Image.open(img2_path).convert("RGB")
    if resize is not None:
        img1 = img1.resize((resize[1], resize[0]), Image.BILINEAR)
        img2 = img2.resize((resize[1], resize[0]), Image.BILINEAR)
    t1 = TF.to_tensor(img1).unsqueeze(0).to(device)
    t2 = TF.to_tensor(img2).unsqueeze(0).to(device)
    flow_pred = model(t1, t2)[-1]  # [1, 2, H, W]
    flow = flow_pred[0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)  # HWC
    return flow


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_index", type=str, required=True)
    parser.add_argument("--output_index", type=str, required=True)
    parser.add_argument("--flow_dir", type=str, required=True)
    parser.add_argument("--flow_key", type=str, default="flow")
    parser.add_argument(
        "--resize", type=int, nargs=2, default=None, metavar=("H", "W"),
        help="Resize images to (H, W) before computing flow.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="If flow_{i:09d}.npy already exists, skip RAFT and reuse it (for interrupted runs).",
    )
    args = parser.parse_args()

    input_index = Path(args.input_index)
    output_index = Path(args.output_index)
    flow_dir = Path(args.flow_dir)
    flow_dir.mkdir(parents=True, exist_ok=True)
    output_index.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = Raft_Large_Weights.DEFAULT
    model = raft_large(weights=weights, progress=True).to(device).eval()

    rows = []
    with input_index.open("r") as f:
        for line in f:
            rows.append(json.loads(line))

    if args.resume:
        n_glob = len(list(flow_dir.glob("flow_*.npy")))
        print(
            f"[resume] flow_dir={flow_dir.resolve()} | "
            f"existing flow_*.npy: {n_glob} | index rows: {len(rows)}. "
            "tqdm always shows 1..N; reused rows are fast, new rows run RAFT (~seconds/it)."
        )

    skipped = 0
    written = 0
    reused = 0
    with output_index.open("w") as fout:
        for i, row in enumerate(tqdm(rows, desc="Building RAFT flow")):
            img_t = row["img_t"]
            img_tp1 = row["img_tp1"]
            flow_path = flow_dir / f"flow_{i:09d}.npy"
            if args.resume and flow_path.is_file():
                try:
                    arr = np.load(flow_path)
                    ok = False
                    if arr.ndim == 3:
                        if arr.shape[-1] == 2:
                            ok = True
                        elif arr.shape[0] == 2:
                            ok = True
                    if ok:
                        row[args.flow_key] = str(flow_path.resolve())
                        fout.write(json.dumps(row) + "\n")
                        written += 1
                        reused += 1
                        continue
                except (OSError, ValueError):
                    pass
            try:
                flow = predict_flow(model, img_t, img_tp1, device=device,
                                    resize=args.resize)
            except (OSError, ValueError) as exc:
                tqdm.write(f"[SKIP] row {i}: {exc}")
                skipped += 1
                continue
            np.save(flow_path, flow)
            row[args.flow_key] = str(flow_path.resolve())
            fout.write(json.dumps(row) + "\n")
            written += 1

    print(f"Done. Wrote {written} rows to: {output_index} (skipped {skipped}, reused_existing {reused})")
    print(f"Flow files at: {flow_dir}")


if __name__ == "__main__":
    main()
