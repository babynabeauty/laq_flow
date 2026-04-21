import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class FlowDataset(Dataset):
    """Dataset for flow reconstruction training.

    Each line in index_jsonl should contain a `flow` field pointing to a `.npy` file
    with shape (H, W, 2) or (2, H, W).
    """

    def __init__(self, index_jsonl: str, flow_key: str = "flow", clip_value: float = 5.0):
        self.index_jsonl = Path(index_jsonl)
        self.flow_key = flow_key
        self.clip_value = clip_value
        self.samples = []

        if not self.index_jsonl.exists():
            raise FileNotFoundError(f"index file not found: {self.index_jsonl}")

        with self.index_jsonl.open("r") as f:
            for line in f:
                row = json.loads(line)
                if flow_key not in row:
                    continue
                self.samples.append(row)

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No samples with key `{flow_key}` found in {self.index_jsonl}. "
                "Please build flow files first."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        row = self.samples[idx]
        flow_path = Path(row[self.flow_key])
        flow = np.load(flow_path)

        if flow.ndim != 3:
            raise ValueError(f"Expected 3D flow array, got shape={flow.shape} from {flow_path}")

        # Convert to (2, H, W)
        if flow.shape[-1] == 2:
            flow = np.transpose(flow, (2, 0, 1))
        elif flow.shape[0] != 2:
            raise ValueError(f"Expected channel dim=2, got shape={flow.shape} from {flow_path}")

        flow = flow.astype(np.float32)
        flow = np.clip(flow, -self.clip_value, self.clip_value) / self.clip_value

        flow_t = torch.from_numpy(flow)
        out = {
            "flow": flow_t,
            "flow_path": str(flow_path),
        }
        if "img_t" in row and "img_tp1" in row:
            out["img_t_path"] = row["img_t"]
            out["img_tp1_path"] = row["img_tp1"]
        return out
