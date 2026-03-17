"""Dataset that yields pairs of consecutive optical-flow maps from the same video.

JSONL format (one line per flow):
    {"video_id": "...", "flow": "/path/to/flow.npy", ...}

Consecutive rows sharing the same ``video_id`` are treated as temporally
ordered within that video.  Pairs are formed from entries separated by
``offset`` steps within each video group.

Each ``__getitem__`` returns a tensor of shape ``(2, 2, H, W)`` –
two flow maps (each with u, v channels) stacked along the time axis,
matching the ``(C, T, H, W)`` convention expected by
``LatentActionQuantization``.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class FlowPairDataset(Dataset):
    def __init__(
        self,
        index_jsonl: str,
        flow_key: str = "flow",
        clip_value: float = 5.0,
        offset: int = 1,
    ):
        self.flow_key = flow_key
        self.clip_value = clip_value
        self.offset = offset

        index_path = Path(index_jsonl)
        if not index_path.exists():
            raise FileNotFoundError(f"Index not found: {index_path}")

        video_groups: dict[str, list[dict]] = defaultdict(list)
        with index_path.open("r") as f:
            for line in f:
                row = json.loads(line)
                if flow_key not in row:
                    continue
                vid = row.get("video_id", "__default__")
                video_groups[vid].append(row)

        self.pairs: list[tuple[str, str]] = []
        for vid in sorted(video_groups.keys()):
            entries = video_groups[vid]
            for i in range(len(entries) - offset):
                flow_a = entries[i][flow_key]
                flow_b = entries[i + offset][flow_key]
                self.pairs.append((flow_a, flow_b))

        if len(self.pairs) == 0:
            raise RuntimeError(
                f"No flow pairs built from {index_path} "
                f"(offset={offset}, flow_key={flow_key})."
            )

    def __len__(self):
        return len(self.pairs)

    def _load_flow(self, path: str) -> torch.Tensor:
        flow = np.load(path).astype(np.float32)
        if flow.ndim != 3:
            raise ValueError(f"Expected 3-D flow, got shape={flow.shape} from {path}")
        if flow.shape[-1] == 2:
            flow = np.transpose(flow, (2, 0, 1))  # (H,W,2) -> (2,H,W)
        elif flow.shape[0] != 2:
            raise ValueError(f"Expected channel dim=2, got shape={flow.shape} from {path}")
        flow = np.clip(flow, -self.clip_value, self.clip_value) / self.clip_value
        return torch.from_numpy(flow)  # (2, H, W)

    def __getitem__(self, idx):
        path_a, path_b = self.pairs[idx]
        flow_a = self._load_flow(path_a).unsqueeze(1)  # (2, 1, H, W)
        flow_b = self._load_flow(path_b).unsqueeze(1)  # (2, 1, H, W)
        return torch.cat([flow_a, flow_b], dim=1)       # (2, 2, H, W)
