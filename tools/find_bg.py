"""Find the VQ-VAE token ID that encodes static (zero) optical flow.

Method: feed an all-zero flow tensor (same as training: normalized space; 0 stays 0)
through a frozen FlowVQVAE in eval mode and read encode() indices.

Usage (from repo root):
  python tools/find_bg.py --ckpt path/to/flow_vqvae_best.pt

By default the script infers codebook_size / embedding_dim / hidden_dim /
downsample_factor from the checkpoint weights (avoids size mismatch errors).

If you must set shapes by hand: add --no_infer_arch and pass those flags.

If you saved a full training checkpoint (dict with model/optim), pass the same path;
the script loads state_dict from the "model" key when present.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# Resolve imports like laq/train_flow_vqvae.py (package flow_vq lives under laq/)
_REPO_ROOT = Path(__file__).resolve().parents[1]
_LAQ_ROOT = _REPO_ROOT / "laq"
if str(_LAQ_ROOT) not in sys.path:
    sys.path.insert(0, str(_LAQ_ROOT))

from flow_vq.vqvae_flow import FlowVQVAE  # noqa: E402


def load_model_state(ckpt_path: Path, device: torch.device) -> dict:
    obj = torch.load(ckpt_path, map_location=device)
    if isinstance(obj, dict) and "model" in obj:
        return obj["model"]
    return obj


def infer_arch_from_state(state: dict) -> dict:
    """Infer FlowVQVAE constructor args from a saved state_dict."""
    if "vq.embeddings.weight" not in state:
        raise KeyError("state_dict missing vq.embeddings.weight; not a FlowVQVAE ckpt?")
    wq = state["vq.embeddings.weight"]
    codebook_size, embedding_dim = int(wq.shape[0]), int(wq.shape[1])
    if "encoder.0.0.weight" not in state:
        raise KeyError("state_dict missing encoder.0.0.weight")
    hidden_dim = int(state["encoder.0.0.weight"].shape[0])
    enc_indices = set()
    prefix = "encoder."
    for k in state:
        if not k.startswith(prefix):
            continue
        tail = k[len(prefix) :].split(".", 1)[0]
        if tail.isdigit():
            enc_indices.add(int(tail))
    n_enc_children = len(enc_indices)
    # Sequential: 1 first block + (downsample_factor-1) blocks + 1 conv to embedding_dim
    downsample_factor = n_enc_children - 1
    if downsample_factor < 1:
        raise ValueError(f"Could not infer downsample_factor from encoder children: {n_enc_children}")
    return {
        "codebook_size": codebook_size,
        "embedding_dim": embedding_dim,
        "hidden_dim": hidden_dim,
        "downsample_factor": downsample_factor,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Static-flow VQ token ID from zero input")
    parser.add_argument("--ckpt", type=str, required=True, help="flow_vqvae_best.pt or flow_vqvae_epoch_*.pt")
    parser.add_argument(
        "--no_infer_arch",
        action="store_true",
        help="Do not read shapes from ckpt; use --codebook_size / --embedding_dim / --hidden_dim / --downsample_factor",
    )
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--codebook_size", type=int, default=256)
    parser.add_argument("--downsample_factor", type=int, default=5)
    parser.add_argument("--vq_commitment", type=float, default=0.25)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--device", type=str, default="", help="cuda / cpu; default auto")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    state = load_model_state(ckpt_path, device)
    use_infer = not args.no_infer_arch
    if use_infer:
        arch = infer_arch_from_state(state)
        hidden_dim = arch["hidden_dim"]
        embedding_dim = arch["embedding_dim"]
        codebook_size = arch["codebook_size"]
        downsample_factor = arch["downsample_factor"]
        print(
            "Inferred from checkpoint: "
            f"codebook_size={codebook_size}, embedding_dim={embedding_dim}, "
            f"hidden_dim={hidden_dim}, downsample_factor={downsample_factor}"
        )
    else:
        hidden_dim = args.hidden_dim
        embedding_dim = args.embedding_dim
        codebook_size = args.codebook_size
        downsample_factor = args.downsample_factor

    model = FlowVQVAE(
        in_channels=2,
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        codebook_size=codebook_size,
        downsample_factor=downsample_factor,
        vq_commitment=args.vq_commitment,
    ).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()

    static_flow = torch.zeros(1, 2, args.height, args.width, device=device, dtype=torch.float32)
    with torch.no_grad():
        static_indices = model.encode(static_flow)

    flat = static_indices.view(-1)
    uniq = torch.unique(flat)
    print("Token ID map shape:", tuple(static_indices.shape))
    print("Unique IDs in map:", uniq.cpu().tolist())
    print("Counts per ID:", {int(u): int((flat == u).sum().item()) for u in uniq})
    sid = int(static_indices[0, 0, 0].item())
    print(f"Representative static ID (first spatial token): {sid}")
    if uniq.numel() == 1:
        print(f"All tokens agree — static flow ID: {int(uniq[0].item())}")
    else:
        print(
            "Note: multiple IDs appear (encoder is not perfectly spatial-constant on zeros). "
            "Use the histogram above or the mode ID for your application."
        )
        mode_id = int(torch.mode(flat.flatten())[0].item())
        print(f"Mode ID (most frequent): {mode_id}")


if __name__ == "__main__":
    main()
