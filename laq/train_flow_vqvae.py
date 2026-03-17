import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from matplotlib.colors import hsv_to_rgb
from PIL import Image

from flow_vq.flow_dataset import FlowDataset
from flow_vq.vqvae_flow import FlowVQVAE


def flow_to_rgb(flow_chw: torch.Tensor) -> np.ndarray:
    """Convert a 2xHxW flow map to RGB visualization."""
    flow_np = flow_chw.detach().cpu().numpy()
    u, v = flow_np[0], flow_np[1]
    mag = np.sqrt(u * u + v * v)
    ang = np.arctan2(v, u)

    h = (ang + np.pi) / (2 * np.pi)
    s = np.ones_like(h)
    val = mag / (mag.max() + 1e-6)

    hsv = np.stack([h, s, val], axis=-1)
    rgb = hsv_to_rgb(hsv)
    return (rgb * 255.0).astype(np.uint8)


def save_flow_comparison(flow_batch, recon_batch, save_path: Path) -> None:
    rows = []
    for i in range(flow_batch.shape[0]):
        gt_rgb = flow_to_rgb(flow_batch[i])
        pred_rgb = flow_to_rgb(recon_batch[i])
        row = np.concatenate([gt_rgb, pred_rgb], axis=1)
        rows.append(row)
    canvas = np.concatenate(rows, axis=0)
    Image.fromarray(canvas).save(save_path)


def cosine_lr_with_warmup(optimizer, step, total_steps, warmup_steps, base_lr, min_lr=1e-6):
    if step < warmup_steps:
        lr = base_lr * step / max(1, warmup_steps)
    else:
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index_jsonl", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="flow_vq_results")
    parser.add_argument("--flow_key", type=str, default="flow")
    parser.add_argument("--clip_value", type=float, default=5.0)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--codebook_size", type=int, default=256)
    parser.add_argument("--downsample_factor", type=int, default=5,
                        help="Number of 2x downsamples. 128->4: factor=5, 128->8: factor=4")
    parser.add_argument("--vq_weight", type=float, default=1.0)
    parser.add_argument("--vq_commitment", type=float, default=0.25)
    parser.add_argument("--val_ratio", type=float, default=0.02)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--vis_every", type=int, default=5)
    parser.add_argument("--num_vis_samples", type=int, default=10)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_ds = FlowDataset(args.index_jsonl, flow_key=args.flow_key, clip_value=args.clip_value)
    val_size = max(1, int(len(full_ds) * args.val_ratio))
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(
        full_ds, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_dl = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=torch.cuda.is_available(), drop_last=True,
    )
    val_dl = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
    )

    model = FlowVQVAE(
        in_channels=2,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        codebook_size=args.codebook_size,
        downsample_factor=args.downsample_factor,
        vq_commitment=args.vq_commitment,
    ).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    total_steps = args.epochs * len(train_dl)
    warmup_steps = args.warmup_epochs * len(train_dl)

    spatial_size = 128 // (2 ** args.downsample_factor)
    print(f"Dataset: {train_size} train / {val_size} val")
    print(f"Encoder output: {spatial_size}x{spatial_size} = {spatial_size**2} tokens, "
          f"codebook_size={args.codebook_size}")
    print(f"Total steps: {total_steps}, warmup: {warmup_steps}")

    global_step = 0
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_dl, desc=f"epoch {epoch}")
        running = {"loss": 0.0, "recon": 0.0, "vq": 0.0, "unique": 0.0}
        n_batches = 0

        for batch in pbar:
            cur_lr = cosine_lr_with_warmup(optim, global_step, total_steps, warmup_steps, args.lr)
            flow = batch["flow"].to(device, non_blocking=True)
            out = model(flow, vq_weight=args.vq_weight)
            loss = out["loss"]

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optim.step()

            global_step += 1
            n_batches += 1
            running["loss"] += out["loss"].item()
            running["recon"] += out["recon_loss"].item()
            running["vq"] += out["vq_loss"].item()
            running["unique"] += out["unique_codes"]
            pbar.set_postfix(
                loss=f"{out['loss'].item():.4f}",
                recon=f"{out['recon_loss'].item():.4f}",
                vq=f"{out['vq_loss'].item():.4f}",
                uniq=int(out["unique_codes"]),
                lr=f"{cur_lr:.2e}",
            )

        n = max(1, n_batches)
        print(
            f"[epoch {epoch}] "
            f"loss={running['loss']/n:.4f} "
            f"recon={running['recon']/n:.4f} "
            f"vq={running['vq']/n:.4f} "
            f"unique={running['unique']/n:.0f}/{args.codebook_size}"
        )

        # --- validation ---
        model.eval()
        val_running = {"loss": 0.0, "recon": 0.0}
        val_n = 0
        last_flow = None
        last_recon = None
        with torch.no_grad():
            for batch in val_dl:
                flow = batch["flow"].to(device, non_blocking=True)
                out = model(flow, vq_weight=args.vq_weight)
                val_running["loss"] += out["loss"].item()
                val_running["recon"] += out["recon_loss"].item()
                val_n += 1
                if last_flow is None:
                    n_vis = min(args.num_vis_samples, flow.shape[0])
                    last_flow = flow[:n_vis].cpu()
                    last_recon = out["recon"][:n_vis].cpu()

        vn = max(1, val_n)
        val_loss = val_running["loss"] / vn
        print(f"  val: loss={val_loss:.4f} recon={val_running['recon']/vn:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), out_dir / "flow_vqvae_best.pt")
            print(f"  -> new best model saved (val_loss={val_loss:.4f})")

        if args.vis_every > 0 and epoch % args.vis_every == 0 and last_flow is not None:
            vis_path = out_dir / f"flow_vs_recon_epoch_{epoch}.png"
            save_flow_comparison(last_flow, last_recon, vis_path)

        if args.save_every > 0 and epoch % args.save_every == 0:
            ckpt = {
                "epoch": epoch,
                "step": global_step,
                "model": model.state_dict(),
                "optim": optim.state_dict(),
                "args": vars(args),
                "best_val_loss": best_val_loss,
            }
            torch.save(ckpt, out_dir / f"flow_vqvae_epoch_{epoch}.pt")

    torch.save(model.state_dict(), out_dir / "flow_vqvae_final.pt")
    print(f"Training done. Best val_loss={best_val_loss:.4f}. Checkpoints in {out_dir}")


if __name__ == "__main__":
    main()
