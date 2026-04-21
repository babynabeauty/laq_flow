import argparse
import collections
import gc
import json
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


def infer_vis_group_from_flow_path(flow_path: str) -> str:
    p = str(flow_path).replace("\\", "/")
    if "/libero/" in p:
        return "libero"
    if "/robocasa/" in p:
        return "robocasa"
    if "/sthv2/" in p:
        return "sthv2"
    return "other"


def balanced_vis_indices(
    samples: list,
    val_indices: list,
    flow_key: str,
    num_total: int,
    rng: np.random.Generator,
) -> list:
    """Pick validation indices with equal count per inferred data source (libero/robocasa/sthv2/other)."""
    by_g: dict[str, list] = collections.defaultdict(list)
    for idx in val_indices:
        fp = samples[idx].get(flow_key, "")
        g = infer_vis_group_from_flow_path(fp)
        by_g[g].append(idx)
    by_g = {g: v for g, v in by_g.items() if v}
    if not by_g:
        idxs = list(val_indices)
        rng.shuffle(idxs)
        return idxs[: min(num_total, len(idxs))]

    groups = sorted(by_g.keys(), key=lambda x: (x == "other", x))
    k = len(groups)
    base = num_total // k
    rem = num_total % k
    out: list = []
    for gi, g in enumerate(groups):
        want = base + (1 if gi < rem else 0)
        pool = list(by_g[g])
        rng.shuffle(pool)
        take = min(want, len(pool))
        out.extend(pool[:take])
    if len(out) < num_total:
        rest = [i for i in val_indices if i not in out]
        rng.shuffle(rest)
        out.extend(rest[: num_total - len(out)])
    rng.shuffle(out)
    return out[:num_total]


def load_image_rgb(path: str, target_hw: tuple[int, int]) -> np.ndarray:
    """Load image as uint8 HxWx3, resize to (H,W) = target_hw."""
    im = Image.open(path).convert("RGB")
    h, w = target_hw
    if im.size != (w, h):
        im = im.resize((w, h), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def save_flow_comparison(
    flow_batch,
    recon_batch,
    save_path: Path,
    img_t_list: list | None = None,
    img_tp1_list: list | None = None,
) -> None:
    """Each row: img_t | img_tp1 | flow_gt | flow_recon (RGB visualizations)."""
    rows = []
    n = flow_batch.shape[0]
    for i in range(n):
        gt_rgb = flow_to_rgb(flow_batch[i])
        pred_rgb = flow_to_rgb(recon_batch[i])
        h, w = gt_rgb.shape[:2]
        if img_t_list is not None and i < len(img_t_list) and img_t_list[i] is not None:
            a = np.asarray(img_t_list[i], dtype=np.uint8)
            if a.shape[0] != h or a.shape[1] != w:
                a = np.asarray(
                    Image.fromarray(a).resize((w, h), Image.BILINEAR), dtype=np.uint8
                )
        else:
            a = np.zeros((h, w, 3), dtype=np.uint8)
        if img_tp1_list is not None and i < len(img_tp1_list) and img_tp1_list[i] is not None:
            b = np.asarray(img_tp1_list[i], dtype=np.uint8)
            if b.shape[0] != h or b.shape[1] != w:
                b = np.asarray(
                    Image.fromarray(b).resize((w, h), Image.BILINEAR), dtype=np.uint8
                )
        else:
            b = np.zeros((h, w, 3), dtype=np.uint8)
        row = np.concatenate([a, b, gt_rgb, pred_rgb], axis=1)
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


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    args: argparse.Namespace,
) -> dict[str, float]:
    """Validation / eval: losses, val-wide codebook usage, optional EPE, optional per-source stats."""
    codebook_size = int(args.codebook_size)
    used = torch.zeros(codebook_size, dtype=torch.bool, device=device)
    sum_flow_n = 0
    sum_loss_flow = 0.0
    sum_recon_flow = 0.0
    sum_latent_n = 0
    sum_vq_latent = 0.0
    sum_epe_pix = 0.0
    sum_epe_w = 0
    sum_loss_batch = 0.0
    n_batches = 0

    stratify = not bool(getattr(args, "no_stratify_val", False))
    val_epe = not bool(getattr(args, "no_val_epe", False))
    groups = ("libero", "robocasa", "sthv2", "other")
    g_recon_num: dict[str, float] = {g: 0.0 for g in groups}
    g_flow_w: dict[str, float] = {g: 0.0 for g in groups}
    g_epe_num: dict[str, float] = {g: 0.0 for g in groups}
    g_epe_w: dict[str, int] = {g: 0 for g in groups}
    g_vq_sum: dict[str, float] = {g: 0.0 for g in groups}
    g_count: dict[str, int] = {g: 0 for g in groups}
    g_used: dict[str, torch.Tensor] = {
        g: torch.zeros(codebook_size, dtype=torch.bool, device=device) for g in groups
    }

    model.eval()
    for batch in loader:
        flow = batch["flow"].to(device, non_blocking=True)
        flow_n = int(flow.numel())
        out = model(flow, vq_weight=args.vq_weight)
        loss_b = out["loss"].item()
        recon_b = out["recon_loss"].item()
        vq_b = out["vq_loss"].item()
        indices = out["indices"]
        latent_n = int(indices.numel())
        recon = out["recon"]

        sum_flow_n += flow_n
        sum_loss_flow += loss_b * flow_n
        sum_recon_flow += recon_b * flow_n
        sum_latent_n += latent_n
        sum_vq_latent += vq_b * latent_n
        sum_loss_batch += loss_b
        n_batches += 1

        uq = indices.reshape(-1).unique()
        used.index_fill_(0, uq.long(), True)

        if val_epe:
            diff = (recon - flow) * float(args.clip_value)
            epe_map = diff.pow(2).sum(dim=1).sqrt()
            sum_epe_pix += float(epe_map.sum().item())
            sum_epe_w += int(epe_map.numel())

        if stratify:
            paths = batch.get("flow_path")
            if paths is None:
                paths = [""] * flow.shape[0]
            elif not isinstance(paths, (list, tuple)):
                paths = [paths] * flow.shape[0]
            bsz, _, h, w = flow.shape
            vq_share = vq_b / max(1, bsz)
            for b in range(bsz):
                g = infer_vis_group_from_flow_path(str(paths[b]))
                if g not in g_recon_num:
                    g = "other"
                n_pix = 2 * h * w
                r_b = float((recon[b] - flow[b]).abs().mean().item())
                g_recon_num[g] += r_b * n_pix
                g_flow_w[g] += float(n_pix)
                g_vq_sum[g] += vq_share
                g_count[g] += 1
                g_uq = indices[b].reshape(-1).unique()
                g_used[g].index_fill_(0, g_uq.long(), True)
                if val_epe:
                    d_b = (recon[b : b + 1] - flow[b : b + 1]) * float(args.clip_value)
                    epe_b = d_b.pow(2).sum(dim=1).sqrt()
                    g_epe_num[g] += float(epe_b.sum().item())
                    g_epe_w[g] += int(epe_b.numel())

        del out, recon, flow, indices

    eps = 1e-12
    val_recon = sum_recon_flow / max(sum_flow_n, eps)
    val_vq = sum_vq_latent / max(sum_latent_n, eps)
    val_total_decomp = val_recon + float(args.vq_weight) * val_vq
    val_loss_pixel_weighted = sum_loss_flow / max(sum_flow_n, eps)
    val_loss_batchmean = sum_loss_batch / max(n_batches, 1)

    num_active = int(used.sum().item())
    usage_ratio = num_active / max(codebook_size, 1)

    metrics: dict[str, float] = {
        "val/loss": float(val_loss_batchmean),
        "val/recon_l1": float(val_recon),
        "val/vq_loss": float(val_vq),
        "val/total_loss_decomp": float(val_total_decomp),
        "val/total_loss_pixel_weighted": float(val_loss_pixel_weighted),
        "val/num_active_codes": float(num_active),
        "val/codebook_usage_ratio": float(usage_ratio),
    }
    if val_epe and sum_epe_w > 0:
        metrics["val/epe_denorm"] = float(sum_epe_pix / sum_epe_w)

    if stratify:
        for g in groups:
            if g_flow_w[g] > 0:
                metrics[f"val/{g}/recon_l1"] = float(g_recon_num[g] / g_flow_w[g])
            if val_epe and g_epe_w[g] > 0:
                metrics[f"val/{g}/epe_denorm"] = float(g_epe_num[g] / g_epe_w[g])
            if g_count[g] > 0:
                metrics[f"val/{g}/vq_loss"] = float(g_vq_sum[g] / g_count[g])
            na_g = int(g_used[g].sum().item())
            metrics[f"val/{g}/num_active_codes"] = float(na_g)
            metrics[f"val/{g}/codebook_usage_ratio"] = float(na_g / max(codebook_size, 1))

    return metrics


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
    parser.add_argument("--resume_ckpt", type=str, default="",
                        help="Path to checkpoint (.pt) for resuming training")
    parser.add_argument("--no_stratify_val", action="store_true",
                        help="Disable per-source val metrics (libero/robocasa/sthv2)")
    parser.add_argument("--no_val_epe", action="store_true",
                        help="Skip denormalized EPE on val (saves a little compute)")
    parser.add_argument("--metrics_log", type=str, default="",
                        help="Append one JSON line per epoch (path); empty disables")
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
    print("********************************************************")
    print(f"args.downsample_factor: {args.downsample_factor}")
    print("********************************************************")
    model = FlowVQVAE(
        in_channels=2,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        codebook_size=args.codebook_size,
        downsample_factor=args.downsample_factor,
        vq_commitment=args.vq_commitment,
    ).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")
    if args.resume_ckpt:
        ckpt_path = Path(args.resume_ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"resume checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            if "optim" in ckpt:
                optim.load_state_dict(ckpt["optim"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            global_step = int(ckpt.get("step", 0))
            best_val_loss = float(ckpt.get("best_val_loss", best_val_loss))
            print(
                f"Resumed from {ckpt_path}: start_epoch={start_epoch}, "
                f"global_step={global_step}, best_val_loss={best_val_loss:.4f}"
            )
        else:
            model.load_state_dict(ckpt)
            print(f"Loaded model-only checkpoint from {ckpt_path}; optimizer not resumed.")

    total_steps = args.epochs * len(train_dl)
    warmup_steps = args.warmup_epochs * len(train_dl)

    spatial_size = 128 // (2 ** args.downsample_factor)
    print(f"Dataset: {train_size} train / {val_size} val")
    print(f"Encoder output: {spatial_size}x{spatial_size} = {spatial_size**2} tokens, "
          f"codebook_size={args.codebook_size}")
    print(f"Total steps: {total_steps}, warmup: {warmup_steps}")

    if start_epoch > args.epochs:
        raise ValueError(
            f"resume start_epoch={start_epoch} is greater than epochs={args.epochs}; "
            "please increase --epochs."
        )

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        pbar = tqdm(train_dl, desc=f"epoch {epoch}")
        running = {"loss": 0.0, "recon": 0.0, "vq": 0.0, "unique": 0.0}
        n_batches = 0

        for batch in pbar:
            cur_lr = cosine_lr_with_warmup(optim, global_step, total_steps, warmup_steps, args.lr)
            flow = batch["flow"].to(device, non_blocking=True)
            out = model(flow, vq_weight=args.vq_weight)
            loss = out["loss"]
            del out["recon"], out["indices"]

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
            del out, loss, flow

        n = max(1, n_batches)
        del pbar
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[epoch {epoch}] "
            f"loss={running['loss']/n:.4f} "
            f"recon={running['recon']/n:.4f} "
            f"vq={running['vq']/n:.4f} "
            f"unique={running['unique']/n:.0f}/{args.codebook_size}"
        )

        # --- validation / eval metrics ---
        metrics = evaluate(model, val_dl, device, args)
        val_loss = metrics["val/loss"]
        val_recon = metrics["val/recon_l1"]
        val_vq = metrics["val/vq_loss"]
        n_act = int(metrics["val/num_active_codes"])
        usage = metrics["val/codebook_usage_ratio"]
        line = (
            f"  val: loss={val_loss:.4f} recon_l1={val_recon:.4f} vq={val_vq:.4f} "
            f"codes={n_act}/{args.codebook_size} usage={usage:.3f}"
        )
        if "val/epe_denorm" in metrics:
            line += f" epe_denorm={metrics['val/epe_denorm']:.4f}"
        print(line)
        if not args.no_stratify_val:
            parts = []
            for g in ("libero", "robocasa", "sthv2", "other"):
                rk = f"val/{g}/recon_l1"
                if rk in metrics:
                    parts.append(f"{g}:recon={metrics[rk]:.4f}")
                ek = f"val/{g}/epe_denorm"
                if ek in metrics:
                    parts.append(f"{g}:epe={metrics[ek]:.4f}")
            if parts:
                print("  val(by_src): " + " ".join(parts))

        if args.metrics_log:
            log_path = Path(args.metrics_log)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            row = {"epoch": epoch, **metrics}
            with log_path.open("a") as mf:
                mf.write(json.dumps(row) + "\n")

        gc.collect()
        torch.cuda.empty_cache()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), out_dir / "flow_vqvae_best.pt")
            print(f"  -> new best model saved (val/loss={val_loss:.4f})")

        if (
            args.vis_every > 0
            and epoch % args.vis_every == 0
            and args.num_vis_samples > 0
            and len(val_ds.indices) > 0
        ):
            n_vis = min(args.num_vis_samples, len(val_ds.indices))
            rng_vis = np.random.default_rng(42 + epoch)
            vis_idx = balanced_vis_indices(
                full_ds.samples,
                list(val_ds.indices),
                args.flow_key,
                n_vis,
                rng_vis,
            )
            vis_flow_cpu = torch.stack([full_ds[i]["flow"] for i in vis_idx])
            img_t_list: list = []
            img_tp1_list: list = []
            h0, w0 = int(vis_flow_cpu.shape[2]), int(vis_flow_cpu.shape[3])
            for i in vis_idx:
                row = full_ds.samples[i]
                p_t = row.get("img_t")
                p_tp1 = row.get("img_tp1")
                try:
                    if p_t and p_tp1:
                        img_t_list.append(load_image_rgb(p_t, (h0, w0)))
                        img_tp1_list.append(load_image_rgb(p_tp1, (h0, w0)))
                    else:
                        img_t_list.append(None)
                        img_tp1_list.append(None)
                except OSError:
                    img_t_list.append(None)
                    img_tp1_list.append(None)
            with torch.no_grad():
                vf = vis_flow_cpu.to(device, non_blocking=True)
                vout = model(vf, vq_weight=args.vq_weight)
                vis_recon_cpu = vout["recon"].cpu()
                del vout, vf
            vis_path = out_dir / f"flow_vs_recon_epoch_{epoch}.png"
            save_flow_comparison(
                vis_flow_cpu,
                vis_recon_cpu,
                vis_path,
                img_t_list=img_t_list,
                img_tp1_list=img_tp1_list,
            )
            del vis_flow_cpu, vis_recon_cpu
            gc.collect()
            torch.cuda.empty_cache()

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

        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / (1024 ** 2)
            reserved = torch.cuda.memory_reserved() / (1024 ** 2)
            print(f"  GPU mem: allocated={alloc:.0f}MB, reserved={reserved:.0f}MB")

    torch.save(model.state_dict(), out_dir / "flow_vqvae_final.pt")
    print(f"Training done. Best val_loss={best_val_loss:.4f}. Checkpoints in {out_dir}")


if __name__ == "__main__":
    main()
