"""Flow VQ-VAE (encoder / VQ / decoder).

Training-time visualization (RGB frames + flow GT vs recon) lives in
``laq/train_flow_vqvae.py``, not in this module.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EMAVectorQuantizer(nn.Module):
    """Vector Quantizer with EMA codebook updates and dead-code reset."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        commitment_cost: float = 0.25,
        ema_decay: float = 0.99,
        reset_threshold: int = 20, #死代码重置阈值
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.ema_decay = ema_decay
        self.reset_threshold = reset_threshold

        self.embeddings = nn.Embedding(num_embeddings, embedding_dim)
        self.embeddings.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)

        self.register_buffer("ema_cluster_size", torch.zeros(num_embeddings))
        self.register_buffer("ema_embed_sum", self.embeddings.weight.data.clone())
        self.register_buffer("unused_count", torch.zeros(num_embeddings, dtype=torch.long))

    def _ema_update(self, flat_z: torch.Tensor, encoding_indices: torch.Tensor) -> None:
        encodings = F.one_hot(encoding_indices, self.num_embeddings).float()  # [N, K]
        new_cluster_size = encodings.sum(0)  # [K]
        new_embed_sum = encodings.t() @ flat_z  # [K, D]

        self.ema_cluster_size.mul_(self.ema_decay).add_(new_cluster_size, alpha=1 - self.ema_decay)
        self.ema_embed_sum.mul_(self.ema_decay).add_(new_embed_sum, alpha=1 - self.ema_decay)

        n = self.ema_cluster_size.sum()
        smoothed = (self.ema_cluster_size + 1e-5) / (n + self.num_embeddings * 1e-5) * n
        self.embeddings.weight.data.copy_(self.ema_embed_sum / smoothed.unsqueeze(1))

    def _reset_dead_codes(self, flat_z: torch.Tensor, encoding_indices: torch.Tensor) -> None:
        used_mask = torch.zeros(self.num_embeddings, device=flat_z.device)
        used_mask.scatter_(0, encoding_indices.unique(), 1.0)

        self.unused_count += 1
        self.unused_count[used_mask.bool()] = 0

        dead = self.unused_count >= self.reset_threshold
        n_dead = dead.sum().item()
        if n_dead > 0:
            rand_idx = torch.randint(0, flat_z.shape[0], (n_dead,), device=flat_z.device)
            self.embeddings.weight.data[dead] = flat_z[rand_idx].detach()
            self.ema_embed_sum[dead] = flat_z[rand_idx].detach()
            self.ema_cluster_size[dead] = 1.0
            self.unused_count[dead] = 0

    def forward(self, z: torch.Tensor):
        b, c, h, w = z.shape
        z_perm = z.permute(0, 2, 3, 1).contiguous()  # [B, H, W, C]
        flat_z = z_perm.view(-1, c)  # [B*H*W, C]

        # 距离计算和 embedding lookup 不参与反向传播，
        # 在 no_grad 下执行避免构建无用的 autograd 图（否则会泄漏显存）
        with torch.no_grad():
            emb = self.embeddings.weight
            distances = (
                flat_z.pow(2).sum(dim=1, keepdim=True)
                - 2 * flat_z @ emb.t()
                + emb.pow(2).sum(dim=1, keepdim=True).t()
            )
            encoding_indices = torch.argmin(distances, dim=1)
            quantized_raw = self.embeddings(encoding_indices).view(b, h, w, c)

        if self.training:
            self._ema_update(flat_z.detach(), encoding_indices)
            self._reset_dead_codes(flat_z.detach(), encoding_indices)

        commitment_loss = self.commitment_cost * F.mse_loss(quantized_raw.detach(), z_perm)

        quantized = z_perm + (quantized_raw - z_perm).detach()
        quantized = quantized.permute(0, 3, 1, 2).contiguous()

        unique_codes = encoding_indices.unique().numel()
        return quantized, commitment_loss, encoding_indices.view(b, h, w), unique_codes


#encoder block
def _enc_block(in_ch: int, out_ch: int, stride: int = 2, groups: int = 32):
    g = min(groups, out_ch)
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 4, stride=stride, padding=1),
        nn.GroupNorm(g, out_ch),
        nn.SiLU(inplace=True),
    )


def _dec_block(in_ch: int, out_ch: int, stride: int = 2, groups: int = 32):
    g = min(groups, out_ch)
    return nn.Sequential(
        nn.ConvTranspose2d(in_ch, out_ch, 4, stride=stride, padding=1),
        nn.GroupNorm(g, out_ch),
        nn.SiLU(inplace=True),
    )


class FlowVQVAE(nn.Module):
    """VQ-VAE for optical flow with configurable downsampling factor.

    downsample_factor controls how many times we halve spatial dims.
    128x128 input -> factor 4 gives 8x8=64 tokens, factor 5 gives 4x4=16 tokens.
    """

    def __init__(
        self,
        in_channels: int = 2,
        hidden_dim: int = 128,
        embedding_dim: int = 64,
        codebook_size: int = 256,
        downsample_factor: int = 4,
        vq_commitment: float = 0.25,
        vq_ema_decay: float = 0.99,
        vq_reset_threshold: int = 20,
    ):
        super().__init__()
        self.downsample_factor = downsample_factor

        enc_layers = [_enc_block(in_channels, hidden_dim)]
        for _ in range(downsample_factor - 1):
            enc_layers.append(_enc_block(hidden_dim, hidden_dim))
        #从隐藏层到embedding层
        enc_layers.append(nn.Conv2d(hidden_dim, embedding_dim, 3, padding=1))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers = [_dec_block(embedding_dim, hidden_dim)]
        #下采样层数
        for _ in range(downsample_factor - 1):
            dec_layers.append(_dec_block(hidden_dim, hidden_dim))
        dec_layers.append(nn.Conv2d(hidden_dim, in_channels, 3, padding=1))
        dec_layers.append(nn.Tanh())
        self.decoder = nn.Sequential(*dec_layers)

        self.vq = EMAVectorQuantizer(
            codebook_size,
            embedding_dim,
            commitment_cost=vq_commitment,
            ema_decay=vq_ema_decay,
            reset_threshold=vq_reset_threshold,
        )

    def encode(self, flow: torch.Tensor) -> torch.LongTensor:
        """Return discrete token IDs of shape (B, h, w)."""
        z = self.encoder(flow)
        _, _, indices, _ = self.vq(z)
        return indices

    def forward(self, flow: torch.Tensor, vq_weight: float = 1.0):
        z = self.encoder(flow)
        z_q, vq_loss, indices, unique_codes = self.vq(z)
        recon = self.decoder(z_q)
        recon_loss = F.l1_loss(recon, flow)
        loss = recon_loss + vq_weight * vq_loss
        return {
            "loss": loss,
            "recon_loss": recon_loss,
            "vq_loss": vq_loss,
            "unique_codes": unique_codes,
            "recon": recon,
            "indices": indices,
        }
