"""Action Chunking Transformer for dual PiPER manipulation."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

TASKS = ("jepa", "cube", "pen", "airpods")


class Attention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, d * 2)
        self.out = nn.Linear(d, d)

    def forward(self, x, mem, valid=None):
        n, l, d = x.shape
        q = self.q(x).view(n, l, 8, d // 8).transpose(1, 2)
        k, v = self.kv(mem).view(n, -1, 2, 8, d // 8).permute(2, 0, 3, 1, 4).unbind(0)
        att = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None if valid is None else valid[:, None, None, :]
        )
        return self.out(att.transpose(1, 2).reshape(n, l, d))


class Layer(nn.Module):
    def __init__(self, d, cross=False):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.att = Attention(d)
        if cross:
            self.cross = Attention(d)
            self.cnorm = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)
        )
        self.drop = nn.Dropout(0.05)

    def forward(self, x, mem=None, valid=None):
        z = self.norm(x)
        x = x + self.drop(self.att(z, z, valid))
        if mem is not None:
            x = x + self.drop(self.cross(self.cnorm(x), mem))
        return x + self.drop(self.ff(x))


class ACT(nn.Module):
    def __init__(self, d=256, h=32, z=32):
        super().__init__()
        self.d = d
        self.h = h
        self.z = z
        self.task = nn.Embedding(4, d)
        self.proprio = nn.Linear(14, d)
        self.action_in = nn.Linear(14, d)
        self.posterior = nn.ModuleList([Layer(d) for _ in range(3)])
        self.latent = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * z))
        self.latent_in = nn.Linear(z, d)
        self.visual = nn.Sequential(nn.Linear(512, d), nn.LayerNorm(d))
        self.cam = nn.Embedding(3, d)
        self.encoder = nn.ModuleList([Layer(d) for _ in range(4)])
        self.decoder = nn.ModuleList([Layer(d, cross=True) for _ in range(5)])
        self.ctx = nn.LayerNorm(d)
        self.regression = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 14))
        self.cls = nn.Parameter(0.15 * torch.randn(1, 1, d))
        self.post_pos = nn.Parameter(0.2 * torch.randn(1, h + 2, d))
        self.spatial = nn.Parameter(0.25 * torch.randn(1, 1, 20, d))
        self.query = nn.Parameter(0.20 * torch.randn(1, h, d))
        freq = torch.arange(d // 2).float() / (d // 2)
        t = torch.arange(h)[:, None] * torch.exp(-6 * freq[None])
        self.register_buffer("order", torch.cat((torch.sin(t), torch.cos(t)), -1)[None])

    def forward(self, rgb, q, task, actions=None, valid=None):
        n = len(q)
        pro = self.proprio(q)[:, None]
        tid = self.task(task)[:, None]
        if actions is not None:
            post = (
                torch.cat(
                    (self.cls.expand(n, -1, -1), pro + tid, self.action_in(actions)), 1
                )
                + self.post_pos
            )
            keep = F.pad(valid, (2, 0), value=True)
            for layer in self.posterior:
                post = layer(post, valid=keep)
            mu, logv = self.latent(post[:, 0]).float().chunk(2, -1)
            logv = logv.clamp(-10, 6)
            latent = mu + torch.randn_like(mu) * torch.exp(0.5 * logv)
            kl = 0.5 * (mu.square() + logv.exp() - logv - 1).sum(1).mean()
        else:
            latent = q.new_zeros(n, self.z)
            kl = q.new_zeros(())
        # Three 4x5 feature maps, preserving camera ID and spatial location
        visual = self.visual(rgb.float() / 16).view(n, 3, 20, self.d)
        visual = visual + self.cam.weight[None, :, None] * 0.42 + self.spatial
        mem = torch.cat(
            [self.latent_in(latent)[:, None], pro, tid, visual.flatten(1, 2)], dim=1
        )
        for block in self.encoder:
            mem = block(mem)
        mem = self.ctx(mem)
        out = (self.query + self.order).expand(n, -1, -1)
        for block in self.decoder:
            out = block(out, mem=mem)
        return self.regression(out).float(), kl


class Policy(nn.Module):
    """Single-task ACT. Input cameras are left wrist, head, right wrist."""

    def __init__(self, task, device="cpu"):
        super().__init__()
        self.index = TASKS.index(task)
        data = torch.load(
            Path(__file__).with_name("weights") / (task + ".pt"),
            map_location="cpu",
            weights_only=True,
        )
        if data["task"] != task:
            raise ValueError("Task and checkpoint do not match")
        self.act = ACT()
        self.act.load_state_dict(data["weights"], strict=True)
        for name, value in zip(("q_mean", "q_std", "action_scale"), data["stats"]):
            self.register_buffer(name, value[self.index].clone())
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(backbone.children())[:-2]).requires_grad_(
            False
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]))
        self.to(device).eval()
        if self.mean.is_cuda:
            self.features.to(memory_format=torch.channels_last).half()
            # Match the FP16 normalization buffers used for the visual features.
            self.mean = self.mean.half()
            self.std = self.std.half()

    def encode(self, rgb):
        """B x 3 x 120 x 160 x 3 RGB bytes -> B x 60 x 512 feature bytes."""
        if rgb.shape[1:] != (3, 120, 160, 3) or rgb.dtype != torch.uint8:
            raise ValueError("Expected uint8 RGB with shape (B, 3, 120, 160, 3)")
        x = (rgb.reshape(-1, 120, 160, 3).float() / 255 - self.mean) / self.std
        feat = self.features(x.permute(0, 3, 1, 2).to(self.features[0].weight.dtype))
        return (
            (feat.permute(0, 2, 3, 1).reshape(-1, 60, 512) * 16)
            .round()
            .clamp(0, 255)
            .byte()
        )

    @torch.inference_mode()
    def forward(self, rgb, q):
        """Return 32 absolute 14-DoF targets per batch item."""
        if q.shape != (len(rgb), 14):
            raise ValueError("Expected (B, 14) joint positions and gripper widths")
        q = q.float()
        feat = self.encode(rgb)
        ids = torch.full((len(q),), self.index, device=q.device, dtype=torch.long)
        amp = q.is_cuda and torch.cuda.is_bf16_supported()
        with torch.autocast(q.device.type, dtype=torch.bfloat16, enabled=amp):
            delta, _ = self.act(
                feat, ((q - self.q_mean) / self.q_std).clamp(-6, 6), ids
            )
        return q[:, None] + self.action_scale * delta
