"""A shared Action Chunking Transformer for blocks, a cube and two markers."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

TASKS = ("jepa", "cube", "pen")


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
        self.task = nn.Embedding(len(TASKS), d)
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
        """Use encoded RGB features, normalized joints and one task ID per example.

        RGB features have shape (B, 60, 512). The training posterior takes
        normalized action deltas (B, 32, 14) and a boolean mask (B, 32).
        Omitting targets selects the zero latent for closed-loop inference.
        """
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


class FrozenVision(nn.Module):
    """Encode RGB images in left wrist, overhead, right wrist order."""

    def __init__(self):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(backbone.children())[:-2]).requires_grad_(
            False
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]))
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, rgb):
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

@torch.no_grad()
def normalization_stats(q, actions, valid, task):
    """Fit joint statistics and RMS action deltas separately for each task."""
    floor = q.new_tensor([0.065] * 6 + [0.012]).repeat(2)
    stats = []
    for i in range(len(TASKS)):
        select = task == i
        joints = q[select]
        delta = (actions[select] - joints[:, None])[valid[select]]
        stats.append((
            joints.mean(0),
            joints.std(0).maximum(floor),
            delta.square().mean(0).sqrt().maximum(floor),
        ))
    return tuple(torch.stack(x) for x in zip(*stats))


def balanced_indices(task, per_task=128):
    """Sample the same number of training windows from each task."""
    result = []
    for i in range(len(TASKS)):
        pool = torch.where(task == i)[0]
        if not len(pool):
            raise ValueError(f"Missing task {TASKS[i]}")
        draw = torch.randint(len(pool), (per_task,), device=pool.device)
        result.append(pool[draw])
    return torch.cat(result)


def act_loss(model, features, q, task, actions, valid, stats):
    """Absolute action labels have shape (B, 32, 14). True marks valid steps."""
    mean, std, scale = stats
    joints = ((q - mean[task]) / std[task]).clamp(-6, 6)
    target = (actions - q[:, None]) / scale[task, None]
    delta, kl = model(features, joints, task, target, valid)
    error = (delta - target).abs() * valid[:, :, None]
    reconstruction = error.sum() / (valid.sum(dtype=torch.float32) * 14)
    return reconstruction + 0.01 * kl


class Policy(nn.Module):
    """Shared ACT policy. Task IDs follow the order of TASKS."""

    def __init__(self, device="cpu", checkpoint=None, *, encoded=False):
        super().__init__()
        if checkpoint is None:
            checkpoint = Path(__file__).with_name("act.pt")
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.act = ACT()
        self.act.load_state_dict(data["weights"], strict=True)
        for name, value in zip(("q_mean", "q_std", "action_scale"), data["stats"]):
            self.register_buffer(name, value)
        self.vision = None if encoded else FrozenVision()
        self.to(device).eval()
        if self.vision is not None and self.q_mean.is_cuda:
            self.vision.to(memory_format=torch.channels_last).half()

    @torch.inference_mode()
    def forward(self, rgb, q, task):
        """Return 32 absolute joint and gripper targets for each observation.

        Use a task name for a homogeneous batch or a vector of integer task IDs.
        With encoded=True, pass the frozen features in place of RGB images.
        """
        if q.shape != (len(rgb), 14):
            raise ValueError("Expected a (B, 14) joint and gripper state")
        if isinstance(task, str):
            task = TASKS.index(task)
        ids = torch.as_tensor(task, device=q.device, dtype=torch.long).expand(len(q))
        features = self.vision(rgb) if self.vision is not None else rgb
        q = q.float()
        joints = ((q - self.q_mean[ids]) / self.q_std[ids]).clamp(-6, 6)
        amp = q.is_cuda and torch.cuda.is_bf16_supported()
        with torch.autocast(q.device.type, dtype=torch.bfloat16, enabled=amp):
            delta, _ = self.act(features, joints, ids)
        return q[:, None] + self.action_scale[ids, None] * delta


class Controller:
    """Query every fourth frame at 20 Hz and blend overlapping chunks."""

    def __init__(self, policy):
        self.policy = policy
        self.reset()

    def reset(self):
        self.frame = 0
        self.chunks = []

    def step(self, rgb, q, task):
        """Call once per frame. Reset when the episode or task changes."""
        k = self.frame
        if k % 4 == 0:
            self.chunks = [(i, a) for i, a in self.chunks if k - i < 32]
            self.chunks.append((k, self.policy(rgb, q, task)))
        self.frame += 1
        action = np.average(
            [a[:, k - i].cpu().numpy() for i, a in self.chunks],
            axis=0,
            weights=[np.exp(-0.12 * (k - i)) for i, _ in self.chunks],
        )
        return torch.from_numpy(action).to(q.device)
