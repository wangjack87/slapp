"""Model + in-graph preprocessing (exported to ONNX as one graph).

SignModel.forward(raw) takes the raw Kaggle layout [T, 543, 3] float32 with NaNs and does:
  1. gather the 124-landmark subset (landmarks.STORED), keep x,y
  2. resample to at most MAX_FRAMES frames (nearest, idx = floor(i*(T-1)/(n-1) + 0.5))
  3. normalize: subtract the sequence mean of all valid points, divide by their std
  4. features: positions, frame-to-frame motion, hand shapes normalized per frame; NaN -> 0
  5. conv + transformer encoder, masked mean pooling, linear head -> logits[250]

Training uses SignModel.core(x124, mask) on padded batches of the stored subset (padding = NaN).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from landmarks import S_LHAND, S_RHAND, STORED, N_STORED

MAX_FRAMES = 64
N_CLASSES = 250

# Mirror permutation over the STORED subset (for flip augmentation).
_LIP_PAIRS = [(61, 291), (185, 409), (40, 270), (39, 269), (37, 267), (146, 375), (91, 321), (181, 405), (84, 314),
              (78, 308), (191, 415), (80, 310), (81, 311), (82, 312), (95, 324), (88, 318), (178, 402), (87, 317)]
_FACE_PAIRS = [(33, 263), (133, 362), (159, 386), (145, 374), (70, 300), (105, 334), (234, 454)]
_POSE_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (23, 24)]


def mirror_perm():
    m = {}
    for a, b in _LIP_PAIRS + _FACE_PAIRS:
        m[a], m[b] = b, a
    for a, b in _POSE_PAIRS:
        m[489 + a], m[489 + b] = 489 + b, 489 + a
    for i in range(21):
        m[468 + i], m[522 + i] = 522 + i, 468 + i
    pos = {lm: k for k, lm in enumerate(STORED)}
    return [pos[m.get(lm, lm)] for lm in STORED]


def resample_index(T, max_frames=MAX_FRAMES):
    """Indices matching the app's frames.ts resample(): round(i*(T-1)/(n-1)), n=min(T,max)."""
    n = torch.clamp(T, max=max_frames)
    i = torch.arange(n, dtype=torch.float32) if not torch.is_tensor(n) else torch.arange(0, n).float()
    denom = torch.clamp(n - 1, min=1).float()
    idx = torch.floor(i * (T - 1).float() / denom + 0.5).long()
    return idx


def features(x, mask):
    """x: [B,T,124,2] (NaN = missing / padding), mask: [B,T] float (1 = real frame).
    Returns [B,T,F] with NaN replaced by 0."""
    valid = ~torch.isnan(x)
    v = valid.float()
    x0 = torch.where(valid, x, torch.zeros_like(x))
    cnt = v.sum(dim=(1, 2), keepdim=True).clamp(min=1.0)           # [B,1,1,2]
    mean = x0.sum(dim=(1, 2), keepdim=True) / cnt
    d = torch.where(valid, x0 - mean, torch.zeros_like(x))
    var = (d * d).sum(dim=(1, 2, 3), keepdim=True) / cnt.sum(dim=3, keepdim=True)
    std = torch.sqrt(var).clamp(min=1e-3)
    xn = d / std                                                     # 0 where missing
    B, T = x.shape[0], x.shape[1]
    pos = xn.reshape(B, T, N_STORED * 2)
    # motion: x[t+1]-x[t], only where both valid
    vb = valid[:, 1:] & valid[:, :-1]
    mot = torch.where(vb, xn[:, 1:] - xn[:, :-1], torch.zeros_like(xn[:, 1:]))
    mot = torch.cat([mot, torch.zeros_like(xn[:, :1])], dim=1).reshape(B, T, N_STORED * 2)
    # per-frame hand shape: hand points centered on the hand mean, scaled by the hand std
    hs = []
    for s in (S_LHAND, S_RHAND):
        h = x[:, :, s[0]:s[-1] + 1]                                    # [B,T,21,2]
        hv = ~torch.isnan(h[..., :1, :1])                              # [B,T,1,1]
        h0 = torch.where(torch.isnan(h), torch.zeros_like(h), h)
        hm = h0.mean(dim=2, keepdim=True)
        hd = h0 - hm
        hsd = torch.sqrt((hd * hd).mean(dim=(2, 3), keepdim=True)).clamp(min=1e-4)
        hs.append(torch.where(hv, hd / hsd, torch.zeros_like(hd)).reshape(B, T, 42))
    f = torch.cat([pos, mot] + hs, dim=-1)
    return f * mask[..., None]


N_FEATURES = N_STORED * 4 + 84


class ConvBlock(nn.Module):
    def __init__(self, dim, k=17, expand=2, drop=0.1):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * expand)
        self.dw = nn.Conv1d(dim * expand, dim * expand, k, padding=k // 2, groups=dim * expand)
        self.bn = nn.BatchNorm1d(dim * expand, momentum=0.05)
        self.pw2 = nn.Linear(dim * expand, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        h = self.pw1(self.ln(x)) * mask[..., None]
        h = F.silu(h)
        h = self.dw(h.transpose(1, 2))
        h = F.silu(self.bn(h)).transpose(1, 2)
        h = self.pw2(h)
        return (x + self.drop(h)) * mask[..., None]


class AttnBlock(nn.Module):
    def __init__(self, dim, heads=4, ffn=2, drop=0.1):
        super().__init__()
        self.h = heads
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ff1 = nn.Linear(dim, dim * ffn)
        self.ff2 = nn.Linear(dim * ffn, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(D // self.h))
        a = a + (mask[:, None, None, :] - 1.0) * 1e4
        a = a.softmax(-1)
        o = (a @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.proj(o))
        x = x + self.drop(self.ff2(F.silu(self.ff1(self.ln2(x)))))
        return x * mask[..., None]


class SignModel(nn.Module):
    def __init__(self, dim=192, depth=3, heads=4, k=17, drop=0.1, head_drop=0.3):
        super().__init__()
        self.register_buffer('stored_idx', torch.tensor(STORED, dtype=torch.long), persistent=False)
        self.embed = nn.Sequential(nn.Linear(N_FEATURES, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Linear(dim, dim))
        self.pos = nn.Parameter(torch.zeros(1, MAX_FRAMES, dim))
        blocks = []
        for _ in range(depth):
            blocks += [ConvBlock(dim, k, drop=drop), ConvBlock(dim, k, drop=drop), AttnBlock(dim, heads, drop=drop)]
        self.blocks = nn.ModuleList(blocks)
        self.ln = nn.LayerNorm(dim)
        self.head_drop = nn.Dropout(head_drop)
        self.head = nn.Linear(dim, N_CLASSES)

    def core(self, x, mask):
        """x: [B,T<=64,124,2] (NaN = missing), mask [B,T] float. Returns logits [B,250]."""
        T = x.shape[1]
        h = self.embed(features(x, mask)) + self.pos[:, :T]
        h = h * mask[..., None]
        for b in self.blocks:
            h = b(h, mask)
        h = self.ln(h)
        pooled = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1.0)
        return self.head(self.head_drop(pooled))

    def forward(self, raw):
        """raw: [T,543,3] float32, NaN = missing. Returns logits [250]."""
        T = torch.tensor(raw.shape[0]) if not torch.jit.is_tracing() else torch._shape_as_tensor(raw)[0]
        idx = resample_index(T)
        x = raw.index_select(0, idx).index_select(1, self.stored_idx)[..., :2]
        x = x[None]
        mask = torch.ones_like(x[:, :, 0, 0])
        return self.core(x, mask)[0]
