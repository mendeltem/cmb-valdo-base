"""Stage 2: the candidate classifier.

Every stage-1 component with probability > 0.15 and at least 1 mm3 is a candidate. A small 3D CNN looks at a 16 x 16 x 16 mm
cube around it (16 x 32 x 32 voxels in z, y, x on the 0.5 x 0.5 x 1 mm grid; channels: inverted image, FRST, stage-1
probability) and gives a score; the candidate is kept when the mean score of the three members is >= the stored threshold.
The released classifier was trained on the candidates of the public VALDO 2021 scans only and was never fitted to other data.
"""
from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn as nn

HALF = (20, 20, 10)          # stored block, half sizes in (x, y, z) grid voxels -> 40 x 40 x 20
CROP = (16, 32, 32)          # (z, y, x) fed to the network


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv3d(c_in, c_out, 3, padding=1, bias=False), nn.InstanceNorm3d(c_out, affine=True), nn.LeakyReLU(0.01, True),
                         nn.Conv3d(c_out, c_out, 3, padding=1, bias=False), nn.InstanceNorm3d(c_out, affine=True), nn.LeakyReLU(0.01, True))


class CandidateNet(nn.Module):
    """Encoder 16-32-64 channels, global average, one hidden layer of 64, one logit."""

    def __init__(self) -> None:
        super().__init__()
        self.local = nn.Module()
        self.local.body = nn.Sequential(_block(3, 16), nn.MaxPool3d(2), _block(16, 32), nn.MaxPool3d(2), _block(32, 64),
                                        nn.AdaptiveAvgPool3d(1), nn.Flatten())
        self.fuse = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 64), nn.LeakyReLU(0.01, True))
        self.head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.fuse(self.local.body(x))).squeeze(1)


class CandidateClassifier:
    def __init__(self, members: List[nn.Module], threshold: float, meta: dict):
        self.members, self.threshold, self.meta = members, float(threshold), meta

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "CandidateClassifier":
        bundle = torch.load(path, map_location="cpu", weights_only=False)
        members = []
        for state in bundle["members"]:
            net = CandidateNet()
            net.load_state_dict(state, strict=True)
            members.append(net.to(device).eval())
        if tuple(bundle.get("crop", CROP)) != CROP:
            raise ValueError(f"classifier crop {bundle.get('crop')} differs from {CROP}")
        meta = {k: v for k, v in bundle.items() if k != "members"}
        return cls(members, bundle["threshold"], meta)

    def score(self, cubes: np.ndarray, device: str = "cpu") -> np.ndarray:
        """``cubes``: (n, 3, z, y, x) blocks centred on the candidates -> mean member probability per candidate."""
        if len(cubes) == 0:
            return np.zeros(0, np.float32)
        z0, y0, x0 = ((s - c) // 2 for s, c in zip(cubes.shape[-3:], CROP))
        x = torch.from_numpy(np.ascontiguousarray(cubes[..., z0:z0 + CROP[0], y0:y0 + CROP[1], x0:x0 + CROP[2]],
                                                  dtype=np.float32)).to(device)
        with torch.no_grad():
            scores = np.mean([torch.sigmoid(m(x)).float().cpu().numpy() for m in self.members], axis=0)
        return scores.astype(np.float32)


def crop_block(volume: np.ndarray, centre, half=HALF) -> np.ndarray:
    """Block of ``2 * half`` around ``centre`` (x, y, z), zero-padded at the volume border."""
    out = np.zeros([2 * h for h in half], volume.dtype)
    src, dst = [], []
    for c, h, n in zip(centre, half, volume.shape):
        lo, hi = c - h, c + h
        start, stop = max(lo, 0), min(hi, n)
        if start >= stop:
            return out
        src.append(slice(start, stop))
        dst.append(slice(start - lo, stop - lo))
    out[tuple(dst)] = volume[tuple(src)]
    return out


def candidate_cubes(image: np.ndarray, frst: np.ndarray, prob: np.ndarray, rows) -> np.ndarray:
    """(n, 3, z, y, x) blocks for the candidate rows (centres in grid voxels, x y z). Stored as float16 and the probability
    in steps of 1/255, exactly as the training candidates were stored."""
    cubes = []
    for r in rows:
        block = np.stack([crop_block(v, r["centre_voxel"]) for v in (image, frst, prob)])      # (3, x, y, z)
        cubes.append(np.transpose(block, (0, 3, 2, 1)).astype(np.float16).astype(np.float32))
    return np.stack(cubes) if cubes else np.zeros((0, 3, 2 * HALF[2], 2 * HALF[1], 2 * HALF[0]), np.float32)
