"""Shared DINOv2 patch embedder for indexing and searching player crops."""

from __future__ import annotations

from typing import List

import cv2
import numpy as np
import torch
import torch.nn as nn


def get_device() -> str:
    """Return the best available PyTorch compute device."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class PatchEmbedder:
    """Embed cropped person patches using a frozen DINOv2 model."""

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        model_name: str = "facebook/dinov2-small",
        device: str | None = None,
        resize_to: int = 224,
    ) -> None:
        from transformers import AutoModel

        self.device = device or get_device()
        self.resize_to = resize_to
        self.model = AutoModel.from_pretrained(model_name).eval().to(self.device)

    def _preprocess(self, bgr_img: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.resize_to, self.resize_to))
        arr = (rgb.astype(np.float32) / 255.0 - self.MEAN) / self.STD
        return arr.transpose(2, 0, 1)

    @torch.no_grad()
    def embed_batch(self, bgr_images: List[np.ndarray], batch_size: int = 32) -> np.ndarray:
        """Return (N, D) L2-normalized CLS embeddings for a list of BGR images."""
        if not bgr_images:
            return np.empty((0, 0), dtype=np.float32)

        chunks: List[np.ndarray] = []
        for start in range(0, len(bgr_images), batch_size):
            batch_imgs = bgr_images[start : start + batch_size]
            batch_arr = np.stack([self._preprocess(img) for img in batch_imgs], axis=0)
            tensor = torch.from_numpy(batch_arr).float().to(self.device)
            out = self.model(pixel_values=tensor)
            cls = out.last_hidden_state[:, 0].detach().cpu().numpy()
            norms = np.linalg.norm(cls, axis=1, keepdims=True) + 1e-8
            chunks.append((cls / norms).astype(np.float32))
        return np.vstack(chunks)

    def embed(self, bgr_img: np.ndarray) -> np.ndarray:
        """Return a 1D L2-normalized CLS embedding for one BGR image."""
        return self.embed_batch([bgr_img], batch_size=1)[0]


class DINOv2TopHead(nn.Module):
    """Lightweight MLP classification head on frozen DINOv2 CLS embeddings."""

    def __init__(self, in_dim: int = 384, hidden_dim: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
