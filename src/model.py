"""Two-branch audio-visual deepfake detector and unimodal baselines with video-level window aggregation."""

from __future__ import annotations

from typing import Optional, Tuple

import timm
import torch
import torch.nn as nn

from src.config import (
    AUDIO_FEAT_DIM,
    DEFAULT_TIMM_MODEL,
    DROPOUT,
    FUSED_DIM,
    VISUAL_FEAT_DIM,
)


def aggregate_window_features(
    feats: torch.Tensor,
    window_mask: Optional[torch.Tensor] = None,
    mode: str = "mean",
) -> torch.Tensor:
    """Aggregate per-window embeddings (B, W, D) into video-level embedding (B, D).

    Videos retain a single video-level label; windows are never supervised independently.
    """
    if feats.dim() != 3:
        raise ValueError(f"Expected (B, W, D) window features, got shape {tuple(feats.shape)}")
    b, w, d = feats.shape
    if window_mask is None:
        if mode == "max":
            return feats.max(dim=1).values
        return feats.mean(dim=1)

    mask = window_mask.to(device=feats.device, dtype=torch.bool)
    if mask.shape != (b, w):
        raise ValueError(f"window_mask shape {tuple(mask.shape)} does not match ({b}, {w})")

    if mode == "max":
        masked = feats.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        out = masked.max(dim=1).values
        # Guard against hypothetical all-False row
        all_false = ~mask.any(dim=1)
        if all_false.any():
            out[all_false] = 0.0
        return out

    if mode == "mean":
        weights = mask.to(dtype=feats.dtype).unsqueeze(-1)
        denom = weights.sum(dim=1).clamp(min=1.0)
        return (feats * weights).sum(dim=1) / denom

    raise ValueError(f"Unsupported window aggregation mode {mode!r}. Expected 'mean' or 'max'.")


class AudioBranch(nn.Module):
    """3-block CNN over 128-bin log-mel spectrograms (B x 1 x 128 x T) -> (B x out_dim)."""

    def __init__(self, out_dim: int = AUDIO_FEAT_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, out_dim)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        if spec.dim() != 4:
            raise ValueError(f"Expected spectrogram tensor (B, 1, F, T), got shape {tuple(spec.shape)}")
        x = self.net(spec).flatten(1)
        return self.fc(x)

    def encode_windows(
        self,
        specs: torch.Tensor,
        window_mask: Optional[torch.Tensor] = None,
        window_agg: str = "mean",
    ) -> torch.Tensor:
        """Encode (B, W, 1, F, T) spectrograms skipping padding windows, then aggregate to (B, out_dim)."""
        b, w, c, f, t = specs.shape
        out_dim = self.fc.out_features
        flat_specs = specs.reshape(b * w, c, f, t)

        if window_mask is None:
            flat_emb = self.forward(flat_specs)
            return aggregate_window_features(flat_emb.view(b, w, out_dim), None, mode=window_agg)

        flat_mask = window_mask.to(device=specs.device, dtype=torch.bool).reshape(-1)
        valid_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
        flat_out = torch.zeros(b * w, out_dim, device=specs.device, dtype=specs.dtype)
        if valid_idx.numel() > 0:
            # Skip padding windows so BatchNorm2d stats are unaffected by zero-padding
            valid_emb = self.forward(flat_specs.index_select(0, valid_idx))
            flat_out = flat_out.to(dtype=valid_emb.dtype)
            flat_out.index_copy_(0, valid_idx, valid_emb)
        return aggregate_window_features(flat_out.view(b, w, out_dim), window_mask, mode=window_agg)


class MultimodalDetector(nn.Module):
    """EfficientNet-B0 visual branch + 3-block audio CNN, late fusion, dual heads.

    Supports both single-window and synchronized multi-window video-level aggregation:
      - Cached single-window: `(B, 1280)` + `(B, 1, 128, T)`
      - Cached multi-window:  `(B, W, 1280)` + `(B, W, 1, 128, T)` + `window_mask (B, W)`
      - Raw single-window:    `(B, T, 3, H, W)` + `(B, 1, 128, T)`
      - Raw multi-window:     `(B, W, T, 3, H, W)` + `(B, W, 1, 128, T)` + `window_mask (B, W)`
    """

    def __init__(
        self,
        out_dim: int = FUSED_DIM,
        visual_model_name: str = DEFAULT_TIMM_MODEL,
        pretrained_visual: bool = True,
        freeze_visual: bool = True,
        dropout: float = DROPOUT,
        visual_dim: int = VISUAL_FEAT_DIM,
        audio_dim: int = AUDIO_FEAT_DIM,
        include_visual_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.visual_dim = visual_dim
        self.audio_dim = audio_dim
        self.out_dim = out_dim
        self.visual_model_name = visual_model_name
        self.include_visual_backbone = include_visual_backbone

        if include_visual_backbone:
            self.visual = timm.create_model(
                visual_model_name, pretrained=pretrained_visual, num_classes=0
            )
            if freeze_visual:
                self.freeze_visual_backbone()
        else:
            self.visual = None

        self.audio = AudioBranch(out_dim=audio_dim)
        self.fuse = nn.Sequential(
            nn.Linear(visual_dim + audio_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.fake_head = nn.Linear(out_dim, 2)      # 0=real, 1=fake
        self.category_head = nn.Linear(out_dim, 4)  # 0=RVRA, 1=FVRA, 2=RVFA, 3=FVFA

    def freeze_visual_backbone(self) -> None:
        if self.visual is None:
            return
        for param in self.visual.parameters():
            param.requires_grad = False
        self.visual.eval()

    def unfreeze_visual_backbone(self) -> None:
        if self.visual is None:
            return
        for param in self.visual.parameters():
            param.requires_grad = True

    def encode_visual(
        self,
        visual_input: torch.Tensor,
        window_mask: Optional[torch.Tensor] = None,
        window_agg: str = "mean",
    ) -> torch.Tensor:
        if visual_input.dim() == 2:
            if visual_input.shape[1] != self.visual_dim:
                raise ValueError(
                    f"Expected cached visual feature dim {self.visual_dim}, got {visual_input.shape[1]}"
                )
            return visual_input

        if visual_input.dim() == 3:
            if visual_input.shape[2] != self.visual_dim:
                raise ValueError(
                    f"Expected cached visual feature dim {self.visual_dim}, got {visual_input.shape[2]}"
                )
            return aggregate_window_features(visual_input, window_mask, mode=window_agg)

        if self.visual is None:
            raise RuntimeError("Visual backbone not loaded; pass cached (B, [W,] 1280) features.")

        if visual_input.dim() == 6:
            # (B, W, T, C, H, W) -> encode valid windows only -> mean-pool T -> aggregate W
            b, w, t, c, h, width = visual_input.shape
            flat_wins = visual_input.reshape(b * w, t, c, h, width)
            if window_mask is None:
                feats = self.visual(flat_wins.reshape(b * w * t, c, h, width))
                per_win = feats.view(b, w, t, -1).mean(dim=2)
                return aggregate_window_features(per_win, None, mode=window_agg)

            flat_mask = window_mask.to(device=visual_input.device, dtype=torch.bool).reshape(-1)
            valid_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
            flat_out = torch.zeros(b * w, self.visual_dim, device=visual_input.device, dtype=visual_input.dtype)
            if valid_idx.numel() > 0:
                valid_frames = flat_wins.index_select(0, valid_idx).reshape(-1, c, h, width)
                valid_feats = self.visual(valid_frames).view(valid_idx.numel(), t, -1).mean(dim=1)
                flat_out = flat_out.to(dtype=valid_feats.dtype)
                flat_out.index_copy_(0, valid_idx, valid_feats)
            return aggregate_window_features(flat_out.view(b, w, self.visual_dim), window_mask, mode=window_agg)

        if visual_input.dim() == 5:
            b, t, c, h, w = visual_input.shape
            feats = self.visual(visual_input.view(b * t, c, h, w))
            return feats.view(b, t, -1).mean(dim=1)

        if visual_input.dim() == 4:
            return self.visual(visual_input)

        raise ValueError(
            f"Unsupported visual input shape {tuple(visual_input.shape)}. "
            "Expected (B, 1280), (B, W, 1280), (B, T, 3, H, W), (B, W, T, 3, H, W), or (B, 3, H, W)."
        )

    def forward(
        self,
        frames_or_feats: torch.Tensor,
        spec: torch.Tensor,
        window_mask: Optional[torch.Tensor] = None,
        window_agg: str = "mean",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        v = self.encode_visual(frames_or_feats, window_mask=window_mask, window_agg=window_agg)
        if spec.dim() == 5:
            a = self.audio.encode_windows(spec, window_mask=window_mask, window_agg=window_agg)
        else:
            a = self.audio(spec)
        z = self.fuse(torch.cat([v, a], dim=1))
        return self.fake_head(z), self.category_head(z)


class VisualOnlyDetector(nn.Module):
    """Unimodal visual baseline with its own projection and dual classification heads."""

    def __init__(
        self,
        out_dim: int = FUSED_DIM,
        visual_model_name: str = DEFAULT_TIMM_MODEL,
        pretrained_visual: bool = True,
        freeze_visual: bool = True,
        dropout: float = DROPOUT,
        visual_dim: int = VISUAL_FEAT_DIM,
        include_visual_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.visual_dim = visual_dim
        self.out_dim = out_dim
        self.visual_model_name = visual_model_name
        self.include_visual_backbone = include_visual_backbone

        if include_visual_backbone:
            self.visual = timm.create_model(
                visual_model_name, pretrained=pretrained_visual, num_classes=0
            )
            if freeze_visual:
                for param in self.visual.parameters():
                    param.requires_grad = False
                self.visual.eval()
        else:
            self.visual = None

        self.proj = nn.Sequential(
            nn.Linear(visual_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.fake_head = nn.Linear(out_dim, 2)
        self.category_head = nn.Linear(out_dim, 4)

    def encode_visual(
        self,
        visual_input: torch.Tensor,
        window_mask: Optional[torch.Tensor] = None,
        window_agg: str = "mean",
    ) -> torch.Tensor:
        if visual_input.dim() == 2:
            return visual_input
        if visual_input.dim() == 3:
            return aggregate_window_features(visual_input, window_mask, mode=window_agg)
        if self.visual is None:
            raise RuntimeError("Visual backbone not loaded; pass cached (B, [W,] 1280) features.")
        if visual_input.dim() == 6:
            b, w, t, c, h, width = visual_input.shape
            flat_wins = visual_input.reshape(b * w, t, c, h, width)
            if window_mask is None:
                feats = self.visual(flat_wins.reshape(b * w * t, c, h, width))
                per_win = feats.view(b, w, t, -1).mean(dim=2)
                return aggregate_window_features(per_win, None, mode=window_agg)
            flat_mask = window_mask.to(device=visual_input.device, dtype=torch.bool).reshape(-1)
            valid_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
            flat_out = torch.zeros(b * w, self.visual_dim, device=visual_input.device, dtype=visual_input.dtype)
            if valid_idx.numel() > 0:
                valid_frames = flat_wins.index_select(0, valid_idx).reshape(-1, c, h, width)
                valid_feats = self.visual(valid_frames).view(valid_idx.numel(), t, -1).mean(dim=1)
                flat_out = flat_out.to(dtype=valid_feats.dtype)
                flat_out.index_copy_(0, valid_idx, valid_feats)
            return aggregate_window_features(flat_out.view(b, w, self.visual_dim), window_mask, mode=window_agg)
        if visual_input.dim() == 5:
            b, t, c, h, w = visual_input.shape
            feats = self.visual(visual_input.view(b * t, c, h, w))
            return feats.view(b, t, -1).mean(dim=1)
        if visual_input.dim() == 4:
            return self.visual(visual_input)
        raise ValueError(f"Unsupported visual input shape {tuple(visual_input.shape)}.")

    def forward(
        self,
        frames_or_feats: torch.Tensor,
        window_mask: Optional[torch.Tensor] = None,
        window_agg: str = "mean",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        v = self.encode_visual(frames_or_feats, window_mask=window_mask, window_agg=window_agg)
        z = self.proj(v)
        return self.fake_head(z), self.category_head(z)


class AudioOnlyDetector(nn.Module):
    """Unimodal audio baseline with its own 3-block CNN, projection, and dual heads."""

    def __init__(
        self,
        out_dim: int = FUSED_DIM,
        audio_dim: int = AUDIO_FEAT_DIM,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.audio_dim = audio_dim
        self.out_dim = out_dim
        self.audio = AudioBranch(out_dim=audio_dim)
        self.proj = nn.Sequential(
            nn.Linear(audio_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.fake_head = nn.Linear(out_dim, 2)
        self.category_head = nn.Linear(out_dim, 4)

    def forward(
        self,
        spec: torch.Tensor,
        window_mask: Optional[torch.Tensor] = None,
        window_agg: str = "mean",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if spec.dim() == 5:
            a = self.audio.encode_windows(spec, window_mask=window_mask, window_agg=window_agg)
        else:
            a = self.audio(spec)
        z = self.proj(a)
        return self.fake_head(z), self.category_head(z)


def build_model(
    modality: str,
    out_dim: int = FUSED_DIM,
    visual_model_name: str = DEFAULT_TIMM_MODEL,
    pretrained_visual: bool = True,
    freeze_visual: bool = True,
    dropout: float = DROPOUT,
    include_visual_backbone: bool = True,
) -> nn.Module:
    """Factory for multimodal, visual-only, and audio-only detectors."""
    if modality == "multimodal":
        return MultimodalDetector(
            out_dim=out_dim,
            visual_model_name=visual_model_name,
            pretrained_visual=pretrained_visual,
            freeze_visual=freeze_visual,
            dropout=dropout,
            include_visual_backbone=include_visual_backbone,
        )
    if modality == "visual":
        return VisualOnlyDetector(
            out_dim=out_dim,
            visual_model_name=visual_model_name,
            pretrained_visual=pretrained_visual,
            freeze_visual=freeze_visual,
            dropout=dropout,
            include_visual_backbone=include_visual_backbone,
        )
    if modality == "audio":
        return AudioOnlyDetector(out_dim=out_dim, dropout=dropout)
    raise ValueError(f"Unknown modality {modality!r}. Expected 'multimodal', 'visual', or 'audio'.")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (trainable_params, total_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
