"""Two-branch audio-visual deepfake detector and unimodal baselines.

Visual encoder backends (both output 1280-dim pooled features):
  - V1 (`timm_imagenet`): `timm.create_model("efficientnet_b0", pretrained=True, num_classes=0)`
    with ImageNet mean/std normalization.
  - V2 (`torchvision_ffpp_c23`): `torchvision.models.efficientnet_b0` loaded STRICTLY from
    `Xicor9/efficientnet-b0-ffpp-c23` (`efficientnet_b0_ffpp_c23.pth`, 2-class FF++ C23
    checkpoint), then `classifier` replaced by `nn.Identity()` to retain 1280-dim features.
    Requires `[0.0, 1.0]` RGB input (`ToTensor()`, NO ImageNet mean/std).

Implementation note: V1 checkpoints store `timm` visual keys (`visual.blocks.*`) when saved
with backbone included; V2 checkpoints store `torchvision` visual keys (`visual.features.*`).
Both are distinguished via `visual_backend` saved inside checkpoint metadata, and cached-feature
checkpoints always rebuild the exact matching frozen encoder at inference time.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional, Tuple

import timm
import torch
import torch.nn as nn
from torchvision import models as tv_models

from src.config import (
    AUDIO_FEAT_DIM,
    DEFAULT_TIMM_MODEL,
    DROPOUT,
    FFPP_VISUAL_FILENAME,
    FFPP_VISUAL_REPO,
    FFPP_VISUAL_REVISION,
    FUSED_DIM,
    VISUAL_BACKEND_FFPP,
    VISUAL_BACKEND_TIMM,
    VISUAL_FEAT_DIM,
)


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_ffpp_weights_path(
    weights_path: Optional[str | Path] = None,
    repo_id: str = FFPP_VISUAL_REPO,
    filename: str = FFPP_VISUAL_FILENAME,
    revision: Optional[str] = FFPP_VISUAL_REVISION,
) -> Path:
    """Locate local FF++ C23 checkpoint or download it from Hugging Face; fail loudly on error."""
    if weights_path is not None:
        p = Path(weights_path)
        if not p.is_file():
            raise FileNotFoundError(
                f"FF++ C23 visual checkpoint not found at {p}. "
                "Refusing to fall back to randomly initialized weights."
            )
        return p

    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
        )
        return Path(downloaded)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download {repo_id}/{filename} (revision={revision}): {exc}. "
            "Refusing to fall back to randomly initialized weights."
        ) from exc


def load_ffpp_visual_encoder(
    weights_path: Optional[str | Path] = None,
    repo_id: str = FFPP_VISUAL_REPO,
    filename: str = FFPP_VISUAL_FILENAME,
    revision: Optional[str] = FFPP_VISUAL_REVISION,
    freeze: bool = True,
) -> Tuple[nn.Module, str]:
    """Load Xicor9/efficientnet-b0-ffpp-c23 into torchvision EfficientNet-B0 and strip classifier.

    Returns ``(encoder_module, weights_sha256)``. Raises on any missing/mismatched weights.
    """
    resolved = resolve_ffpp_weights_path(
        weights_path=weights_path, repo_id=repo_id, filename=filename, revision=revision
    )
    sha256 = _sha256_file(resolved)
    try:
        state_dict = torch.load(resolved, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load FF++ C23 weights from {resolved}: {exc}. "
            "Refusing to fall back to randomly initialized weights."
        ) from exc

    if not isinstance(state_dict, dict):
        raise RuntimeError(
            f"Unexpected checkpoint format in {resolved}: expected state_dict mapping, got {type(state_dict)}."
        )

    cls_w = state_dict.get("classifier.1.weight")
    if cls_w is None or tuple(cls_w.shape) != (2, VISUAL_FEAT_DIM):
        raise RuntimeError(
            f"Unexpected FF++ C23 classifier head shape in {resolved}: "
            f"{None if cls_w is None else tuple(cls_w.shape)} (expected (2, {VISUAL_FEAT_DIM}))."
        )

    model = tv_models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise RuntimeError(
            f"Strict state_dict load failed for FF++ C23 checkpoint {resolved}: {exc}."
        ) from exc

    # Remove 2-class head while preserving 1280-dim pooled representation
    model.classifier = nn.Identity()
    setattr(model, "weights_sha256", sha256)
    setattr(model, "weights_path", str(resolved))
    if freeze:
        for param in model.parameters():
            param.requires_grad = False
        model.eval()
    return model, sha256


def build_visual_backbone(
    visual_backend: str = VISUAL_BACKEND_TIMM,
    visual_model_name: str = DEFAULT_TIMM_MODEL,
    pretrained_visual: bool = True,
    freeze_visual: bool = True,
    ffpp_weights_path: Optional[str | Path] = None,
) -> Tuple[nn.Module, Optional[str]]:
    """Build the exact visual encoder matching `visual_backend`.

    Never silently falls back to randomly initialized weights when `pretrained_visual=True`.
    """
    if visual_backend == VISUAL_BACKEND_TIMM:
        backbone = timm.create_model(
            visual_model_name, pretrained=pretrained_visual, num_classes=0
        )
        if freeze_visual:
            for param in backbone.parameters():
                param.requires_grad = False
            backbone.eval()
        return backbone, None

    if visual_backend == VISUAL_BACKEND_FFPP:
        if not pretrained_visual:
            # Explicit opt-out permitted ONLY for offline unit tests
            backbone = tv_models.efficientnet_b0(weights=None)
            backbone.classifier = nn.Identity()
            if freeze_visual:
                for param in backbone.parameters():
                    param.requires_grad = False
                backbone.eval()
            return backbone, None
        return load_ffpp_visual_encoder(
            weights_path=ffpp_weights_path, freeze=freeze_visual
        )

    raise ValueError(
        f"Unknown visual_backend {visual_backend!r}. "
        f"Expected {VISUAL_BACKEND_TIMM!r} or {VISUAL_BACKEND_FFPP!r}."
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
            valid_emb = self.forward(flat_specs.index_select(0, valid_idx))
            flat_out = flat_out.to(dtype=valid_emb.dtype)
            flat_out.index_copy_(0, valid_idx, valid_emb)
        return aggregate_window_features(flat_out.view(b, w, out_dim), window_mask, mode=window_agg)


def load_pretrained_audio_branch(
    audio_branch: AudioBranch,
    weights_path: str | Path,
) -> str:
    """Strictly load pretrained 3-block AudioBranch weights and return SHA-256 hex digest."""
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Pretrained audio checkpoint not found at {path}. "
            "Refusing to fall back to randomly initialized audio weights."
        )
    sha256 = _sha256_file(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid pretrained audio checkpoint {path}: expected dict.")
    state = ckpt.get("audio_branch_state_dict")
    if state is None:
        raise ValueError(
            f"Invalid pretrained audio checkpoint {path}: missing 'audio_branch_state_dict'."
        )
    try:
        audio_branch.load_state_dict(state, strict=True)
    except Exception as exc:
        raise RuntimeError(
            f"Strict state_dict load failed for pretrained AudioBranch {path}: {exc}"
        ) from exc
    return sha256


class MultimodalDetector(nn.Module):
    """EfficientNet-B0 visual branch + 3-block audio CNN, late fusion, dual heads.

    Supports both V1 (`timm_imagenet`) and V2 (`torchvision_ffpp_c23`) visual encoders,
    optional pretrained `AudioBranch`, and synchronized multi-window video-level aggregation.
    """

    def __init__(
        self,
        out_dim: int = FUSED_DIM,
        visual_model_name: str = DEFAULT_TIMM_MODEL,
        visual_backend: str = VISUAL_BACKEND_TIMM,
        pretrained_visual: bool = True,
        freeze_visual: bool = True,
        dropout: float = DROPOUT,
        visual_dim: int = VISUAL_FEAT_DIM,
        audio_dim: int = AUDIO_FEAT_DIM,
        include_visual_backbone: bool = True,
        ffpp_weights_path: Optional[str | Path] = None,
        pretrained_audio_path: Optional[str | Path] = None,
        use_aux_heads: bool = False,
    ) -> None:
        super().__init__()
        self.visual_dim = visual_dim
        self.audio_dim = audio_dim
        self.out_dim = out_dim
        self.visual_model_name = visual_model_name
        self.visual_backend = visual_backend
        self.include_visual_backbone = include_visual_backbone
        self.use_aux_heads = use_aux_heads
        self.visual_weights_sha256: Optional[str] = None
        self.pretrained_audio_sha256: Optional[str] = None

        if include_visual_backbone:
            self.visual, self.visual_weights_sha256 = build_visual_backbone(
                visual_backend=visual_backend,
                visual_model_name=visual_model_name,
                pretrained_visual=pretrained_visual,
                freeze_visual=freeze_visual,
                ffpp_weights_path=ffpp_weights_path,
            )
        else:
            self.visual = None

        self.audio = AudioBranch(out_dim=audio_dim)
        if pretrained_audio_path is not None:
            self.pretrained_audio_sha256 = load_pretrained_audio_branch(
                self.audio, pretrained_audio_path
            )

        self.fuse = nn.Sequential(
            nn.Linear(visual_dim + audio_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.fake_head = nn.Linear(out_dim, 2)      # 0=real, 1=fake
        self.category_head = nn.Linear(out_dim, 4)  # 0=RVRA, 1=FVRA, 2=RVFA, 3=FVFA
        # Optional auxiliary modality-specific heads (V3): never alter the main fusion path
        if use_aux_heads:
            self.aux_visual_head: Optional[nn.Module] = nn.Linear(visual_dim, 2)
            self.aux_audio_head: Optional[nn.Module] = nn.Linear(audio_dim, 2)
        else:
            self.aux_visual_head = None
            self.aux_audio_head = None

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

    def forward_with_aux(
        self,
        frames_or_feats: torch.Tensor,
        spec: torch.Tensor,
        window_mask: Optional[torch.Tensor] = None,
        window_agg: str = "mean",
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return (fake_logits, cat_logits, aux_visual_logits, aux_audio_logits)."""
        v = self.encode_visual(frames_or_feats, window_mask=window_mask, window_agg=window_agg)
        if spec.dim() == 5:
            a = self.audio.encode_windows(spec, window_mask=window_mask, window_agg=window_agg)
        else:
            a = self.audio(spec)
        z = self.fuse(torch.cat([v, a], dim=1))
        aux_v = self.aux_visual_head(v) if self.aux_visual_head is not None else None
        aux_a = self.aux_audio_head(a) if self.aux_audio_head is not None else None
        return self.fake_head(z), self.category_head(z), aux_v, aux_a

    def forward(
        self,
        frames_or_feats: torch.Tensor,
        spec: torch.Tensor,
        window_mask: Optional[torch.Tensor] = None,
        window_agg: str = "mean",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        fake_logits, cat_logits, _, _ = self.forward_with_aux(
            frames_or_feats, spec, window_mask=window_mask, window_agg=window_agg
        )
        return fake_logits, cat_logits


class VisualOnlyDetector(nn.Module):
    """Unimodal visual baseline with its own projection and dual classification heads."""

    def __init__(
        self,
        out_dim: int = FUSED_DIM,
        visual_model_name: str = DEFAULT_TIMM_MODEL,
        visual_backend: str = VISUAL_BACKEND_TIMM,
        pretrained_visual: bool = True,
        freeze_visual: bool = True,
        dropout: float = DROPOUT,
        visual_dim: int = VISUAL_FEAT_DIM,
        include_visual_backbone: bool = True,
        ffpp_weights_path: Optional[str | Path] = None,
    ) -> None:
        super().__init__()
        self.visual_dim = visual_dim
        self.out_dim = out_dim
        self.visual_model_name = visual_model_name
        self.visual_backend = visual_backend
        self.include_visual_backbone = include_visual_backbone
        self.visual_weights_sha256: Optional[str] = None

        if include_visual_backbone:
            self.visual, self.visual_weights_sha256 = build_visual_backbone(
                visual_backend=visual_backend,
                visual_model_name=visual_model_name,
                pretrained_visual=pretrained_visual,
                freeze_visual=freeze_visual,
                ffpp_weights_path=ffpp_weights_path,
            )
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
        pretrained_audio_path: Optional[str | Path] = None,
    ) -> None:
        super().__init__()
        self.audio_dim = audio_dim
        self.out_dim = out_dim
        self.pretrained_audio_sha256: Optional[str] = None
        self.audio = AudioBranch(out_dim=audio_dim)
        if pretrained_audio_path is not None:
            self.pretrained_audio_sha256 = load_pretrained_audio_branch(
                self.audio, pretrained_audio_path
            )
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
    visual_backend: str = VISUAL_BACKEND_TIMM,
    pretrained_visual: bool = True,
    freeze_visual: bool = True,
    dropout: float = DROPOUT,
    include_visual_backbone: bool = True,
    ffpp_weights_path: Optional[str | Path] = None,
    pretrained_audio_path: Optional[str | Path] = None,
    use_aux_heads: bool = False,
) -> nn.Module:
    """Factory for multimodal, visual-only, and audio-only detectors."""
    if modality == "multimodal":
        return MultimodalDetector(
            out_dim=out_dim,
            visual_model_name=visual_model_name,
            visual_backend=visual_backend,
            pretrained_visual=pretrained_visual,
            freeze_visual=freeze_visual,
            dropout=dropout,
            include_visual_backbone=include_visual_backbone,
            ffpp_weights_path=ffpp_weights_path,
            pretrained_audio_path=pretrained_audio_path,
            use_aux_heads=use_aux_heads,
        )
    if modality == "visual":
        return VisualOnlyDetector(
            out_dim=out_dim,
            visual_model_name=visual_model_name,
            visual_backend=visual_backend,
            pretrained_visual=pretrained_visual,
            freeze_visual=freeze_visual,
            dropout=dropout,
            include_visual_backbone=include_visual_backbone,
            ffpp_weights_path=ffpp_weights_path,
        )
    if modality == "audio":
        return AudioOnlyDetector(
            out_dim=out_dim,
            dropout=dropout,
            pretrained_audio_path=pretrained_audio_path,
        )
    raise ValueError(f"Unknown modality {modality!r}. Expected 'multimodal', 'visual', or 'audio'.")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (trainable_params, total_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
