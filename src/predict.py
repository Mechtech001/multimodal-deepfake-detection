"""Inference pipeline with strict checkpoint validation and synchronized multi-window aggregation."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.config import (
    BINARY_ID_TO_NAME,
    CATEGORY_DESCRIPTIONS,
    CATEGORY_ID_TO_NAME,
    CATEGORY_TO_BINARY,
    FFPP_VISUAL_MEAN,
    FFPP_VISUAL_STD,
    PreprocessingConfig,
    VISUAL_BACKEND_FFPP,
    VISUAL_BACKEND_TIMM,
)
from src.model import build_model
from src.preprocessing import PreprocessedSample, preprocess_video_windows


@dataclass
class PredictionResult:
    """Structured genuine prediction output for UI and CLI."""

    binary_label: int
    binary_name: str
    binary_probabilities: Dict[str, float]
    category_label: int
    category_name: str
    category_description: str
    category_probabilities: Dict[str, float]
    heads_consistent: bool
    consistency_warning: Optional[str]
    binary_threshold: float
    low_confidence: bool
    low_confidence_warning: Optional[str]
    modality: str
    window_agg: str
    num_windows: int
    windows: List[Tuple[float, float]]
    checkpoint_path: str
    processing_time_sec: float
    sample: PreprocessedSample
    warnings: List[str]

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "binary_label": self.binary_label,
            "binary_name": self.binary_name,
            "binary_probabilities": self.binary_probabilities,
            "category_label": self.category_label,
            "category_name": self.category_name,
            "category_description": self.category_description,
            "category_probabilities": self.category_probabilities,
            "heads_consistent": self.heads_consistent,
            "consistency_warning": self.consistency_warning,
            "binary_threshold": round(self.binary_threshold, 4),
            "low_confidence": self.low_confidence,
            "low_confidence_warning": self.low_confidence_warning,
            "modality": self.modality,
            "window_agg": self.window_agg,
            "num_windows": self.num_windows,
            "windows": [[round(s, 3), round(e, 3)] for s, e in self.windows],
            "checkpoint_path": self.checkpoint_path,
            "processing_time_sec": round(self.processing_time_sec, 4),
            "has_audio": self.sample.has_audio,
            "faces_detected": self.sample.faces_detected_count,
            "fallback_frames": self.sample.fallback_frames_count,
            "duration_sec": round(self.sample.duration_sec, 3),
            "warnings": self.warnings,
        }


class DeepfakePredictor:
    """Loads a trained checkpoint strictly and runs identical multi-window preprocessing + inference."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: Optional[str] = None,
        pretrained_visual: bool = True,
        ffmpeg_bin: Optional[str] = None,
        ffpp_weights_path: Optional[str | Path] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint file does not exist: {self.checkpoint_path}. "
                "Train a model first using src/train.py or Colab."
            )

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.ffmpeg_bin = ffmpeg_bin

        try:
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        except Exception as exc:
            raise ValueError(f"Failed to load checkpoint {self.checkpoint_path}: {exc}") from exc

        if not isinstance(ckpt, dict):
            raise ValueError(f"Invalid checkpoint format in {self.checkpoint_path}: expected dict.")
        for required_key in ("modality", "state_dict", "config"):
            if required_key not in ckpt:
                raise ValueError(
                    f"Invalid checkpoint {self.checkpoint_path}: missing required key {required_key!r}."
                )

        self.modality: str = str(ckpt["modality"])
        if self.modality not in ("multimodal", "visual", "audio"):
            raise ValueError(f"Unsupported checkpoint modality: {self.modality!r}.")

        self.run_config: Dict = dict(ckpt["config"])
        self.format_version: str = str(ckpt.get("format_version", "1.0"))
        self.binary_threshold: float = float(ckpt.get("binary_threshold", 0.5))
        self.use_aux_heads: bool = bool(ckpt.get("use_aux_heads", self.run_config.get("use_aux_heads", False)))
        self.window_agg: str = str(ckpt.get("window_agg", self.run_config.get("window_agg", "mean")))
        self.preprocessing_config = PreprocessingConfig.from_dict(
            ckpt.get("preprocessing_config", self.run_config.get("preprocessing_config", {}))
        )
        self.visual_backend: str = str(
            ckpt.get(
                "visual_backend",
                self.run_config.get("visual_backend", self.preprocessing_config.visual_backend),
            )
        )
        self.preprocessing_config.visual_backend = self.visual_backend
        if self.visual_backend == VISUAL_BACKEND_FFPP:
            # Enforce exact FF++ C23 [0, 1] preprocessing even if an older config lacked mean/std
            self.preprocessing_config.mean = FFPP_VISUAL_MEAN
            self.preprocessing_config.std = FFPP_VISUAL_STD
        self.visual_weights_id: str = str(
            ckpt.get(
                "visual_weights_id",
                self.run_config.get("visual_weights_id", self.preprocessing_config.visual_weights_id),
            )
        )
        self.best_epoch = ckpt.get("best_epoch")

        need_visual_backbone = self.modality in ("multimodal", "visual")
        self.model = build_model(
            modality=self.modality,
            out_dim=int(self.run_config.get("out_dim", 256)),
            visual_model_name=self.preprocessing_config.timm_model_name,
            visual_backend=self.visual_backend,
            pretrained_visual=pretrained_visual if need_visual_backbone else False,
            freeze_visual=True,
            dropout=float(self.run_config.get("dropout", 0.3)),
            include_visual_backbone=need_visual_backbone,
            ffpp_weights_path=ffpp_weights_path,
            use_aux_heads=self.use_aux_heads if self.modality == "multimodal" else False,
        )

        # Verify visual encoder SHA-256 matches training cache when recorded
        expected_sha = ckpt.get("visual_weights_sha256") or self.run_config.get("visual_weights_sha256")
        actual_sha = getattr(self.model, "visual_weights_sha256", None)
        if expected_sha and actual_sha and expected_sha != actual_sha:
            raise RuntimeError(
                f"Visual encoder weight SHA-256 mismatch for {self.checkpoint_path}: "
                f"trained with {expected_sha[:12]}, loaded {actual_sha[:12]}."
            )

        missing, unexpected = self.model.load_state_dict(ckpt["state_dict"], strict=False)
        bad_missing = [k for k in missing if not k.startswith(("visual.", "aux_"))]
        bad_unexpected = [k for k in unexpected if not k.startswith(("visual.", "aux_"))]
        if bad_missing or bad_unexpected:
            raise ValueError(
                f"Incompatible checkpoint weights in {self.checkpoint_path}: "
                f"missing={bad_missing}, unexpected={bad_unexpected}"
            )

        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(
        self,
        video_path: str | Path,
        threshold_override: Optional[float] = None,
    ) -> PredictionResult:
        t0 = time.time()
        video = preprocess_video_windows(
            video_path,
            config=self.preprocessing_config,
            ffmpeg_bin=self.ffmpeg_bin,
        )

        warnings = list(video.warnings)
        if not video.has_audio and self.modality in ("multimodal", "audio"):
            warnings.append(
                "Audio stream is missing; audio branch received zero spectrogram(s). "
                "Interpret prediction with caution."
            )

        # (1, W, T, 3, H, W) and (1, W, 1, 128, 188)
        frames_b = video.frame_tensors.unsqueeze(0).to(self.device)
        spec_b = video.spectrograms.unsqueeze(0).to(self.device)
        mask_b = torch.ones((1, video.num_windows), dtype=torch.bool, device=self.device)

        if self.modality == "multimodal":
            logits_bin, logits_cat = self.model(
                frames_b, spec_b, window_mask=mask_b, window_agg=self.window_agg
            )
        elif self.modality == "visual":
            logits_bin, logits_cat = self.model(
                frames_b, window_mask=mask_b, window_agg=self.window_agg
            )
        else:
            logits_bin, logits_cat = self.model(
                spec_b, window_mask=mask_b, window_agg=self.window_agg
            )

        probs_bin = torch.softmax(logits_bin, dim=1)[0].cpu().numpy()
        probs_cat = torch.softmax(logits_cat, dim=1)[0].cpu().numpy()

        p_fake = float(probs_bin[1])
        active_threshold = float(self.binary_threshold if threshold_override is None else threshold_override)
        bin_label = 1 if p_fake >= active_threshold else 0
        cat_label = int(np.argmax(probs_cat))

        low_conf = max(float(probs_bin[0]), float(probs_bin[1])) < 0.65 or abs(p_fake - active_threshold) < 0.12
        low_conf_warning = None
        if low_conf:
            low_conf_warning = (
                f"Low-confidence binary prediction: P(Fake)={p_fake:.3f} is close to threshold "
                f"{active_threshold:.2f}. Treat this result cautiously."
            )
            warnings.append(low_conf_warning)

        consistent = bin_label == CATEGORY_TO_BINARY[cat_label]
        consistency_warning = None
        if not consistent:
            consistency_warning = (
                f"Head disagreement: binary head predicts {BINARY_ID_TO_NAME[bin_label]} "
                f"while 4-class head predicts {CATEGORY_ID_TO_NAME[cat_label]} "
                f"({CATEGORY_DESCRIPTIONS[cat_label]})."
            )
            warnings.append(consistency_warning)

        rep = video.representative_window_index()
        rep_start, rep_end = video.windows[rep]
        rep_sample = PreprocessedSample(
            frame_tensor=video.frame_tensors[rep],
            spectrogram=video.spectrograms[rep],
            face_frames_rgb=video.face_frames_rgb[rep],
            face_detected_flags=video.face_detected_flags[rep],
            waveform=video.waveforms[rep],
            has_audio=video.has_audio_per_window[rep],
            window_start_sec=rep_start,
            window_end_sec=rep_end,
            duration_sec=video.duration_sec,
            warnings=warnings,
        )

        elapsed = time.time() - t0
        return PredictionResult(
            binary_label=bin_label,
            binary_name=BINARY_ID_TO_NAME[bin_label],
            binary_probabilities={
                BINARY_ID_TO_NAME[0]: float(probs_bin[0]),
                BINARY_ID_TO_NAME[1]: float(probs_bin[1]),
            },
            category_label=cat_label,
            category_name=CATEGORY_ID_TO_NAME[cat_label],
            category_description=CATEGORY_DESCRIPTIONS[cat_label],
            category_probabilities={
                CATEGORY_ID_TO_NAME[i]: float(probs_cat[i]) for i in range(4)
            },
            heads_consistent=consistent,
            consistency_warning=consistency_warning,
            binary_threshold=active_threshold,
            low_confidence=low_conf,
            low_confidence_warning=low_conf_warning,
            modality=self.modality,
            window_agg=self.window_agg,
            num_windows=video.num_windows,
            windows=video.windows,
            checkpoint_path=str(self.checkpoint_path.resolve()),
            processing_time_sec=elapsed,
            sample=rep_sample,
            warnings=warnings,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deepfake inference on a video clip using a trained checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--ffmpeg-bin", default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    predictor = DeepfakePredictor(
        checkpoint_path=args.checkpoint,
        device=args.device,
        pretrained_visual=not args.no_pretrained,
        ffmpeg_bin=args.ffmpeg_bin,
    )
    result = predictor.predict(args.video)
    print(json.dumps(result.to_summary_dict(), indent=2))


if __name__ == "__main__":
    main()
