"""Automated verification tests for V2 upgrades (FF++ visual encoder, audio pretraining, cache invalidation, V1/V2 compatibility)."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import (
    DEEPSAFE_AUDIO_FAKE_SOURCES,
    DEEPSAFE_AUDIO_REAL_SOURCES,
    FFPP_VISUAL_MEAN,
    FFPP_VISUAL_STD,
    PreprocessingConfig,
    VISUAL_BACKEND_FFPP,
    VISUAL_BACKEND_TIMM,
    get_v2_preprocessing_config,
)
from src.download_audio import create_audio_splits, probe_audio_quality
from src.download_dataset import find_ffmpeg_binary
from src.evaluate import compare_v1_and_v2, evaluate_checkpoint
from src.model import (
    AudioBranch,
    MultimodalDetector,
    build_model,
    load_ffpp_visual_encoder,
    load_pretrained_audio_branch,
)
from src.predict import DeepfakePredictor
from src.preprocessing import cache_from_manifest
from src.pretrain_audio import pretrain_audio_branch
from src.train import train_model


def _make_wav(path: Path, freq: float = 440.0, duration_sec: float = 1.0, sr: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(sr * duration_sec), dtype=np.float32) / sr
    samples = (0.35 * np.sin(2.0 * np.pi * freq * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return path


def test_audio_sources_and_license_budget() -> None:
    # Single-source ASVspoof 2019 LA only (167 genuine + 167 fake) to prevent dataset-source shortcut leakage
    assert list(DEEPSAFE_AUDIO_REAL_SOURCES.keys()) == ["audio/real/asvspoof"]
    assert all(k.startswith("audio/fake/asvspoof_A") for k in DEEPSAFE_AUDIO_FAKE_SOURCES)
    assert sum(v[1] for v in DEEPSAFE_AUDIO_REAL_SOURCES.values()) == 167
    assert sum(v[1] for v in DEEPSAFE_AUDIO_FAKE_SOURCES.values()) == 167
    for _, (_, _, _, lic) in {**DEEPSAFE_AUDIO_REAL_SOURCES, **DEEPSAFE_AUDIO_FAKE_SOURCES}.items():
        assert lic == "ODC-By"
        assert "ND" not in lic


def test_cache_fingerprint_separates_v1_and_v2() -> None:
    v1_cfg = PreprocessingConfig()
    v2_cfg = get_v2_preprocessing_config()
    assert v1_cfg.visual_backend == VISUAL_BACKEND_TIMM
    assert v2_cfg.visual_backend == VISUAL_BACKEND_FFPP
    assert v2_cfg.mean == FFPP_VISUAL_MEAN and v2_cfg.std == FFPP_VISUAL_STD
    assert v1_cfg.fingerprint() != v2_cfg.fingerprint()

    # Changing weights ID must invalidate cache fingerprint
    v2_cfg_alt = get_v2_preprocessing_config(visual_weights_id="other_sha_99999")
    assert v2_cfg_alt.fingerprint() != v2_cfg.fingerprint()


def test_ffpp_loader_rejects_missing_or_corrupt_weights(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_ffpp_visual_encoder(weights_path=tmp_path / "missing.pth")

    bad_path = tmp_path / "bad.pth"
    torch.save({"classifier.1.weight": torch.zeros(10, 1280)}, bad_path)
    with pytest.raises(RuntimeError):
        load_ffpp_visual_encoder(weights_path=bad_path)


def test_ffpp_visual_real_checkpoint_if_cached() -> None:
    """When Xicor9/efficientnet-b0-ffpp-c23 is already in local HF cache, verify strict load & 1280-d output."""
    cache_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--Xicor9--efficientnet-b0-ffpp-c23"
    matches = list(cache_root.rglob("efficientnet_b0_ffpp_c23.pth")) if cache_root.is_dir() else []
    if not matches:
        pytest.skip("FF++ C23 checkpoint not cached locally.")
    enc, sha = load_ffpp_visual_encoder(weights_path=matches[0], freeze=True)
    assert len(sha) == 64
    assert all(not p.requires_grad for p in enc.parameters())
    with torch.no_grad():
        out = enc(torch.rand(2, 3, 224, 224))
    assert out.shape == (2, 1280)


def test_v2_audio_pretrain_load_and_fusion_mismatch_guard(tmp_path: Path) -> None:
    ffmpeg_bin = find_ffmpeg_binary()
    if not ffmpeg_bin:
        pytest.skip("FFmpeg unavailable.")

    rows = []
    for i in range(12):
        label = i % 2
        wav = _make_wav(tmp_path / "wavs" / f"s_{i}.wav", freq=220.0 + label * 400.0 + i * 10.0)
        q = probe_audio_quality(wav, ffmpeg_bin=ffmpeg_bin)
        assert q["ok"] is True
        rows.append(
            {
                "sample_id": f"aud_{i}",
                "filepath": str(wav),
                "relative_path": f"wavs/s_{i}.wav",
                "subset_folder": "fake" if label else "real",
                "source_name": "synthetic",
                "license": "Public Domain",
                "binary_label": label,
                "duration_sec": q["duration_sec"],
                "rms_energy": q["rms_energy"],
                "file_size_bytes": wav.stat().st_size,
                "sha256": f"h_{i}",
                "status": "ok",
                "exclusion_reason": "",
            }
        )
    manifest = tmp_path / "audio_manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    sp = create_audio_splits(manifest, tmp_path / "audio_splits", val_ratio=0.25, test_ratio=0.25, seed=42)
    assert sp["train"]["total"] + sp["val"]["total"] + sp["test"]["total"] == 12

    pre = pretrain_audio_branch(
        train_csv=tmp_path / "audio_splits" / "train.csv",
        val_csv=tmp_path / "audio_splits" / "val.csv",
        test_csv=tmp_path / "audio_splits" / "test.csv",
        output_dir=tmp_path / "audio_pretrain",
        epochs=2,
        batch_size=2,
        lr=1e-3,
        seed=42,
    )
    weights_path = Path(pre["weights_path"])
    assert weights_path.is_file()

    # Load into MultimodalDetector strictly
    model = MultimodalDetector(
        visual_backend=VISUAL_BACKEND_FFPP,
        pretrained_visual=False,
        include_visual_backbone=True,
        pretrained_audio_path=weights_path,
    )
    assert model.pretrained_audio_sha256 is not None
    assert all(not p.requires_grad for p in model.visual.parameters())

    # Reject mismatched/corrupt audio weights
    bad_aud = tmp_path / "bad_audio.pt"
    torch.save({"foo": "bar"}, bad_aud)
    with pytest.raises(ValueError):
        load_pretrained_audio_branch(AudioBranch(), bad_aud)

    # Confirm V1 cache cannot be used accidentally with V2 backend
    fake_cache = tmp_path / "v1_cache"
    fake_cache.mkdir()
    (fake_cache / "cache_meta.json").write_text(
        json.dumps({"visual_backend": VISUAL_BACKEND_TIMM, "config": PreprocessingConfig().to_dict()}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="visual_backend mismatch"):
        train_model(
            train_csv=tmp_path / "audio_splits" / "train.csv",
            val_csv=tmp_path / "audio_splits" / "val.csv",
            output_dir=tmp_path / "ckpt_fail",
            cache_dir=fake_cache,
            visual_backend=VISUAL_BACKEND_FFPP,
            pretrained_visual=False,
        )


def test_v1_checkpoint_compatibility_and_v1_vs_v2_comparison(tmp_path: Path) -> None:
    # Existing preserved V1 checkpoint loads cleanly if present locally
    v1_ckpt = Path("outputs_v1/checkpoints/multimodal/best_model.pt")
    if v1_ckpt.is_file():
        pred = DeepfakePredictor(v1_ckpt, pretrained_visual=False)
        assert pred.visual_backend == VISUAL_BACKEND_TIMM
        assert pred.modality == "multimodal"

    # V1 vs V2 comparison table against preserved outputs_v1/results
    v1_res_dir = Path("outputs_v1/results")
    if v1_res_dir.is_dir():
        dummy_v2 = [
            {
                "model_name": "multimodal",
                "modality": "multimodal",
                "visual_backend": VISUAL_BACKEND_FFPP,
                "num_test_samples": 15,
                "binary": {
                    "accuracy": 0.6,
                    "recall": 0.4,
                    "f1": 0.4,
                    "macro_f1": 0.55,
                    "roc_auc": 0.62,
                    "confusion_matrix": [[7, 3], [3, 2]],
                },
                "category": {"accuracy": 0.53, "f1_macro": 0.3},
            }
        ]
        df = compare_v1_and_v2(v1_res_dir, dummy_v2, tmp_path / "cmp", dataset_label="exploratory_lavdf_test")
        assert "V1_multimodal" in df["model_name"].tolist()
        assert "V2_multimodal" in df["model_name"].tolist()
        assert (tmp_path / "cmp" / "v1_vs_v2_comparison.png").is_file()
        payload = json.loads((tmp_path / "cmp" / "v1_vs_v2_comparison.json").read_text(encoding="utf-8"))
        assert "exploratory" in payload["caveat"].lower()


def test_v2_train_checkpoint_sha_guard_on_predict(tmp_path: Path) -> None:
    """Predictor rejects loading a V2 checkpoint if expected visual weight SHA mismatches."""
    model = build_model(
        "multimodal",
        visual_backend=VISUAL_BACKEND_FFPP,
        pretrained_visual=False,
        include_visual_backbone=False,
    )
    cache_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--Xicor9--efficientnet-b0-ffpp-c23"
    matches = list(cache_root.rglob("efficientnet_b0_ffpp_c23.pth")) if cache_root.is_dir() else []
    if not matches:
        pytest.skip("FF++ C23 checkpoint not cached locally.")

    ckpt_path = tmp_path / "v2_bad_sha.pt"
    torch.save(
        {
            "format_version": "2.1",
            "modality": "multimodal",
            "visual_backend": VISUAL_BACKEND_FFPP,
            "visual_weights_sha256": "0" * 64,
            "state_dict": model.state_dict(),
            "config": {"out_dim": 256, "visual_backend": VISUAL_BACKEND_FFPP},
            "preprocessing_config": get_v2_preprocessing_config().to_dict(),
        },
        ckpt_path,
    )
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        DeepfakePredictor(ckpt_path, pretrained_visual=True, ffpp_weights_path=matches[0])

