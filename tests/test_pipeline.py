"""Automated unit and acceptance tests for the multimodal deepfake detection pipeline."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from src.config import (
    CATEGORY_ID_TO_NAME,
    DEEPSAFE_SUBSETS,
    PreprocessingConfig,
)
from src.data_loader import (
    CachedMultimodalDataset,
    collate_multimodal_batch,
    create_splits,
    load_manifest,
)
from src.download_dataset import (
    build_manifest_from_directory,
    find_ffmpeg_binary,
    write_manifest_csv,
)
from src.evaluate import compare_models, compute_majority_baseline, evaluate_checkpoint
from src.model import (
    AudioBranch,
    AudioOnlyDetector,
    MultimodalDetector,
    VisualOnlyDetector,
    aggregate_window_features,
    build_model,
)
from src.predict import DeepfakePredictor
from src.preprocessing import (
    cache_from_manifest,
    compute_log_mel_spectrogram,
    compute_temporal_windows,
    preprocess_video,
    preprocess_video_windows,
)
from src.train import train_model


def _make_synthetic_video(
    out_path: Path,
    with_audio: bool = False,
    duration_sec: float = 3.2,
    fps: int = 12,
    size: tuple[int, int] = (256, 256),
    color_seed: int = 0,
) -> Path:
    """Create a tiny real MP4 clip using OpenCV (and optionally mux a sine tone with FFmpeg)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_mp4 = out_path.with_suffix(".raw.mp4") if with_audio else out_path
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_mp4), fourcc, float(fps), size)
    assert writer.isOpened(), f"Failed to open VideoWriter for {raw_mp4}"

    n_frames = max(int(round(duration_sec * fps)), 8)
    for i in range(n_frames):
        frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        # Moving colored square varied by color_seed so clips have distinct content hashes
        x = 20 + (i * 5 + color_seed * 13) % (size[0] - 80)
        y = 30 + (i * 3 + color_seed * 17) % (size[1] - 80)
        cv2.rectangle(
            frame,
            (x, y),
            (x + 60, y + 60),
            ((40 + i * 7 + color_seed * 29) % 255, (120 + color_seed * 19) % 255, (220 - color_seed * 11) % 255),
            -1,
        )
        writer.write(frame)
    writer.release()

    if not with_audio:
        return out_path

    ffmpeg_bin = find_ffmpeg_binary()
    if not ffmpeg_bin:
        pytest.skip("FFmpeg unavailable to mux synthetic audio fixture.")

    wav_path = out_path.with_suffix(".tmp.wav")
    sr = 16000
    n_samples = int(round(duration_sec * sr))
    t = np.arange(n_samples, dtype=np.float32) / sr
    freq = 330.0 + (color_seed % 10) * 55.0
    tone = (0.3 * np.sin(2.0 * np.pi * freq * t) * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(tone.tobytes())

    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_mp4),
            "-i",
            str(wav_path),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    raw_mp4.unlink(missing_ok=True)
    wav_path.unlink(missing_ok=True)
    assert proc.returncode == 0, f"FFmpeg mux failed: {proc.stderr}"
    return out_path


def test_label_mappings_and_subsets() -> None:
    assert CATEGORY_ID_TO_NAME == {0: "RVRA", 1: "FVRA", 2: "RVFA", 3: "FVFA"}
    assert DEEPSAFE_SUBSETS["video/real/lavdf"] == (0, 0, "RVRA", 50)
    assert DEEPSAFE_SUBSETS["video/fake/lavdf_video"] == (1, 1, "FVRA", 8)
    assert DEEPSAFE_SUBSETS["video/fake/lavdf_audio"] == (1, 2, "RVFA", 8)
    assert DEEPSAFE_SUBSETS["video/fake/lavdf_both"] == (1, 3, "FVFA", 8)


def test_model_forward_shapes_and_frozen_backbone() -> None:
    audio_branch = AudioBranch(out_dim=256)
    spec = torch.randn(2, 1, 128, 188)
    assert audio_branch(spec).shape == (2, 256)

    mm = MultimodalDetector(pretrained_visual=False, freeze_visual=True, include_visual_backbone=True)
    assert all(not p.requires_grad for p in mm.visual.parameters())
    assert any(p.requires_grad for p in mm.audio.parameters())
    assert any(p.requires_grad for p in mm.fuse.parameters())

    frames = torch.randn(2, 8, 3, 224, 224)
    out_bin, out_cat = mm(frames, spec)
    assert out_bin.shape == (2, 2)
    assert out_cat.shape == (2, 4)

    cached_vis = torch.randn(2, 1280)
    out_bin_c, out_cat_c = mm(cached_vis, spec)
    assert out_bin_c.shape == (2, 2)
    assert out_cat_c.shape == (2, 4)

    v_only = VisualOnlyDetector(pretrained_visual=False, freeze_visual=True, include_visual_backbone=False)
    vb, vc = v_only(cached_vis)
    assert vb.shape == (2, 2) and vc.shape == (2, 4)

    a_only = AudioOnlyDetector()
    ab, ac = a_only(spec)
    assert ab.shape == (2, 2) and ac.shape == (2, 4)


def test_trainable_params_update_and_frozen_stay_fixed() -> None:
    torch.manual_seed(0)
    model = MultimodalDetector(pretrained_visual=False, freeze_visual=True, include_visual_backbone=True)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    ce = torch.nn.CrossEntropyLoss()

    frames = torch.randn(2, 8, 3, 224, 224)
    spec = torch.randn(2, 1, 128, 188)
    y_bin = torch.tensor([0, 1])
    y_cat = torch.tensor([0, 3])

    vis_before = next(model.visual.parameters()).detach().clone()
    head_before = model.fake_head.weight.detach().clone()

    b1, c1 = model(frames, spec)
    loss1 = ce(b1, y_bin) + ce(c1, y_cat)
    opt.zero_grad()
    loss1.backward()
    opt.step()

    b2, c2 = model(frames, spec)
    loss2 = ce(b2, y_bin) + ce(c2, y_cat)

    assert torch.equal(vis_before, next(model.visual.parameters()).detach()), "Frozen visual params changed!"
    assert not torch.equal(head_before, model.fake_head.weight.detach()), "Trainable head params did not update!"
    assert loss2.item() != loss1.item()


def test_checkpoint_save_reload_consistency(tmp_path: Path) -> None:
    torch.manual_seed(42)
    model = build_model("multimodal", pretrained_visual=False, include_visual_backbone=False)
    model.eval()
    vis = torch.randn(2, 1280)
    spec = torch.randn(2, 1, 128, 188)
    with torch.no_grad():
        ref_bin, ref_cat = model(vis, spec)

    ckpt_path = tmp_path / "ckpt.pt"
    torch.save({"modality": "multimodal", "state_dict": model.state_dict(), "config": {"out_dim": 256}}, ckpt_path)

    reloaded = build_model("multimodal", pretrained_visual=False, include_visual_backbone=False)
    state = torch.load(ckpt_path, weights_only=False)
    reloaded.load_state_dict(state["state_dict"])
    reloaded.eval()
    with torch.no_grad():
        new_bin, new_cat = reloaded(vis, spec)

    assert torch.allclose(ref_bin, new_bin)
    assert torch.allclose(ref_cat, new_cat)


def test_preprocessing_real_and_missing_audio_and_corrupt(tmp_path: Path) -> None:
    cfg = PreprocessingConfig()
    clip_audio = _make_synthetic_video(tmp_path / "with_audio.mp4", with_audio=True)
    sample_a = preprocess_video(clip_audio, config=cfg)
    assert sample_a.frame_tensor.shape == (8, 3, 224, 224)
    assert sample_a.spectrogram.shape == (1, 128, cfg.spec_frames)
    assert sample_a.has_audio is True
    assert float(sample_a.spectrogram.abs().sum()) > 0.0
    assert len(sample_a.face_frames_rgb) == 8

    clip_silent = _make_synthetic_video(tmp_path / "no_audio.mp4", with_audio=False)
    sample_s = preprocess_video(clip_silent, config=cfg)
    assert sample_s.frame_tensor.shape == (8, 3, 224, 224)
    assert sample_s.spectrogram.shape == (1, 128, cfg.spec_frames)
    assert sample_s.has_audio is False
    assert float(sample_s.spectrogram.abs().sum()) == 0.0
    assert any("audio" in w.lower() for w in sample_s.warnings)

    # Zero-waveform spectrogram directly
    zero_spec = compute_log_mel_spectrogram(np.zeros(cfg.audio_num_samples, dtype=np.float32), cfg, has_audio=False)
    assert zero_spec.shape == (1, 128, cfg.spec_frames)
    assert np.all(zero_spec == 0.0)

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a valid video file")
    with pytest.raises(ValueError):
        preprocess_video(corrupt, config=cfg)


def test_splits_disjoint_and_grouped(tmp_path: Path) -> None:
    rows = []
    for cat_id, (binary, name) in enumerate([(0, "RVRA"), (1, "FVRA"), (1, "RVFA"), (1, "FVFA")]):
        for j in range(5):
            rows.append(
                {
                    "sample_id": f"s_{cat_id}_{j}",
                    "filepath": str(tmp_path / f"{name}_{j}.mp4"),
                    "relative_path": f"{name}/{j}.mp4",
                    "dataset_source": "synthetic",
                    "subset_folder": name,
                    "binary_label": binary,
                    "category_label": cat_id,
                    "category_name": name,
                    "group_id": f"grp_{j}",
                    "has_video_stream": True,
                    "has_audio_stream": True,
                    "duration_sec": 3.0,
                    "fps": 25.0,
                    "width": 224,
                    "height": 224,
                    "frame_count": 75,
                    "file_size_bytes": 100,
                    "sha256": f"hash_{cat_id}_{j}",
                    "status": "ok",
                    "exclusion_reason": "",
                }
            )
    manifest = tmp_path / "manifest.csv"
    write_manifest_csv(rows, manifest)
    summary = create_splits(manifest, tmp_path / "splits", val_ratio=0.2, test_ratio=0.2, seed=42)
    assert summary["split_method"] == "stratified_group_kfold"

    tr = pd.read_csv(tmp_path / "splits" / "train.csv")
    va = pd.read_csv(tmp_path / "splits" / "val.csv")
    te = pd.read_csv(tmp_path / "splits" / "test.csv")

    assert not (set(tr["filepath"]) & set(va["filepath"]))
    assert not (set(tr["filepath"]) & set(te["filepath"]))
    assert not (set(va["filepath"]) & set(te["filepath"]))
    assert not (set(tr["group_id"]) & set(te["group_id"]))


def test_end_to_end_manifest_cache_train_eval_predict(tmp_path: Path) -> None:
    ds_root = tmp_path / "ds"
    # Build tiny synthetic dataset mirroring DeepSafe 4-folder layout
    color_seed = 1
    for subset in DEEPSAFE_SUBSETS:
        sub_dir = ds_root / subset
        for i in range(3):
            with_aud = (i % 2 == 0)
            dur = 4.2 if i == 0 else 1.5
            _make_synthetic_video(
                sub_dir / f"clip_{subset.split('/')[-1]}_{i}.mp4",
                with_audio=with_aud,
                duration_sec=dur,
                color_seed=color_seed,
            )
            color_seed += 1

    manifest_csv = tmp_path / "manifest.csv"
    summary = build_manifest_from_directory(
        root_dir=ds_root,
        manifest_csv=manifest_csv,
        summary_json=tmp_path / "manifest_summary.json",
        layout="deepsafe",
    )
    assert summary["total_included"] == 12
    assert summary["total_excluded"] == 0

    split_dir = tmp_path / "splits"
    create_splits(manifest_csv, split_dir, val_ratio=0.25, test_ratio=0.25, seed=7)

    # Cache with no-pretrained backbone so tests work offline too
    cache_report = cache_from_manifest(
        manifest_csv=split_dir / "splits.csv",
        cache_root=tmp_path / "cache",
        config=PreprocessingConfig(window_mode="multi", window_stride_sec=3.0, max_windows=8),
        pretrained_visual=False,
    )
    assert cache_report["cached_new"] == 12
    assert cache_report["window_stats"]["max_windows"] == 2
    assert cache_report["window_stats"]["min_windows"] == 1
    cache_dir = Path(cache_report["cache_dir"])

    # Verify video-level dataset returns per-window features (W, 1280) and (W, 1, 128, 188)
    ds = CachedMultimodalDataset(split_dir / "train.csv", cache_dir)
    item = ds[0]
    assert item["visual_features"].ndim == 2 and item["visual_features"].shape[1] == 1280
    assert item["spectrogram"].ndim == 4 and item["spectrogram"].shape[1:] == (1, 128, PreprocessingConfig().spec_frames)
    assert item["visual_features"].shape[0] == item["num_windows"]

    # Train all 3 modalities for 2 epochs
    evals = []
    for modality in ("visual", "audio", "multimodal"):
        ckpt_dir = tmp_path / "ckpts" / modality
        train_res = train_model(
            train_csv=split_dir / "train.csv",
            val_csv=split_dir / "val.csv",
            output_dir=ckpt_dir,
            cache_dir=cache_dir,
            modality=modality,
            window_agg="mean",
            epochs=2,
            batch_size=2,
            lr=1e-3,
            patience=5,
            seed=42,
            pretrained_visual=False,
        )
        ckpt_path = Path(train_res["checkpoint_path"])
        assert ckpt_path.is_file()
        assert (ckpt_dir / "config.json").is_file()
        assert (ckpt_dir / "label_mapping.json").is_file()
        assert (ckpt_dir / "history.json").is_file()

        ev = evaluate_checkpoint(
            checkpoint_path=ckpt_path,
            test_csv=split_dir / "test.csv",
            train_csv=split_dir / "train.csv",
            output_dir=tmp_path / "results",
            cache_dir=cache_dir,
            batch_size=2,
            model_name=modality,
        )
        evals.append(ev)
        assert "majority_baseline" in ev
        assert "leakage_uncertainty" in ev
        assert "small_sample_limitation" in ev
        assert "macro_f1" in ev["binary"]
        assert (tmp_path / "results" / f"{modality}_metrics.json").is_file()
        assert (tmp_path / "results" / f"{modality}_cm_binary.png").is_file()
        assert (tmp_path / "results" / f"{modality}_cm_category.png").is_file()

    comp_df = compare_models(evals, tmp_path / "results")
    # 1 majority_baseline row + 3 model rows
    assert len(comp_df) == 4
    assert "majority_baseline" in str(comp_df.iloc[0]["model_name"])
    assert (tmp_path / "results" / "model_comparison.csv").is_file()
    assert (tmp_path / "results" / "model_comparison.png").is_file()

    # Predict with trained multimodal checkpoint on a clip with missing audio
    test_clip = _make_synthetic_video(tmp_path / "infer_silent.mp4", with_audio=False, duration_sec=1.5)
    predictor = DeepfakePredictor(
        checkpoint_path=tmp_path / "ckpts" / "multimodal" / "best_model.pt",
        pretrained_visual=False,
    )
    pred = predictor.predict(test_clip)
    assert pred.binary_label in (0, 1)
    assert pred.category_label in (0, 1, 2, 3)
    assert abs(sum(pred.binary_probabilities.values()) - 1.0) < 1e-4
    assert abs(sum(pred.category_probabilities.values()) - 1.0) < 1e-4
    assert pred.sample.has_audio is False
    assert any("audio" in w.lower() for w in pred.warnings)


def test_predict_rejects_missing_and_invalid_checkpoints(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        DeepfakePredictor(tmp_path / "does_not_exist.pt", pretrained_visual=False)

    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"foo": "bar"}, bad_ckpt)
    with pytest.raises(ValueError):
        DeepfakePredictor(bad_ckpt, pretrained_visual=False)


def test_multi_window_coverage_and_masked_aggregation(tmp_path: Path) -> None:
    # Short clip -> single window covering entire duration
    assert compute_temporal_windows(2.0, window_sec=3.0, stride_sec=3.0, window_mode="multi") == [(0.0, 2.0)]

    # 4.10s clip -> 2 windows starting at 0.0 and ending at 4.10
    w_short = compute_temporal_windows(4.10, window_sec=3.0, stride_sec=3.0, window_mode="multi")
    assert len(w_short) == 2
    assert w_short[0][0] == 0.0 and abs(w_short[-1][1] - 4.10) < 1e-3

    # 18.94s clip (max LAV-DF duration) -> 7 windows covering [0, 18.94] completely
    w_long = compute_temporal_windows(18.94, window_sec=3.0, stride_sec=3.0, window_mode="multi", max_windows=8)
    assert len(w_long) == 7
    assert w_long[0][0] == 0.0 and abs(w_long[-1][1] - 18.94) < 1e-3
    for (s1, e1), (s2, e2) in zip(w_long, w_long[1:]):
        assert s2 <= e1 + 1e-3, f"Gap between windows {(s1, e1)} and {(s2, e2)}"

    # Masked aggregation matches unpadded output for both mean and max
    torch.manual_seed(0)
    real_feats = torch.randn(1, 2, 1280)
    padded_feats = torch.cat([real_feats, torch.full((1, 2, 1280), 999.0)], dim=1)
    mask = torch.tensor([[True, True, False, False]])
    assert torch.allclose(
        aggregate_window_features(real_feats, None, mode="mean"),
        aggregate_window_features(padded_feats, mask, mode="mean"),
    )
    assert torch.allclose(
        aggregate_window_features(real_feats, None, mode="max"),
        aggregate_window_features(padded_feats, mask, mode="max"),
    )

    # AudioBranch.encode_windows skips padding windows (eval mode invariance)
    model = MultimodalDetector(pretrained_visual=False, include_visual_backbone=False).eval()
    real_spec = torch.randn(1, 2, 1, 128, 188)
    padded_spec = torch.cat([real_spec, torch.full((1, 2, 1, 128, 188), 50.0)], dim=1)
    with torch.no_grad():
        b_real, c_real = model(real_feats, real_spec)
        b_pad, c_pad = model(padded_feats, padded_spec, window_mask=mask)
    assert torch.allclose(b_real, b_pad, atol=1e-5)
    assert torch.allclose(c_real, c_pad, atol=1e-5)

    # Verify majority-class baseline uses train split majority class
    mb = compute_majority_baseline(
        y_bin_test=[0, 0, 1, 1, 1],
        y_cat_test=[0, 0, 1, 2, 3],
        y_bin_train=[0, 0, 0, 1],
        y_cat_train=[0, 0, 0, 1],
    )
    assert mb["majority_source"] == "train_split"
    assert mb["majority_binary_class"] == 0
    assert abs(mb["binary"]["accuracy"] - 0.4) < 1e-6

    # Portable manifest path resolution (simulates Windows path moved to Linux/Colab)
    ds_dir = tmp_path / "portable_ds" / "video" / "real" / "lavdf"
    fake_clip = _make_synthetic_video(ds_dir / "moved.mp4", with_audio=False, duration_sec=1.2)
    rows = [
        {
            "sample_id": "p1",
            "filepath": r"C:\NonExistent\Windows\Path\moved.mp4",
            "relative_path": "video/real/lavdf/moved.mp4",
            "dataset_source": "deepsafe_lavdf",
            "subset_folder": "video/real/lavdf",
            "binary_label": 0,
            "category_label": 0,
            "category_name": "RVRA",
            "group_id": "",
            "has_video_stream": True,
            "has_audio_stream": False,
            "duration_sec": 1.2,
            "fps": 12.0,
            "width": 256,
            "height": 256,
            "frame_count": 14,
            "file_size_bytes": 100,
            "sha256": "abc",
            "status": "ok",
            "exclusion_reason": "",
        }
    ]
    m_csv = tmp_path / "portable_ds" / "manifest.csv"
    write_manifest_csv(rows, m_csv)
    loaded = load_manifest(m_csv)
    assert Path(loaded.iloc[0]["filepath"]).resolve() == fake_clip.resolve()
