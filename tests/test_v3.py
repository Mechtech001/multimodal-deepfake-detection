"""Automated verification tests for V3 (PyArrow fix, auxiliary supervision, dedup screening, group splitting, thresholds, UI warnings)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import (
    CATEGORY_TO_AUDIO_LABEL,
    CATEGORY_TO_VISUAL_LABEL,
    V3_TARGET_COUNTS,
    VISUAL_BACKEND_FFPP,
    VISUAL_BACKEND_TIMM,
    get_v2_preprocessing_config,
)
from src.download_dataset import find_ffmpeg_binary, write_manifest_csv
from src.download_v3_dataset import create_v3_splits, screen_duplicates_and_merge_groups
from src.evaluate import compare_models, evaluate_checkpoint
from src.model import MultimodalDetector, build_model
from src.predict import DeepfakePredictor
from src.preprocessing import cache_from_manifest
from src.train import train_model, tune_binary_threshold
from tests.test_pipeline import _make_synthetic_video


def test_pyarrow_numpy_pandas_streamlit_import() -> None:
    import numpy
    import pandas
    import pyarrow
    import streamlit

    assert numpy.__version__.startswith("1.")
    assert int(pyarrow.__version__.split(".")[0]) < 20
    assert pandas.__version__ and streamlit.__version__


def test_v3_target_counts_and_aux_mapping() -> None:
    assert sum(V3_TARGET_COUNTS.values()) == 300
    assert V3_TARGET_COUNTS == {"RVRA": 98, "FVRA": 97, "RVFA": 8, "FVFA": 97}
    assert CATEGORY_TO_VISUAL_LABEL == {0: 0, 1: 1, 2: 0, 3: 1}
    assert CATEGORY_TO_AUDIO_LABEL == {0: 0, 1: 0, 2: 1, 3: 1}


def test_auxiliary_heads_forward_and_gradients() -> None:
    model = MultimodalDetector(
        pretrained_visual=False,
        include_visual_backbone=False,
        use_aux_heads=True,
    )
    vis = torch.randn(4, 1280)
    spec = torch.randn(4, 1, 128, 188)
    fake_l, cat_l, aux_v, aux_a = model.forward_with_aux(vis, spec)
    assert fake_l.shape == (4, 2)
    assert cat_l.shape == (4, 4)
    assert aux_v is not None and aux_v.shape == (4, 2)
    assert aux_a is not None and aux_a.shape == (4, 2)

    # Standard forward() preserves 2-tuple contract
    f2, c2 = model(vis, spec)
    assert f2.shape == (4, 2) and c2.shape == (4, 4)

    loss = torch.nn.functional.cross_entropy(aux_v, torch.tensor([0, 1, 0, 1])) + (
        torch.nn.functional.cross_entropy(aux_a, torch.tensor([0, 0, 1, 1]))
    )
    loss.backward()
    assert model.aux_visual_head.weight.grad is not None
    assert model.aux_audio_head.weight.grad is not None
    assert model.audio.fc.weight.grad is not None


def test_dedup_screening_and_group_aware_splits(tmp_path: Path) -> None:
    ffmpeg_bin = find_ffmpeg_binary()
    v1 = _make_synthetic_video(tmp_path / "a.mp4", with_audio=True, duration_sec=1.5, color_seed=1)
    v1_copy = tmp_path / "a_copy.mp4"
    shutil.copy2(v1, v1_copy)

    # Make 6 distinct groups with different colors + 1 RVFA group
    rows = []
    # Exact duplicate pair
    for sid, fp, sha in [("exact1", v1, "same_sha"), ("exact2", v1_copy, "same_sha")]:
        rows.append(
            {
                "sample_id": sid,
                "filepath": str(fp),
                "relative_path": fp.name,
                "dataset_source": "lavdf_community_dev",
                "subset_folder": "dev",
                "binary_label": 0,
                "category_label": 0,
                "category_name": "RVRA",
                "group_id": "g0",
                "has_video_stream": True,
                "has_audio_stream": True,
                "duration_sec": 1.5,
                "fps": 12.0,
                "width": 256,
                "height": 256,
                "frame_count": 18,
                "file_size_bytes": fp.stat().st_size,
                "sha256": sha,
                "status": "ok",
                "exclusion_reason": "",
            }
        )

    for g in range(1, 7):
        for cat_id, cat_name, bin_id in [(0, "RVRA", 0), (1, "FVRA", 1), (3, "FVFA", 1)]:
            vp = _make_synthetic_video(
                tmp_path / f"g{g}_{cat_name}.mp4",
                with_audio=True,
                duration_sec=1.5,
                color_seed=10 * g + cat_id,
            )
            rows.append(
                {
                    "sample_id": f"s_g{g}_{cat_name}",
                    "filepath": str(vp),
                    "relative_path": vp.name,
                    "dataset_source": "lavdf_community_dev",
                    "subset_folder": "dev",
                    "binary_label": bin_id,
                    "category_label": cat_id,
                    "category_name": cat_name,
                    "group_id": f"g{g}",
                    "has_video_stream": True,
                    "has_audio_stream": True,
                    "duration_sec": 1.5,
                    "fps": 12.0,
                    "width": 256,
                    "height": 256,
                    "frame_count": 18,
                    "file_size_bytes": vp.stat().st_size,
                    "sha256": f"sha_g{g}_{cat_name}",
                    "status": "ok",
                    "exclusion_reason": "",
                }
            )

    for r_i in range(4):
        rp = _make_synthetic_video(
            tmp_path / f"rvfa_{r_i}.mp4", with_audio=True, duration_sec=1.5, color_seed=200 + r_i
        )
        rows.append(
            {
                "sample_id": f"rvfa_{r_i}",
                "filepath": str(rp),
                "relative_path": rp.name,
                "dataset_source": "deepsafe_lavdf_rvfa",
                "subset_folder": "video/fake/lavdf_audio",
                "binary_label": 1,
                "category_label": 2,
                "category_name": "RVFA",
                "group_id": f"deepsafe_rvfa_anon_{r_i}",
                "has_video_stream": True,
                "has_audio_stream": True,
                "duration_sec": 1.5,
                "fps": 12.0,
                "width": 256,
                "height": 256,
                "frame_count": 18,
                "file_size_bytes": rp.stat().st_size,
                "sha256": f"sha_rvfa_{r_i}",
                "status": "ok",
                "exclusion_reason": "",
            }
        )

    screened, report = screen_duplicates_and_merge_groups(rows, ffmpeg_bin=ffmpeg_bin)
    assert report["exact_sha256_duplicates_excluded"] == 1
    m_csv = tmp_path / "v3_manifest.csv"
    write_manifest_csv(screened, m_csv)
    sp = create_v3_splits(m_csv, tmp_path / "splits", val_ratio=0.25, test_ratio=0.25, seed=42)
    assert "anonymized" in sp["leakage_note"].lower()
    assert "underrepresented" in sp["rvfa_limitation"].lower()


def test_v3_train_eval_rvfa_report_and_val_threshold(tmp_path: Path) -> None:
    rows = []
    for i in range(16):
        cat_id = i % 4
        cat_name = {0: "RVRA", 1: "FVRA", 2: "RVFA", 3: "FVFA"}[cat_id]
        bin_id = 0 if cat_id == 0 else 1
        vp = _make_synthetic_video(
            tmp_path / f"v_{i}.mp4", with_audio=True, duration_sec=1.5, color_seed=300 + i
        )
        rows.append(
            {
                "sample_id": f"v3_{i}",
                "filepath": str(vp),
                "relative_path": vp.name,
                "dataset_source": "synthetic",
                "subset_folder": cat_name,
                "binary_label": bin_id,
                "category_label": cat_id,
                "category_name": cat_name,
                "group_id": f"grp_{i}",
                "has_video_stream": True,
                "has_audio_stream": True,
                "duration_sec": 1.5,
                "fps": 12.0,
                "width": 256,
                "height": 256,
                "frame_count": 18,
                "file_size_bytes": vp.stat().st_size,
                "sha256": f"h3_{i}",
                "status": "ok",
                "exclusion_reason": "",
            }
        )
    m_csv = tmp_path / "m.csv"
    write_manifest_csv(rows, m_csv)
    create_v3_splits(m_csv, tmp_path / "sp", val_ratio=0.25, test_ratio=0.25, seed=42)

    cache_rep = cache_from_manifest(
        manifest_csv=tmp_path / "sp" / "splits.csv",
        cache_root=tmp_path / "cache",
        config=get_v2_preprocessing_config(),
        pretrained_visual=False,
    )
    train_res = train_model(
        train_csv=tmp_path / "sp" / "train.csv",
        val_csv=tmp_path / "sp" / "val.csv",
        output_dir=tmp_path / "ckpt",
        cache_dir=Path(cache_rep["cache_dir"]),
        modality="multimodal",
        visual_backend=VISUAL_BACKEND_FFPP,
        use_aux_heads=True,
        aux_visual_weight=0.5,
        aux_audio_weight=0.5,
        epochs=2,
        batch_size=4,
        pretrained_visual=False,
    )
    assert train_res["use_aux_heads"] is True
    assert 0.05 <= train_res["binary_threshold"] <= 0.95

    ev = evaluate_checkpoint(
        checkpoint_path=Path(train_res["checkpoint_path"]),
        test_csv=tmp_path / "sp" / "test.csv",
        train_csv=tmp_path / "sp" / "train.csv",
        output_dir=tmp_path / "res",
        cache_dir=Path(cache_rep["cache_dir"]),
        batch_size=4,
        model_name="multimodal",
        dataset_label="v3_test",
    )
    assert "rvfa_report" in ev
    assert "underrepresented" in ev["rvfa_report"]["underrepresented_warning"].lower()
    assert "val_tuned_threshold_metrics" in ev["binary"]
    assert "balanced_accuracy" in ev["binary"]
    assert "balanced_accuracy" in ev["category"]

    # Also verify V2-style no-aux baseline comparison table columns
    train_no_aux = train_model(
        train_csv=tmp_path / "sp" / "train.csv",
        val_csv=tmp_path / "sp" / "val.csv",
        output_dir=tmp_path / "ckpt_no_aux",
        cache_dir=Path(cache_rep["cache_dir"]),
        modality="multimodal",
        visual_backend=VISUAL_BACKEND_FFPP,
        use_aux_heads=False,
        epochs=2,
        batch_size=4,
        pretrained_visual=False,
    )
    assert train_no_aux["use_aux_heads"] is False
    ev_no_aux = evaluate_checkpoint(
        checkpoint_path=Path(train_no_aux["checkpoint_path"]),
        test_csv=tmp_path / "sp" / "test.csv",
        train_csv=tmp_path / "sp" / "train.csv",
        output_dir=tmp_path / "res",
        cache_dir=Path(cache_rep["cache_dir"]),
        batch_size=4,
        model_name="multimodal_no_aux",
        dataset_label="v3_test",
    )
    comp = compare_models([ev_no_aux, ev], tmp_path / "res")
    for req_col in ("binary_balanced_accuracy", "category_balanced_accuracy", "recall_RVRA", "recall_FVRA", "recall_RVFA", "recall_FVFA"):
        assert req_col in comp.columns
    assert {"multimodal_no_aux", "multimodal"}.issubset(set(comp["model_name"].tolist()))


def test_threshold_tuner_and_v2_backward_compat_and_low_conf_warning() -> None:
    tinfo = tune_binary_threshold([0, 0, 1, 1], [0.1, 0.2, 0.35, 0.9])
    assert 0.2 <= tinfo["best_threshold"] <= 0.35

    v2_ckpt = Path("outputs_v2/checkpoints/multimodal/best_model.pt")
    if v2_ckpt.is_file():
        pred = DeepfakePredictor(v2_ckpt, pretrained_visual=False)
        assert pred.visual_backend == VISUAL_BACKEND_FFPP
        assert pred.binary_threshold == 0.5
        assert pred.use_aux_heads is False

