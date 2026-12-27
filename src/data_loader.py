"""Dataset manifest loading, portable path resolution, deterministic splitting, and multi-window Datasets.

Preserves original FakeAVCeleb helper utilities (`CATEGORIES`, `list_videos`, `extract_frames`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from torch.utils.data import Dataset, WeightedRandomSampler

from src.config import (
    CATEGORIES,
    CATEGORY_ID_TO_NAME,
    DATA_DIR,
    FRAMES_PER_CLIP,
    IMG_SIZE,
    PreprocessingConfig,
)

__all__ = [
    "CATEGORIES",
    "IMG_SIZE",
    "FRAMES_PER_CLIP",
    "list_videos",
    "extract_frames",
    "load_manifest",
    "create_splits",
    "CachedMultimodalDataset",
    "RawMultimodalDataset",
    "collate_multimodal_batch",
    "make_weighted_sampler",
    "compute_class_weights",
]


def list_videos(root: str) -> List[Tuple[str, int, int]]:
    """Walk the FakeAVCeleb dataset folder, return (path, binary_label, category_label)."""
    samples = []
    for cat_name, (binary, category) in CATEGORIES.items():
        cat_dir = os.path.join(root, cat_name)
        if not os.path.isdir(cat_dir):
            continue
        for speaker in sorted(os.listdir(cat_dir)):
            speaker_dir = os.path.join(cat_dir, speaker)
            if not os.path.isdir(speaker_dir):
                continue
            for fname in sorted(os.listdir(speaker_dir)):
                if fname.lower().endswith((".mp4", ".avi")):
                    samples.append((os.path.join(speaker_dir, fname), binary, category))
    return samples


def extract_frames(video_path: str, num_frames: int = FRAMES_PER_CLIP) -> List[np.ndarray]:
    """Grab evenly spaced resized frames from a clip (legacy helper kept for compatibility)."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    idxs = [int(i * total / num_frames) for i in range(num_frames)]
    frames = []
    pos = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if pos in idxs:
            frames.append(cv2.resize(frame, (IMG_SIZE, IMG_SIZE)))
        pos += 1
    cap.release()
    return frames


def _resolve_manifest_filepath(
    filepath: str,
    relative_path: str,
    manifest_csv: Path,
    data_root: Optional[Path] = None,
) -> str:
    """Resolve video filepaths portably across Windows/Linux/Colab when moving manifests."""
    fp = str(filepath).strip()
    if fp and Path(fp).is_file():
        return fp

    rel = str(relative_path).replace("\\", "/").strip()
    if not rel:
        return fp

    candidates: List[Path] = []
    if data_root is not None:
        candidates.append(data_root / rel)
    manifest_dir = manifest_csv.resolve().parent
    candidates.extend(
        [
            manifest_dir / rel,
            manifest_dir / "deepsafe_lavdf" / rel,
            manifest_dir.parent / rel,
            manifest_dir.parent / "deepsafe_lavdf" / rel,
            DATA_DIR / "deepsafe_lavdf" / rel,
            DATA_DIR / rel,
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return str(cand.resolve())
    return fp


def load_manifest(
    manifest_csv: str | Path,
    only_ok: bool = True,
    data_root: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Load standardized CSV manifest, validate labels, and resolve paths portably."""
    manifest_path = Path(manifest_csv)
    df = pd.read_csv(manifest_path)
    required = {"sample_id", "filepath", "binary_label", "category_label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest {manifest_path} is missing required columns: {sorted(missing)}")
    if only_ok and "status" in df.columns:
        df = df[df["status"] == "ok"].copy()
    df["binary_label"] = df["binary_label"].astype(int)
    df["category_label"] = df["category_label"].astype(int)
    if "group_id" not in df.columns:
        df["group_id"] = ""
    df["group_id"] = df["group_id"].fillna("").astype(str)
    if "relative_path" not in df.columns:
        df["relative_path"] = ""
    df["relative_path"] = df["relative_path"].fillna("").astype(str)
    if "category_name" not in df.columns:
        df["category_name"] = df["category_label"].map(CATEGORY_ID_TO_NAME)

    root_path = Path(data_root) if data_root is not None else None
    df["filepath"] = [
        _resolve_manifest_filepath(fp, rel, manifest_path, data_root=root_path)
        for fp, rel in zip(df["filepath"].astype(str), df["relative_path"])
    ]
    df = df.reset_index(drop=True)
    return df


def _stratified_split_indices(
    labels: np.ndarray,
    test_size: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified split with safe fallback for tiny classes that have <2 members."""
    counts = Counter(labels.tolist())
    can_stratify = all(c >= 2 for c in counts.values()) and len(labels) * test_size >= len(counts)
    if can_stratify:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        return next(sss.split(np.zeros(len(labels)), labels))

    rng = np.random.default_rng(seed)
    train_idx: List[int] = []
    holdout_idx: List[int] = []
    for cls in sorted(counts.keys()):
        cls_indices = np.where(labels == cls)[0]
        rng.shuffle(cls_indices)
        if len(cls_indices) == 1:
            train_idx.extend(cls_indices.tolist())
        else:
            n_hold = max(1, int(round(len(cls_indices) * test_size)))
            n_hold = min(n_hold, len(cls_indices) - 1)
            holdout_idx.extend(cls_indices[:n_hold].tolist())
            train_idx.extend(cls_indices[n_hold:].tolist())
    return np.array(sorted(train_idx)), np.array(sorted(holdout_idx))


def _grouped_stratified_split(
    df: pd.DataFrame,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split using StratifiedGroupKFold when group_id metadata is present for all rows."""
    labels = df["category_label"].to_numpy()
    groups = df["group_id"].to_numpy()
    unique_groups = len(set(groups.tolist()))
    n_splits_test = max(3, min(unique_groups, int(round(1.0 / max(test_ratio, 0.05)))))
    sgkf_test = StratifiedGroupKFold(n_splits=n_splits_test, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(sgkf_test.split(df, labels, groups))

    trainval_df = df.iloc[trainval_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    rel_val = val_ratio / max(1.0 - test_ratio, 1e-6)
    tv_groups = trainval_df["group_id"].to_numpy()
    tv_unique = len(set(tv_groups.tolist()))
    n_splits_val = max(2, min(tv_unique, int(round(1.0 / max(rel_val, 0.05)))))
    sgkf_val = StratifiedGroupKFold(n_splits=n_splits_val, shuffle=True, random_state=seed + 1)
    tr_sub, va_sub = next(
        sgkf_val.split(trainval_df, trainval_df["category_label"].to_numpy(), tv_groups)
    )
    train_df = trainval_df.iloc[tr_sub].reset_index(drop=True)
    val_df = trainval_df.iloc[va_sub].reset_index(drop=True)
    return train_df, val_df, test_df


def create_splits(
    manifest_csv: str | Path,
    output_dir: str | Path,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Dict[str, object]:
    """Deterministically split manifest into train/val/test BEFORE preprocessing."""
    df = load_manifest(manifest_csv, only_ok=True)
    if len(df) < 3:
        raise ValueError(f"Need at least 3 valid samples to split, found {len(df)}.")

    if "sha256" in df.columns:
        non_empty_sha = df["sha256"].fillna("").astype(str)
        dup_mask = (non_empty_sha != "") & non_empty_sha.duplicated(keep="first")
        duplicates_dropped = int(dup_mask.sum())
        if duplicates_dropped > 0:
            df = df[~dup_mask].reset_index(drop=True)
    else:
        duplicates_dropped = 0

    all_grouped = bool((df["group_id"].str.strip() != "").all())
    unique_groups = int(df["group_id"].nunique()) if all_grouped else 0

    if all_grouped and unique_groups >= 5:
        split_method = "stratified_group_kfold"
        train_df, val_df, test_df = _grouped_stratified_split(df, val_ratio, test_ratio, seed)
        leakage_note = "Grouped by group_id; zero group overlap across train/val/test."
    else:
        split_method = "stratified_shuffle_split"
        labels = df["category_label"].to_numpy()
        trainval_idx, test_idx = _stratified_split_indices(labels, test_size=test_ratio, seed=seed)
        trainval_df = df.iloc[trainval_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)

        rel_val = val_ratio / max(1.0 - test_ratio, 1e-6)
        tr_sub, va_sub = _stratified_split_indices(
            trainval_df["category_label"].to_numpy(), test_size=rel_val, seed=seed + 1
        )
        train_df = trainval_df.iloc[tr_sub].reset_index(drop=True)
        val_df = trainval_df.iloc[va_sub].reset_index(drop=True)
        leakage_note = (
            "Identity/source group metadata is unavailable (or insufficient distinct groups). "
            "Deterministic stratified splitting was used; speaker/source overlap between splits "
            "cannot be ruled out and should be disclosed as a limitation."
        )

    # Assert strict disjointness on sample_id and filepath
    assert not (set(train_df["sample_id"]) & set(val_df["sample_id"])), "Train/val sample_id overlap!"
    assert not (set(train_df["sample_id"]) & set(test_df["sample_id"])), "Train/test sample_id overlap!"
    assert not (set(val_df["sample_id"]) & set(test_df["sample_id"])), "Val/test sample_id overlap!"
    assert not (set(train_df["filepath"]) & set(val_df["filepath"])), "Train/val filepath overlap!"
    assert not (set(train_df["filepath"]) & set(test_df["filepath"])), "Train/test filepath overlap!"
    assert not (set(val_df["filepath"]) & set(test_df["filepath"])), "Val/test filepath overlap!"

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_df = train_df.copy(); train_df["split"] = "train"
    val_df = val_df.copy(); val_df["split"] = "val"
    test_df = test_df.copy(); test_df["split"] = "test"

    combined_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    train_csv = out_path / "train.csv"
    val_csv = out_path / "val.csv"
    test_csv = out_path / "test.csv"
    all_csv = out_path / "splits.csv"
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    combined_df.to_csv(all_csv, index=False)

    def _counts(part: pd.DataFrame) -> Dict[str, object]:
        cat_c = Counter(part["category_name"].tolist())
        bin_c = Counter(part["binary_label"].tolist())
        return {
            "total": len(part),
            "binary": {"0_real": bin_c.get(0, 0), "1_fake": bin_c.get(1, 0)},
            "category": {name: cat_c.get(name, 0) for name in ("RVRA", "FVRA", "RVFA", "FVFA")},
        }

    summary = {
        "seed": seed,
        "split_method": split_method,
        "requested_ratios": {
            "train": round(1.0 - val_ratio - test_ratio, 4),
            "val": val_ratio,
            "test": test_ratio,
        },
        "duplicates_dropped_by_sha256": duplicates_dropped,
        "leakage_note": leakage_note,
        "counts": {
            "train": _counts(train_df),
            "val": _counts(val_df),
            "test": _counts(test_df),
        },
        "files": {
            "train_csv": str(train_csv.resolve()),
            "val_csv": str(val_csv.resolve()),
            "test_csv": str(test_csv.resolve()),
            "splits_csv": str(all_csv.resolve()),
        },
    }
    (out_path / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


class CachedMultimodalDataset(Dataset):
    """Video-level PyTorch Dataset reading cached multi-window (W, 1280) & (W, 1, 128, T) tensors."""

    def __init__(self, split_csv: str | Path, cache_dir: str | Path) -> None:
        self.df = load_manifest(split_csv, only_ok=True)
        self.cache_dir = Path(cache_dir)
        self.records: List[Dict[str, object]] = []
        missing = 0
        for row in self.df.to_dict(orient="records"):
            npz_path = self.cache_dir / f"{row['sample_id']}.npz"
            if not npz_path.is_file():
                missing += 1
                continue
            row["_npz_path"] = str(npz_path)
            self.records.append(row)
        if missing > 0:
            print(f"[WARN] {missing} sample(s) from {split_csv} missing in cache {cache_dir}; skipped.")
        if not self.records:
            raise RuntimeError(f"No cached samples found for {split_csv} inside {cache_dir}.")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.records[idx]
        with np.load(str(row["_npz_path"]), allow_pickle=False) as data:
            vis_np = data["visual_features"].astype(np.float32)
            # Support both multi-window v2 (W, 1280) and legacy single-window v1 (1280,)
            if vis_np.ndim == 1:
                vis_np = vis_np[np.newaxis, :]
            if "spectrograms" in data:
                spec_np = data["spectrograms"].astype(np.float32)
            else:
                spec_np = data["spectrogram"].astype(np.float32)
            if spec_np.ndim == 3:
                spec_np = spec_np[np.newaxis, :, :, :]
            has_audio = bool(data["has_audio"])
            faces_detected = int(data["faces_detected"])
        return {
            "sample_id": str(row["sample_id"]),
            "visual_features": torch.from_numpy(vis_np),   # (W, 1280)
            "spectrogram": torch.from_numpy(spec_np),      # (W, 1, 128, T)
            "num_windows": int(vis_np.shape[0]),
            "binary_label": torch.tensor(int(row["binary_label"]), dtype=torch.long),
            "category_label": torch.tensor(int(row["category_label"]), dtype=torch.long),
            "has_audio": torch.tensor(has_audio, dtype=torch.bool),
            "faces_detected": torch.tensor(faces_detected, dtype=torch.long),
        }


class RawMultimodalDataset(Dataset):
    """On-the-fly synchronized multi-window video-level Dataset."""

    def __init__(
        self,
        split_csv: str | Path,
        config: Optional[PreprocessingConfig] = None,
        ffmpeg_bin: Optional[str] = None,
        data_root: Optional[str | Path] = None,
    ) -> None:
        self.df = load_manifest(split_csv, only_ok=True, data_root=data_root)
        self.config = config or PreprocessingConfig()
        self.ffmpeg_bin = ffmpeg_bin

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        from src.preprocessing import preprocess_video_windows

        row = self.df.iloc[idx]
        video = preprocess_video_windows(row["filepath"], config=self.config, ffmpeg_bin=self.ffmpeg_bin)
        return {
            "sample_id": str(row["sample_id"]),
            "frames": video.frame_tensors,           # (W, T, 3, H, W)
            "spectrogram": video.spectrograms,       # (W, 1, 128, T)
            "num_windows": video.num_windows,
            "binary_label": torch.tensor(int(row["binary_label"]), dtype=torch.long),
            "category_label": torch.tensor(int(row["category_label"]), dtype=torch.long),
            "has_audio": torch.tensor(video.has_audio, dtype=torch.bool),
            "faces_detected": torch.tensor(video.faces_detected_count, dtype=torch.long),
        }


def collate_multimodal_batch(batch: List[Dict[str, object]]) -> Dict[str, object]:
    """Pad variable-length window lists in a batch and return a boolean `window_mask`."""
    b = len(batch)
    max_w = max(int(item["num_windows"]) for item in batch)  # type: ignore[arg-type]
    window_mask = torch.zeros((b, max_w), dtype=torch.bool)
    num_windows = torch.zeros((b,), dtype=torch.long)

    out: Dict[str, object] = {
        "sample_id": [item["sample_id"] for item in batch],
        "binary_label": torch.stack([item["binary_label"] for item in batch], dim=0),      # type: ignore[arg-type]
        "category_label": torch.stack([item["category_label"] for item in batch], dim=0),  # type: ignore[arg-type]
        "has_audio": torch.stack([item["has_audio"] for item in batch], dim=0),            # type: ignore[arg-type]
        "faces_detected": torch.stack([item["faces_detected"] for item in batch], dim=0),  # type: ignore[arg-type]
        "window_mask": window_mask,
        "num_windows": num_windows,
    }

    if "visual_features" in batch[0]:
        feat_dim = int(batch[0]["visual_features"].shape[-1])  # type: ignore[attr-defined]
        vis_pad = torch.zeros((b, max_w, feat_dim), dtype=torch.float32)
        for i, item in enumerate(batch):
            w = int(item["num_windows"])  # type: ignore[arg-type]
            vis_pad[i, :w] = item["visual_features"]  # type: ignore[assignment]
            window_mask[i, :w] = True
            num_windows[i] = w
        out["visual_features"] = vis_pad
    elif "frames" in batch[0]:
        t, c, h, width = batch[0]["frames"].shape[1:]  # type: ignore[attr-defined]
        frames_pad = torch.zeros((b, max_w, t, c, h, width), dtype=torch.float32)
        for i, item in enumerate(batch):
            w = int(item["num_windows"])  # type: ignore[arg-type]
            frames_pad[i, :w] = item["frames"]  # type: ignore[assignment]
            window_mask[i, :w] = True
            num_windows[i] = w
        out["frames"] = frames_pad

    spec_shape = batch[0]["spectrogram"].shape[1:]  # type: ignore[attr-defined]
    spec_pad = torch.zeros((b, max_w, *spec_shape), dtype=torch.float32)
    for i, item in enumerate(batch):
        w = int(item["num_windows"])  # type: ignore[arg-type]
        spec_pad[i, :w] = item["spectrogram"]  # type: ignore[assignment]
    out["spectrogram"] = spec_pad

    return out


def compute_class_weights(labels: Sequence[int], num_classes: int) -> torch.Tensor:
    """Inverse-frequency class weights normalized so mean weight of present classes is 1.0."""
    counts = np.zeros(num_classes, dtype=np.float64)
    for y in labels:
        counts[int(y)] += 1.0
    total = counts.sum()
    weights = np.zeros(num_classes, dtype=np.float32)
    present = counts > 0
    if present.any():
        raw = np.zeros(num_classes, dtype=np.float64)
        raw[present] = total / (counts[present] * present.sum())
        raw[present] = raw[present] / raw[present].mean()
        weights = raw.astype(np.float32)
    else:
        weights[:] = 1.0
    return torch.from_numpy(weights)


def make_weighted_sampler(category_labels: Sequence[int]) -> WeightedRandomSampler:
    """Balanced WeightedRandomSampler over 4-class category labels."""
    counts = Counter(int(y) for y in category_labels)
    sample_weights = [1.0 / counts[int(y)] for y in category_labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic train/val/test splits from manifest CSV.")
    parser.add_argument("--manifest", type=Path, default=DATA_DIR / "manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "splits")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = create_splits(
        manifest_csv=args.manifest,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
