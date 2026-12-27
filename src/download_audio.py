"""Selective license-verified audio downloader and manifest builder for CNN pretraining."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import (
    AUDIO_SAMPLE_RATE,
    DEEPSAFE_AUDIO_FAKE_SOURCES,
    DEEPSAFE_AUDIO_OPTIONAL_EXTRA_REAL_SOURCES,
    DEEPSAFE_AUDIO_REAL_SOURCES,
    HF_DATASET_REPO,
    V2_AUDIO_DATA_DIR,
)
from src.download_dataset import compute_sha256, find_ffmpeg_binary

AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".m4a", ".ogg")

AUDIO_MANIFEST_COLUMNS = [
    "sample_id",
    "filepath",
    "relative_path",
    "subset_folder",
    "source_name",
    "license",
    "binary_label",
    "duration_sec",
    "rms_energy",
    "file_size_bytes",
    "sha256",
    "status",
    "exclusion_reason",
]


def probe_audio_quality(
    audio_path: Path,
    ffmpeg_bin: Optional[str],
    sample_rate: int = AUDIO_SAMPLE_RATE,
    min_duration_sec: float = 0.25,
    min_rms: float = 1e-4,
) -> Dict[str, object]:
    """Decode audio via FFmpeg to mono 16 kHz PCM and verify duration and non-silence."""
    if not ffmpeg_bin:
        return {"ok": False, "duration_sec": 0.0, "rms_energy": 0.0, "error": "ffmpeg_missing"}

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
    except Exception as exc:
        return {"ok": False, "duration_sec": 0.0, "rms_energy": 0.0, "error": f"ffmpeg_exc:{exc}"}

    if proc.returncode != 0 or not proc.stdout:
        return {"ok": False, "duration_sec": 0.0, "rms_energy": 0.0, "error": "decode_failed"}

    pcm = np.frombuffer(proc.stdout, dtype=np.int16)
    if pcm.size == 0:
        return {"ok": False, "duration_sec": 0.0, "rms_energy": 0.0, "error": "empty_audio"}

    wav = pcm.astype(np.float32) / 32768.0
    duration = float(wav.shape[0]) / float(sample_rate)
    rms = float(np.sqrt(np.mean(wav * wav)))
    reasons: List[str] = []
    if duration < min_duration_sec:
        reasons.append("too_short")
    if rms < min_rms:
        reasons.append("near_silent")
    return {
        "ok": len(reasons) == 0,
        "duration_sec": round(duration, 4),
        "rms_energy": round(rms, 6),
        "error": ";".join(reasons),
    }


def _source_family(subset_folder: str) -> str:
    """Map subset folder to dataset source family for source-leakage checks."""
    tail = subset_folder.split("/")[-1].lower()
    if tail.startswith("asvspoof"):
        return "asvspoof_2019_la"
    return tail


def _select_remote_audio_files(
    repo_id: str,
    max_real: int,
    max_fake: int,
    seed: int,
    token: Optional[str] = None,
    allow_mixed_sources: bool = False,
) -> Tuple[List[Dict[str, object]], Dict[str, Dict[str, object]], int]:
    """Query Hugging Face metadata, select matched-source audio files, and compute byte size."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    info = api.dataset_info(repo_id=repo_id, files_metadata=True)

    all_sources: Dict[str, Tuple[int, int, str, str]] = {}
    all_sources.update(DEEPSAFE_AUDIO_REAL_SOURCES)
    if allow_mixed_sources:
        all_sources.update(DEEPSAFE_AUDIO_OPTIONAL_EXTRA_REAL_SOURCES)
    all_sources.update(DEEPSAFE_AUDIO_FAKE_SOURCES)

    files_by_folder: Dict[str, List[Tuple[str, int]]] = {k: [] for k in all_sources}
    for sib in info.siblings:
        rpath = sib.rfilename
        if not rpath.lower().endswith(AUDIO_EXTENSIONS):
            continue
        for folder in all_sources:
            prefix = folder.rstrip("/") + "/"
            if rpath.startswith(prefix):
                files_by_folder[folder].append((rpath, int(sib.size or 0)))
                break

    rng = random.Random(seed)
    real_available_total = sum(
        min(len(files_by_folder[f]), cap)
        for f, (lbl, cap, _, _) in all_sources.items()
        if lbl == 0
    )
    fake_available_total = sum(
        min(len(files_by_folder[f]), cap)
        for f, (lbl, cap, _, _) in all_sources.items()
        if lbl == 1
    )
    # Enforce 1:1 balance within available single-source pool by default
    effective_cap = min(max_real, max_fake, real_available_total, fake_available_total)
    if not allow_mixed_sources:
        max_real = effective_cap
        max_fake = effective_cap

    selected: List[Dict[str, object]] = []
    folder_report: Dict[str, Dict[str, object]] = {}
    total_bytes = 0

    real_remaining = max_real
    fake_remaining = max_fake

    for folder in sorted(all_sources.keys()):
        binary_label, cap, source_name, license_name = all_sources[folder]
        available = sorted(files_by_folder[folder], key=lambda x: x[0])
        rng.shuffle(available)

        if binary_label == 0:
            take = min(len(available), cap, max(real_remaining, 0))
            real_remaining -= take
        else:
            take = min(len(available), cap, max(fake_remaining, 0))
            fake_remaining -= take

        chosen = sorted(available[:take], key=lambda x: x[0])
        folder_bytes = sum(sz for _, sz in chosen)
        total_bytes += folder_bytes
        folder_report[folder] = {
            "source_name": source_name,
            "license": license_name,
            "binary_label": binary_label,
            "available_count": len(available),
            "selected_count": take,
            "selected_mb": round(folder_bytes / (1024 * 1024), 2),
        }
        for rpath, sz in chosen:
            selected.append(
                {
                    "rpath": rpath,
                    "size_bytes": sz,
                    "subset_folder": folder,
                    "source_name": source_name,
                    "license": license_name,
                    "binary_label": binary_label,
                }
            )

    return selected, folder_report, total_bytes


def download_deepsafe_audio_subset(
    output_dir: Path = V2_AUDIO_DATA_DIR,
    manifest_csv: Optional[Path] = None,
    summary_json: Optional[Path] = None,
    repo_id: str = HF_DATASET_REPO,
    max_real: int = 167,
    max_fake: int = 167,
    max_total_gb: float = 1.5,
    seed: int = 42,
    ffmpeg_bin: Optional[str] = None,
    lavdf_manifest_csv: Optional[Path] = None,
    token: Optional[str] = None,
    allow_mixed_sources: bool = False,
    dry_run: bool = False,
) -> Dict[str, object]:
    """Selectively download balanced single-source ASVspoof 2019 LA audio recordings."""
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    manifest_out = manifest_csv or (output_dir / "audio_manifest.csv")
    summary_out = summary_json or (output_dir / "audio_manifest_summary.json")

    selected, folder_report, total_bytes = _select_remote_audio_files(
        repo_id=repo_id,
        max_real=max_real,
        max_fake=max_fake,
        seed=seed,
        token=token,
        allow_mixed_sources=allow_mixed_sources,
    )
    total_gb = total_bytes / (1024 ** 3)
    real_sel = sum(1 for x in selected if x["binary_label"] == 0)
    fake_sel = sum(1 for x in selected if x["binary_label"] == 1)
    real_families = dict(Counter(_source_family(str(x["subset_folder"])) for x in selected if x["binary_label"] == 0))
    fake_families = dict(Counter(_source_family(str(x["subset_folder"])) for x in selected if x["binary_label"] == 1))
    source_leakage_risk = set(real_families.keys()) != set(fake_families.keys())
    source_leakage_note = (
        f"WARNING: Dataset-source mismatch detected! real_sources={real_families}, fake_sources={fake_families}. "
        "The CNN may exploit recording-channel differences instead of spoofing artifacts."
        if source_leakage_risk
        else f"Source-matched single-family selection: real={real_families}, fake={fake_families} (zero cross-dataset shortcut)."
    )

    print(
        f"Selected {len(selected)} audio files (real={real_sel}, fake={fake_sel}) | "
        f"Estimated download: {total_bytes / (1024 * 1024):.2f} MB ({total_gb:.4f} GB) | "
        f"Limit: {max_total_gb:.2f} GB"
    )
    print(source_leakage_note)
    if total_gb > max_total_gb:
        raise RuntimeError(
            f"Refusing to download: estimated size {total_gb:.3f} GB exceeds limit {max_total_gb:.3f} GB."
        )

    if dry_run:
        return {
            "repo_id": repo_id,
            "dry_run": True,
            "selected_real": real_sel,
            "selected_fake": fake_sel,
            "real_source_families": real_families,
            "fake_source_families": fake_families,
            "source_leakage_risk": source_leakage_risk,
            "source_leakage_note": source_leakage_note,
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "total_gb": round(total_gb, 4),
            "folders": folder_report,
        }

    ffmpeg_path = find_ffmpeg_binary(ffmpeg_bin)
    if not ffmpeg_path:
        raise RuntimeError("FFmpeg not found; required to verify audio quality.")

    lavdf_hashes = set()
    if lavdf_manifest_csv and lavdf_manifest_csv.is_file():
        ldf = pd.read_csv(lavdf_manifest_csv)
        if "sha256" in ldf.columns:
            lavdf_hashes = set(ldf["sha256"].dropna().astype(str).tolist())

    output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    seen_sha = set()

    for idx, item in enumerate(selected, start=1):
        rpath = str(item["rpath"])
        local_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=rpath,
                repo_type="dataset",
                local_dir=str(output_dir),
                token=token,
            )
        )
        file_size = local_path.stat().st_size if local_path.exists() else 0
        sha = compute_sha256(local_path) if file_size > 0 else ""
        quality = probe_audio_quality(local_path, ffmpeg_bin=ffmpeg_path)
        reasons: List[str] = []
        if not quality["ok"]:
            reasons.append(str(quality["error"]))
        if sha and sha in seen_sha:
            reasons.append("duplicate_sha256")
        if sha and sha in lavdf_hashes:
            reasons.append("overlaps_lavdf_eval")
        if sha:
            seen_sha.add(sha)

        sample_id = hashlib.sha1(f"deepsafe_audio:{rpath}".encode("utf-8")).hexdigest()[:16]
        rows.append(
            {
                "sample_id": sample_id,
                "filepath": str(local_path.resolve()),
                "relative_path": rpath,
                "subset_folder": item["subset_folder"],
                "source_name": item["source_name"],
                "license": item["license"],
                "binary_label": int(item["binary_label"]),
                "duration_sec": quality["duration_sec"],
                "rms_energy": quality["rms_energy"],
                "file_size_bytes": file_size,
                "sha256": sha,
                "status": "excluded" if reasons else "ok",
                "exclusion_reason": ";".join(reasons),
            }
        )
        if idx % 100 == 0 or idx == len(selected):
            print(f"  Downloaded & verified {idx}/{len(selected)} audio files...")

    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with manifest_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=AUDIO_MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    included = [r for r in rows if r["status"] == "ok"]
    excluded = [r for r in rows if r["status"] != "ok"]
    inc_real_families = dict(Counter(_source_family(str(r["subset_folder"])) for r in included if r["binary_label"] == 0))
    inc_fake_families = dict(Counter(_source_family(str(r["subset_folder"])) for r in included if r["binary_label"] == 1))
    summary = {
        "repo_id": repo_id,
        "seed": seed,
        "allow_mixed_sources": allow_mixed_sources,
        "total_downloaded": len(rows),
        "total_included": len(included),
        "total_excluded": len(excluded),
        "included_binary_counts": {
            "0_real": sum(1 for r in included if r["binary_label"] == 0),
            "1_fake": sum(1 for r in included if r["binary_label"] == 1),
        },
        "real_source_families": inc_real_families,
        "fake_source_families": inc_fake_families,
        "source_leakage_risk": set(inc_real_families.keys()) != set(inc_fake_families.keys()),
        "source_leakage_note": source_leakage_note,
        "exclusion_reasons": dict(Counter(str(r["exclusion_reason"]) for r in excluded)),
        "licenses_used": sorted({str(r["license"]) for r in included}),
        "total_download_mb": round(sum(int(r["file_size_bytes"]) for r in rows) / (1024 * 1024), 2),
        "folders": folder_report,
        "overlap_with_lavdf_checked": bool(lavdf_manifest_csv and lavdf_manifest_csv.is_file()),
        "speaker_leakage_note": (
            "Speaker identity metadata is not included in DeepSafe-benchmark audio filenames; "
            "stratified splitting balances attack types and binary labels but cannot guarantee zero speaker overlap."
        ),
        "license_note": (
            "Default audio pretraining uses single-source ASVspoof 2019 LA (ODC-By) only "
            "to prevent dataset-source shortcut leakage. Optional extra real sources "
            "(LibriSpeech/VCTK CC BY 4.0, LJSpeech Public Domain) require --allow-mixed-sources."
        ),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Audio manifest saved: {manifest_out} | included={summary['total_included']} | "
        f"excluded={summary['total_excluded']} | size={summary['total_download_mb']} MB"
    )
    return summary


def create_audio_splits(
    audio_manifest_csv: str | Path,
    output_dir: str | Path,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, object]:
    """Deterministic stratified split by (source_name, binary_label) keeping pretrain & eval separate."""
    df = pd.read_csv(audio_manifest_csv)
    df = df[df["status"] == "ok"].reset_index(drop=True)
    strat_key = df["binary_label"].astype(str) + "_" + df["subset_folder"].astype(str)
    counts = Counter(strat_key.tolist())
    # Fall back to binary_label if any subset is tiny
    use_key = strat_key.to_numpy() if all(c >= 3 for c in counts.values()) else df["binary_label"].to_numpy()

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    tv_idx, test_idx = next(sss1.split(df, use_key))
    tv_df = df.iloc[tv_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    rel_val = val_ratio / max(1.0 - test_ratio, 1e-6)
    tv_key = use_key[tv_idx]
    tv_counts = Counter(tv_key.tolist())
    use_tv_key = tv_key if all(c >= 2 for c in tv_counts.values()) else tv_df["binary_label"].to_numpy()

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed + 1)
    tr_idx, va_idx = next(sss2.split(tv_df, use_tv_key))
    train_df = tv_df.iloc[tr_idx].reset_index(drop=True)
    val_df = tv_df.iloc[va_idx].reset_index(drop=True)

    assert not (set(train_df["sample_id"]) & set(val_df["sample_id"]))
    assert not (set(train_df["sample_id"]) & set(test_df["sample_id"]))
    assert not (set(val_df["sample_id"]) & set(test_df["sample_id"]))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out / "train.csv", index=False)
    val_df.to_csv(out / "val.csv", index=False)
    test_df.to_csv(out / "test.csv", index=False)

    summary = {
        "seed": seed,
        "speaker_leakage_note": (
            "Speaker IDs are unavailable in DeepSafe-benchmark audio filenames; "
            "zero speaker overlap across audio train/val/test splits cannot be guaranteed."
        ),
        "train": {"total": len(train_df), "real": int((train_df["binary_label"] == 0).sum()), "fake": int((train_df["binary_label"] == 1).sum())},
        "val": {"total": len(val_df), "real": int((val_df["binary_label"] == 0).sum()), "fake": int((val_df["binary_label"] == 1).sum())},
        "test": {"total": len(test_df), "real": int((test_df["binary_label"] == 0).sum()), "fake": int((test_df["binary_label"] == 1).sum())},
    }
    (out / "audio_split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Download balanced single-source ASVspoof audio subset for pretraining.")
    parser.add_argument("--output-dir", type=Path, default=V2_AUDIO_DATA_DIR)
    parser.add_argument("--max-real", type=int, default=167)
    parser.add_argument("--max-fake", type=int, default=167)
    parser.add_argument("--max-total-gb", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ffmpeg-bin", default=None)
    parser.add_argument("--lavdf-manifest", type=Path, default=None)
    parser.add_argument("--allow-mixed-sources", action="store_true", help="Opt in to non-ASVspoof real sources (risks source shortcut leakage).")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--create-splits", action="store_true")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    summary = download_deepsafe_audio_subset(
        output_dir=args.output_dir,
        max_real=args.max_real,
        max_fake=args.max_fake,
        max_total_gb=args.max_total_gb,
        seed=args.seed,
        ffmpeg_bin=args.ffmpeg_bin,
        lavdf_manifest_csv=args.lavdf_manifest,
        token=token,
        allow_mixed_sources=args.allow_mixed_sources,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(summary, indent=2))
    elif args.create_splits:
        sp = create_audio_splits(args.output_dir / "audio_manifest.csv", args.output_dir / "splits", seed=args.seed)
        print(json.dumps(sp, indent=2))


if __name__ == "__main__":
    main()

