"""Selective Hugging Face downloader and standardized CSV manifest builder."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from src.config import (
    CATEGORIES,
    CATEGORY_ID_TO_NAME,
    DATA_DIR,
    DEEPSAFE_SUBSETS,
    HF_DATASET_REPO,
    LAVDF_LICENSE_NOTE,
    MANIFEST_COLUMNS,
    VIDEO_EXTENSIONS,
)


def _is_runnable_ffmpeg(path: str) -> bool:
    try:
        proc = subprocess.run(
            [path, "-version"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except OSError:
        return False


def find_ffmpeg_binary(explicit_path: Optional[str] = None) -> Optional[str]:
    """Locate a runnable ffmpeg executable via explicit path, PATH, imageio-ffmpeg, or common dirs."""
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return str(p)
        raise FileNotFoundError(f"Explicit ffmpeg binary not found: {explicit_path}")

    candidates: List[str] = []
    found = shutil.which("ffmpeg")
    if found:
        candidates.append(found)

    try:
        import imageio_ffmpeg  # type: ignore

        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass

    candidates.extend(
        [
            r"C:\MediaToolkit\ffmpeg.exe",
            r"C:\ffmpeg\bin\ffmpeg.exe",
            r"C:\ProgramData\chocolatey\bin\ffmpeg.exe",
            r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        ]
    )

    seen = set()
    for candidate in candidates:
        if candidate in seen or not candidate:
            continue
        seen.add(candidate)
        if os.path.isfile(candidate) and _is_runnable_ffmpeg(candidate):
            return candidate
    return None


def find_ffprobe_binary(ffmpeg_bin: Optional[str] = None) -> Optional[str]:
    """Locate ffprobe alongside ffmpeg or on PATH."""
    found = shutil.which("ffprobe")
    if found:
        return found
    if ffmpeg_bin:
        candidate = Path(ffmpeg_bin).with_name(
            "ffprobe.exe" if ffmpeg_bin.lower().endswith(".exe") else "ffprobe"
        )
        if candidate.is_file():
            return str(candidate)
    return None


def compute_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def probe_media_streams(
    video_path: Path,
    ffmpeg_bin: Optional[str] = None,
    ffprobe_bin: Optional[str] = None,
) -> Dict[str, object]:
    """Inspect video and audio streams using OpenCV + ffprobe (or ffmpeg fallback)."""
    info: Dict[str, object] = {
        "has_video_stream": False,
        "has_audio_stream": False,
        "duration_sec": 0.0,
        "fps": 0.0,
        "width": 0,
        "height": 0,
        "frame_count": 0,
        "probe_error": "",
    }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        info["probe_error"] = "opencv_cannot_open"
        return info

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, _ = cap.read()
        if ok and width > 0 and height > 0:
            info["has_video_stream"] = True
            info["fps"] = round(fps, 4) if fps > 0 else 0.0
            info["frame_count"] = max(frame_count, 0)
            info["width"] = width
            info["height"] = height
            if fps > 0 and frame_count > 0:
                info["duration_sec"] = round(frame_count / fps, 4)
        else:
            info["probe_error"] = "opencv_cannot_decode_first_frame"
    finally:
        cap.release()

    if ffprobe_bin is None and ffmpeg_bin is None:
        ffmpeg_bin = find_ffmpeg_binary()
    if ffprobe_bin is None:
        ffprobe_bin = find_ffprobe_binary(ffmpeg_bin)

    if ffprobe_bin:
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_type:format=duration",
                    "-of",
                    "json",
                    str(video_path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                payload = json.loads(proc.stdout)
                streams = payload.get("streams", [])
                info["has_audio_stream"] = any(
                    s.get("codec_type") == "audio" for s in streams
                )
                fmt_dur = payload.get("format", {}).get("duration")
                if fmt_dur is not None:
                    try:
                        dur = float(fmt_dur)
                        if dur > 0:
                            info["duration_sec"] = round(dur, 4)
                    except (TypeError, ValueError):
                        pass
                return info
        except Exception as exc:
            info["probe_error"] = (
                f"{info['probe_error']};ffprobe_error:{exc}".strip(";")
            )

    if ffmpeg_bin:
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-hide_banner", "-i", str(video_path)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            stderr = proc.stderr or ""
            info["has_audio_stream"] = bool(
                re.search(r"Stream\s+#\d+:\d+.*:\s+Audio:", stderr)
            )
            m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
            if m:
                h, mn, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
                dur = h * 3600 + mn * 60 + s
                if dur > 0:
                    info["duration_sec"] = round(dur, 4)
        except Exception as exc:
            info["probe_error"] = (
                f"{info['probe_error']};ffmpeg_probe_error:{exc}".strip(";")
            )

    return info


def infer_group_id(path: Path, dataset_source: str) -> str:
    """Best-effort extraction of identity/source clip ID from filename or parent folder.

    Returns empty string when no reliable grouping metadata can be inferred so that
    downstream splitting honestly discloses potential leakage uncertainty.
    """
    stem = path.stem
    if dataset_source == "fakeavceleb":
        # FakeAVCeleb typically stores files under speaker ID folders like id00076/
        parent = path.parent.name
        if re.match(r"^id\d+$", parent, flags=re.IGNORECASE):
            return parent.lower()
    # LAV-DF / DeepSafe clips sometimes encode numeric clip IDs or prefixes
    m = re.match(r"^(id\d+)", stem, flags=re.IGNORECASE)
    if m:
        return m.group(1).lower()
    return ""


def _build_manifest_row(
    video_path: Path,
    base_dir: Path,
    dataset_source: str,
    subset_folder: str,
    binary_label: int,
    category_label: int,
    category_name: str,
    ffmpeg_bin: Optional[str],
    ffprobe_bin: Optional[str],
    require_audio: bool = False,
    group_id_override: str = "",
) -> Dict[str, object]:
    rel = os.path.relpath(video_path, base_dir).replace("\\", "/")
    sample_id = hashlib.sha1(f"{dataset_source}:{rel}".encode("utf-8")).hexdigest()[:16]
    file_size = video_path.stat().st_size if video_path.exists() else 0
    sha = compute_sha256(video_path) if file_size > 0 else ""

    probe = probe_media_streams(video_path, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)
    has_video = bool(probe["has_video_stream"])
    has_audio = bool(probe["has_audio_stream"])
    reasons: List[str] = []
    if file_size == 0:
        reasons.append("empty_file")
    if not has_video:
        reasons.append(str(probe.get("probe_error") or "no_readable_video_stream"))
    if require_audio and not has_audio:
        reasons.append("missing_audio_stream")

    status = "excluded" if reasons else "ok"
    group_id = group_id_override or infer_group_id(video_path, dataset_source)

    return {
        "sample_id": sample_id,
        "filepath": str(video_path.resolve()),
        "relative_path": rel,
        "dataset_source": dataset_source,
        "subset_folder": subset_folder,
        "binary_label": int(binary_label),
        "category_label": int(category_label),
        "category_name": category_name,
        "group_id": group_id,
        "has_video_stream": has_video,
        "has_audio_stream": has_audio,
        "duration_sec": probe["duration_sec"],
        "fps": probe["fps"],
        "width": probe["width"],
        "height": probe["height"],
        "frame_count": probe["frame_count"],
        "file_size_bytes": file_size,
        "sha256": sha,
        "status": status,
        "exclusion_reason": ";".join(reasons),
    }


def write_manifest_csv(rows: List[Dict[str, object]], output_csv: Path) -> None:
    """Write manifest rows to CSV with the canonical column order."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in MANIFEST_COLUMNS})


def summarize_manifest(
    rows: List[Dict[str, object]],
    expected_counts: Optional[Dict[str, int]] = None,
    extra: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Build structured summary statistics for a manifest."""
    included = [r for r in rows if r.get("status") == "ok"]
    excluded = [r for r in rows if r.get("status") != "ok"]
    subset_counts = Counter(str(r.get("subset_folder", "")) for r in rows)
    included_class_counts = Counter(str(r.get("category_name", "")) for r in included)
    included_binary_counts = Counter(str(r.get("binary_label", "")) for r in included)
    audio_by_class = Counter(
        str(r.get("category_name", "")) for r in included if r.get("has_audio_stream")
    )
    exclusion_reasons = Counter(str(r.get("exclusion_reason", "")) for r in excluded)
    with_group_id = sum(1 for r in included if str(r.get("group_id", "")).strip())

    # Check duplicate content hashes across files
    sha_counts = Counter(str(r.get("sha256", "")) for r in included if r.get("sha256"))
    dup_hashes = {h: c for h, c in sha_counts.items() if c > 1}

    summary: Dict[str, object] = {
        "total_discovered": len(rows),
        "total_included": len(included),
        "total_excluded": len(excluded),
        "actual_subset_counts": dict(sorted(subset_counts.items())),
        "expected_subset_counts": expected_counts or {},
        "included_binary_counts": {
            "0_real": included_binary_counts.get("0", 0),
            "1_fake": included_binary_counts.get("1", 0),
        },
        "included_category_counts": {
            name: included_class_counts.get(name, 0)
            for name in ("RVRA", "FVRA", "RVFA", "FVFA")
        },
        "included_with_audio_by_category": {
            name: audio_by_class.get(name, 0)
            for name in ("RVRA", "FVRA", "RVFA", "FVFA")
        },
        "included_without_audio": sum(1 for r in included if not r.get("has_audio_stream")),
        "exclusion_reasons": dict(exclusion_reasons),
        "duplicate_sha256_groups": len(dup_hashes),
        "samples_with_group_id": with_group_id,
        "leakage_uncertainty": (
            "No identity/source group metadata found for some or all clips. "
            "Stratified splitting cannot guarantee zero speaker/source overlap between splits."
            if with_group_id < len(included)
            else "All included clips have group_id metadata; grouped splitting can prevent identity overlap."
        ),
        "license_note": LAVDF_LICENSE_NOTE,
    }
    if extra:
        summary.update(extra)
    return summary


def download_deepsafe_lavdf(
    output_dir: Path,
    manifest_csv: Path,
    summary_json: Path,
    repo_id: str = HF_DATASET_REPO,
    ffmpeg_bin: Optional[str] = None,
    require_audio: bool = False,
    token: Optional[str] = None,
    max_per_subset: Optional[int] = None,
    dry_run: bool = False,
) -> Dict[str, object]:
    """Selectively download only the 4 LAV-DF subsets from Hugging Face and build manifest."""
    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    api = HfApi(token=token)
    all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")

    selected_by_subset: Dict[str, List[str]] = {k: [] for k in DEEPSAFE_SUBSETS}
    ignored_metadata: List[str] = []
    for rel_path in sorted(all_files):
        for subset in DEEPSAFE_SUBSETS:
            prefix = subset.rstrip("/") + "/"
            if rel_path.startswith(prefix):
                if rel_path.lower().endswith(VIDEO_EXTENSIONS):
                    selected_by_subset[subset].append(rel_path)
                else:
                    ignored_metadata.append(rel_path)
                break

    if max_per_subset is not None and max_per_subset > 0:
        for subset in selected_by_subset:
            selected_by_subset[subset] = selected_by_subset[subset][:max_per_subset]

    expected_counts = {k: v[3] for k, v in DEEPSAFE_SUBSETS.items()}
    found_counts = {k: len(v) for k, v in selected_by_subset.items()}

    print(f"Repository: {repo_id}")
    print("Remote video file counts (expected vs found):")
    for subset, (_, _, cat_name, expected) in DEEPSAFE_SUBSETS.items():
        print(f"  {subset} ({cat_name}): expected={expected}, found={found_counts[subset]}")
    if ignored_metadata:
        print(f"Non-video files under target folders (not downloaded): {ignored_metadata}")

    if dry_run:
        return {
            "repo_id": repo_id,
            "dry_run": True,
            "expected_subset_counts": expected_counts,
            "remote_subset_counts": found_counts,
            "ignored_non_video_files": ignored_metadata,
        }

    ffmpeg_path = find_ffmpeg_binary(ffmpeg_bin)
    ffprobe_path = find_ffprobe_binary(ffmpeg_path)
    print(f"FFmpeg binary: {ffmpeg_path or 'NOT FOUND'}")
    print(f"FFprobe binary: {ffprobe_path or 'NOT FOUND (using ffmpeg -i fallback)'}")

    output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    downloaded = 0

    for subset, (binary_label, cat_label, cat_name, _) in DEEPSAFE_SUBSETS.items():
        rel_files = selected_by_subset[subset]
        for rel_file in rel_files:
            local_path = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=rel_file,
                    repo_type="dataset",
                    local_dir=str(output_dir),
                    token=token,
                )
            )
            downloaded += 1
            row = _build_manifest_row(
                video_path=local_path,
                base_dir=output_dir,
                dataset_source="deepsafe_lavdf",
                subset_folder=subset,
                binary_label=binary_label,
                category_label=cat_label,
                category_name=cat_name,
                ffmpeg_bin=ffmpeg_path,
                ffprobe_bin=ffprobe_path,
                require_audio=require_audio,
            )
            rows.append(row)

    # Deduplicate identical content hashes? Keep rows intact in manifest but report duplicates.
    write_manifest_csv(rows, manifest_csv)
    elapsed = round(time.time() - t0, 2)
    summary = summarize_manifest(
        rows,
        expected_counts=expected_counts,
        extra={
            "repo_id": repo_id,
            "downloaded_files": downloaded,
            "ignored_non_video_files": ignored_metadata,
            "elapsed_sec": elapsed,
            "manifest_csv": str(manifest_csv.resolve()),
            "local_dir": str(output_dir.resolve()),
        },
    )
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nManifest written to: {manifest_csv}")
    print(f"Summary written to:  {summary_json}")
    print(
        f"Included: {summary['total_included']} | Excluded: {summary['total_excluded']} | "
        f"Without audio: {summary['included_without_audio']} | Elapsed: {elapsed:.2f}s"
    )
    print(f"Categories: {summary['included_category_counts']}")
    print(f"Audio streams by category: {summary['included_with_audio_by_category']}")
    if summary["duplicate_sha256_groups"]:
        print(f"WARNING: Found {summary['duplicate_sha256_groups']} duplicate SHA-256 content group(s).")
    print(f"NOTE: {summary['leakage_uncertainty']}")
    return summary


def build_manifest_from_directory(
    root_dir: Path,
    manifest_csv: Path,
    summary_json: Optional[Path] = None,
    layout: str = "deepsafe",
    ffmpeg_bin: Optional[str] = None,
    require_audio: bool = False,
) -> Dict[str, object]:
    """Build standardized manifest CSV from an already-downloaded directory.

    Supports:
      - layout='deepsafe': video/real/lavdf, video/fake/lavdf_video, ...
      - layout='fakeavceleb': RealVideo-RealAudio/<speaker>/*.mp4, ...
    """
    ffmpeg_path = find_ffmpeg_binary(ffmpeg_bin)
    ffprobe_path = find_ffprobe_binary(ffmpeg_path)
    rows: List[Dict[str, object]] = []
    expected_counts: Dict[str, int] = {}

    if layout == "deepsafe":
        expected_counts = {k: v[3] for k, v in DEEPSAFE_SUBSETS.items()}
        for subset, (binary, cat, cat_name, _) in DEEPSAFE_SUBSETS.items():
            sub_dir = root_dir / subset
            if not sub_dir.is_dir():
                continue
            for p in sorted(sub_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
                    rows.append(
                        _build_manifest_row(
                            video_path=p,
                            base_dir=root_dir,
                            dataset_source="deepsafe_lavdf",
                            subset_folder=subset,
                            binary_label=binary,
                            category_label=cat,
                            category_name=cat_name,
                            ffmpeg_bin=ffmpeg_path,
                            ffprobe_bin=ffprobe_path,
                            require_audio=require_audio,
                        )
                    )
    elif layout == "fakeavceleb":
        for cat_folder, (binary, cat) in CATEGORIES.items():
            cat_dir = root_dir / cat_folder
            if not cat_dir.is_dir():
                continue
            cat_name = CATEGORY_ID_TO_NAME[cat]
            for p in sorted(cat_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
                    rows.append(
                        _build_manifest_row(
                            video_path=p,
                            base_dir=root_dir,
                            dataset_source="fakeavceleb",
                            subset_folder=cat_folder,
                            binary_label=binary,
                            category_label=cat,
                            category_name=cat_name,
                            ffmpeg_bin=ffmpeg_path,
                            ffprobe_bin=ffprobe_path,
                            require_audio=require_audio,
                        )
                    )
    else:
        raise ValueError(f"Unsupported layout: {layout!r}. Expected 'deepsafe' or 'fakeavceleb'.")

    write_manifest_csv(rows, manifest_csv)
    summary = summarize_manifest(rows, expected_counts=expected_counts)
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Selectively download DeepSafe LAV-DF subset from Hugging Face and build manifest."
    )
    parser.add_argument("--repo-id", default=HF_DATASET_REPO)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "deepsafe_lavdf")
    parser.add_argument("--manifest", type=Path, default=DATA_DIR / "manifest.csv")
    parser.add_argument("--summary", type=Path, default=DATA_DIR / "manifest_summary.json")
    parser.add_argument("--ffmpeg-bin", default=None)
    parser.add_argument("--require-audio", action="store_true")
    parser.add_argument("--max-per-subset", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="List matching remote files without downloading.")
    parser.add_argument(
        "--from-local",
        action="store_true",
        help="Build manifest from existing local directory instead of downloading.",
    )
    parser.add_argument(
        "--layout",
        choices=("deepsafe", "fakeavceleb"),
        default="deepsafe",
        help="Folder layout when using --from-local.",
    )
    args = parser.parse_args()

    if args.from_local:
        summary = build_manifest_from_directory(
            root_dir=args.output_dir,
            manifest_csv=args.manifest,
            summary_json=args.summary,
            layout=args.layout,
            ffmpeg_bin=args.ffmpeg_bin,
            require_audio=args.require_audio,
        )
        print(json.dumps(summary, indent=2))
        return

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    download_deepsafe_lavdf(
        output_dir=args.output_dir,
        manifest_csv=args.manifest,
        summary_json=args.summary,
        repo_id=args.repo_id,
        ffmpeg_bin=args.ffmpeg_bin,
        require_audio=args.require_audio,
        token=token,
        max_per_subset=args.max_per_subset,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()

