"""V3 300-video dataset builder (98 RVRA, 97 FVRA, 8 RVFA, 97 FVFA) with near-duplicate screening."""

from __future__ import annotations

import argparse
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

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import (
    CATEGORY_ID_TO_NAME,
    CATEGORY_NAME_TO_ID,
    CATEGORY_TO_BINARY,
    DATA_DIR,
    DEEPSAFE_SUBSETS,
    HF_DATASET_REPO,
    LAVDF_LICENSE_NOTE,
    V3_CANDIDATE_REPO,
    V3_DATA_DIR,
    V3_TARGET_COUNTS,
)
from src.download_dataset import (
    compute_sha256,
    find_ffmpeg_binary,
    find_ffprobe_binary,
    probe_media_streams,
    write_manifest_csv,
)


def compute_video_dhashes(video_path: Path, num_frames: int = 3) -> List[int]:
    """Compute 64-bit difference hashes (dHash) on evenly spaced grayscale frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            return []
        idxs = sorted({int(round(i)) for i in np.linspace(0, max(total - 1, 0), num=num_frames)})
        hashes: List[int] = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
            diff = resized[:, 1:] > resized[:, :-1]
            bits = 0
            for b in diff.flatten():
                bits = (bits << 1) | int(bool(b))
            hashes.append(bits)
        return hashes
    finally:
        cap.release()


def _hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def _video_hash_match(hlist_a: List[int], hlist_b: List[int], max_dist: int = 6) -> bool:
    if not hlist_a or not hlist_b:
        return False
    n = min(len(hlist_a), len(hlist_b))
    dists = [_hamming_distance(hlist_a[i], hlist_b[i]) for i in range(n)]
    return (sum(dists) / n) <= max_dist


def compute_audio_fingerprint(
    video_path: Path,
    ffmpeg_bin: Optional[str],
    sr: int = 8000,
    num_bins: int = 64,
) -> Optional[np.ndarray]:
    """Compute a compact normalized RMS energy envelope fingerprint for near-duplicate audio screening."""
    if not ffmpeg_bin:
        return None
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-t",
        "10",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "s16le",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=20, check=False)
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if pcm.size < num_bins:
        return None
    chunks = np.array_split(pcm, num_bins)
    env = np.array([float(np.sqrt(np.mean(c * c))) for c in chunks], dtype=np.float32)
    norm = float(np.linalg.norm(env))
    if norm < 1e-8:
        return None
    return env / norm


def screen_duplicates_and_merge_groups(
    rows: List[Dict[str, object]],
    ffmpeg_bin: Optional[str],
    dhash_max_dist: int = 6,
    audio_cos_thresh: float = 0.992,
    duration_tol_sec: float = 0.35,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Run SHA-256 duplicate removal + video/audio near-duplicate screening and Union-Find grouping.

    Exact SHA-256 duplicates are marked excluded (keeping first occurrence). Near-duplicate pairs
    across either subset are merged into the SAME `group_id` so they never cross train/val/test.
    """
    n = len(rows)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 1. Exact SHA-256 duplicates
    sha_first: Dict[str, int] = {}
    exact_dups = 0
    for i, r in enumerate(rows):
        sha = str(r.get("sha256", "")).strip()
        if not sha:
            continue
        if sha in sha_first:
            r["status"] = "excluded"
            r["exclusion_reason"] = ";".join(
                filter(None, [str(r.get("exclusion_reason", "")), "duplicate_sha256"])
            )
            union(sha_first[sha], i)
            exact_dups += 1
        else:
            sha_first[sha] = i

    # Pre-merge rows that already share metadata group_id (original source video)
    meta_group_first: Dict[str, int] = {}
    for i, r in enumerate(rows):
        gid = str(r.get("group_id", "")).strip()
        if gid:
            if gid in meta_group_first:
                union(meta_group_first[gid], i)
            else:
                meta_group_first[gid] = i

    # 2. Compute perceptual video dHashes & audio fingerprints
    active = [i for i, r in enumerate(rows) if r.get("status") == "ok"]
    v_hashes: Dict[int, List[int]] = {}
    a_fps: Dict[int, Optional[np.ndarray]] = {}
    for i in active:
        fp = Path(str(rows[i]["filepath"]))
        v_hashes[i] = compute_video_dhashes(fp, num_frames=3)
        a_fps[i] = compute_audio_fingerprint(fp, ffmpeg_bin=ffmpeg_bin)

    video_near_dups: List[Tuple[str, str]] = []
    audio_near_dups: List[Tuple[str, str]] = []
    cross_subset_hits: List[Tuple[str, str, str]] = []

    for idx_a in range(len(active)):
        i = active[idx_a]
        dur_i = float(rows[i].get("duration_sec", 0.0) or 0.0)
        src_i = str(rows[i].get("dataset_source", ""))
        for idx_b in range(idx_a + 1, len(active)):
            j = active[idx_b]
            if find(i) == find(j):
                continue
            dur_j = float(rows[j].get("duration_sec", 0.0) or 0.0)
            src_j = str(rows[j].get("dataset_source", ""))
            matched_reason = ""

            if _video_hash_match(v_hashes[i], v_hashes[j], max_dist=dhash_max_dist):
                video_near_dups.append((str(rows[i]["sample_id"]), str(rows[j]["sample_id"])))
                matched_reason = "video_dhash"

            af_i, af_j = a_fps[i], a_fps[j]
            if (
                not matched_reason
                and af_i is not None
                and af_j is not None
                and abs(dur_i - dur_j) <= duration_tol_sec
            ):
                cos = float(np.dot(af_i, af_j))
                if cos >= audio_cos_thresh:
                    audio_near_dups.append((str(rows[i]["sample_id"]), str(rows[j]["sample_id"])))
                    matched_reason = "audio_fp"

            if matched_reason:
                union(i, j)
                if src_i != src_j:
                    cross_subset_hits.append(
                        (str(rows[i]["sample_id"]), str(rows[j]["sample_id"]), matched_reason)
                    )

    # Assign canonical cluster group_id while keeping existing source-group names readable
    cluster_names: Dict[int, str] = {}
    for i, r in enumerate(rows):
        root = find(i)
        gid = str(r.get("group_id", "")).strip()
        if root not in cluster_names:
            cluster_names[root] = gid if gid else f"cluster_{rows[root]['sample_id']}"
    for i, r in enumerate(rows):
        r["group_id"] = cluster_names[find(i)]

    report = {
        "exact_sha256_duplicates_excluded": exact_dups,
        "video_dhash_pairs_merged": len(video_near_dups),
        "audio_fp_pairs_merged": len(audio_near_dups),
        "cross_subset_near_dup_pairs": len(cross_subset_hits),
        "cross_subset_hits_sample": cross_subset_hits[:20],
        "unique_final_groups": len({str(r["group_id"]) for r in rows if r.get("status") == "ok"}),
        "dhash_max_distance": dhash_max_dist,
        "audio_cosine_threshold": audio_cos_thresh,
        "duration_tolerance_sec": duration_tol_sec,
    }
    return rows, report


def _select_community_lavdf_files(
    repo_id: str,
    target_rvra: int,
    target_fvra: int,
    target_fvfa: int,
    seed: int,
    token: Optional[str] = None,
) -> Tuple[List[Dict[str, object]], int]:
    """Select verified RVRA/FVRA/FVFA clips from HasiniSachintha/lav-df-ds preferring complete triples."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=token)
    info = api.dataset_info(repo_id=repo_id, files_metadata=True)
    mp4_sizes = {s.rfilename: int(s.size or 0) for s in info.siblings if s.rfilename.lower().endswith(".mp4")}

    meta_path = hf_hub_download(repo_id=repo_id, filename="metadata.min.json", repo_type="dataset", token=token)
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))

    by_group: Dict[str, Dict[str, Dict]] = {}
    for entry in meta:
        f = entry.get("file", "")
        if f not in mp4_sizes:
            continue
        cat = ("FV" if entry["modify_video"] else "RV") + ("FA" if entry["modify_audio"] else "RA")
        if cat not in ("RVRA", "FVRA", "FVFA"):
            continue
        group_key = entry.get("original") or f
        # Keep deterministic first entry per category per source group
        by_group.setdefault(group_key, {}).setdefault(cat, entry)

    rng = random.Random(seed)
    triples = sorted([g for g, d in by_group.items() if {"RVRA", "FVRA", "FVFA"}.issubset(d.keys())])
    singles_rvra = sorted([g for g, d in by_group.items() if list(d.keys()) == ["RVRA"]])
    rng.shuffle(triples)
    rng.shuffle(singles_rvra)

    need = {"RVRA": target_rvra, "FVRA": target_fvra, "FVFA": target_fvfa}
    selected: List[Dict[str, object]] = []
    total_bytes = 0

    for g in triples:
        if need["RVRA"] <= 0 and need["FVRA"] <= 0 and need["FVFA"] <= 0:
            break
        for cat in ("RVRA", "FVRA", "FVFA"):
            if need[cat] <= 0:
                continue
            entry = by_group[g][cat]
            rel_f = entry["file"]
            sz = mp4_sizes[rel_f]
            total_bytes += sz
            selected.append(
                {
                    "rpath": rel_f,
                    "size_bytes": sz,
                    "category_name": cat,
                    "group_id": f"lavdf_dev:{g}",
                    "fake_periods": entry.get("fake_periods", []),
                    "duration_meta": float(entry.get("duration", 0.0) or 0.0),
                }
            )
            need[cat] -= 1

    # Top up remaining RVRA from standalone real source groups
    for g in singles_rvra:
        if need["RVRA"] <= 0:
            break
        entry = by_group[g]["RVRA"]
        rel_f = entry["file"]
        sz = mp4_sizes[rel_f]
        total_bytes += sz
        selected.append(
            {
                "rpath": rel_f,
                "size_bytes": sz,
                "category_name": "RVRA",
                "group_id": f"lavdf_dev:{g}",
                "fake_periods": [],
                "duration_meta": float(entry.get("duration", 0.0) or 0.0),
            }
        )
        need["RVRA"] -= 1

    if any(v > 0 for v in need.values()):
        raise RuntimeError(f"Insufficient verified clips in {repo_id}; remaining deficit: {need}")

    return selected, total_bytes


def build_v3_dataset(
    output_dir: Path = V3_DATA_DIR,
    manifest_csv: Optional[Path] = None,
    summary_json: Optional[Path] = None,
    deepsafe_dir: Path = DATA_DIR / "deepsafe_lavdf",
    repo_id: str = V3_CANDIDATE_REPO,
    target_counts: Optional[Dict[str, int]] = None,
    max_total_gb: float = 1.5,
    seed: int = 42,
    ffmpeg_bin: Optional[str] = None,
    token: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, object]:
    """Build the verified 300-video V3 dataset (98 RVRA, 97 FVRA, 8 RVFA, 97 FVFA)."""
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    counts = dict(target_counts or V3_TARGET_COUNTS)
    manifest_out = manifest_csv or (output_dir / "v3_manifest.csv")
    summary_out = summary_json or (output_dir / "v3_manifest_summary.json")

    selected_comm, comm_bytes = _select_community_lavdf_files(
        repo_id=repo_id,
        target_rvra=counts["RVRA"],
        target_fvra=counts["FVRA"],
        target_fvfa=counts["FVFA"],
        seed=seed,
        token=token,
    )
    comm_mb = comm_bytes / (1024 * 1024)
    total_gb = comm_bytes / (1024 ** 3)
    print(
        f"Selected {len(selected_comm)} community LAV-DF clips "
        f"(RVRA={counts['RVRA']}, FVRA={counts['FVRA']}, FVFA={counts['FVFA']}) | "
        f"Est download: {comm_mb:.2f} MB ({total_gb:.4f} GB) | Limit: {max_total_gb:.2f} GB"
    )
    if total_gb > max_total_gb:
        raise RuntimeError(f"Download size {total_gb:.3f} GB exceeds limit {max_total_gb:.3f} GB.")

    if dry_run:
        return {
            "dry_run": True,
            "repo_id": repo_id,
            "target_counts": counts,
            "community_selected": len(selected_comm),
            "community_est_mb": round(comm_mb, 2),
            "deepsafe_rvfa_target": counts["RVFA"],
            "unique_community_source_groups": len({str(x["group_id"]) for x in selected_comm}),
        }

    ffmpeg_path = find_ffmpeg_binary(ffmpeg_bin)
    ffprobe_path = find_ffprobe_binary(ffmpeg_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []

    # 1. Download verified community LAV-DF clips
    comm_dir = output_dir / "community_lavdf"
    for idx, item in enumerate(selected_comm, start=1):
        rel = str(item["rpath"])
        local_p = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=rel,
                repo_type="dataset",
                local_dir=str(comm_dir),
                token=token,
            )
        )
        cat_name = str(item["category_name"])
        cat_id = CATEGORY_NAME_TO_ID[cat_name]
        bin_id = CATEGORY_TO_BINARY[cat_id]
        probe = probe_media_streams(local_p, ffmpeg_bin=ffmpeg_path, ffprobe_bin=ffprobe_path)
        sha = compute_sha256(local_p)
        sample_id = hashlib.sha1(f"v3_comm:{rel}".encode("utf-8")).hexdigest()[:16]
        reasons = []
        if not probe["has_video_stream"]:
            reasons.append("no_video_stream")
        if not probe["has_audio_stream"]:
            reasons.append("no_audio_stream")
        rows.append(
            {
                "sample_id": sample_id,
                "filepath": str(local_p.resolve()),
                "relative_path": f"community_lavdf/{rel}",
                "dataset_source": "lavdf_community_dev",
                "subset_folder": "dev",
                "binary_label": bin_id,
                "category_label": cat_id,
                "category_name": cat_name,
                "group_id": str(item["group_id"]),
                "has_video_stream": bool(probe["has_video_stream"]),
                "has_audio_stream": bool(probe["has_audio_stream"]),
                "duration_sec": probe["duration_sec"],
                "fps": probe["fps"],
                "width": probe["width"],
                "height": probe["height"],
                "frame_count": probe["frame_count"],
                "file_size_bytes": local_p.stat().st_size,
                "sha256": sha,
                "status": "excluded" if reasons else "ok",
                "exclusion_reason": ";".join(reasons),
            }
        )
        if idx % 50 == 0 or idx == len(selected_comm):
            print(f"  Downloaded & probed {idx}/{len(selected_comm)} community LAV-DF clips...")

    # 2. Incorporate the 8 verified RVFA clips from siddharthksah/DeepSafe-benchmark
    rvfa_folder = "video/fake/lavdf_audio"
    rvfa_local_dir = deepsafe_dir / rvfa_folder
    if rvfa_local_dir.is_dir():
        rvfa_paths = sorted(p for p in rvfa_local_dir.iterdir() if p.suffix.lower() == ".mp4")
    else:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        all_ds_files = api.list_repo_files(repo_id=HF_DATASET_REPO, repo_type="dataset")
        rvfa_remote = sorted(
            f for f in all_ds_files if f.startswith(rvfa_folder + "/") and f.lower().endswith(".mp4")
        )[: counts["RVFA"]]
        rvfa_paths = [
            Path(
                hf_hub_download(
                    repo_id=HF_DATASET_REPO,
                    filename=rf,
                    repo_type="dataset",
                    local_dir=str(deepsafe_dir),
                    token=token,
                )
            )
            for rf in rvfa_remote
        ]

    for p in rvfa_paths[: counts["RVFA"]]:
        probe = probe_media_streams(p, ffmpeg_bin=ffmpeg_path, ffprobe_bin=ffprobe_path)
        sha = compute_sha256(p)
        rel = f"deepsafe_lavdf/{rvfa_folder}/{p.name}"
        sample_id = hashlib.sha1(f"v3_deepsafe:{rvfa_folder}/{p.name}".encode("utf-8")).hexdigest()[:16]
        reasons = []
        if not probe["has_video_stream"]:
            reasons.append("no_video_stream")
        if not probe["has_audio_stream"]:
            reasons.append("no_audio_stream")
        rows.append(
            {
                "sample_id": sample_id,
                "filepath": str(p.resolve()),
                "relative_path": rel,
                "dataset_source": "deepsafe_lavdf_rvfa",
                "subset_folder": rvfa_folder,
                "binary_label": 1,
                "category_label": 2,
                "category_name": "RVFA",
                # Anonymized filename -> unique placeholder group until near-dup screening runs
                "group_id": f"deepsafe_rvfa_anon:{sample_id}",
                "has_video_stream": bool(probe["has_video_stream"]),
                "has_audio_stream": bool(probe["has_audio_stream"]),
                "duration_sec": probe["duration_sec"],
                "fps": probe["fps"],
                "width": probe["width"],
                "height": probe["height"],
                "frame_count": probe["frame_count"],
                "file_size_bytes": p.stat().st_size,
                "sha256": sha,
                "status": "excluded" if reasons else "ok",
                "exclusion_reason": ";".join(reasons),
            }
        )

    # 3. Screen exact SHA-256 duplicates + perceptual video/audio near-duplicates across BOTH subsets
    print("Running SHA-256 duplicate and video/audio near-duplicate screening...")
    rows, screening = screen_duplicates_and_merge_groups(rows, ffmpeg_bin=ffmpeg_path)
    write_manifest_csv(rows, manifest_out)

    included = [r for r in rows if r["status"] == "ok"]
    excluded = [r for r in rows if r["status"] != "ok"]
    cat_counts = {k: sum(1 for r in included if r["category_name"] == k) for k in ("RVRA", "FVRA", "RVFA", "FVFA")}
    audio_counts = {
        k: sum(1 for r in included if r["category_name"] == k and r["has_audio_stream"])
        for k in ("RVRA", "FVRA", "RVFA", "FVFA")
    }
    summary = {
        "candidate_repo": repo_id,
        "rvfa_source_repo": HF_DATASET_REPO,
        "total_discovered": len(rows),
        "total_included": len(included),
        "total_excluded": len(excluded),
        "target_counts": counts,
        "included_category_counts": cat_counts,
        "included_binary_counts": {
            "0_real": sum(1 for r in included if r["binary_label"] == 0),
            "1_fake": sum(1 for r in included if r["binary_label"] == 1),
        },
        "included_with_audio_by_category": audio_counts,
        "total_download_mb": round(sum(int(r["file_size_bytes"]) for r in rows) / (1024 * 1024), 2),
        "duplicate_screening": screening,
        "leakage_disclosure": (
            "Community LAV-DF clips (RVRA/FVRA/FVFA) are grouped by official `original` source clip ID "
            "plus SHA-256/video-dHash/audio-fingerprint clusters so overlapping source clips never cross splits. "
            "HOWEVER, the 8 DeepSafe-benchmark RVFA clips use anonymized filenames (vid_xxxxx.mp4), so "
            "speaker/identity/source overlap with community LAV-DF clips cannot be completely ruled out."
        ),
        "rvfa_limitation": (
            "RVFA contains only 8 total clips across train/val/test and is severely underrepresented. "
            "Do not claim robust four-category generalization for RVFA based on these 8 clips."
        ),
        "license_note": LAVDF_LICENSE_NOTE,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"V3 manifest saved: {manifest_out} | counts={cat_counts} | size={summary['total_download_mb']} MB")
    print("Screening:", json.dumps(screening))
    return summary


def create_v3_splits(
    manifest_csv: Path,
    output_dir: Path,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Dict[str, object]:
    """Source-group-aware stratified split keeping all merged groups intact within a single split."""
    df = pd.read_csv(manifest_csv)
    df = df[df["status"] == "ok"].reset_index(drop=True)

    # Group by canonical group_id
    group_ids = sorted(df["group_id"].astype(str).unique().tolist())
    group_meta = []
    for gid in group_ids:
        sub = df[df["group_id"].astype(str) == gid]
        cats = set(sub["category_name"].tolist())
        # Label each group by its rarest/dominant type for stratification
        if "RVFA" in cats:
            g_label = "RVFA"
        elif {"RVRA", "FVRA", "FVFA"}.issubset(cats):
            g_label = "TRIPLE"
        elif "FVFA" in cats:
            g_label = "FVFA"
        elif "FVRA" in cats:
            g_label = "FVRA"
        else:
            g_label = "RVRA"
        group_meta.append({"group_id": gid, "g_label": g_label})
    gdf = pd.DataFrame(group_meta)

    def _safe_group_split(frame: pd.DataFrame, hold_ratio: float, s: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
        counts = Counter(frame["g_label"].tolist())
        can_strat = all(c >= 2 for c in counts.values()) and len(frame) * hold_ratio >= len(counts)
        if can_strat:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=hold_ratio, random_state=s)
            a_idx, b_idx = next(sss.split(frame, frame["g_label"]))
            return frame.iloc[a_idx].reset_index(drop=True), frame.iloc[b_idx].reset_index(drop=True)

        rng = np.random.default_rng(s)
        keep_idx, hold_idx = [], []
        for lbl in sorted(counts.keys()):
            idxs = np.where(frame["g_label"].to_numpy() == lbl)[0]
            rng.shuffle(idxs)
            if len(idxs) == 1:
                keep_idx.extend(idxs.tolist())
            else:
                nh = max(1, min(len(idxs) - 1, int(round(len(idxs) * hold_ratio))))
                hold_idx.extend(idxs[:nh].tolist())
                keep_idx.extend(idxs[nh:].tolist())
        return frame.iloc[sorted(keep_idx)].reset_index(drop=True), frame.iloc[sorted(hold_idx)].reset_index(drop=True)

    tv_g, test_g = _safe_group_split(gdf, test_ratio, seed)
    rel_val = val_ratio / max(1.0 - test_ratio, 1e-6)
    train_g, val_g = _safe_group_split(tv_g, rel_val, seed + 1)

    train_df = df[df["group_id"].isin(set(train_g["group_id"]))].copy()
    val_df = df[df["group_id"].isin(set(val_g["group_id"]))].copy()
    test_df = df[df["group_id"].isin(set(test_g["group_id"]))].copy()

    # Strict disjointness assertions across sample_id, filepath, sha256, and group_id
    for col in ("sample_id", "filepath", "sha256", "group_id"):
        tr_s = set(train_df[col].astype(str))
        va_s = set(val_df[col].astype(str))
        te_s = set(test_df[col].astype(str))
        assert not (tr_s & va_s), f"Overlap in {col} between train and val!"
        assert not (tr_s & te_s), f"Overlap in {col} between train and test!"
        assert not (va_s & te_s), f"Overlap in {col} between val and test!"

    output_dir.mkdir(parents=True, exist_ok=True)
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"
    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)

    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    combined.to_csv(output_dir / "splits.csv", index=False)

    def _stats(part: pd.DataFrame) -> Dict[str, object]:
        return {
            "total": len(part),
            "unique_groups": int(part["group_id"].nunique()),
            "binary": {
                "0_real": int((part["binary_label"] == 0).sum()),
                "1_fake": int((part["binary_label"] == 1).sum()),
            },
            "category": {k: int((part["category_name"] == k).sum()) for k in ("RVRA", "FVRA", "RVFA", "FVFA")},
        }

    counts_map = {"train": _stats(train_df), "val": _stats(val_df), "test": _stats(test_df)}
    missing_cats_by_split = {
        sp: [k for k, v in counts_map[sp]["category"].items() if v == 0]  # type: ignore[index]
        for sp in ("train", "val", "test")
    }
    all_categories_present = all(len(v) == 0 for v in missing_cats_by_split.values())

    summary = {
        "seed": seed,
        "split_method": "source_group_aware_stratified",
        "retained_total": int(len(df)),
        "counts": counts_map,
        "all_categories_present_in_each_split": all_categories_present,
        "missing_categories_by_split": missing_cats_by_split,
        "leakage_note": (
            "Zero overlap in sample_id, filepath, sha256, and merged source/near-duplicate group_id across splits. "
            "CAVEAT: DeepSafe RVFA clips use anonymized filenames, so residual identity/source overlap "
            "with community LAV-DF clips cannot be completely ruled out."
        ),
        "rvfa_limitation": (
            f"RVFA counts: train={int((train_df['category_name']=='RVFA').sum())}, "
            f"val={int((val_df['category_name']=='RVFA').sum())}, "
            f"test={int((test_df['category_name']=='RVFA').sum())}. "
            "Extremely underrepresented — do not claim robust four-category generalization for RVFA."
        ),
    }
    print(f"Retained dataset size after screening: {len(df)} clips")
    for sp_name in ("train", "val", "test"):
        st = counts_map[sp_name]
        print(f"  {sp_name}: total={st['total']} | groups={st['unique_groups']} | categories={st['category']}")
    print(f"All 4 categories represented in each split: {all_categories_present}")
    if not all_categories_present:
        print(f"WARNING: Missing categories by split: {missing_cats_by_split}")
    (output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verified 300-video V3 dataset with dedup & group-aware splits.")
    parser.add_argument("--output-dir", type=Path, default=V3_DATA_DIR)
    parser.add_argument("--deepsafe-dir", type=Path, default=DATA_DIR / "deepsafe_lavdf")
    parser.add_argument("--max-total-gb", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ffmpeg-bin", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--create-splits", action="store_true")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    summary = build_v3_dataset(
        output_dir=args.output_dir,
        deepsafe_dir=args.deepsafe_dir,
        max_total_gb=args.max_total_gb,
        seed=args.seed,
        ffmpeg_bin=args.ffmpeg_bin,
        token=token,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(summary, indent=2))
    elif args.create_splits:
        sp = create_v3_splits(args.output_dir / "v3_manifest.csv", args.output_dir / "splits", seed=args.seed)
        print(json.dumps(sp, indent=2))


if __name__ == "__main__":
    main()

