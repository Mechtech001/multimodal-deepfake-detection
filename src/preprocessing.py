"""Video frame sampling, face cropping, synchronized multi-window audio/visual preprocessing, and caching."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import librosa
import numpy as np
import torch

from src.config import (
    CACHE_DIR,
    FFPP_VISUAL_MEAN,
    FFPP_VISUAL_REPO,
    FFPP_VISUAL_REVISION,
    FFPP_VISUAL_STD,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PreprocessingConfig,
    VISUAL_BACKEND_FFPP,
    VISUAL_BACKEND_TIMM,
    VISUAL_FEAT_DIM,
)
from src.download_dataset import find_ffmpeg_binary, find_ffprobe_binary, probe_media_streams


@dataclass
class PreprocessedSample:
    """In-memory result of preprocessing a single temporal window (or single-window clip)."""

    frame_tensor: torch.Tensor            # (T, 3, H, W), normalized float32
    spectrogram: torch.Tensor             # (1, n_mels, spec_frames), float32
    face_frames_rgb: List[np.ndarray]     # T uint8 RGB arrays (H, W, 3) for visualization
    face_detected_flags: List[bool]
    waveform: np.ndarray                  # 1D float32 mono waveform at sample_rate
    has_audio: bool
    window_start_sec: float
    window_end_sec: float
    duration_sec: float
    warnings: List[str] = field(default_factory=list)

    @property
    def faces_detected_count(self) -> int:
        return sum(1 for flag in self.face_detected_flags if flag)

    @property
    def fallback_frames_count(self) -> int:
        return sum(1 for flag in self.face_detected_flags if not flag)


@dataclass
class PreprocessedVideo:
    """In-memory synchronized multi-window representation of a full video clip.

    One video retains ONE video-level label; individual windows are never assigned labels.
    """

    frame_tensors: torch.Tensor                  # (W, T, 3, H, W), float32
    spectrograms: torch.Tensor                   # (W, 1, n_mels, spec_frames), float32
    windows: List[Tuple[float, float]]           # W (start_sec, end_sec) pairs
    has_audio_per_window: List[bool]             # length W
    face_frames_rgb: List[List[np.ndarray]]      # W x T uint8 RGB crops
    face_detected_flags: List[List[bool]]        # W x T booleans
    waveforms: List[np.ndarray]                  # W mono float32 waveforms
    duration_sec: float
    warnings: List[str] = field(default_factory=list)

    @property
    def num_windows(self) -> int:
        return len(self.windows)

    @property
    def has_audio(self) -> bool:
        return any(self.has_audio_per_window)

    @property
    def faces_detected_count(self) -> int:
        return sum(sum(1 for flag in flags if flag) for flags in self.face_detected_flags)

    @property
    def total_frames_count(self) -> int:
        return sum(len(flags) for flags in self.face_detected_flags)

    @property
    def fallback_frames_count(self) -> int:
        return self.total_frames_count - self.faces_detected_count

    def representative_window_index(self) -> int:
        """Index of the middle window for compact preview display."""
        return len(self.windows) // 2 if self.windows else 0


_HAAR_CACHE: Dict[str, Optional[cv2.CascadeClassifier]] = {}


def _get_face_cascade(detector_name: str = "haar_frontal") -> Optional[cv2.CascadeClassifier]:
    if detector_name == "none":
        return None
    if detector_name in _HAAR_CACHE:
        return _HAAR_CACHE[detector_name]
    xml_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    cascade = cv2.CascadeClassifier(xml_path)
    if cascade.empty():
        _HAAR_CACHE[detector_name] = None
    else:
        _HAAR_CACHE[detector_name] = cascade
    return _HAAR_CACHE[detector_name]


def resolve_timm_normalization(
    model_name: str,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Resolve exact input mean/std expected by a timm pretrained backbone."""
    try:
        import timm

        dummy = timm.create_model(model_name, pretrained=False, num_classes=0)
        cfg = timm.data.resolve_data_config({}, model=dummy)
        mean = tuple(float(x) for x in cfg.get("mean", IMAGENET_MEAN))
        std = tuple(float(x) for x in cfg.get("std", IMAGENET_STD))
        return mean, std  # type: ignore[return-value]
    except Exception:
        return IMAGENET_MEAN, IMAGENET_STD


def compute_temporal_window(
    duration_sec: float,
    window_sec: float,
    window_mode: str = "center",
) -> Tuple[float, float]:
    """Select a single temporal [start_sec, end_sec) window shared by video and audio."""
    duration = max(float(duration_sec), 0.0)
    win = max(float(window_sec), 0.01)
    if duration <= win:
        return 0.0, duration
    if window_mode == "start":
        return 0.0, win
    start = (duration - win) / 2.0
    return start, start + win


def compute_temporal_windows(
    duration_sec: float,
    window_sec: float,
    stride_sec: float = 3.0,
    window_mode: str = "multi",
    max_windows: int = 8,
) -> List[Tuple[float, float]]:
    """Compute synchronized [start_sec, end_sec) windows covering a clip.

    In ``multi`` mode, evenly spaced windows span ``[0, duration_sec]`` so that
    localized manipulations anywhere in the clip (beginning, middle, or end) are
    covered without near-duplicate tail overlap, capped at ``max_windows``.
    """
    duration = max(float(duration_sec), 0.0)
    win = max(float(window_sec), 0.01)
    if duration <= win:
        return [(0.0, duration)]

    if window_mode in ("center", "start"):
        return [compute_temporal_window(duration, win, window_mode=window_mode)]

    stride = max(float(stride_sec), 0.25)
    # Number of windows needed to cover [0, duration] at given stride
    n_needed = max(2, int(math.ceil(duration / stride)))
    n_windows = min(n_needed, max(1, int(max_windows)))
    if n_windows == 1:
        return [compute_temporal_window(duration, win, window_mode="center")]

    starts = np.linspace(0.0, duration - win, num=n_windows)
    return [(round(float(s), 4), round(float(s + win), 4)) for s in starts]


def center_square_crop(frame_rgb: np.ndarray, img_size: int) -> np.ndarray:
    """Documented fallback crop when no face is detected."""
    h, w = frame_rgb.shape[:2]
    side = min(h, w)
    y0 = max((h - side) // 2, 0)
    x0 = max((w - side) // 2, 0)
    crop = frame_rgb[y0 : y0 + side, x0 : x0 + side]
    return cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_AREA)


def crop_face_or_fallback(
    frame_rgb: np.ndarray,
    img_size: int,
    detector_name: str = "haar_frontal",
    margin: float = 0.25,
) -> Tuple[np.ndarray, bool]:
    """Detect the largest frontal face and crop with margin; fallback to center square crop."""
    cascade = _get_face_cascade(detector_name)
    if cascade is None:
        return center_square_crop(frame_rgb, img_size), False

    h, w = frame_rgb.shape[:2]
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    min_dim = max(24, int(min(h, w) * 0.12))
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_dim, min_dim),
    )
    if len(faces) == 0:
        return center_square_crop(frame_rgb, img_size), False

    x, y, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
    pad_x = int(round(fw * margin))
    pad_y = int(round(fh * margin))
    x0 = max(int(x) - pad_x, 0)
    y0 = max(int(y) - pad_y, 0)
    x1 = min(int(x + fw) + pad_x, w)
    y1 = min(int(y + fh) + pad_y, h)
    crop = frame_rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return center_square_crop(frame_rgb, img_size), False
    return cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_AREA), True


def normalize_frames(
    frames_rgb: List[np.ndarray],
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Convert list of (H, W, 3) uint8 RGB frames into normalized (T, 3, H, W) float32 tensor."""
    arr = np.stack(frames_rgb, axis=0).astype(np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 1, 3)
    arr = (arr - mean_arr) / std_arr
    arr = np.transpose(arr, (0, 3, 1, 2))
    return torch.from_numpy(np.ascontiguousarray(arr))


def _read_frames_for_indices(
    cap: cv2.VideoCapture,
    target_indices: List[int],
    all_frames_fallback: Optional[List[np.ndarray]],
) -> List[np.ndarray]:
    if all_frames_fallback is not None:
        return [all_frames_fallback[i] for i in target_indices]

    raw_bgr_frames: List[np.ndarray] = []
    for idx in target_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if ok and bgr is not None:
            raw_bgr_frames.append(bgr)

    if len(raw_bgr_frames) < len(target_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        target_set = set(target_indices)
        max_target = max(target_indices)
        seq_map: Dict[int, np.ndarray] = {}
        last_ok: Optional[np.ndarray] = None
        pos = 0
        while pos <= max_target:
            ok, bgr = cap.read()
            if not ok:
                break
            last_ok = bgr
            if pos in target_set:
                seq_map[pos] = bgr
            pos += 1
        raw_bgr_frames = []
        for idx in target_indices:
            if idx in seq_map:
                raw_bgr_frames.append(seq_map[idx])
            elif last_ok is not None:
                raw_bgr_frames.append(last_ok)

    return raw_bgr_frames


def _open_video_metadata(
    cap: cv2.VideoCapture, video_path: Path
) -> Tuple[float, int, float, Optional[List[np.ndarray]], List[str]]:
    warnings: List[str] = []
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    reported_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    all_frames_fallback: Optional[List[np.ndarray]] = None

    if reported_total <= 0 or fps <= 0:
        all_frames_fallback = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            all_frames_fallback.append(bgr)
        total_frames = len(all_frames_fallback)
        if total_frames == 0:
            raise ValueError(f"Video contains no decodable frames: {video_path}")
        if fps <= 0:
            fps = 25.0
            warnings.append("Missing FPS metadata; assumed 25.0 fps for window calculation.")
        duration = total_frames / fps
    else:
        total_frames = reported_total
        duration = total_frames / fps

    return fps, total_frames, duration, all_frames_fallback, warnings


def _crop_window_frames(
    raw_bgr_frames: List[np.ndarray],
    config: PreprocessingConfig,
    video_path: Path,
) -> Tuple[List[np.ndarray], List[bool], List[str]]:
    warnings: List[str] = []
    if not raw_bgr_frames:
        raise ValueError(f"Failed to decode any frames from video: {video_path}")

    frames_copy = list(raw_bgr_frames)
    if len(frames_copy) < config.frames_per_clip:
        warnings.append(
            f"Decoded {len(frames_copy)}/{config.frames_per_clip} frames; padded with last frame."
        )
        while len(frames_copy) < config.frames_per_clip:
            frames_copy.append(frames_copy[-1].copy())

    face_frames_rgb: List[np.ndarray] = []
    face_flags: List[bool] = []
    for bgr in frames_copy[: config.frames_per_clip]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        crop, detected = crop_face_or_fallback(
            rgb,
            img_size=config.img_size,
            detector_name=config.face_detector,
            margin=config.face_margin,
        )
        face_frames_rgb.append(crop)
        face_flags.append(detected)

    return face_frames_rgb, face_flags, warnings


def extract_window_frames(
    video_path: Path,
    config: PreprocessingConfig,
    window_start_sec: Optional[float] = None,
    window_end_sec: Optional[float] = None,
) -> Tuple[List[np.ndarray], List[bool], float, float, float, List[str]]:
    """Sample evenly spaced RGB face crops from a single temporal window."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    try:
        fps, total_frames, duration, all_frames_fallback, warnings = _open_video_metadata(cap, video_path)
        if window_start_sec is None or window_end_sec is None:
            start_sec, end_sec = compute_temporal_window(
                duration_sec=duration,
                window_sec=config.audio_window_sec,
                window_mode="center" if config.window_mode == "multi" else config.window_mode,
            )
        else:
            start_sec, end_sec = float(window_start_sec), float(window_end_sec)

        start_idx = max(0, min(int(round(start_sec * fps)), total_frames - 1))
        end_idx = max(start_idx, min(int(round(end_sec * fps)) - 1, total_frames - 1))
        target_indices = [int(round(i)) for i in np.linspace(start_idx, end_idx, num=config.frames_per_clip)]
        raw_bgr_frames = _read_frames_for_indices(cap, target_indices, all_frames_fallback)
        face_frames_rgb, face_flags, crop_warnings = _crop_window_frames(raw_bgr_frames, config, video_path)
        warnings.extend(crop_warnings)

        fallback_count = sum(1 for d in face_flags if not d)
        if fallback_count == len(face_flags):
            warnings.append(
                f"No face detected in any of {len(face_flags)} frames; used center-square crop fallback."
            )
        elif fallback_count > 0:
            warnings.append(
                f"Face detected in {len(face_flags) - fallback_count}/{len(face_flags)} frames; "
                f"used center-square crop fallback for {fallback_count} frame(s)."
            )

        return face_frames_rgb, face_flags, start_sec, end_sec, duration, warnings
    finally:
        cap.release()


def extract_audio_window(
    video_path: Path,
    start_sec: float,
    config: PreprocessingConfig,
    ffmpeg_bin: Optional[str] = None,
) -> Tuple[np.ndarray, bool, List[str]]:
    """Extract mono 16 kHz audio window using FFmpeg; return zeros on missing audio."""
    warnings: List[str] = []
    num_samples = config.audio_num_samples
    ffmpeg_path = find_ffmpeg_binary(ffmpeg_bin)
    if not ffmpeg_path:
        warnings.append("FFmpeg not found; returning silent zero waveform (has_audio=False).")
        return np.zeros(num_samples, dtype=np.float32), False, warnings

    cmd = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{max(float(start_sec), 0.0):.4f}",
        "-i",
        str(video_path),
        "-t",
        f"{float(config.audio_window_sec):.4f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(config.audio_sample_rate),
        "-f",
        "s16le",
        "-",
    ]

    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
    except Exception as exc:
        warnings.append(f"FFmpeg audio extraction failed ({exc}); using silent fallback.")
        return np.zeros(num_samples, dtype=np.float32), False, warnings

    if proc.returncode != 0 or not proc.stdout:
        stderr_txt = (proc.stderr or b"").decode("utf-8", errors="ignore").strip()
        if stderr_txt:
            warnings.append(f"Missing or unreadable audio stream ({stderr_txt[:140]}); using zero spectrogram.")
        else:
            warnings.append("No audio stream found in clip; using zero spectrogram.")
        return np.zeros(num_samples, dtype=np.float32), False, warnings

    pcm = np.frombuffer(proc.stdout, dtype=np.int16)
    if pcm.size == 0:
        warnings.append("Decoded empty audio track; using zero spectrogram.")
        return np.zeros(num_samples, dtype=np.float32), False, warnings

    wav = pcm.astype(np.float32) / 32768.0
    if wav.shape[0] < num_samples:
        wav = np.pad(wav, (0, num_samples - wav.shape[0]), mode="constant")
    elif wav.shape[0] > num_samples:
        wav = wav[:num_samples]
    return wav, True, warnings


def compute_log_mel_spectrogram(
    waveform: np.ndarray,
    config: PreprocessingConfig,
    has_audio: bool = True,
) -> np.ndarray:
    """Compute fixed-size 128-bin log-mel spectrogram shaped (1, n_mels, spec_frames)."""
    if not has_audio or waveform.size == 0 or not np.any(waveform):
        return np.zeros((1, config.n_mels, config.spec_frames), dtype=np.float32)

    mel = librosa.feature.melspectrogram(
        y=waveform.astype(np.float32),
        sr=config.audio_sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        n_mels=config.n_mels,
        fmin=config.fmin,
        fmax=config.fmax,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=1.0, top_db=80.0)
    norm_mel = np.clip((log_mel + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)

    t = norm_mel.shape[1]
    if t < config.spec_frames:
        norm_mel = np.pad(norm_mel, ((0, 0), (0, config.spec_frames - t)), mode="constant")
    elif t > config.spec_frames:
        norm_mel = norm_mel[:, : config.spec_frames]

    return norm_mel[np.newaxis, :, :]


def preprocess_video(
    video_path: str | Path,
    config: Optional[PreprocessingConfig] = None,
    ffmpeg_bin: Optional[str] = None,
) -> PreprocessedSample:
    """Run synchronized single-window preprocessing (kept for single-window tests/compatibility)."""
    cfg = config or PreprocessingConfig()
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    ffmpeg_path = find_ffmpeg_binary(ffmpeg_bin)
    ffprobe_bin = find_ffprobe_binary(ffmpeg_path)
    probe = probe_media_streams(path, ffmpeg_bin=ffmpeg_path, ffprobe_bin=ffprobe_bin)
    if not probe["has_video_stream"]:
        raise ValueError(f"Invalid or unreadable video stream: {path} ({probe.get('probe_error', '')})")

    probed_dur = float(probe["duration_sec"] or 0.0)
    w_mode = "center" if cfg.window_mode == "multi" else cfg.window_mode
    if probed_dur > 0:
        w_start, w_end = compute_temporal_window(probed_dur, cfg.audio_window_sec, w_mode)
    else:
        w_start, w_end = None, None

    face_frames_rgb, face_flags, start_sec, end_sec, vid_dur, vid_warnings = extract_window_frames(
        path, cfg, window_start_sec=w_start, window_end_sec=w_end
    )
    frame_tensor = normalize_frames(face_frames_rgb, mean=cfg.mean, std=cfg.std)

    waveform, has_audio, aud_warnings = extract_audio_window(
        path, start_sec=start_sec, config=cfg, ffmpeg_bin=ffmpeg_path
    )
    spec_np = compute_log_mel_spectrogram(waveform, config=cfg, has_audio=has_audio)
    spec_tensor = torch.from_numpy(spec_np)

    return PreprocessedSample(
        frame_tensor=frame_tensor,
        spectrogram=spec_tensor,
        face_frames_rgb=face_frames_rgb,
        face_detected_flags=face_flags,
        waveform=waveform,
        has_audio=has_audio,
        window_start_sec=start_sec,
        window_end_sec=end_sec,
        duration_sec=max(probed_dur, vid_dur),
        warnings=vid_warnings + aud_warnings,
    )


def preprocess_video_windows(
    video_path: str | Path,
    config: Optional[PreprocessingConfig] = None,
    ffmpeg_bin: Optional[str] = None,
) -> PreprocessedVideo:
    """Extract synchronized multi-window frames + audio spectrograms covering the full clip."""
    cfg = config or PreprocessingConfig()
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    ffmpeg_path = find_ffmpeg_binary(ffmpeg_bin)
    ffprobe_bin = find_ffprobe_binary(ffmpeg_path)
    probe = probe_media_streams(path, ffmpeg_bin=ffmpeg_path, ffprobe_bin=ffprobe_bin)
    if not probe["has_video_stream"]:
        raise ValueError(f"Invalid or unreadable video stream: {path} ({probe.get('probe_error', '')})")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path}")

    try:
        fps, total_frames, vid_dur, all_frames_fallback, warnings = _open_video_metadata(cap, path)
        duration = max(float(probe["duration_sec"] or 0.0), vid_dur)
        windows = compute_temporal_windows(
            duration_sec=duration,
            window_sec=cfg.audio_window_sec,
            stride_sec=cfg.window_stride_sec,
            window_mode=cfg.window_mode,
            max_windows=cfg.max_windows,
        )

        frame_tensors_list: List[torch.Tensor] = []
        spec_list: List[torch.Tensor] = []
        all_face_frames: List[List[np.ndarray]] = []
        all_face_flags: List[List[bool]] = []
        all_waveforms: List[np.ndarray] = []
        has_audio_per_win: List[bool] = []
        audio_warn_emitted = False

        for start_sec, end_sec in windows:
            start_idx = max(0, min(int(round(start_sec * fps)), total_frames - 1))
            end_idx = max(start_idx, min(int(round(end_sec * fps)) - 1, total_frames - 1))
            target_indices = [
                int(round(i)) for i in np.linspace(start_idx, end_idx, num=cfg.frames_per_clip)
            ]
            raw_bgr = _read_frames_for_indices(cap, target_indices, all_frames_fallback)
            faces_rgb, flags, crop_warns = _crop_window_frames(raw_bgr, cfg, path)
            warnings.extend(crop_warns)

            frame_tensors_list.append(normalize_frames(faces_rgb, mean=cfg.mean, std=cfg.std))
            all_face_frames.append(faces_rgb)
            all_face_flags.append(flags)

            wav, has_aud, aud_warns = extract_audio_window(
                path, start_sec=start_sec, config=cfg, ffmpeg_bin=ffmpeg_path
            )
            spec_np = compute_log_mel_spectrogram(wav, config=cfg, has_audio=has_aud)
            spec_list.append(torch.from_numpy(spec_np))
            all_waveforms.append(wav)
            has_audio_per_win.append(has_aud)
            if aud_warns and not audio_warn_emitted:
                warnings.extend(aud_warns)
                audio_warn_emitted = True
    finally:
        cap.release()

    total_frames_sampled = sum(len(f) for f in all_face_flags)
    total_faces = sum(sum(1 for flag in f if flag) for f in all_face_flags)
    fallback_total = total_frames_sampled - total_faces
    if fallback_total == total_frames_sampled:
        warnings.append(
            f"No face detected in any of {total_frames_sampled} sampled frames across {len(windows)} window(s); "
            "used center-square crop fallback."
        )
    elif fallback_total > 0:
        warnings.append(
            f"Face detected in {total_faces}/{total_frames_sampled} sampled frames across {len(windows)} window(s); "
            f"used center-square crop fallback for {fallback_total} frame(s)."
        )

    return PreprocessedVideo(
        frame_tensors=torch.stack(frame_tensors_list, dim=0),   # (W, T, 3, H, W)
        spectrograms=torch.stack(spec_list, dim=0),             # (W, 1, n_mels, spec_frames)
        windows=windows,
        has_audio_per_window=has_audio_per_win,
        face_frames_rgb=all_face_frames,
        face_detected_flags=all_face_flags,
        waveforms=all_waveforms,
        duration_sec=duration,
        warnings=warnings,
    )


def build_frozen_visual_encoder(
    model_name: str,
    device: torch.device,
    pretrained: bool = True,
    visual_backend: str = VISUAL_BACKEND_TIMM,
    ffpp_weights_path: Optional[str | Path] = None,
) -> Tuple[torch.nn.Module, Optional[str]]:
    """Create frozen visual feature extractor matching `visual_backend`.

    Returns ``(encoder, weights_sha256)``. Never silently falls back to random weights.
    """
    from src.model import build_visual_backbone

    encoder, sha256 = build_visual_backbone(
        visual_backend=visual_backend,
        visual_model_name=model_name,
        pretrained_visual=pretrained,
        freeze_visual=True,
        ffpp_weights_path=ffpp_weights_path,
    )
    return encoder.to(device), sha256


@torch.no_grad()
def extract_pooled_visual_feature(
    frame_tensor: torch.Tensor,
    visual_encoder: torch.nn.Module,
    device: torch.device,
) -> np.ndarray:
    """Run frozen visual backbone over (T, 3, H, W) frames and mean-pool to (1280,)."""
    x = frame_tensor.to(device)
    feats = visual_encoder(x)
    return feats.mean(dim=0).detach().cpu().numpy().astype(np.float32)


@torch.no_grad()
def extract_window_visual_features(
    frame_tensors: torch.Tensor,
    visual_encoder: torch.nn.Module,
    device: torch.device,
) -> np.ndarray:
    """Run frozen visual backbone over (W, T, 3, H, W) windows -> (W, 1280) float32."""
    w, t, c, h, width = frame_tensors.shape
    flat = frame_tensors.view(w * t, c, h, width).to(device)
    feats = visual_encoder(flat).view(w, t, -1).mean(dim=1)
    return feats.detach().cpu().numpy().astype(np.float32)


def get_cache_subdir(cache_root: Path, config: PreprocessingConfig) -> Path:
    return cache_root / config.fingerprint()


def cache_from_manifest(
    manifest_csv: Path,
    cache_root: Path = CACHE_DIR,
    config: Optional[PreprocessingConfig] = None,
    device: Optional[str] = None,
    ffmpeg_bin: Optional[str] = None,
    overwrite: bool = False,
    pretrained_visual: bool = True,
    max_samples: Optional[int] = None,
    ffpp_weights_path: Optional[str | Path] = None,
) -> Dict[str, object]:
    """Preprocess and cache per-window visual features + spectrograms per video.

    Cache fingerprint accounts for `visual_backend`, `visual_weights_id`, normalization,
    and windowing parameters so V1 and V2 caches can never collide.
    """
    from src.data_loader import load_manifest

    t0 = time.time()
    cfg = config or PreprocessingConfig()
    if cfg.visual_backend == VISUAL_BACKEND_FFPP:
        # Verified Xicor9 FF++ C23 preprocessing: Resize(224,224) + ToTensor() -> [0, 1]
        cfg.mean = FFPP_VISUAL_MEAN
        cfg.std = FFPP_VISUAL_STD
        if cfg.visual_weights_id == "imagenet":
            cfg.visual_weights_id = f"{FFPP_VISUAL_REPO}@{FFPP_VISUAL_REVISION[:8]}"
    else:
        mean, std = resolve_timm_normalization(cfg.timm_model_name)
        cfg.mean = mean
        cfg.std = std

    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    visual_encoder, visual_weights_sha = build_frozen_visual_encoder(
        cfg.timm_model_name,
        device=dev,
        pretrained=pretrained_visual,
        visual_backend=cfg.visual_backend,
        ffpp_weights_path=ffpp_weights_path,
    )
    if visual_weights_sha:
        cfg.visual_weights_id = f"{cfg.visual_backend}:{visual_weights_sha[:12]}"

    out_dir = get_cache_subdir(cache_root, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = out_dir / "cache_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "cache_format": "multi_window_v2",
                "config": cfg.to_dict(),
                "fingerprint": cfg.fingerprint(),
                "visual_backend": cfg.visual_backend,
                "visual_weights_id": cfg.visual_weights_id,
                "visual_weights_sha256": visual_weights_sha,
                "normalization_mean": list(cfg.mean),
                "normalization_std": list(cfg.std),
                "visual_feat_dim": VISUAL_FEAT_DIM,
                "pretrained_visual": pretrained_visual,
                "created_at_epoch": time.time(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    df = load_manifest(manifest_csv, only_ok=True)
    rows = df.to_dict(orient="records")
    if max_samples is not None and max_samples > 0:
        rows = rows[:max_samples]

    cached_count = 0
    skipped_existing = 0
    failed: List[Dict[str, str]] = []
    missing_audio_count = 0
    no_face_clips = 0
    window_counts: List[int] = []

    for idx, row in enumerate(rows, start=1):
        sample_id = str(row["sample_id"])
        cache_file = out_dir / f"{sample_id}.npz"
        if cache_file.exists() and not overwrite:
            skipped_existing += 1
            continue
        try:
            video = preprocess_video_windows(row["filepath"], config=cfg, ffmpeg_bin=ffmpeg_bin)
            vis_feats = extract_window_visual_features(video.frame_tensors, visual_encoder, dev)
            window_counts.append(video.num_windows)
            if not video.has_audio:
                missing_audio_count += 1
            if video.faces_detected_count == 0:
                no_face_clips += 1
            np.savez_compressed(
                cache_file,
                visual_features=vis_feats,                                             # (W, 1280)
                spectrograms=video.spectrograms.numpy().astype(np.float32),            # (W, 1, 128, 188)
                windows=np.asarray(video.windows, dtype=np.float32),                   # (W, 2)
                has_audio_per_window=np.asarray(video.has_audio_per_window, dtype=bool),
                has_audio=np.bool_(video.has_audio),
                faces_detected=np.int32(video.faces_detected_count),
                fallback_frames=np.int32(video.fallback_frames_count),
                num_windows=np.int32(video.num_windows),
                warnings_json=json.dumps(video.warnings),
            )
            cached_count += 1
        except Exception as exc:
            failed.append({"sample_id": sample_id, "filepath": str(row["filepath"]), "error": str(exc)})
            print(f"  [WARN] Failed to preprocess {sample_id} ({row.get('relative_path', '')}): {exc}")

        if idx == 50 and len(rows) > 50:
            elapsed_50 = time.time() - t0
            est_total = (elapsed_50 / 50.0) * len(rows)
            print(
                f"  [Benchmark] First 50 clips: {elapsed_50:.2f}s ({elapsed_50/50.0:.3f}s/clip) | "
                f"Estimated total for {len(rows)} clips: {est_total:.1f}s (~{est_total/60.0:.2f} min)"
            )
        if idx % 10 == 0 or idx == len(rows):
            print(
                f"  Processed {idx}/{len(rows)} clips "
                f"(cached={cached_count}, skipped={skipped_existing}, failed={len(failed)})"
            )

    elapsed = round(time.time() - t0, 2)
    report = {
        "cache_format": "multi_window_v2",
        "cache_dir": str(out_dir.resolve()),
        "fingerprint": cfg.fingerprint(),
        "visual_backend": cfg.visual_backend,
        "visual_weights_id": cfg.visual_weights_id,
        "visual_weights_sha256": visual_weights_sha,
        "normalization_mean": list(cfg.mean),
        "normalization_std": list(cfg.std),
        "window_mode": cfg.window_mode,
        "window_stride_sec": cfg.window_stride_sec,
        "max_windows": cfg.max_windows,
        "total_manifest_ok": len(rows),
        "cached_new": cached_count,
        "skipped_existing": skipped_existing,
        "failed_count": len(failed),
        "failed_samples": failed,
        "missing_audio_count": missing_audio_count,
        "no_face_detected_clips": no_face_clips,
        "window_stats": {
            "min_windows": int(min(window_counts)) if window_counts else 0,
            "mean_windows": round(float(np.mean(window_counts)), 2) if window_counts else 0.0,
            "max_windows": int(max(window_counts)) if window_counts else 0,
            "total_windows": int(sum(window_counts)) if window_counts else 0,
        },
        "elapsed_sec": elapsed,
    }
    (out_dir / "cache_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Cache ready: {out_dir} | window_stats={report['window_stats']} | elapsed={elapsed:.2f}s")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess and cache synchronized multi-window visual features and log-mel spectrograms."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="CSV manifest (e.g., data/splits/splits.csv).")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--device", default=None)
    parser.add_argument("--ffmpeg-bin", default=None)
    parser.add_argument("--window-mode", choices=("multi", "center", "start"), default="multi")
    parser.add_argument("--window-stride-sec", type=float, default=3.0)
    parser.add_argument("--max-windows", type=int, default=8)
    parser.add_argument("--visual-backend", choices=(VISUAL_BACKEND_TIMM, VISUAL_BACKEND_FFPP), default=VISUAL_BACKEND_TIMM)
    parser.add_argument("--ffpp-weights-path", type=Path, default=None)
    parser.add_argument("--face-detector", choices=("haar_frontal", "none"), default="haar_frontal")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true", help="Skip downloading weights (offline tests only).")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    cfg = PreprocessingConfig(
        visual_backend=args.visual_backend,
        visual_weights_id=(
            f"{FFPP_VISUAL_REPO}@{FFPP_VISUAL_REVISION[:8]}"
            if args.visual_backend == VISUAL_BACKEND_FFPP
            else "imagenet"
        ),
        window_mode=args.window_mode,
        window_stride_sec=args.window_stride_sec,
        max_windows=args.max_windows,
        face_detector=args.face_detector,
    )
    cache_from_manifest(
        manifest_csv=args.manifest,
        cache_root=args.cache_dir,
        config=cfg,
        device=args.device,
        ffmpeg_bin=args.ffmpeg_bin,
        overwrite=args.overwrite,
        pretrained_visual=not args.no_pretrained,
        max_samples=args.max_samples,
        ffpp_weights_path=args.ffpp_weights_path,
    )


if __name__ == "__main__":
    main()
