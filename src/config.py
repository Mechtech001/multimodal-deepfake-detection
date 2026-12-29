"""Central configuration, label mappings, and shared constants."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

# Repository paths (V1 preserved; V2 writes to outputs_v2/)
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OUTPUTS_DIR = REPO_ROOT / "outputs"
CACHE_DIR = OUTPUTS_DIR / "cache"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
RESULTS_DIR = OUTPUTS_DIR / "results"

V1_BACKUP_DIR = REPO_ROOT / "outputs_v1"
V2_OUTPUTS_DIR = REPO_ROOT / "outputs_v2"
V2_CACHE_DIR = V2_OUTPUTS_DIR / "cache"
V2_CHECKPOINTS_DIR = V2_OUTPUTS_DIR / "checkpoints"
V2_RESULTS_DIR = V2_OUTPUTS_DIR / "results"
V2_AUDIO_DATA_DIR = DATA_DIR / "deepsafe_audio"
V2_AUDIO_PRETRAIN_DIR = V2_OUTPUTS_DIR / "audio_pretrain"

V3_OUTPUTS_DIR = REPO_ROOT / "outputs_v3"
V3_CACHE_DIR = V3_OUTPUTS_DIR / "cache"
V3_CHECKPOINTS_DIR = V3_OUTPUTS_DIR / "checkpoints"
V3_RESULTS_DIR = V3_OUTPUTS_DIR / "results"
V3_DATA_DIR = DATA_DIR / "v3_lavdf"
V3_CANDIDATE_REPO = "HasiniSachintha/lav-df-ds"
V3_TARGET_COUNTS: Dict[str, int] = {
    "RVRA": 98,
    "FVRA": 97,
    "RVFA": 8,
    "FVFA": 97,
}

# Visual encoder backends
VISUAL_BACKEND_TIMM = "timm_imagenet"
VISUAL_BACKEND_FFPP = "torchvision_ffpp_c23"

# Verified Hugging Face FF++ C23 EfficientNet-B0 checkpoint (torchvision architecture)
FFPP_VISUAL_REPO = "Xicor9/efficientnet-b0-ffpp-c23"
FFPP_VISUAL_FILENAME = "efficientnet_b0_ffpp_c23.pth"
FFPP_VISUAL_REVISION = "21aebf2d1c8a7ba85eb61734884c50c877c38ea3"
FFPP_VISUAL_LICENSE_NOTE = (
    "Xicor9/efficientnet-b0-ffpp-c23 carries YAML tag license:mit; README prose specifies "
    "strictly research and educational use only under upstream FaceForensics++ dataset terms."
)
# Verified from Xicor9 README: Resize((224,224)) + ToTensor() -> [0.0, 1.0] (NO ImageNet mean/std)
FFPP_VISUAL_MEAN: Tuple[float, float, float] = (0.0, 0.0, 0.0)
FFPP_VISUAL_STD: Tuple[float, float, float] = (1.0, 1.0, 1.0)

# Audio pretraining sources from siddharthksah/DeepSafe-benchmark
# SINGLE-SOURCE (ASVspoof 2019 LA only, ODC-By) by default to eliminate dataset-source
# shortcut leakage (mixing LibriSpeech/LJSpeech/VCTK real speech with ASVspoof-only fake
# speech lets the CNN classify recording conditions instead of deepfake artifacts).
# Format: folder -> (binary_label, max_samples, source_name, license_name)
DEEPSAFE_AUDIO_REAL_SOURCES: Dict[str, Tuple[int, int, str, str]] = {
    "audio/real/asvspoof": (0, 167, "ASVspoof 2019 LA (real)", "ODC-By"),
}

# 19 ASVspoof 2019 LA spoofing attack types (A01-A19), ODC-By license -> 167 total
# Balanced 1:1 with the 167 genuine ASVspoof 2019 LA clips available in DeepSafe-benchmark.
DEEPSAFE_AUDIO_FAKE_SOURCES: Dict[str, Tuple[int, int, str, str]] = {
    f"audio/fake/asvspoof_A{i:02d}": (
        1,
        9 if i <= 15 else 8,
        f"ASVspoof 2019 LA (A{i:02d})",
        "ODC-By",
    )
    for i in range(1, 20)
}

# Optional extra real sources (NOT used by default — opt-in only with leakage warning)
DEEPSAFE_AUDIO_OPTIONAL_EXTRA_REAL_SOURCES: Dict[str, Tuple[int, int, str, str]] = {
    "audio/real/librispeech": (0, 100, "LibriSpeech", "CC BY 4.0"),
    "audio/real/ljspeech": (0, 67, "LJSpeech", "Public Domain"),
    "audio/real/vctk": (0, 66, "VCTK", "CC BY 4.0"),
}

# Hugging Face dataset configuration
HF_DATASET_REPO = "siddharthksah/DeepSafe-benchmark"
HF_DATASET_TYPE = "dataset"
LAVDF_LICENSE_NOTE = (
    "LAV-DF subset is subject to the original LAV-DF license terms "
    "(Creative Commons Attribution-NonCommercial 4.0 International, CC BY-NC 4.0): "
    "academic/non-commercial research use only with attribution to the original authors."
)

# Subset path -> (binary_label, category_label, category_name, expected_count)
# binary: 0 = real, 1 = fake
# category: 0 = RVRA, 1 = FVRA, 2 = RVFA, 3 = FVFA
DEEPSAFE_SUBSETS: Dict[str, Tuple[int, int, str, int]] = {
    "video/real/lavdf": (0, 0, "RVRA", 50),
    "video/fake/lavdf_video": (1, 1, "FVRA", 8),
    "video/fake/lavdf_audio": (1, 2, "RVFA", 8),
    "video/fake/lavdf_both": (1, 3, "FVFA", 8),
}

# FakeAVCeleb folder mapping (preserved for backward compatibility)
CATEGORIES: Dict[str, Tuple[int, int]] = {
    "RealVideo-RealAudio": (0, 0),
    "FakeVideo-RealAudio": (1, 1),
    "RealVideo-FakeAudio": (1, 2),
    "FakeVideo-FakeAudio": (1, 3),
}

BINARY_ID_TO_NAME: Dict[int, str] = {0: "Real", 1: "Fake"}
CATEGORY_ID_TO_NAME: Dict[int, str] = {
    0: "RVRA",
    1: "FVRA",
    2: "RVFA",
    3: "FVFA",
}
CATEGORY_NAME_TO_ID: Dict[str, int] = {v: k for k, v in CATEGORY_ID_TO_NAME.items()}
CATEGORY_DESCRIPTIONS: Dict[int, str] = {
    0: "Real Video, Real Audio",
    1: "Fake Video, Real Audio",
    2: "Real Video, Fake Audio",
    3: "Fake Video, Fake Audio",
}
CATEGORY_TO_BINARY: Dict[int, int] = {0: 0, 1: 1, 2: 1, 3: 1}
# Auxiliary modality-specific supervision targets:
# RVRA=(0,0), FVRA=(1,0), RVFA=(0,1), FVFA=(1,1)
CATEGORY_TO_VISUAL_LABEL: Dict[int, int] = {0: 0, 1: 1, 2: 0, 3: 1}
CATEGORY_TO_AUDIO_LABEL: Dict[int, int] = {0: 0, 1: 0, 2: 1, 3: 1}

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")

# Visual preprocessing defaults
DEFAULT_TIMM_MODEL = "efficientnet_b0"
IMG_SIZE = 224
FRAMES_PER_CLIP = 8
VISUAL_FEAT_DIM = 1280
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# Audio preprocessing defaults
AUDIO_SAMPLE_RATE = 16000
AUDIO_WINDOW_SEC = 3.0
AUDIO_NUM_SAMPLES = int(AUDIO_SAMPLE_RATE * AUDIO_WINDOW_SEC)  # 48000
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 256
FMIN = 20.0
FMAX = 8000.0
SPEC_FRAMES = (AUDIO_NUM_SAMPLES // HOP_LENGTH) + 1  # 188 for 48000 / 256 + 1

# Model defaults
AUDIO_FEAT_DIM = 256
FUSED_DIM = 256
DROPOUT = 0.3

# Manifest schema (shared by DeepSafe LAV-DF, FakeAVCeleb, and custom datasets)
MANIFEST_COLUMNS = [
    "sample_id",
    "filepath",
    "relative_path",
    "dataset_source",
    "subset_folder",
    "binary_label",
    "category_label",
    "category_name",
    "group_id",
    "has_video_stream",
    "has_audio_stream",
    "duration_sec",
    "fps",
    "width",
    "height",
    "frame_count",
    "file_size_bytes",
    "sha256",
    "status",
    "exclusion_reason",
]

LABEL_MAPPING = {
    "binary": {str(k): v for k, v in BINARY_ID_TO_NAME.items()},
    "category": {str(k): v for k, v in CATEGORY_ID_TO_NAME.items()},
    "category_descriptions": {str(k): v for k, v in CATEGORY_DESCRIPTIONS.items()},
    "category_to_binary": {str(k): v for k, v in CATEGORY_TO_BINARY.items()},
}


@dataclass
class PreprocessingConfig:
    """Serializable preprocessing specification stored in caches and checkpoints."""

    visual_backend: str = VISUAL_BACKEND_TIMM
    visual_weights_id: str = "imagenet"
    timm_model_name: str = DEFAULT_TIMM_MODEL
    img_size: int = IMG_SIZE
    frames_per_clip: int = FRAMES_PER_CLIP
    mean: Tuple[float, float, float] = IMAGENET_MEAN
    std: Tuple[float, float, float] = IMAGENET_STD
    face_detector: str = "haar_frontal"
    face_margin: float = 0.25
    window_mode: str = "multi"  # "multi" | "center" | "start"
    window_stride_sec: float = AUDIO_WINDOW_SEC
    max_windows: int = 8
    audio_sample_rate: int = AUDIO_SAMPLE_RATE
    audio_window_sec: float = AUDIO_WINDOW_SEC
    n_mels: int = N_MELS
    n_fft: int = N_FFT
    hop_length: int = HOP_LENGTH
    fmin: float = FMIN
    fmax: float = FMAX
    spec_frames: int = SPEC_FRAMES

    @property
    def audio_num_samples(self) -> int:
        return int(round(self.audio_sample_rate * self.audio_window_sec))

    def to_dict(self) -> Dict:
        data = asdict(self)
        data["mean"] = list(self.mean)
        data["std"] = list(self.std)
        return data

    @classmethod
    def from_dict(cls, data: Dict) -> "PreprocessingConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if "mean" in filtered:
            filtered["mean"] = tuple(float(x) for x in filtered["mean"])
        if "std" in filtered:
            filtered["std"] = tuple(float(x) for x in filtered["std"])
        return cls(**filtered)

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:12]


def get_v2_preprocessing_config(
    window_mode: str = "multi",
    window_stride_sec: float = AUDIO_WINDOW_SEC,
    max_windows: int = 8,
    face_detector: str = "haar_frontal",
    visual_weights_id: Optional[str] = None,
) -> PreprocessingConfig:
    """Return V2 preprocessing config matched to Xicor9/efficientnet-b0-ffpp-c23 ([0, 1] RGB)."""
    weights_id = visual_weights_id or f"{FFPP_VISUAL_REPO}@{FFPP_VISUAL_REVISION[:8]}"
    return PreprocessingConfig(
        visual_backend=VISUAL_BACKEND_FFPP,
        visual_weights_id=weights_id,
        timm_model_name=DEFAULT_TIMM_MODEL,
        mean=FFPP_VISUAL_MEAN,
        std=FFPP_VISUAL_STD,
        face_detector=face_detector,
        window_mode=window_mode,
        window_stride_sec=window_stride_sec,
        max_windows=max_windows,
    )

