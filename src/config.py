"""Central configuration, label mappings, and shared constants."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

# Repository paths
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OUTPUTS_DIR = REPO_ROOT / "outputs"
CACHE_DIR = OUTPUTS_DIR / "cache"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
RESULTS_DIR = OUTPUTS_DIR / "results"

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

