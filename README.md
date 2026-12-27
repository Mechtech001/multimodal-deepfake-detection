# Deep Learning Based Multimodal Deepfake Detection

**IIIT Ranchi Minor Project (7th Semester, Dept. of CSE)**  
By Aditya Sharma (2023UG1063) & Swyam Gupta (2023UG1116)  
Supervisor: Dr. Dhiran Kumar Mahto

A two-branch audio-visual deepfake detector using PyTorch and `timm`:
- **Visual branch:** ImageNet-pretrained `efficientnet_b0` (frozen by default) over 8 RGB face crops (224×224, `timm` normalization), mean-pooled into a 1280-dim vector. Face detection uses OpenCV Haar cascade with a documented center-square crop fallback.
- **Audio branch:** FFmpeg mono 16 kHz audio from the corresponding 3-second temporal window, converted into a 128-bin log-mel spectrogram `(1, 128, 188)` (scaled `[0, 1]` with `ref=1.0`, `top_db=80`), encoded by a 3-block CNN (Conv-BN-ReLU-Pool × 2 + Conv-BN-ReLU-AdaptiveAvgPool + Linear) into a 256-dim vector. Missing audio produces an explicit zero spectrogram and warning.
- **Fusion & dual heads:** Concatenate `1280 + 256` features → `Linear(1536, 256) → ReLU → Dropout(0.3)` →
  - Binary head: `2` logits (`0 = Real`, `1 = Fake`)
  - Category head: `4` logits (`0 = RVRA`, `1 = FVRA`, `2 = RVFA`, `3 = FVFA`)
- **Loss:** Weighted or unweighted `CrossEntropyLoss` for both heads.
- **Unimodal baselines:** Separate `VisualOnlyDetector` and `AudioOnlyDetector` models with independently trained projection and dual heads.

## Project Structure

```text
├── app.py                         # Streamlit web UI for real checkpoint inference
├── notebooks/
│   └── training_colab.ipynb       # End-to-end Google Colab training & export notebook
├── requirements.txt               # Pinned compatible dependencies
├── src/
│   ├── __init__.py
│   ├── config.py                  # Shared constants, label mappings, PreprocessingConfig
│   ├── download_dataset.py        # Selective HF download + CSV manifest builder + stream probe
│   ├── preprocessing.py           # Synchronized video/audio windows, face crop, spectrograms, caching
│   ├── data_loader.py             # Manifest loader, stratified/grouped splits, PyTorch Datasets
│   ├── model.py                   # AudioBranch, MultimodalDetector, VisualOnly & AudioOnly baselines
│   ├── train.py                   # Full training loop (AdamW, cosine LR, early stopping, checkpointing)
│   ├── evaluate.py                # Held-out test evaluation, confusion matrices, head consistency, plots
│   └── predict.py                 # Strict checkpoint loading and genuine inference API/CLI
└── tests/
    └── test_pipeline.py           # Unit and acceptance tests
```

## Dataset & License Terms

Default subset: **`siddharthksah/DeepSafe-benchmark`** on Hugging Face, selecting **only**:
- `video/real/lavdf` (`0 = RVRA`, expected 50 clips)
- `video/fake/lavdf_video` (`1 = FVRA`, expected 8 clips)
- `video/fake/lavdf_audio` (`2 = RVFA`, expected 8 clips)
- `video/fake/lavdf_both` (`3 = FVFA`, expected 8 clips)

**LAV-DF License:** The LAV-DF dataset is governed by **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** — academic/non-commercial research use only, with proper attribution to the original LAV-DF authors.

**Arbitrary larger datasets:** Any dataset (including FakeAVCeleb v1.2 or full LAV-DF) can use the exact same pipeline via `data/manifest.csv`. Use `--from-local --layout fakeavceleb` with `src/download_dataset.py`.

## Known Limitations

- **Small benchmark subset (~74 clips):** Held-out evaluation metrics on the DeepSafe LAV-DF subset have high variance and should not be equated with full-benchmark performance reported in literature.
- **Leakage uncertainty:** If identity/source `group_id` metadata is absent for clips in the Hugging Face subset, `create_splits()` falls back to deterministic stratified splitting and explicitly discloses that speaker/source overlap cannot be ruled out.
- **Class imbalance:** Real (50) vs each fake category (8/8/8) is imbalanced; `train.py` enables inverse-frequency class weights by default (plus optional `--weighted-sampler`).
- **Face detector fallback:** OpenCV Haar cascade may miss profile or occluded faces; affected frames fall back to a centered square crop and are logged in warnings and metadata.

## Setup (Windows / Linux)

```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate

pip install -r requirements.txt
```

FFmpeg is required for audio extraction. `src/download_dataset.py` searches `PATH`, common Windows paths (including `C:\MediaToolkit\ffmpeg.exe`), and `imageio-ffmpeg` fallback automatically; you can also pass `--ffmpeg-bin <path>`.

## End-to-End Commands

### 1. Selectively download dataset & build manifest
```bash
python -m src.download_dataset --output-dir data/deepsafe_lavdf --manifest data/manifest.csv --summary data/manifest_summary.json
```
To inspect remote file counts without downloading:
```bash
python -m src.download_dataset --dry-run
```
For an existing local FakeAVCeleb directory:
```bash
python -m src.download_dataset --from-local --layout fakeavceleb --output-dir data/FakeAVCeleb_v1.2 --manifest data/manifest.csv
```

### 2. Split BEFORE preprocessing
```bash
python -m src.data_loader --manifest data/manifest.csv --output-dir data/splits --val-ratio 0.2 --test-ratio 0.2 --seed 42
```

### 3. Preprocess & cache frozen visual features + spectrograms
```bash
python -m src.preprocessing --manifest data/splits/splits.csv --cache-dir outputs/cache
```
Note the printed cache subdirectory (e.g., `outputs/cache/<fingerprint>`).

### 4. Train fused model and unimodal baselines
```bash
python -m src.train --train-csv data/splits/train.csv --val-csv data/splits/val.csv --cache-dir outputs/cache/<fingerprint> --modality multimodal --output-dir outputs/checkpoints/multimodal --epochs 15 --batch-size 8 --lr 1e-4

python -m src.train --train-csv data/splits/train.csv --val-csv data/splits/val.csv --cache-dir outputs/cache/<fingerprint> --modality visual --output-dir outputs/checkpoints/visual --epochs 15 --batch-size 8 --lr 1e-4

python -m src.train --train-csv data/splits/train.csv --val-csv data/splits/val.csv --cache-dir outputs/cache/<fingerprint> --modality audio --output-dir outputs/checkpoints/audio --epochs 15 --batch-size 8 --lr 1e-4
```

### 5. Evaluate on held-out test split
```bash
python -m src.evaluate --test-csv data/splits/test.csv --cache-dir outputs/cache/<fingerprint> \
  --visual-ckpt outputs/checkpoints/visual/best_model.pt \
  --audio-ckpt outputs/checkpoints/audio/best_model.pt \
  --multimodal-ckpt outputs/checkpoints/multimodal/best_model.pt \
  --output-dir outputs/results
```

### 6. CLI inference on a video
```bash
python -m src.predict --checkpoint outputs/checkpoints/multimodal/best_model.pt --video path/to/clip.mp4
```

### 7. Launch Streamlit UI
```bash
streamlit run app.py
```

### 8. Run automated acceptance tests
```bash
pytest -v
```
