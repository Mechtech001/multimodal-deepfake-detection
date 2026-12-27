"""Binary speech authenticity pretraining for our custom 3-block AudioBranch CNN."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

from src.config import (
    AUDIO_FEAT_DIM,
    DROPOUT,
    PreprocessingConfig,
    V2_AUDIO_DATA_DIR,
    V2_AUDIO_PRETRAIN_DIR,
)
from src.data_loader import compute_class_weights
from src.download_dataset import find_ffmpeg_binary
from src.model import AudioBranch
from src.preprocessing import compute_log_mel_spectrogram, extract_audio_window
from src.train import set_seed


class AudioPretrainModel(nn.Module):
    """Wraps the exact project 3-block AudioBranch with a temporary binary classifier head."""

    def __init__(self, out_dim: int = AUDIO_FEAT_DIM, dropout: float = DROPOUT) -> None:
        super().__init__()
        self.audio = AudioBranch(out_dim=out_dim)
        self.head = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 2),
        )

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        return self.head(self.audio(spec))


class AudioSpectrogramDataset(Dataset):
    """Reads precomputed or on-the-fly 128-bin log-mel spectrograms for binary speech pretraining."""

    def __init__(
        self,
        split_csv: str | Path,
        config: PreprocessingConfig,
        ffmpeg_bin: Optional[str] = None,
        spec_cache_dir: Optional[Path] = None,
    ) -> None:
        df = pd.read_csv(split_csv)
        if "status" in df.columns:
            df = df[df["status"] == "ok"].copy()
        self.df = df.reset_index(drop=True)
        self.config = config
        self.ffmpeg_bin = find_ffmpeg_binary(ffmpeg_bin)
        self.spec_cache_dir = spec_cache_dir
        if self.spec_cache_dir is not None:
            self.spec_cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        row = self.df.iloc[idx]
        sample_id = str(row["sample_id"])
        label = int(row["binary_label"])

        if self.spec_cache_dir is not None:
            cache_file = self.spec_cache_dir / f"{sample_id}.npy"
            if cache_file.is_file():
                spec_np = np.load(cache_file).astype(np.float32)
                return torch.from_numpy(spec_np), torch.tensor(label, dtype=torch.long), sample_id

        dur = float(row.get("duration_sec", 0.0) or 0.0)
        start_sec = max((dur - self.config.audio_window_sec) / 2.0, 0.0) if dur > self.config.audio_window_sec else 0.0
        wav, has_aud, _ = extract_audio_window(
            Path(str(row["filepath"])),
            start_sec=start_sec,
            config=self.config,
            ffmpeg_bin=self.ffmpeg_bin,
        )
        spec_np = compute_log_mel_spectrogram(wav, config=self.config, has_audio=has_aud)
        if self.spec_cache_dir is not None:
            np.save(self.spec_cache_dir / f"{sample_id}.npy", spec_np)
        return torch.from_numpy(spec_np), torch.tensor(label, dtype=torch.long), sample_id


def _eval_audio_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[float] = []

    with torch.no_grad():
        for spec, y, _ in loader:
            spec = spec.to(device)
            y = y.to(device)
            logits = model(spec)
            loss = criterion(logits, y)
            probs = torch.softmax(logits, dim=1)[:, 1]
            bs = int(y.shape[0])
            total_loss += float(loss.item()) * bs
            total_n += bs
            y_true.extend(y.cpu().tolist())
            y_pred.extend(torch.argmax(logits, dim=1).cpu().tolist())
            y_prob.extend(probs.cpu().tolist())

    auc = float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) >= 2 else None
    return {
        "loss": round(total_loss / max(total_n, 1), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "roc_auc": round(auc, 6) if auc is not None else None,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "samples": total_n,
    }


def pretrain_audio_branch(
    train_csv: Path,
    val_csv: Path,
    test_csv: Optional[Path] = None,
    output_dir: Path = V2_AUDIO_PRETRAIN_DIR,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 3e-4,
    weight_decay: float = 1e-3,
    patience: int = 6,
    seed: int = 42,
    device: Optional[str] = None,
    ffmpeg_bin: Optional[str] = None,
    cache_specs: bool = True,
) -> Dict[str, object]:
    """Pretrain the custom 3-block AudioBranch CNN on binary real/fake speech and save encoder weights."""
    t0 = time.time()
    set_seed(seed)
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = PreprocessingConfig()

    output_dir.mkdir(parents=True, exist_ok=True)
    spec_cache = (output_dir / "spec_cache") if cache_specs else None

    train_ds = AudioSpectrogramDataset(train_csv, cfg, ffmpeg_bin=ffmpeg_bin, spec_cache_dir=spec_cache)
    val_ds = AudioSpectrogramDataset(val_csv, cfg, ffmpeg_bin=ffmpeg_bin, spec_cache_dir=spec_cache)

    # Assert strict separation between pretraining train/val/test splits
    tr_ids = set(train_ds.df["sample_id"].astype(str))
    va_ids = set(val_ds.df["sample_id"].astype(str))
    assert not (tr_ids & va_ids), "Audio pretraining train/val overlap detected!"

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)

    model = AudioPretrainModel(out_dim=AUDIO_FEAT_DIM, dropout=DROPOUT).to(dev)
    weights = compute_class_weights(train_ds.df["binary_label"].tolist(), num_classes=2).to(dev)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.01)

    best_val_loss: Optional[float] = None
    best_epoch = 0
    best_val_metrics: Dict[str, object] = {}
    best_audio_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0
    history: List[Dict[str, object]] = []

    print(
        f"Pretraining 3-block AudioBranch | device={dev} | "
        f"train={len(train_ds)} | val={len(val_ds)} | epochs={epochs}"
    )

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for spec, y, _ in train_loader:
            if int(y.shape[0]) == 1:
                continue
            spec = spec.to(dev)
            y = y.to(dev)
            optimizer.zero_grad(set_to_none=True)
            logits = model(spec)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            bs = int(y.shape[0])
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs
        scheduler.step()

        val_metrics = _eval_audio_loader(model, val_loader, criterion, dev)
        tr_loss = round(tr_loss_sum / max(tr_n, 1), 6)
        improved = best_val_loss is None or float(val_metrics["loss"]) < best_val_loss - 1e-6

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": tr_loss,
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["accuracy"],
            "val_f1": val_metrics["f1"],
            "val_auc": val_metrics["roc_auc"],
            "epoch_sec": round(time.time() - ep_t0, 3),
        }
        history.append(row)
        marker = " *" if improved else ""
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | tr_loss={tr_loss:.4f} val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} val_auc={val_metrics['roc_auc']}{marker}"
        )

        if improved:
            best_val_loss = float(val_metrics["loss"])
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_audio_state = {k: v.detach().cpu().clone() for k, v in model.audio.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(f"Early stopping audio pretraining at epoch {epoch}.")
                break

    assert best_audio_state is not None, "Audio pretraining produced no checkpoint."
    model.audio.load_state_dict(best_audio_state)

    test_metrics: Optional[Dict[str, object]] = None
    if test_csv is not None and test_csv.is_file():
        test_ds = AudioSpectrogramDataset(test_csv, cfg, ffmpeg_bin=ffmpeg_bin, spec_cache_dir=spec_cache)
        te_ids = set(test_ds.df["sample_id"].astype(str))
        assert not (tr_ids & te_ids), "Audio pretraining train/test overlap detected!"
        assert not (va_ids & te_ids), "Audio pretraining val/test overlap detected!"
        test_loader = DataLoader(test_ds, batch_size=min(batch_size, len(test_ds)), shuffle=False)
        test_metrics = _eval_audio_loader(model, test_loader, criterion, dev)
        print(
            f"[Audio pretrain test] acc={test_metrics['accuracy']:.4f} "
            f"f1={test_metrics['f1']:.4f} macro_f1={test_metrics['macro_f1']:.4f} "
            f"auc={test_metrics['roc_auc']}"
        )

    weights_out = output_dir / "audio_branch_pretrained.pt"
    torch.save(
        {
            "format_version": "audio_branch_v1",
            "audio_dim": AUDIO_FEAT_DIM,
            "audio_branch_state_dict": best_audio_state,
            "preprocessing_config": {
                "audio_sample_rate": cfg.audio_sample_rate,
                "audio_window_sec": cfg.audio_window_sec,
                "n_mels": cfg.n_mels,
                "n_fft": cfg.n_fft,
                "hop_length": cfg.hop_length,
                "fmin": cfg.fmin,
                "fmax": cfg.fmax,
                "spec_frames": cfg.spec_frames,
            },
            "best_epoch": best_epoch,
            "best_val_metrics": best_val_metrics,
            "test_metrics": test_metrics,
            "train_csv": str(train_csv.resolve()),
            "val_csv": str(val_csv.resolve()),
            "test_csv": str(test_csv.resolve()) if test_csv else None,
            "seed": seed,
        },
        weights_out,
    )

    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        if history:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    summary = {
        "weights_path": str(weights_out.resolve()),
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (output_dir / "pretrain_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved pretrained AudioBranch weights -> {weights_out} ({summary['elapsed_sec']:.2f}s)")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain custom 3-block AudioBranch CNN on binary speech data.")
    parser.add_argument("--train-csv", type=Path, default=V2_AUDIO_DATA_DIR / "splits" / "train.csv")
    parser.add_argument("--val-csv", type=Path, default=V2_AUDIO_DATA_DIR / "splits" / "val.csv")
    parser.add_argument("--test-csv", type=Path, default=V2_AUDIO_DATA_DIR / "splits" / "test.csv")
    parser.add_argument("--output-dir", type=Path, default=V2_AUDIO_PRETRAIN_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--ffmpeg-bin", default=None)
    parser.add_argument("--no-spec-cache", action="store_true")
    args = parser.parse_args()

    pretrain_audio_branch(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        test_csv=args.test_csv,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
        ffmpeg_bin=args.ffmpeg_bin,
        cache_specs=not args.no_spec_cache,
    )


if __name__ == "__main__":
    main()

