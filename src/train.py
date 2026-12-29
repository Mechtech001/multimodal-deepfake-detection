"""Complete training pipeline for multimodal, visual-only, and audio-only detectors."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from src.config import (
    CATEGORY_TO_AUDIO_LABEL,
    CATEGORY_TO_VISUAL_LABEL,
    CHECKPOINTS_DIR,
    DATA_DIR,
    DEFAULT_TIMM_MODEL,
    DROPOUT,
    FFPP_VISUAL_REPO,
    FFPP_VISUAL_REVISION,
    FUSED_DIM,
    LABEL_MAPPING,
    PreprocessingConfig,
    VISUAL_BACKEND_FFPP,
    VISUAL_BACKEND_TIMM,
)
from src.data_loader import (
    CachedMultimodalDataset,
    RawMultimodalDataset,
    collate_multimodal_batch,
    compute_class_weights,
    load_manifest,
    make_weighted_sampler,
)
from src.model import build_model, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def safe_binary_auc(y_true: List[int], y_prob: List[float]) -> Optional[float]:
    if len(set(y_true)) < 2:
        return None
    try:
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return None


def forward_batch(
    model: nn.Module,
    batch: Dict[str, object],
    modality: str,
    device: torch.device,
    use_cache: bool,
    window_agg: str = "mean",
    return_aux: bool = False,
):
    window_mask = batch.get("window_mask")
    mask_dev = window_mask.to(device) if isinstance(window_mask, torch.Tensor) else None

    if modality == "audio":
        spec = batch["spectrogram"].to(device)  # type: ignore[attr-defined]
        out = model(spec, window_mask=mask_dev, window_agg=window_agg)
        return (*out, None, None) if return_aux else out

    vis_key = "visual_features" if use_cache else "frames"
    vis = batch[vis_key].to(device)  # type: ignore[attr-defined]
    if modality == "visual":
        out = model(vis, window_mask=mask_dev, window_agg=window_agg)
        return (*out, None, None) if return_aux else out

    spec = batch["spectrogram"].to(device)  # type: ignore[attr-defined]
    if return_aux and hasattr(model, "forward_with_aux"):
        return model.forward_with_aux(vis, spec, window_mask=mask_dev, window_agg=window_agg)
    out = model(vis, spec, window_mask=mask_dev, window_agg=window_agg)
    return (*out, None, None) if return_aux else out


def _category_to_aux_targets(y_cat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map 4-class category IDs to (visual_binary, audio_binary) supervision targets."""
    vis_map = torch.tensor([CATEGORY_TO_VISUAL_LABEL[i] for i in range(4)], device=y_cat.device, dtype=torch.long)
    aud_map = torch.tensor([CATEGORY_TO_AUDIO_LABEL[i] for i in range(4)], device=y_cat.device, dtype=torch.long)
    return vis_map[y_cat], aud_map[y_cat]


def tune_binary_threshold(
    y_true: List[int], y_prob: List[float]
) -> Dict[str, object]:
    """Select binary decision threshold on VALIDATION probabilities maximizing macro F1."""
    if len(set(y_true)) < 2 or not y_prob:
        return {"best_threshold": 0.5, "val_macro_f1_at_threshold": None, "val_macro_f1_at_0_5": None}
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    f1_default = float(f1_score(y_arr, (p_arr >= 0.5).astype(int), average="macro", zero_division=0))
    best_t = 0.5
    best_f1 = f1_default
    for t in np.linspace(0.05, 0.95, num=91):
        preds = (p_arr >= t).astype(int)
        score = float(f1_score(y_arr, preds, average="macro", zero_division=0))
        if score > best_f1 + 1e-9 or (abs(score - best_f1) <= 1e-9 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_f1 = score
            best_t = float(t)
    return {
        "best_threshold": round(best_t, 4),
        "val_macro_f1_at_threshold": round(best_f1, 6),
        "val_macro_f1_at_0_5": round(f1_default, 6),
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    modality: str,
    device: torch.device,
    use_cache: bool,
    criterion_bin: nn.Module,
    criterion_cat: nn.Module,
    binary_loss_weight: float,
    category_loss_weight: float,
    window_agg: str = "mean",
    optimizer: Optional[torch.optim.Optimizer] = None,
    use_aux_heads: bool = False,
    criterion_aux_vis: Optional[nn.Module] = None,
    criterion_aux_aud: Optional[nn.Module] = None,
    aux_visual_weight: float = 0.5,
    aux_audio_weight: float = 0.5,
) -> Dict[str, object]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_bin_loss = 0.0
    total_cat_loss = 0.0
    total_aux_loss = 0.0
    total_samples = 0

    y_bin_true: List[int] = []
    y_bin_pred: List[int] = []
    y_bin_prob: List[float] = []
    y_cat_true: List[int] = []
    y_cat_pred: List[int] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in loader:
            y_bin = batch["binary_label"].to(device)    # type: ignore[attr-defined]
            y_cat = batch["category_label"].to(device)  # type: ignore[attr-defined]
            bs = int(y_bin.shape[0])

            # Avoid BatchNorm failure on tiny last batch of size 1
            if is_train and bs == 1:
                continue

            logits_bin, logits_cat, aux_vis, aux_aud = forward_batch(
                model, batch, modality, device, use_cache, window_agg=window_agg, return_aux=True
            )
            loss_bin = criterion_bin(logits_bin, y_bin)
            loss_cat = criterion_cat(logits_cat, y_cat)
            loss = binary_loss_weight * loss_bin + category_loss_weight * loss_cat
            loss_aux_val = 0.0
            if use_aux_heads and aux_vis is not None and aux_aud is not None:
                y_vis, y_aud = _category_to_aux_targets(y_cat)
                l_v = (criterion_aux_vis or criterion_bin)(aux_vis, y_vis)
                l_a = (criterion_aux_aud or criterion_bin)(aux_aud, y_aud)
                loss_aux = aux_visual_weight * l_v + aux_audio_weight * l_a
                loss = loss + loss_aux
                loss_aux_val = float(loss_aux.item())

            if is_train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=5.0
                )
                optimizer.step()

            total_loss += float(loss.item()) * bs
            total_bin_loss += float(loss_bin.item()) * bs
            total_cat_loss += float(loss_cat.item()) * bs
            total_aux_loss += loss_aux_val * bs
            total_samples += bs

            probs_bin = torch.softmax(logits_bin.detach(), dim=1)[:, 1].cpu().tolist()
            preds_bin = torch.argmax(logits_bin.detach(), dim=1).cpu().tolist()
            preds_cat = torch.argmax(logits_cat.detach(), dim=1).cpu().tolist()

            y_bin_true.extend(y_bin.detach().cpu().tolist())
            y_bin_pred.extend(preds_bin)
            y_bin_prob.extend(probs_bin)
            y_cat_true.extend(y_cat.detach().cpu().tolist())
            y_cat_pred.extend(preds_cat)

    if total_samples == 0:
        raise RuntimeError("No samples processed in epoch (check batch size and dataset size).")

    return {
        "loss": total_loss / total_samples,
        "bin_loss": total_bin_loss / total_samples,
        "cat_loss": total_cat_loss / total_samples,
        "aux_loss": total_aux_loss / total_samples,
        "bin_acc": float(accuracy_score(y_bin_true, y_bin_pred)),
        "bin_f1": float(f1_score(y_bin_true, y_bin_pred, zero_division=0)),
        "bin_macro_f1": float(f1_score(y_bin_true, y_bin_pred, average="macro", zero_division=0)),
        "bin_auc": safe_binary_auc(y_bin_true, y_bin_prob),
        "cat_acc": float(accuracy_score(y_cat_true, y_cat_pred)),
        "cat_macro_f1": float(f1_score(y_cat_true, y_cat_pred, average="macro", zero_division=0)),
        "samples": total_samples,
        "_y_bin_true": y_bin_true,
        "_y_bin_prob": y_bin_prob,
    }


def _resolve_cache_meta(cache_dir: Path) -> Tuple[PreprocessingConfig, Dict]:
    meta_path = cache_dir / "cache_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg = PreprocessingConfig.from_dict(meta.get("config", {}))
        return cfg, meta
    return PreprocessingConfig(), {}


def _pick_monitor_score(
    metrics: Dict[str, object], monitor: str
) -> Tuple[float, bool]:
    if monitor == "val_auc":
        auc = metrics.get("bin_auc")
        if auc is not None:
            return float(auc), True
        return float(metrics["loss"]), False
    if monitor == "val_cat_f1":
        return float(metrics["cat_macro_f1"]), True
    if monitor == "val_bin_f1":
        return float(metrics["bin_f1"]), True
    return float(metrics["loss"]), False


def train_model(
    train_csv: Path,
    val_csv: Path,
    output_dir: Path,
    cache_dir: Optional[Path] = None,
    modality: str = "multimodal",
    epochs: int = 15,
    batch_size: int = 8,
    lr: float = 1e-4,
    weight_decay: float = 0.05,
    dropout: float = DROPOUT,
    out_dim: int = FUSED_DIM,
    binary_loss_weight: float = 1.0,
    category_loss_weight: float = 1.0,
    use_class_weights: bool = True,
    use_weighted_sampler: bool = False,
    window_agg: str = "mean",
    patience: int = 5,
    monitor: str = "val_loss",
    seed: int = 42,
    device: Optional[str] = None,
    num_workers: int = 0,
    freeze_visual: bool = True,
    pretrained_visual: bool = True,
    visual_model_name: str = DEFAULT_TIMM_MODEL,
    visual_backend: Optional[str] = None,
    ffpp_weights_path: Optional[Path] = None,
    pretrained_audio_path: Optional[Path] = None,
    use_aux_heads: bool = False,
    aux_visual_weight: float = 0.5,
    aux_audio_weight: float = 0.5,
    ffmpeg_bin: Optional[str] = None,
) -> Dict[str, object]:
    """Train a video-level detector with synchronized multi-window feature aggregation."""
    t0 = time.time()
    set_seed(seed)
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cache = cache_dir is not None

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_meta: Dict = {}
    if use_cache:
        assert cache_dir is not None
        prep_cfg, cache_meta = _resolve_cache_meta(cache_dir)
        if visual_backend is not None and prep_cfg.visual_backend != visual_backend:
            raise ValueError(
                f"Cache visual_backend mismatch: cache {cache_dir} was built with "
                f"{prep_cfg.visual_backend!r}, but --visual-backend={visual_backend!r} was requested. "
                "Rebuild the cache for the requested backbone."
            )
        resolved_backend = prep_cfg.visual_backend
        cached_visual_sha = cache_meta.get("visual_weights_sha256")
        train_ds = CachedMultimodalDataset(train_csv, cache_dir)
        val_ds = CachedMultimodalDataset(val_csv, cache_dir)
        include_backbone = False
    else:
        resolved_backend = visual_backend or VISUAL_BACKEND_TIMM
        cached_visual_sha = None
        if resolved_backend == VISUAL_BACKEND_FFPP:
            from src.config import get_v2_preprocessing_config

            prep_cfg = get_v2_preprocessing_config()
        else:
            prep_cfg = PreprocessingConfig(timm_model_name=visual_model_name)
        train_ds = RawMultimodalDataset(train_csv, config=prep_cfg, ffmpeg_bin=ffmpeg_bin)
        val_ds = RawMultimodalDataset(val_csv, config=prep_cfg, ffmpeg_bin=ffmpeg_bin)
        include_backbone = modality in ("multimodal", "visual")

    train_df = load_manifest(train_csv, only_ok=True)
    val_df = load_manifest(val_csv, only_ok=True)

    overlap = set(train_df["sample_id"]) & set(val_df["sample_id"])
    if overlap:
        raise ValueError(f"Data leakage detected: {len(overlap)} overlapping sample_id(s) between train and val!")

    sampler = None
    shuffle = True
    if use_weighted_sampler:
        cat_labels_for_sampler = (
            [int(r["category_label"]) for r in train_ds.records]  # type: ignore[attr-defined]
            if use_cache
            else train_df["category_label"].tolist()
        )
        sampler = make_weighted_sampler(cat_labels_for_sampler)
        shuffle = False

    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_multimodal_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, len(val_ds)),
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_multimodal_batch,
    )

    active_aux = bool(use_aux_heads and modality == "multimodal")
    model = build_model(
        modality=modality,
        out_dim=out_dim,
        visual_model_name=prep_cfg.timm_model_name,
        visual_backend=resolved_backend,
        pretrained_visual=pretrained_visual,
        freeze_visual=freeze_visual,
        dropout=dropout,
        include_visual_backbone=include_backbone,
        ffpp_weights_path=ffpp_weights_path,
        pretrained_audio_path=pretrained_audio_path,
        use_aux_heads=active_aux,
    ).to(dev)

    visual_sha = getattr(model, "visual_weights_sha256", None) or cached_visual_sha
    audio_sha = getattr(model, "pretrained_audio_sha256", None)

    trainable_params, total_params = count_parameters(model)

    if use_class_weights:
        bin_labels_all = (
            [int(r["binary_label"]) for r in train_ds.records]  # type: ignore[attr-defined]
            if use_cache
            else train_df["binary_label"].tolist()
        )
        cat_labels_all = (
            [int(r["category_label"]) for r in train_ds.records]  # type: ignore[attr-defined]
            if use_cache
            else train_df["category_label"].tolist()
        )
        w_bin = compute_class_weights(bin_labels_all, num_classes=2).to(dev)
        w_cat = compute_class_weights(cat_labels_all, num_classes=4).to(dev)
        w_aux_vis = compute_class_weights([CATEGORY_TO_VISUAL_LABEL[c] for c in cat_labels_all], num_classes=2).to(dev)
        w_aux_aud = compute_class_weights([CATEGORY_TO_AUDIO_LABEL[c] for c in cat_labels_all], num_classes=2).to(dev)
        criterion_bin = nn.CrossEntropyLoss(weight=w_bin)
        criterion_cat = nn.CrossEntropyLoss(weight=w_cat)
        criterion_aux_vis = nn.CrossEntropyLoss(weight=w_aux_vis)
        criterion_aux_aud = nn.CrossEntropyLoss(weight=w_aux_aud)
    else:
        w_bin = None
        w_cat = None
        criterion_bin = nn.CrossEntropyLoss()
        criterion_cat = nn.CrossEntropyLoss()
        criterion_aux_vis = nn.CrossEntropyLoss()
        criterion_aux_aud = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=lr * 0.01
    )

    run_config = {
        "modality": modality,
        "window_agg": window_agg,
        "train_csv": str(train_csv.resolve()),
        "val_csv": str(val_csv.resolve()),
        "cache_dir": str(cache_dir.resolve()) if cache_dir else None,
        "use_cache": use_cache,
        "include_visual_backbone": include_backbone,
        "visual_model_name": prep_cfg.timm_model_name,
        "visual_backend": resolved_backend,
        "visual_weights_id": prep_cfg.visual_weights_id,
        "visual_weights_sha256": visual_sha,
        "pretrained_audio_path": str(pretrained_audio_path.resolve()) if pretrained_audio_path else None,
        "pretrained_audio_sha256": audio_sha,
        "freeze_visual": freeze_visual,
        "out_dim": out_dim,
        "dropout": dropout,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "binary_loss_weight": binary_loss_weight,
        "category_loss_weight": category_loss_weight,
        "use_aux_heads": active_aux,
        "aux_visual_weight": aux_visual_weight if active_aux else 0.0,
        "aux_audio_weight": aux_audio_weight if active_aux else 0.0,
        "use_class_weights": use_class_weights,
        "use_weighted_sampler": use_weighted_sampler,
        "binary_class_weights": w_bin.cpu().tolist() if w_bin is not None else None,
        "category_class_weights": w_cat.cpu().tolist() if w_cat is not None else None,
        "patience": patience,
        "monitor": monitor,
        "seed": seed,
        "device": str(dev),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "preprocessing_config": prep_cfg.to_dict(),
    }
    (output_dir / "config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    (output_dir / "label_mapping.json").write_text(json.dumps(LABEL_MAPPING, indent=2), encoding="utf-8")
    shutil.copy2(train_csv, output_dir / "split_train.csv")
    shutil.copy2(val_csv, output_dir / "split_val.csv")

    print(
        f"Training modality={modality} | window_agg={window_agg} | mode={prep_cfg.window_mode} | "
        f"device={dev} | cached={use_cache} | train={len(train_ds)} | val={len(val_ds)} | "
        f"trainable={trainable_params:,}/{total_params:,}"
    )

    history: List[Dict[str, object]] = []
    best_score: Optional[float] = None
    best_epoch = 0
    best_val_metrics: Dict[str, object] = {}
    best_threshold_info: Dict[str, object] = {"best_threshold": 0.5}
    epochs_no_improve = 0
    best_ckpt_path = output_dir / "best_model.pt"

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_metrics = run_epoch(
            model,
            train_loader,
            modality,
            dev,
            use_cache,
            criterion_bin,
            criterion_cat,
            binary_loss_weight,
            category_loss_weight,
            window_agg=window_agg,
            optimizer=optimizer,
            use_aux_heads=active_aux,
            criterion_aux_vis=criterion_aux_vis,
            criterion_aux_aud=criterion_aux_aud,
            aux_visual_weight=aux_visual_weight,
            aux_audio_weight=aux_audio_weight,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            modality,
            dev,
            use_cache,
            criterion_bin,
            criterion_cat,
            binary_loss_weight,
            category_loss_weight,
            window_agg=window_agg,
            optimizer=None,
            use_aux_heads=active_aux,
            criterion_aux_vis=criterion_aux_vis,
            criterion_aux_aud=criterion_aux_aud,
            aux_visual_weight=aux_visual_weight,
            aux_audio_weight=aux_audio_weight,
        )
        scheduler.step()

        y_vt = list(val_metrics.pop("_y_bin_true"))  # type: ignore[arg-type]
        y_vp = list(val_metrics.pop("_y_bin_prob"))  # type: ignore[arg-type]
        train_metrics.pop("_y_bin_true", None)
        train_metrics.pop("_y_bin_prob", None)

        score, higher_is_better = _pick_monitor_score(val_metrics, monitor)
        improved = (
            best_score is None
            or (higher_is_better and score > best_score + 1e-6)
            or (not higher_is_better and score < best_score - 1e-6)
        )

        record = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": round(float(train_metrics["loss"]), 6),
            "train_aux_loss": round(float(train_metrics["aux_loss"]), 6),
            "train_bin_acc": round(float(train_metrics["bin_acc"]), 6),
            "train_bin_f1": round(float(train_metrics["bin_f1"]), 6),
            "train_bin_auc": train_metrics["bin_auc"],
            "train_cat_acc": round(float(train_metrics["cat_acc"]), 6),
            "train_cat_macro_f1": round(float(train_metrics["cat_macro_f1"]), 6),
            "val_loss": round(float(val_metrics["loss"]), 6),
            "val_aux_loss": round(float(val_metrics["aux_loss"]), 6),
            "val_bin_acc": round(float(val_metrics["bin_acc"]), 6),
            "val_bin_f1": round(float(val_metrics["bin_f1"]), 6),
            "val_bin_auc": val_metrics["bin_auc"],
            "val_cat_acc": round(float(val_metrics["cat_acc"]), 6),
            "val_cat_macro_f1": round(float(val_metrics["cat_macro_f1"]), 6),
            "epoch_sec": round(time.time() - ep_t0, 3),
        }
        history.append(record)

        auc_str = f"{val_metrics['bin_auc']:.4f}" if val_metrics["bin_auc"] is not None else "N/A"
        marker = " *" if improved else ""
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | lr={current_lr:.2e} | "
            f"tr_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} | "
            f"val_bin_acc={val_metrics['bin_acc']:.4f} val_auc={auc_str} "
            f"val_cat_acc={val_metrics['cat_acc']:.4f}{marker}"
        )

        if improved:
            best_score = score
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_threshold_info = tune_binary_threshold(y_vt, y_vp)
            epochs_no_improve = 0
            checkpoint = {
                "format_version": "3.0" if active_aux else "2.1",
                "modality": modality,
                "use_aux_heads": active_aux,
                "binary_threshold": float(best_threshold_info["best_threshold"]),
                "val_threshold_info": best_threshold_info,
                "visual_backend": resolved_backend,
                "visual_weights_id": prep_cfg.visual_weights_id,
                "visual_weights_sha256": visual_sha,
                "pretrained_audio_sha256": audio_sha,
                "window_agg": window_agg,
                "state_dict": model.state_dict(),
                "config": run_config,
                "preprocessing_config": prep_cfg.to_dict(),
                "label_mapping": LABEL_MAPPING,
                "best_epoch": best_epoch,
                "best_val_metrics": best_val_metrics,
                "monitor": monitor,
                "monitor_score": best_score,
            }
            torch.save(checkpoint, best_ckpt_path)
        else:
            epochs_no_improve += 1
            if patience > 0 and epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
                break

    elapsed = round(time.time() - t0, 2)
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        if history:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    summary = {
        "modality": modality,
        "window_agg": window_agg,
        "use_aux_heads": active_aux,
        "binary_threshold": float(best_threshold_info["best_threshold"]),
        "val_threshold_info": best_threshold_info,
        "checkpoint_path": str(best_ckpt_path.resolve()),
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "epochs_completed": len(history),
        "elapsed_sec": elapsed,
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved best checkpoint (epoch {best_epoch}) -> {best_ckpt_path} ({elapsed:.2f}s)")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multimodal or unimodal deepfake detector.")
    parser.add_argument("--train-csv", type=Path, default=DATA_DIR / "splits" / "train.csv")
    parser.add_argument("--val-csv", type=Path, default=DATA_DIR / "splits" / "val.csv")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Cache subdir containing <sample_id>.npz files.")
    parser.add_argument("--output-dir", type=Path, default=CHECKPOINTS_DIR / "multimodal")
    parser.add_argument("--modality", choices=("multimodal", "visual", "audio"), default="multimodal")
    parser.add_argument("--window-agg", choices=("mean", "max"), default="mean")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--binary-loss-weight", type=float, default=1.0)
    parser.add_argument("--category-loss-weight", type=float, default=1.0)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--weighted-sampler", action="store_true")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--monitor", choices=("val_loss", "val_auc", "val_bin_f1", "val_cat_f1"), default="val_loss")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--unfreeze-visual", action="store_true")
    parser.add_argument("--visual-backend", choices=(VISUAL_BACKEND_TIMM, VISUAL_BACKEND_FFPP), default=None)
    parser.add_argument("--ffpp-weights-path", type=Path, default=None)
    parser.add_argument("--pretrained-audio-path", type=Path, default=None)
    parser.add_argument("--use-aux-heads", action="store_true", help="Enable V3 auxiliary modality-specific heads.")
    parser.add_argument("--aux-visual-weight", type=float, default=0.5)
    parser.add_argument("--aux-audio-weight", type=float, default=0.5)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--ffmpeg-bin", default=None)
    args = parser.parse_args()

    train_model(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        modality=args.modality,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        binary_loss_weight=args.binary_loss_weight,
        category_loss_weight=args.category_loss_weight,
        use_class_weights=not args.no_class_weights,
        use_weighted_sampler=args.weighted_sampler,
        window_agg=args.window_agg,
        patience=args.patience,
        monitor=args.monitor,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
        freeze_visual=not args.unfreeze_visual,
        pretrained_visual=not args.no_pretrained,
        visual_backend=args.visual_backend,
        ffpp_weights_path=args.ffpp_weights_path,
        pretrained_audio_path=args.pretrained_audio_path,
        use_aux_heads=args.use_aux_heads,
        aux_visual_weight=args.aux_visual_weight,
        aux_audio_weight=args.aux_audio_weight,
        ffmpeg_bin=args.ffmpeg_bin,
    )


if __name__ == "__main__":
    main()
