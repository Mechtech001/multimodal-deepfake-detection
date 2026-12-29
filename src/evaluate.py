"""Held-out evaluation, majority-class baseline, confusion matrices, head consistency, and model comparison."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from src.config import (
    BINARY_ID_TO_NAME,
    CATEGORY_ID_TO_NAME,
    CATEGORY_TO_BINARY,
    DATA_DIR,
    RESULTS_DIR,
    VISUAL_BACKEND_TIMM,
)
from src.data_loader import (
    CachedMultimodalDataset,
    RawMultimodalDataset,
    collate_multimodal_batch,
    load_manifest,
)
from src.model import build_model
from src.train import forward_batch


def load_checkpoint_for_eval(
    checkpoint_path: Path,
    device: torch.device,
    use_cache: bool,
    pretrained_visual: bool = True,
    ffpp_weights_path: Optional[Path] = None,
) -> Tuple[torch.nn.Module, Dict]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    for key in ("modality", "state_dict", "config"):
        if key not in ckpt:
            raise ValueError(f"Invalid checkpoint {checkpoint_path}: missing required key {key!r}.")
    cfg = ckpt["config"]
    modality = ckpt["modality"]
    visual_backend = str(
        ckpt.get(
            "visual_backend",
            cfg.get(
                "visual_backend",
                ckpt.get("preprocessing_config", {}).get("visual_backend", VISUAL_BACKEND_TIMM),
            ),
        )
    )
    include_backbone = (not use_cache) and (modality in ("multimodal", "visual"))
    use_aux_heads = bool(ckpt.get("use_aux_heads", cfg.get("use_aux_heads", False)))
    model = build_model(
        modality=modality,
        out_dim=int(cfg.get("out_dim", 256)),
        visual_model_name=str(cfg.get("visual_model_name", "efficientnet_b0")),
        visual_backend=visual_backend,
        pretrained_visual=pretrained_visual if include_backbone else False,
        freeze_visual=True,
        dropout=float(cfg.get("dropout", 0.3)),
        include_visual_backbone=include_backbone,
        ffpp_weights_path=ffpp_weights_path,
        use_aux_heads=use_aux_heads if modality == "multimodal" else False,
    )
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    bad_missing = [k for k in missing if not k.startswith(("visual.", "aux_"))]
    bad_unexpected = [k for k in unexpected if not k.startswith(("visual.", "aux_"))]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"State dict mismatch for {checkpoint_path}: missing={bad_missing}, unexpected={bad_unexpected}"
        )
    model.to(device)
    model.eval()
    return model, ckpt


def compute_majority_baseline(
    y_bin_test: List[int],
    y_cat_test: List[int],
    y_bin_train: Optional[List[int]] = None,
    y_cat_train: Optional[List[int]] = None,
) -> Dict[str, object]:
    """Compute naive majority-class baseline (selected from train split when available)."""
    source = "train_split" if (y_bin_train and y_cat_train) else "test_split_fallback"
    ref_bin = y_bin_train if y_bin_train else y_bin_test
    ref_cat = y_cat_train if y_cat_train else y_cat_test

    maj_bin = Counter(ref_bin).most_common(1)[0][0]
    maj_cat = Counter(ref_cat).most_common(1)[0][0]

    pred_bin = [maj_bin] * len(y_bin_test)
    pred_cat = [maj_cat] * len(y_cat_test)

    return {
        "model_name": "majority_baseline",
        "modality": "baseline",
        "majority_source": source,
        "majority_binary_class": int(maj_bin),
        "majority_binary_name": BINARY_ID_TO_NAME[int(maj_bin)],
        "majority_category_class": int(maj_cat),
        "majority_category_name": CATEGORY_ID_TO_NAME[int(maj_cat)],
        "n_test": len(y_bin_test),
        "binary": {
            "accuracy": round(float(accuracy_score(y_bin_test, pred_bin)), 6),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_bin_test, pred_bin)), 6),
            "precision": round(float(precision_score(y_bin_test, pred_bin, zero_division=0)), 6),
            "recall": round(float(recall_score(y_bin_test, pred_bin, zero_division=0)), 6),
            "f1": round(float(f1_score(y_bin_test, pred_bin, zero_division=0)), 6),
            "macro_f1": round(float(f1_score(y_bin_test, pred_bin, average="macro", zero_division=0)), 6),
            "roc_auc": 0.5 if len(set(y_bin_test)) >= 2 else None,
        },
        "category": {
            "accuracy": round(float(accuracy_score(y_cat_test, pred_cat)), 6),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_cat_test, pred_cat)), 6),
            "f1_macro": round(float(f1_score(y_cat_test, pred_cat, average="macro", zero_division=0)), 6),
            "f1_weighted": round(float(f1_score(y_cat_test, pred_cat, average="weighted", zero_division=0)), 6),
            "roc_auc_macro_ovr": None,
            "per_class": {
                CATEGORY_ID_TO_NAME[i]: {
                    "recall": float(recall_score([1 if y == i else 0 for y in y_cat_test], [1 if p == i else 0 for p in pred_cat], zero_division=0))
                }
                for i in range(4)
            },
        },
        "head_consistency": {
            "inconsistency_rate": 0.0 if int(maj_bin) == CATEGORY_TO_BINARY[int(maj_cat)] else 1.0,
        },
    }


def _detect_leakage_uncertainty(test_df: pd.DataFrame, test_csv: Path) -> str:
    split_summary_path = test_csv.parent / "split_summary.json"
    if split_summary_path.is_file():
        try:
            ss = json.loads(split_summary_path.read_text(encoding="utf-8"))
            if "leakage_note" in ss:
                return str(ss["leakage_note"])
        except Exception:
            pass
    if "group_id" not in test_df.columns or (test_df["group_id"].fillna("").astype(str).str.strip() == "").any():
        return (
            "Identity/source group metadata is missing for some or all clips. "
            "Speaker/source overlap between train, validation, and test splits cannot be ruled out."
        )
    return "All test clips carry group_id metadata; confirm grouped splitting was used."


def _plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    title: str,
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    thresh = cm.max() / 2.0 if cm.size > 0 and cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
            )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _plot_comparison_chart(comparison_rows: List[Dict[str, object]], save_path: Path) -> None:
    if not comparison_rows:
        return
    names = [str(r["model_name"]) for r in comparison_rows]
    metrics = [
        ("binary_accuracy", "Binary Acc"),
        ("binary_macro_f1", "Binary Macro F1"),
        ("binary_roc_auc", "Binary AUC"),
        ("category_accuracy", "4-Class Acc"),
        ("category_macro_f1", "4-Class Macro F1"),
    ]
    x = np.arange(len(metrics))
    width = 0.8 / max(len(names), 1)
    fig, ax = plt.subplots(figsize=(10, 5.0))
    for i, row in enumerate(comparison_rows):
        vals = [float(row[k]) if row.get(k) is not None else 0.0 for k, _ in metrics]
        bars = ax.bar(x + (i - (len(names) - 1) / 2.0) * width, vals, width, label=names[i])
        for bar, (k, _) in zip(bars, metrics):
            if row.get(k) is None:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    0.02,
                    "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )
    ax.set_ylim(0.0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylabel("Score")
    ax.set_title("Held-Out Test Comparison vs Majority-Class Baseline")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def evaluate_checkpoint(
    checkpoint_path: Path,
    test_csv: Path,
    output_dir: Path,
    cache_dir: Optional[Path] = None,
    batch_size: int = 8,
    device: Optional[str] = None,
    ffmpeg_bin: Optional[str] = None,
    model_name: Optional[str] = None,
    train_csv: Optional[Path] = None,
    dataset_label: str = "exploratory_lavdf_test",
    ffpp_weights_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Run held-out video-level evaluation and save metrics, baseline, predictions, and plots."""
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cache = cache_dir is not None
    model, ckpt = load_checkpoint_for_eval(
        checkpoint_path, dev, use_cache=use_cache, ffpp_weights_path=ffpp_weights_path
    )
    modality = str(ckpt["modality"])
    visual_backend = str(
        ckpt.get(
            "visual_backend",
            ckpt["config"].get(
                "visual_backend",
                ckpt.get("preprocessing_config", {}).get("visual_backend", VISUAL_BACKEND_TIMM),
            ),
        )
    )
    window_agg = str(ckpt.get("window_agg", ckpt["config"].get("window_agg", "mean")))
    label_name = model_name or modality

    test_df = load_manifest(test_csv, only_ok=True)
    train_copy = train_csv if (train_csv and train_csv.is_file()) else (checkpoint_path.parent / "split_train.csv")
    y_bin_train: Optional[List[int]] = None
    y_cat_train: Optional[List[int]] = None
    if train_copy.is_file():
        train_df = load_manifest(train_copy, only_ok=True)
        overlap = set(train_df["sample_id"]) & set(test_df["sample_id"])
        if overlap:
            raise ValueError(
                f"Evaluation aborted: {len(overlap)} test sample(s) overlap with checkpoint's train split!"
            )
        y_bin_train = train_df["binary_label"].tolist()
        y_cat_train = train_df["category_label"].tolist()

    if use_cache:
        assert cache_dir is not None
        meta_path = cache_dir / "cache_meta.json"
        if meta_path.is_file():
            cmeta = json.loads(meta_path.read_text(encoding="utf-8"))
            cache_backend = cmeta.get("visual_backend", cmeta.get("config", {}).get("visual_backend", VISUAL_BACKEND_TIMM))
            if modality in ("multimodal", "visual") and cache_backend != visual_backend:
                raise ValueError(
                    f"Evaluation cache mismatch: checkpoint expects {visual_backend!r}, "
                    f"but cache {cache_dir} was built with {cache_backend!r}."
                )
        test_ds = CachedMultimodalDataset(test_csv, cache_dir)
    else:
        from src.config import PreprocessingConfig

        prep_cfg = PreprocessingConfig.from_dict(ckpt.get("preprocessing_config", {}))
        test_ds = RawMultimodalDataset(test_csv, config=prep_cfg, ffmpeg_bin=ffmpeg_bin)

    loader = DataLoader(
        test_ds,
        batch_size=min(batch_size, len(test_ds)),
        shuffle=False,
        collate_fn=collate_multimodal_batch,
    )

    sample_ids: List[str] = []
    num_windows_all: List[int] = []
    y_bin_true: List[int] = []
    y_bin_pred: List[int] = []
    y_bin_prob: List[float] = []
    y_cat_true: List[int] = []
    y_cat_pred: List[int] = []
    cat_probs_all: List[List[float]] = []
    has_audio_all: List[bool] = []

    with torch.no_grad():
        for batch in loader:
            logits_bin, logits_cat = forward_batch(
                model, batch, modality, dev, use_cache, window_agg=window_agg
            )
            probs_bin = torch.softmax(logits_bin, dim=1)
            probs_cat = torch.softmax(logits_cat, dim=1)

            sample_ids.extend(list(batch["sample_id"]))  # type: ignore[arg-type]
            num_windows_all.extend(batch["num_windows"].tolist())  # type: ignore[attr-defined]
            y_bin_true.extend(batch["binary_label"].tolist())  # type: ignore[attr-defined]
            y_cat_true.extend(batch["category_label"].tolist())  # type: ignore[attr-defined]
            y_bin_pred.extend(torch.argmax(probs_bin, dim=1).cpu().tolist())
            y_bin_prob.extend(probs_bin[:, 1].cpu().tolist())
            y_cat_pred.extend(torch.argmax(probs_cat, dim=1).cpu().tolist())
            cat_probs_all.extend(probs_cat.cpu().tolist())
            has_audio_all.extend([bool(x) for x in batch["has_audio"].tolist()])  # type: ignore[attr-defined]

    bin_threshold = float(ckpt.get("binary_threshold", 0.5))
    y_bin_pred_tuned = [1 if p >= bin_threshold else 0 for p in y_bin_prob]

    # Binary metrics (default argmax / 0.5 AND validation-tuned threshold)
    bin_acc = float(accuracy_score(y_bin_true, y_bin_pred))
    bin_bal_acc = float(balanced_accuracy_score(y_bin_true, y_bin_pred))
    bin_prec = float(precision_score(y_bin_true, y_bin_pred, zero_division=0))
    bin_rec = float(recall_score(y_bin_true, y_bin_pred, zero_division=0))
    bin_f1 = float(f1_score(y_bin_true, y_bin_pred, zero_division=0))
    bin_macro_f1 = float(f1_score(y_bin_true, y_bin_pred, average="macro", zero_division=0))
    bin_tuned = {
        "threshold": round(bin_threshold, 4),
        "accuracy": round(float(accuracy_score(y_bin_true, y_bin_pred_tuned)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_bin_true, y_bin_pred_tuned)), 6),
        "precision": round(float(precision_score(y_bin_true, y_bin_pred_tuned, zero_division=0)), 6),
        "recall": round(float(recall_score(y_bin_true, y_bin_pred_tuned, zero_division=0)), 6),
        "f1": round(float(f1_score(y_bin_true, y_bin_pred_tuned, zero_division=0)), 6),
        "macro_f1": round(float(f1_score(y_bin_true, y_bin_pred_tuned, average="macro", zero_division=0)), 6),
        "confusion_matrix": confusion_matrix(y_bin_true, y_bin_pred_tuned, labels=[0, 1]).tolist(),
    }
    if len(set(y_bin_true)) < 2:
        bin_auc: Optional[float] = None
        bin_auc_note = "Undefined: test split contains only one binary class."
    else:
        bin_auc = float(roc_auc_score(y_bin_true, y_bin_prob))
        bin_auc_note = "Computed from binary head P(fake)."
    bin_cm = confusion_matrix(y_bin_true, y_bin_pred, labels=[0, 1])

    # 4-class metrics
    cat_acc = float(accuracy_score(y_cat_true, y_cat_pred))
    cat_bal_acc = float(balanced_accuracy_score(y_cat_true, y_cat_pred))
    cat_prec_macro = float(precision_score(y_cat_true, y_cat_pred, average="macro", zero_division=0))
    cat_rec_macro = float(recall_score(y_cat_true, y_cat_pred, average="macro", zero_division=0))
    cat_f1_macro = float(f1_score(y_cat_true, y_cat_pred, average="macro", zero_division=0))
    cat_f1_weighted = float(f1_score(y_cat_true, y_cat_pred, average="weighted", zero_division=0))
    cat_cm = confusion_matrix(y_cat_true, y_cat_pred, labels=[0, 1, 2, 3])

    if len(set(y_cat_true)) < 4:
        cat_auc_macro: Optional[float] = None
        cat_auc_note = f"Undefined: test split contains {len(set(y_cat_true))}/4 categories."
    else:
        try:
            cat_auc_macro = float(
                roc_auc_score(y_cat_true, np.asarray(cat_probs_all), multi_class="ovr", average="macro")
            )
            cat_auc_note = "One-vs-rest macro ROC-AUC."
        except Exception as exc:
            cat_auc_macro = None
            cat_auc_note = f"Undefined: {exc}"

    report_dict = classification_report(
        y_cat_true,
        y_cat_pred,
        labels=[0, 1, 2, 3],
        target_names=[CATEGORY_ID_TO_NAME[i] for i in range(4)],
        output_dict=True,
        zero_division=0,
    )

    inconsistent_indices = [
        i for i in range(len(sample_ids)) if y_bin_pred[i] != CATEGORY_TO_BINARY[y_cat_pred[i]]
    ]

    majority_baseline = compute_majority_baseline(
        y_bin_test=y_bin_true,
        y_cat_test=y_cat_true,
        y_bin_train=y_bin_train,
        y_cat_train=y_cat_train,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    pred_rows = []
    for i, sid in enumerate(sample_ids):
        inconsistent = y_bin_pred[i] != CATEGORY_TO_BINARY[y_cat_pred[i]]
        pred_rows.append(
            {
                "sample_id": sid,
                "num_windows": num_windows_all[i],
                "true_binary": y_bin_true[i],
                "pred_binary": y_bin_pred[i],
                "prob_fake": round(y_bin_prob[i], 6),
                "true_category": y_cat_true[i],
                "true_category_name": CATEGORY_ID_TO_NAME[y_cat_true[i]],
                "pred_category": y_cat_pred[i],
                "pred_category_name": CATEGORY_ID_TO_NAME[y_cat_pred[i]],
                "prob_RVRA": round(cat_probs_all[i][0], 6),
                "prob_FVRA": round(cat_probs_all[i][1], 6),
                "prob_RVFA": round(cat_probs_all[i][2], 6),
                "prob_FVFA": round(cat_probs_all[i][3], 6),
                "has_audio": has_audio_all[i],
                "heads_consistent": not inconsistent,
            }
        )
    pd.DataFrame(pred_rows).to_csv(output_dir / f"{label_name}_predictions.csv", index=False)

    _plot_confusion_matrix(
        bin_cm,
        ["Real", "Fake"],
        f"{label_name}: Binary Confusion Matrix (n={len(sample_ids)})",
        output_dir / f"{label_name}_cm_binary.png",
    )
    _plot_confusion_matrix(
        cat_cm,
        ["RVRA", "FVRA", "RVFA", "FVFA"],
        f"{label_name}: 4-Class Confusion Matrix (n={len(sample_ids)})",
        output_dir / f"{label_name}_cm_category.png",
    )

    limitation_note = (
        f"Small test-set limitation: held-out test split has only n={len(sample_ids)} clips "
        "(single misclassifications shift accuracy substantially; compare against majority_baseline "
        "and validate on larger datasets such as FakeAVCeleb or full LAV-DF)."
        if len(sample_ids) < 100
        else f"Evaluated on n={len(sample_ids)} held-out test clips."
    )
    leakage_note = _detect_leakage_uncertainty(test_df, test_csv)

    rvfa_stats = dict(report_dict["RVFA"])
    rvfa_support = int(rvfa_stats.get("support", 0))
    rvfa_report = {
        "metrics": rvfa_stats,
        "support_test": rvfa_support,
        "underrepresented_warning": (
            f"EXTREMELY UNDERREPRESENTED: only n={rvfa_support} RVFA clip(s) in this test split "
            "(8 total across the entire 300-video dataset). Do not claim robust four-category "
            "generalization for RVFA based on these clips."
        ),
    }

    results = {
        "model_name": label_name,
        "modality": modality,
        "visual_backend": visual_backend,
        "visual_weights_id": ckpt.get("visual_weights_id", ckpt["config"].get("visual_weights_id")),
        "use_aux_heads": bool(ckpt.get("use_aux_heads", False)),
        "dataset_label": dataset_label,
        "evaluation_caveat": (
            "Exploratory comparison on previously examined LAV-DF test split (not a fresh independent benchmark)."
            if dataset_label == "exploratory_lavdf_test"
            else f"Evaluated on dataset: {dataset_label}."
        ),
        "window_agg": window_agg,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "test_csv": str(test_csv.resolve()),
        "num_test_samples": len(sample_ids),
        "samples_without_audio": sum(1 for a in has_audio_all if not a),
        "binary": {
            "accuracy": round(bin_acc, 6),
            "balanced_accuracy": round(bin_bal_acc, 6),
            "precision": round(bin_prec, 6),
            "recall": round(bin_rec, 6),
            "f1": round(bin_f1, 6),
            "macro_f1": round(bin_macro_f1, 6),
            "roc_auc": round(bin_auc, 6) if bin_auc is not None else None,
            "roc_auc_note": bin_auc_note,
            "confusion_matrix": bin_cm.tolist(),
            "val_tuned_threshold_metrics": bin_tuned,
        },
        "category": {
            "accuracy": round(cat_acc, 6),
            "balanced_accuracy": round(cat_bal_acc, 6),
            "precision_macro": round(cat_prec_macro, 6),
            "recall_macro": round(cat_rec_macro, 6),
            "f1_macro": round(cat_f1_macro, 6),
            "f1_weighted": round(cat_f1_weighted, 6),
            "roc_auc_macro_ovr": round(cat_auc_macro, 6) if cat_auc_macro is not None else None,
            "roc_auc_note": cat_auc_note,
            "confusion_matrix": cat_cm.tolist(),
            "per_class": {CATEGORY_ID_TO_NAME[i]: report_dict[CATEGORY_ID_TO_NAME[i]] for i in range(4)},
        },
        "rvfa_report": rvfa_report,
        "majority_baseline": majority_baseline,
        "head_consistency": {
            "consistent_count": len(sample_ids) - len(inconsistent_indices),
            "inconsistent_count": len(inconsistent_indices),
            "inconsistency_rate": round(len(inconsistent_indices) / max(len(sample_ids), 1), 6),
            "inconsistent_sample_ids": [sample_ids[i] for i in inconsistent_indices],
        },
        "leakage_uncertainty": leakage_note,
        "small_sample_limitation": limitation_note,
    }
    (output_dir / f"{label_name}_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def compare_models(
    evaluations: List[Dict[str, object]],
    output_dir: Path,
) -> pd.DataFrame:
    """Save side-by-side comparison table including majority-class baseline and plot."""
    rows: List[Dict[str, object]] = []

    if evaluations and "majority_baseline" in evaluations[0]:
        mb = evaluations[0]["majority_baseline"]  # type: ignore[index]
        mb_b = mb["binary"]                       # type: ignore[index]
        mb_c = mb["category"]                     # type: ignore[index]
        rows.append(
            {
                "model_name": f"majority_baseline ({mb['majority_category_name']})",  # type: ignore[index]
                "modality": "baseline",
                "n_test": mb["n_test"],           # type: ignore[index]
                "binary_accuracy": mb_b["accuracy"],
                "binary_balanced_accuracy": mb_b.get("balanced_accuracy"),
                "binary_precision": mb_b["precision"],
                "binary_recall": mb_b["recall"],
                "binary_f1": mb_b["f1"],
                "binary_macro_f1": mb_b["macro_f1"],
                "binary_roc_auc": mb_b["roc_auc"],
                "category_accuracy": mb_c["accuracy"],
                "category_balanced_accuracy": mb_c.get("balanced_accuracy"),
                "category_macro_f1": mb_c["f1_macro"],
                "category_weighted_f1": mb_c["f1_weighted"],
                "category_roc_auc_ovr": mb_c["roc_auc_macro_ovr"],
                "recall_RVRA": mb_c.get("per_class", {}).get("RVRA", {}).get("recall"),
                "recall_FVRA": mb_c.get("per_class", {}).get("FVRA", {}).get("recall"),
                "recall_RVFA": mb_c.get("per_class", {}).get("RVFA", {}).get("recall"),
                "recall_FVFA": mb_c.get("per_class", {}).get("FVFA", {}).get("recall"),
                "head_inconsistency_rate": mb["head_consistency"]["inconsistency_rate"],  # type: ignore[index]
            }
        )

    for ev in evaluations:
        b = ev["binary"]     # type: ignore[index]
        c = ev["category"]   # type: ignore[index]
        hc = ev["head_consistency"]  # type: ignore[index]
        pc = c.get("per_class", {})
        rows.append(
            {
                "model_name": ev["model_name"],
                "modality": ev["modality"],
                "n_test": ev["num_test_samples"],
                "binary_accuracy": b["accuracy"],
                "binary_balanced_accuracy": b.get("balanced_accuracy"),
                "binary_precision": b["precision"],
                "binary_recall": b["recall"],
                "binary_f1": b["f1"],
                "binary_macro_f1": b["macro_f1"],
                "binary_roc_auc": b["roc_auc"],
                "category_accuracy": c["accuracy"],
                "category_balanced_accuracy": c.get("balanced_accuracy"),
                "category_macro_f1": c["f1_macro"],
                "category_weighted_f1": c["f1_weighted"],
                "category_roc_auc_ovr": c["roc_auc_macro_ovr"],
                "recall_RVRA": round(float(pc["RVRA"]["recall"]), 6) if "RVRA" in pc else None,
                "recall_FVRA": round(float(pc["FVRA"]["recall"]), 6) if "FVRA" in pc else None,
                "recall_RVFA": round(float(pc["RVFA"]["recall"]), 6) if "RVFA" in pc else None,
                "recall_FVFA": round(float(pc["FVFA"]["recall"]), 6) if "FVFA" in pc else None,
                "head_inconsistency_rate": hc["inconsistency_rate"],
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "model_comparison.csv", index=False)
    (output_dir / "model_comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    _plot_comparison_chart(rows, output_dir / "model_comparison.png")
    return df


def compare_v1_and_v2(
    v1_results_dir: Path,
    v2_evaluations: List[Dict[str, object]],
    output_dir: Path,
    dataset_label: str = "exploratory_lavdf_test",
) -> pd.DataFrame:
    """Compare preserved V1 metrics JSONs side-by-side against V2 evaluation dicts."""
    rows: List[Dict[str, object]] = []

    for mod in ("visual", "audio", "multimodal"):
        v1_path = v1_results_dir / f"{mod}_metrics.json"
        if v1_path.is_file():
            m = json.loads(v1_path.read_text(encoding="utf-8"))
            b, c = m["binary"], m["category"]
            rows.append(
                {
                    "version": "V1",
                    "model_name": f"V1_{mod}",
                    "modality": mod,
                    "visual_backend": m.get("visual_backend", VISUAL_BACKEND_TIMM),
                    "n_test": m["num_test_samples"],
                    "binary_accuracy": b["accuracy"],
                    "fake_recall": b["recall"],
                    "binary_f1": b["f1"],
                    "binary_macro_f1": b.get("macro_f1"),
                    "binary_roc_auc": b["roc_auc"],
                    "category_accuracy": c["accuracy"],
                    "category_macro_f1": c["f1_macro"],
                    "binary_cm": json.dumps(b["confusion_matrix"]),
                }
            )

    for ev in v2_evaluations:
        b, c = ev["binary"], ev["category"]  # type: ignore[index]
        rows.append(
            {
                "version": "V2",
                "model_name": f"V2_{ev['model_name']}",
                "modality": ev["modality"],
                "visual_backend": ev.get("visual_backend", "unknown"),
                "n_test": ev["num_test_samples"],
                "binary_accuracy": b["accuracy"],
                "fake_recall": b["recall"],
                "binary_f1": b["f1"],
                "binary_macro_f1": b.get("macro_f1"),
                "binary_roc_auc": b["roc_auc"],
                "category_accuracy": c["accuracy"],
                "category_macro_f1": c["f1_macro"],
                "binary_cm": json.dumps(b["confusion_matrix"]),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "v1_vs_v2_comparison.csv", index=False)
    payload = {
        "dataset_label": dataset_label,
        "caveat": (
            "Exploratory comparison on previously examined LAV-DF test split (n=15); "
            "use a separate independent test set for final unbiased validation."
            if dataset_label == "exploratory_lavdf_test"
            else f"Comparison evaluated on {dataset_label}."
        ),
        "rows": rows,
    }
    (output_dir / "v1_vs_v2_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot V1 vs V2 multimodal + unimodal binary comparison
    if rows:
        metrics = [
            ("binary_accuracy", "Binary Acc"),
            ("fake_recall", "Fake Recall"),
            ("binary_f1", "Binary F1"),
            ("binary_macro_f1", "Binary Macro F1"),
            ("binary_roc_auc", "Binary AUC"),
            ("category_macro_f1", "4-Class Macro F1"),
        ]
        x = np.arange(len(metrics))
        width = 0.8 / max(len(rows), 1)
        fig, ax = plt.subplots(figsize=(11, 5.2))
        for i, row in enumerate(rows):
            vals = [float(row[k]) if row.get(k) is not None else 0.0 for k, _ in metrics]
            ax.bar(x + (i - (len(rows) - 1) / 2.0) * width, vals, width, label=str(row["model_name"]))
        ax.set_ylim(0.0, 1.08)
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in metrics])
        ax.set_ylabel("Score")
        ax.set_title(f"V1 vs V2 Comparison ({dataset_label})")
        ax.legend(ncol=2, fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / "v1_vs_v2_comparison.png", dpi=150)
        plt.close(fig)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained checkpoint(s) on held-out test split.")
    parser.add_argument("--test-csv", type=Path, default=DATA_DIR / "splits" / "test.csv")
    parser.add_argument("--train-csv", type=Path, default=None, help="Optional train CSV for majority-class baseline.")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--visual-ckpt", type=Path, default=None)
    parser.add_argument("--audio-ckpt", type=Path, default=None)
    parser.add_argument("--multimodal-ckpt", type=Path, default=None)
    parser.add_argument("--compare-v1-dir", type=Path, default=None, help="Preserved V1 results directory.")
    parser.add_argument("--dataset-label", default="exploratory_lavdf_test")
    parser.add_argument("--ffpp-weights-path", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--ffmpeg-bin", default=None)
    args = parser.parse_args()

    targets: List[Tuple[str, Path]] = []
    if args.checkpoint:
        targets.append((args.checkpoint.parent.name or "model", args.checkpoint))
    if args.visual_ckpt:
        targets.append(("visual", args.visual_ckpt))
    if args.audio_ckpt:
        targets.append(("audio", args.audio_ckpt))
    if args.multimodal_ckpt:
        targets.append(("multimodal", args.multimodal_ckpt))

    if not targets:
        raise SystemExit("Provide --checkpoint or at least one of --visual-ckpt / --audio-ckpt / --multimodal-ckpt.")

    evaluations = []
    for name, ckpt_path in targets:
        res = evaluate_checkpoint(
            checkpoint_path=ckpt_path,
            test_csv=args.test_csv,
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            batch_size=args.batch_size,
            device=args.device,
            ffmpeg_bin=args.ffmpeg_bin,
            model_name=name,
            train_csv=args.train_csv,
            dataset_label=args.dataset_label,
            ffpp_weights_path=args.ffpp_weights_path,
        )
        evaluations.append(res)
        print(
            f"[{name}] bin_acc={res['binary']['accuracy']:.4f} "
            f"fake_recall={res['binary']['recall']:.4f} "
            f"bin_f1={res['binary']['f1']:.4f} "
            f"bin_macro_f1={res['binary']['macro_f1']:.4f} "
            f"bin_auc={res['binary']['roc_auc']} | "
            f"cat_acc={res['category']['accuracy']:.4f} "
            f"cat_macro_f1={res['category']['f1_macro']:.4f} | "
            f"head_inconsistent={res['head_consistency']['inconsistent_count']}/{res['num_test_samples']}"
        )

    if evaluations:
        df = compare_models(evaluations, args.output_dir)
        print("\nComparison (with majority-class baseline) saved to:", args.output_dir / "model_comparison.csv")
        print(df.to_string(index=False))
        if args.compare_v1_dir is not None and args.compare_v1_dir.is_dir():
            v12_df = compare_v1_and_v2(
                v1_results_dir=args.compare_v1_dir,
                v2_evaluations=evaluations,
                output_dir=args.output_dir,
                dataset_label=args.dataset_label,
            )
            print("\nV1 vs V2 comparison saved to:", args.output_dir / "v1_vs_v2_comparison.csv")
            print(v12_df.to_string(index=False))
        print("\nLimitations:")
        print(" -", evaluations[0]["evaluation_caveat"])
        print(" -", evaluations[0]["small_sample_limitation"])
        print(" -", evaluations[0]["leakage_uncertainty"])
        print(" -", evaluations[0]["rvfa_report"]["underrepresented_warning"])


if __name__ == "__main__":
    main()
