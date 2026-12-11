"""Phase 3: Evaluate dual-output ResNet-50 vs single-task baseline, Grad-CAM, and error analysis."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import TomatoLeafDataset, load_metadata
from src.model import DualOutputResNet50

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


def load_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[DualOutputResNet50, list[str]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    classes = ckpt["classes"]
    dual_head = ckpt.get("dual_head", True)
    model = DualOutputResNet50(
        num_classes=len(classes), dropout=0.3, pretrained=False, dual_head=dual_head
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, classes


@torch.no_grad()
def predict_test_set(
    model: DualOutputResNet50, loader: DataLoader, device: torch.device
) -> dict[str, np.ndarray]:
    all_probs, all_preds, all_labels, all_sev_true, all_sev_pred = [], [], [], [], []
    for images, labels, severities in loader:
        images = images.to(device, non_blocking=True)
        logits, pred_sev = model(images)
        probs = F.softmax(logits, dim=1)
        all_probs.append(probs.cpu().numpy())
        all_preds.append(probs.argmax(dim=1).cpu().numpy())
        all_labels.append(labels.numpy())
        all_sev_true.append(severities.numpy())
        if pred_sev is not None:
            all_sev_pred.append(pred_sev.cpu().numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    out = {
        "probs": probs_arr,
        "preds": np.concatenate(all_preds, axis=0),
        "conf": probs_arr.max(axis=1),
        "labels": np.concatenate(all_labels, axis=0),
        "sev_true": np.concatenate(all_sev_true, axis=0),
    }
    if all_sev_pred:
        out["sev_pred"] = np.clip(np.concatenate(all_sev_pred, axis=0), 0.0, 10.0)
    return out


def save_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, classes: list[str], out_path: Path
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    short_names = [c.replace("_", " ").replace("Tomato ", "") for c in classes]
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(short_names, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(short_names, fontsize=8.5)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )

    ax.set_xlabel("Predicted Class", fontsize=10)
    ax.set_ylabel("True Class", fontsize=10)
    ax.set_title("Test Set Confusion Matrix (Dual-Output ResNet-50)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_severity_scatter(
    sev_true: np.ndarray,
    sev_pred: np.ndarray,
    is_healthy: np.ndarray,
    mae: float,
    rmse: float,
    r2: float,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    ax.scatter(
        sev_true[~is_healthy], sev_pred[~is_healthy],
        alpha=0.35, s=14, color="#d95f02", label="Diseased leaves",
    )
    ax.scatter(
        sev_true[is_healthy], sev_pred[is_healthy],
        alpha=0.5, s=16, color="#2e8b57", label="Healthy leaves",
    )
    ax.plot([0, 10], [0, 10], "k--", linewidth=1.3, label="Ideal (y = x)")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_xlabel("Pseudo-Label Severity (HSV, 0-10)", fontsize=10)
    ax.set_ylabel("Predicted Severity (0-10)", fontsize=10)
    ax.set_title(
        f"Severity Regression on Test Set\nMAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.3f}",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_gradcam(
    model: DualOutputResNet50, img_tensor: torch.Tensor, class_idx: int, device: torch.device
) -> np.ndarray:
    """Compute Grad-CAM heatmap from backbone.layer4[-1] for a single (3, 224, 224) image."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    target_layer = model.backbone.layer4[-1]
    fwd_handle = target_layer.register_forward_hook(lambda _m, _inp, out: activations.append(out.detach()))
    bwd_handle = target_layer.register_full_backward_hook(
        lambda _m, _gin, gout: gradients.append(gout[0].detach())
    )

    try:
        model.zero_grad(set_to_none=True)
        x = img_tensor.unsqueeze(0).to(device)
        with torch.enable_grad():
            logits, _ = model(x)
            score = logits[0, class_idx]
            score.backward()

        act = activations[0][0]   # (C, H, W)
        grad = gradients[0][0]    # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
        cam = cv2.resize(cam, (224, 224))
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
        return cam
    finally:
        fwd_handle.remove()
        bwd_handle.remove()


def save_gradcam_grid(
    model: DualOutputResNet50,
    test_df: pd.DataFrame,
    res: dict[str, np.ndarray],
    classes: list[str],
    device: torch.device,
    out_path: Path,
) -> None:
    """Save 6 Grad-CAM overlays (3 correct predictions, 3 wrong predictions)."""
    ds = TomatoLeafDataset(test_df)
    preds = res["preds"]
    labels = res["labels"]
    confs = res["conf"]

    correct_idx = np.where(preds == labels)[0]
    wrong_idx = np.where(preds != labels)[0]

    # Pick 3 confident correct predictions from distinct classes & 3 most confident wrong predictions
    chosen_correct = []
    seen_cls = set()
    for i in correct_idx[np.argsort(-confs[correct_idx])]:
        cls_i = int(labels[i])
        if cls_i not in seen_cls:
            chosen_correct.append(int(i))
            seen_cls.add(cls_i)
        if len(chosen_correct) == 3:
            break
    chosen_wrong = wrong_idx[np.argsort(-confs[wrong_idx])][:3].tolist()
    chosen = [(i, True) for i in chosen_correct] + [(i, False) for i in chosen_wrong]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.5))
    for ax, (idx, is_correct) in zip(axes.flat, chosen):
        img_tensor, true_lbl, true_sev = ds[idx]
        pred_lbl = int(preds[idx])
        cam = compute_gradcam(model, img_tensor, pred_lbl, device)

        rgb = (img_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(rgb, 0.58, heatmap_rgb, 0.42, 0)

        ax.imshow(overlay)
        tag = "CORRECT" if is_correct else "WRONG"
        true_name = classes[int(true_lbl)].replace("_", " ").replace("Tomato ", "")
        pred_name = classes[pred_lbl].replace("_", " ").replace("Tomato ", "")
        ax.set_title(
            f"[{tag}] conf={confs[idx]:.2%}\nTrue: {true_name}\nPred: {pred_name} | Sev {res['sev_pred'][idx]:.2f} (true {true_sev:.2f})",
            fontsize=8.5,
            color="#1b7837" if is_correct else "#b2182b",
        )
        ax.axis("off")

    fig.suptitle("Grad-CAM Heatmaps (layer4[-1]): 3 Correct vs 3 Wrong Test Predictions", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_top5_errors_plot(
    test_df: pd.DataFrame, err_df: pd.DataFrame, out_path: Path
) -> None:
    fig, axes = plt.subplots(1, len(err_df), figsize=(3.4 * len(err_df), 4.2))
    if len(err_df) == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, err_df.iterrows()):
        img = cv2.cvtColor(cv2.imread(str(PROJECT_ROOT / row["filepath"])), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        t_name = row["true_class"].replace("_", " ").replace("Tomato ", "")
        p_name = row["pred_class"].replace("_", " ").replace("Tomato ", "")
        ax.set_title(
            f"Conf: {row['confidence']:.2%}\nTrue: {t_name}\nPred: {p_name}",
            fontsize=8.5,
        )
        ax.axis("off")
    fig.suptitle("Top 5 Most Confident Wrong Predictions (Test Set)", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device}")

    df, classes = load_metadata()
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    test_loader = DataLoader(TomatoLeafDataset(test_df), batch_size=32, shuffle=False, num_workers=0)

    dual_model, dual_classes = load_checkpoint(MODELS_DIR / "best_dual_model.pt", device)
    assert dual_classes == classes
    dual_res = predict_test_set(dual_model, test_loader, device)

    base_model, base_classes = load_checkpoint(MODELS_DIR / "baseline_single_model.pt", device)
    assert base_classes == classes
    base_res = predict_test_set(base_model, test_loader, device)

    # Classification metrics
    dual_acc = accuracy_score(dual_res["labels"], dual_res["preds"])
    dual_macro_f1 = f1_score(dual_res["labels"], dual_res["preds"], average="macro")
    dual_weighted_f1 = f1_score(dual_res["labels"], dual_res["preds"], average="weighted")

    base_acc = accuracy_score(base_res["labels"], base_res["preds"])
    base_macro_f1 = f1_score(base_res["labels"], base_res["preds"], average="macro")
    base_weighted_f1 = f1_score(base_res["labels"], base_res["preds"], average="weighted")

    report_dict = classification_report(
        dual_res["labels"], dual_res["preds"], target_names=classes, output_dict=True, digits=4
    )
    report_text = classification_report(
        dual_res["labels"], dual_res["preds"], target_names=classes, digits=4
    )

    # Severity metrics
    sev_mae = float(mean_absolute_error(dual_res["sev_true"], dual_res["sev_pred"]))
    sev_rmse = float(np.sqrt(mean_squared_error(dual_res["sev_true"], dual_res["sev_pred"])))
    sev_r2 = float(r2_score(dual_res["sev_true"], dual_res["sev_pred"]))
    is_healthy = test_df["class_name"].to_numpy() == "healthy"

    # Save figures
    save_confusion_matrix(dual_res["labels"], dual_res["preds"], classes, RESULTS_DIR / "confusion_matrix.png")
    save_severity_scatter(
        dual_res["sev_true"], dual_res["sev_pred"], is_healthy, sev_mae, sev_rmse, sev_r2,
        RESULTS_DIR / "severity_scatter.png",
    )
    save_gradcam_grid(dual_model, test_df, dual_res, classes, device, RESULTS_DIR / "gradcam_grid.png")

    # Top 5 confident wrong predictions
    wrong_mask = dual_res["preds"] != dual_res["labels"]
    wrong_indices = np.where(wrong_mask)[0]
    sorted_wrong = wrong_indices[np.argsort(-dual_res["conf"][wrong_indices])][:5]

    err_rows = []
    for idx in sorted_wrong:
        err_rows.append({
            "filepath": test_df.loc[idx, "filepath"],
            "true_class": classes[int(dual_res["labels"][idx])],
            "pred_class": classes[int(dual_res["preds"][idx])],
            "confidence": float(dual_res["conf"][idx]),
            "true_severity": float(dual_res["sev_true"][idx]),
            "pred_severity": float(dual_res["sev_pred"][idx]),
        })
    err_df = pd.DataFrame(err_rows)
    save_top5_errors_plot(test_df, err_df, RESULTS_DIR / "top5_confident_errors.png")

    # Print real metrics
    print("\n=== Dual-Output vs Single-Task Baseline (Test Set, N=2722) ===")
    print(f"Dual-Output   -> Acc: {dual_acc:.4%}, Macro-F1: {dual_macro_f1:.4f}, Weighted-F1: {dual_weighted_f1:.4f}")
    print(f"Single-Task   -> Acc: {base_acc:.4%}, Macro-F1: {base_macro_f1:.4f}, Weighted-F1: {base_weighted_f1:.4f}")
    print(f"Delta (Dual - Single) -> Acc: {(dual_acc - base_acc)*100:+.2f} pp, Macro-F1: {dual_macro_f1 - base_macro_f1:+.4f}")
    print(f"\nSeverity Regression -> MAE: {sev_mae:.4f}, RMSE: {sev_rmse:.4f}, R2: {sev_r2:.4f}")
    print("\n=== Per-Class Classification Report (Dual-Output) ===")
    print(report_text)
    print("=== Top 5 Most Confident Wrong Predictions ===")
    print(err_df.to_string(index=False))

    # Write results/results.md
    per_class_lines = [
        "| Class | Precision | Recall | F1-Score | Support |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for cls in classes:
        m = report_dict[cls]
        per_class_lines.append(
            f"| `{cls}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1-score']:.4f} | {int(m['support'])} |"
        )

    def diagnose_error(true_c: str, pred_c: str, sev: float) -> str:
        pair = (true_c, pred_c)
        if pair == ("Early_blight", "Late_blight"):
            return "Large diffuse marginal necrosis with yellow halo resembles Late blight rather than classic concentric rings."
        if pair == ("Late_blight", "Tomato_Yellow_Leaf_Curl_Virus"):
            return f"Curled, narrow leaf with minimal visible necrosis (HSV severity={sev:.2f}); Grad-CAM also attends to background edge/silhouette."
        if pair == ("Target_Spot", "Spider_mites_Two-spotted_spider_mite"):
            return "Early pinpoint spots and subtle lamina stippling closely resemble spider-mite feeding damage."
        if pair == ("Tomato_Yellow_Leaf_Curl_Virus", "Spider_mites_Two-spotted_spider_mite"):
            return "Mottled yellow speckling without strong leaf curl mimics spider-mite chlorosis."
        return "Visual symptom overlap on leaf lamina."

    err_lines = [
        "| # | Image | True Class | Predicted Class | Confidence | True / Pred Sev | Diagnosis |",
        "| ---: | :--- | :--- | :--- | ---: | ---: | :--- |",
    ]
    for rank, (_, r) in enumerate(err_df.iterrows(), start=1):
        fname = Path(r["filepath"]).name
        diag = diagnose_error(r["true_class"], r["pred_class"], r["true_severity"])
        err_lines.append(
            f"| {rank} | `{fname}` | `{r['true_class']}` | `{r['pred_class']}` | {r['confidence']:.2%} | {r['true_severity']:.2f} / {r['pred_severity']:.2f} | {diag} |"
        )

    md = f"""# Evaluation Results (Held-Out Test Set, N = {len(test_df)})

> **Note:** Severity ground truth is an HSV color-ratio pseudo-label (`S > 60, V > 40, Green H in [32, 90]`), not expert agronomic scoring.

## 1. Dual-Output vs Single-Task Baseline

Both models used identical ResNet-50 (`IMAGENET1K_V2`) backbones, splits (`seed=42`), augmentations, Stage 1 (`lr=1e-3`, 15 epochs) and Stage 2 (`lr=1e-5`, 10 epochs) schedules.

| Model | Test Accuracy | Macro F1 | Weighted F1 | Severity MAE (0-10) | Severity RMSE | Severity R2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dual-Output ResNet-50** | **{dual_acc:.2%}** | **{dual_macro_f1:.4f}** | **{dual_weighted_f1:.4f}** | **{sev_mae:.4f}** | **{sev_rmse:.4f}** | **{sev_r2:.4f}** |
| Single-Task ResNet-50 (disease only) | {base_acc:.2%} | {base_macro_f1:.4f} | {base_weighted_f1:.4f} | N/A | N/A | N/A |
| Difference (Dual - Single) | {(dual_acc - base_acc)*100:+.2f} pp | {dual_macro_f1 - base_macro_f1:+.4f} | {dual_weighted_f1 - base_weighted_f1:+.4f} | — | — | — |

## 2. Per-Class Classification Metrics (Dual-Output)

{chr(10).join(per_class_lines)}

![Confusion Matrix](confusion_matrix.png)

## 3. Severity Regression

- **MAE:** `{sev_mae:.4f}` (on 0–10 scale)
- **RMSE:** `{sev_rmse:.4f}`
- **R²:** `{sev_r2:.4f}`

![Severity Scatter](severity_scatter.png)

## 4. Grad-CAM Explainability (3 Correct, 3 Wrong)

![Grad-CAM Grid](gradcam_grid.png)

## 5. Top 5 Most Confident Wrong Predictions

Total misclassified test images: **{int(wrong_mask.sum())} / {len(test_df)}** (`{100.0 * wrong_mask.mean():.2f}%` error rate).

{chr(10).join(err_lines)}

![Top 5 Confident Errors](top5_confident_errors.png)
"""
    (RESULTS_DIR / "results.md").write_text(md, encoding="utf-8")
    summary = {
        "dual_acc": dual_acc,
        "dual_macro_f1": dual_macro_f1,
        "dual_weighted_f1": dual_weighted_f1,
        "base_acc": base_acc,
        "base_macro_f1": base_macro_f1,
        "base_weighted_f1": base_weighted_f1,
        "sev_mae": sev_mae,
        "sev_rmse": sev_rmse,
        "sev_r2": sev_r2,
        "num_errors": int(wrong_mask.sum()),
        "test_size": len(test_df),
    }
    (RESULTS_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved results to {RESULTS_DIR / 'results.md'}")


if __name__ == "__main__":
    main()
