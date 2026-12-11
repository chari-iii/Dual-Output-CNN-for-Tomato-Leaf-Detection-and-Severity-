"""Phase 2: Smoke test and two-stage training for the dual-output tomato leaf CNN."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import load_metadata, make_dataloaders
from src.model import DualOutputResNet50

SEED = 42
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: DualOutputResNet50,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    cls_loss_fn: nn.Module,
    sev_loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    sev_weight: float = 0.5,
) -> dict[str, float]:
    """Run one training or evaluation epoch and return averaged metrics."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_cls_loss = 0.0
    total_sev_loss = 0.0
    total_correct = 0
    total_abs_err = 0.0
    total_samples = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, labels, severities in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            severities = severities.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits, pred_sev = model(images)
                cls_loss = cls_loss_fn(logits, labels)
                if model.dual_head and pred_sev is not None:
                    sev_loss = sev_loss_fn(pred_sev, severities)
                    loss = cls_loss + sev_weight * sev_loss
                else:
                    sev_loss = torch.zeros_like(cls_loss)
                    loss = cls_loss

            if is_train:
                if scaler is not None and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            bs = images.size(0)
            total_samples += bs
            total_loss += loss.item() * bs
            total_cls_loss += cls_loss.item() * bs
            total_sev_loss += sev_loss.item() * bs
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            if model.dual_head and pred_sev is not None:
                total_abs_err += (pred_sev - severities).abs().sum().item()

    return {
        "loss": total_loss / total_samples,
        "cls_loss": total_cls_loss / total_samples,
        "sev_loss": total_sev_loss / total_samples,
        "acc": total_correct / total_samples,
        "sev_mae": total_abs_err / total_samples if model.dual_head else 0.0,
    }


def train_stage(
    stage_name: str,
    model: DualOutputResNet50,
    loaders: dict[str, torch.utils.data.DataLoader],
    device: torch.device,
    lr: float,
    max_epochs: int,
    patience: int,
    scaler: torch.amp.GradScaler | None,
    global_epoch_start: int = 1,
) -> tuple[list[dict], dict]:
    """Train one stage with ReduceLROnPlateau + EarlyStopping (restore best weights)."""
    cls_loss_fn = nn.CrossEntropyLoss()
    sev_loss_fn = nn.MSELoss()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = Adam(trainable, lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-7)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history = []

    for local_ep in range(1, max_epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, loaders["train"], device, cls_loss_fn, sev_loss_fn, optimizer, scaler)
        va = run_epoch(model, loaders["val"], device, cls_loss_fn, sev_loss_fn)
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(va["loss"])

        global_ep = global_epoch_start + local_ep - 1
        row = {
            "epoch": global_ep,
            "stage": stage_name,
            "lr": cur_lr,
            "train_loss": tr["loss"],
            "train_cls_loss": tr["cls_loss"],
            "train_sev_loss": tr["sev_loss"],
            "train_acc": tr["acc"],
            "train_sev_mae": tr["sev_mae"],
            "val_loss": va["loss"],
            "val_cls_loss": va["cls_loss"],
            "val_sev_loss": va["sev_loss"],
            "val_acc": va["acc"],
            "val_sev_mae": va["sev_mae"],
            "elapsed_s": elapsed,
        }
        history.append(row)

        sev_msg = f" | val_mae={va['sev_mae']:.3f}" if model.dual_head else ""
        print(
            f"[{stage_name} {local_ep:02d}/{max_epochs:02d}] "
            f"lr={cur_lr:.1e} | tr_loss={tr['loss']:.4f} tr_acc={tr['acc']:.4f} | "
            f"val_loss={va['loss']:.4f} val_acc={va['acc']:.4f}{sev_msg} ({elapsed:.1f}s)",
            flush=True,
        )

        if va["loss"] < best_val_loss - 1e-4:
            best_val_loss = va["loss"]
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"EarlyStopping triggered in {stage_name} after {local_ep} epochs (best val_loss={best_val_loss:.4f}).")
                break

    model.load_state_dict(best_state)
    return history, best_state


def plot_training_curves(hist_df: pd.DataFrame, out_path: Path, dual_head: bool = True) -> None:
    """Save loss and accuracy/MAE training curves across Stage 1 and Stage 2."""
    epochs = hist_df["epoch"]
    stage2_rows = hist_df[hist_df["stage"] == "stage2"]
    split_ep = int(stage2_rows["epoch"].iloc[0]) - 0.5 if not stage2_rows.empty else None

    ncols = 3 if dual_head else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 4.2))

    # 1. Total / Disease Loss
    ax = axes[0]
    ax.plot(epochs, hist_df["train_loss"], label="Train total loss", marker="o", markersize=3)
    ax.plot(epochs, hist_df["val_loss"], label="Val total loss", marker="o", markersize=3)
    if dual_head:
        ax.plot(epochs, hist_df["val_cls_loss"], label="Val disease CE", linestyle="--", alpha=0.8)
    ax.set_title("Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")

    # 2. Disease Accuracy
    ax = axes[1]
    ax.plot(epochs, hist_df["train_acc"] * 100, label="Train acc", marker="o", markersize=3)
    ax.plot(epochs, hist_df["val_acc"] * 100, label="Val acc", marker="o", markersize=3)
    ax.set_title("Disease Classification Accuracy (%)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")

    # 3. Severity Loss & MAE
    if dual_head:
        ax = axes[2]
        ax.plot(epochs, hist_df["train_sev_loss"], label="Train MSE", marker="o", markersize=3)
        ax.plot(epochs, hist_df["val_sev_loss"], label="Val MSE", marker="o", markersize=3)
        ax.plot(epochs, hist_df["val_sev_mae"], label="Val MAE (0-10)", linestyle="--", marker="s", markersize=3)
        ax.set_title("Severity Head (MSE & MAE)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Error")

    for ax in axes:
        if split_ep is not None:
            ax.axvline(split_ep, color="grey", linestyle=":", linewidth=1.2, label="Unfreeze Stage 2")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Dual-Output ResNet-50 Training Curves", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved training curves to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train dual-output ResNet-50 on PlantVillage tomato.")
    parser.add_argument("--smoke-test", action="store_true", help="Run on ~300 images for 1+1 epochs.")
    parser.add_argument("--single-task", action="store_true", help="Train disease-only baseline.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--stage1-epochs", type=int, default=15)
    parser.add_argument("--stage2-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    max_samples = 300 if args.smoke_test else None
    s1_epochs = 1 if args.smoke_test else args.stage1_epochs
    s2_epochs = 1 if args.smoke_test else args.stage2_epochs

    df, classes = load_metadata(max_samples=max_samples, seed=SEED)
    print(f"Dataset samples: total={len(df)} (train={(df['split']=='train').sum()}, val={(df['split']=='val').sum()}, test={(df['split']=='test').sum()}), classes={len(classes)}")

    loaders = make_dataloaders(
        df,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    dual_head = not args.single_task
    model = DualOutputResNet50(num_classes=len(classes), dropout=0.3, pretrained=True, dual_head=dual_head).to(device)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # Stage 1: backbone frozen
    model.freeze_backbone()
    s1_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n--- Stage 1: Backbone frozen ({s1_trainable:,} trainable params), Adam lr=1e-3 ---")
    hist1, _ = train_stage(
        "stage1", model, loaders, device, lr=1e-3, max_epochs=s1_epochs, patience=args.patience, scaler=scaler, global_epoch_start=1
    )

    # Stage 2: unfreeze last ~30 backbone layers
    n_unfrozen, bb_params = model.unfreeze_last_backbone_layers(n_layers=30)
    print(f"\n--- Stage 2: Unfroze last {n_unfrozen} backbone leaf modules ({bb_params:,} backbone params), Adam lr=1e-5 ---")
    hist2, _ = train_stage(
        "stage2",
        model,
        loaders,
        device,
        lr=1e-5,
        max_epochs=s2_epochs,
        patience=args.patience,
        scaler=scaler,
        global_epoch_start=len(hist1) + 1,
    )

    hist_df = pd.DataFrame(hist1 + hist2)

    if args.smoke_test:
        print("\nSmoke test passed cleanly! Final row:")
        print(hist_df.tail(1).to_string(index=False))
        return

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    prefix = "baseline_single_model" if args.single_task else "best_dual_model"
    ckpt_path = MODELS_DIR / f"{prefix}.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": classes,
        "dual_head": dual_head,
        "seed": SEED,
    }, ckpt_path)
    print(f"Saved best model checkpoint to {ckpt_path}")

    hist_csv = RESULTS_DIR / f"{'baseline_' if args.single_task else ''}training_history.csv"
    hist_df.to_csv(hist_csv, index=False)
    if not args.single_task:
        (RESULTS_DIR / "classes.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
        plot_training_curves(hist_df, RESULTS_DIR / "training_curves.png", dual_head=True)


if __name__ == "__main__":
    main()
