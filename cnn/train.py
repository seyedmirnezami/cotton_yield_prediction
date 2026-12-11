import argparse
import io
import sys
from pathlib import Path

import boto3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from torch.optim import AdamW
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import BUCKET, DATA_PREFIX, PlotDataset
from model import build_model, compute_metrics

REGION = "us-east-1"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cnn"


def train_fold(model, train_loader, val_loader, device, epochs, patience, learning_rate):
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.MSELoss()
    
    best_val_r2 = -float("inf")
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            predictions = model(images)
            loss = criterion(predictions, labels)
            loss.backward()
            optimizer.step()
        
        model.eval()
        val_preds, val_labels = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                predictions = model(images).cpu().numpy()
                val_preds.append(predictions)
                val_labels.append(labels.numpy())
        
        val_preds = np.concatenate(val_preds)
        val_labels = np.concatenate(val_labels)
        metrics = compute_metrics(val_labels, val_preds)
        val_r2 = metrics["r2"]
        
        if val_r2 > best_val_r2:
            best_val_r2 = val_r2
            patience_counter = 0
            yield {"epoch": epoch + 1, "val_r2": val_r2, "best": True}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                yield {"epoch": epoch + 1, "val_r2": val_r2, "best": False, "stopped": True}
                break
            yield {"epoch": epoch + 1, "val_r2": val_r2, "best": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3", region_name=REGION)
    
    xlsx = s3.get_object(Bucket=BUCKET, Key=f"{DATA_PREFIX}/groundtruth.xlsx")["Body"].read()
    metadata = pd.read_excel(io.BytesIO(xlsx), sheet_name="groundtruth")
    metadata["plot_id"] = metadata["range"].astype(str) + "_" + metadata["column"].astype(str)
    
    label_mean = float(metadata["sdcyld"].mean())
    label_std = float(metadata["sdcyld"].std())
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = OUTPUT_DIR / "plot_cache"
    
    splitter = GroupKFold(n_splits=args.cv_folds)
    cv_results = []
    all_predictions = np.full(len(metadata), np.nan, dtype=np.float32)
    
    for fold, (train_idx, val_idx) in enumerate(splitter.split(metadata, groups=metadata["plot_id"]), start=1):
        print(f"Training fold {fold}/{args.cv_folds}...", flush=True)
        
        train_dataset = PlotDataset(
            metadata.iloc[train_idx], cache_dir,
            label_mean=label_mean, label_std=label_std, augment=True
        )
        val_dataset = PlotDataset(
            metadata.iloc[val_idx], cache_dir,
            label_mean=label_mean, label_std=label_std, augment=False
        )
        
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
        )
        val_loader = DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
        )
        
        model = build_model().to(device)
        
        for status in train_fold(
            model, train_loader, val_loader, device,
            args.epochs, args.patience, args.learning_rate
        ):
            if status.get("best"):
                checkpoint_path = OUTPUT_DIR / f"fold_{fold}_best.pt"
                torch.save(model.state_dict(), checkpoint_path)
        
        model.eval()
        fold_predictions = []
        with torch.no_grad():
            for images in DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0):
                fold_predictions.append(model(images.to(device)).cpu().numpy())
        
        fold_preds_normalized = np.concatenate(fold_predictions)
        fold_preds_original = fold_preds_normalized * label_std + label_mean
        all_predictions[val_idx] = fold_preds_original
        
        val_actual = metadata.iloc[val_idx]["sdcyld"].to_numpy(dtype=np.float32)
        fold_metrics = compute_metrics(val_actual, fold_preds_original)
        cv_results.append({"fold": fold, **fold_metrics})
        
        print(
            f"Fold {fold} - r2={fold_metrics['r2']:.4f} rmse={fold_metrics['rmse']:.2f} "
            f"mae={fold_metrics['mae']:.2f} error_pct={fold_metrics['error_pct']:.2f}%",
            flush=True,
        )
    
    cv_df = pd.DataFrame(cv_results)
    cv_df.to_csv(OUTPUT_DIR / "cv_results.csv", index=False)
    
    actual = metadata["sdcyld"].to_numpy(dtype=np.float32)
    metrics = compute_metrics(actual, all_predictions)
    
    results = metadata[["shard", "range", "column", "sdcyld"]].copy()
    results["prediction"] = all_predictions
    results["residual"] = all_predictions - actual
    results.to_csv(OUTPUT_DIR / "out_of_fold_predictions.csv", index=False)
    
    lower = min(actual.min(), np.nanmin(all_predictions))
    upper = max(actual.max(), np.nanmax(all_predictions))
    plt.figure(figsize=(8, 8))
    plt.scatter(actual, all_predictions, alpha=0.75, edgecolors="none", color="#176b87")
    plt.plot([lower, upper], [lower, upper], "--", color="#d1495b", linewidth=2)
    plt.xlabel("Actual Yield")
    plt.ylabel("Out-of-Fold Predicted Yield")
    plt.title(
        f"Patch-Attention Model | R2={metrics['r2']:.3f}, RMSE={metrics['rmse']:.1f}, "
        f"MAE={metrics['mae']:.1f}, Error={metrics['error_pct']:.1f}%"
    )
    plt.xlim(lower, upper)
    plt.ylim(lower, upper)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "predicted_vs_actual.png", dpi=180)
    
    print(
        f"OOF r2={metrics['r2']:.4f} rmse={metrics['rmse']:.2f} "
        f"mae={metrics['mae']:.2f} error_pct={metrics['error_pct']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
