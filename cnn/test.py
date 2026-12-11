import argparse
import io
import sys
from pathlib import Path

import boto3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import BUCKET, DATA_PREFIX, PlotDataset
from model import build_model, compute_metrics

REGION = "us-east-1"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cnn"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    if not (OUTPUT_DIR / "fold_1_best.pt").exists():
        raise SystemExit("No trained models found. Run python train.py first.")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3", region_name=REGION)
    
    xlsx = s3.get_object(Bucket=BUCKET, Key=f"{DATA_PREFIX}/groundtruth.xlsx")["Body"].read()
    metadata = pd.read_excel(io.BytesIO(xlsx), sheet_name="groundtruth")
    metadata["plot_id"] = metadata["range"].astype(str) + "_" + metadata["column"].astype(str)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictions = np.full(len(metadata), np.nan, dtype=np.float32)
    
    splitter = GroupKFold(n_splits=5)
    cache_dir = OUTPUT_DIR / "plot_cache"

    for fold, (_, val_idx) in enumerate(splitter.split(metadata, groups=metadata["plot_id"]), start=1):
        dataset = PlotDataset(metadata.iloc[val_idx], cache_dir)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        
        model = build_model().to(device)
        checkpoint = OUTPUT_DIR / f"fold_{fold}_best.pt"
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        model.eval()
        
        fold_predictions = []
        with torch.no_grad():
            for images in loader:
                fold_predictions.append(model(images.to(device)).cpu().numpy())
        
        predictions[val_idx] = np.concatenate(fold_predictions)
        print(f"Predicted validation fold {fold}/5", flush=True)

    label_mean = float(metadata["sdcyld"].mean())
    label_std = float(metadata["sdcyld"].std())
    predictions = predictions * label_std + label_mean
    actual = metadata["sdcyld"].to_numpy(dtype=np.float32)
    metrics = compute_metrics(actual, predictions)

    results = metadata[["shard", "range", "column", "sdcyld"]].copy()
    results["prediction"] = predictions
    results["residual"] = predictions - actual
    results.to_csv(OUTPUT_DIR / "out_of_fold_predictions.csv", index=False)

    lower = min(actual.min(), predictions.min())
    upper = max(actual.max(), predictions.max())
    plt.figure(figsize=(8, 8))
    plt.scatter(actual, predictions, alpha=0.75, edgecolors="none", color="#176b87")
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
