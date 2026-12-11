# Cotton Yield Prediction - Patch-Attention Model

Predict cotton yield from UAV imagery using a patch-based attention mechanism.

## Architecture

```
Input (1276×214) → Resize (1526×256) → Extract 22 patches (128×128)
→ ResNet-18 Encoder → Attention Mechanism → Weighted Aggregation
→ Regression Head (512→256→64→1) → Yield Prediction
```

## Setup

```bash
pip install -r requirements.txt
```

## Training

```bash
cd cnn
python train.py --epochs 50 --batch-size 2 --cv-folds 5 --patience 10
```

## Evaluation

```bash
cd cnn
python test.py
```

## Model Details

- **Input**: 1526×256 RGB images
- **Patches**: 22 non-overlapping 128×128 patches
- **Encoder**: ResNet-18 (pretrained, frozen)
- **Features**: 512-dimensional per patch
- **Attention**: 512→128→1 (softmax)
- **Aggregation**: Weighted sum (permutation-invariant)
- **Head**: 512→256→64→1 (ReLU + Dropout 0.3)
- **Loss**: Mean Squared Error (MSE)
- **Optimizer**: AdamW (lr=1e-4, weight_decay=1e-4)
- **CV**: GroupKFold (k=5)
- **Early Stopping**: patience=10 on validation R²

## Outputs

- `outputs/cnn/predicted_vs_actual.png` - Visualization
- `outputs/cnn/out_of_fold_predictions.csv` - Predictions
- `outputs/cnn/cv_results.csv` - Metrics
- `outputs/cnn/fold_*_best.pt` - Checkpoints
