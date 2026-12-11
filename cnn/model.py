import numpy as np
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class PatchAttentionModel(nn.Module):
    INPUT_SIZE = (1526, 256)
    PATCH_SIZE = 128
    ENCODER_DIM = 512
    DROPOUT = 0.3

    def __init__(self):
        super().__init__()
        resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.patch_encoder = nn.Sequential(*list(resnet.children())[:-1])
        self.attention = nn.Sequential(
            nn.Linear(self.ENCODER_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Softmax(dim=1),
        )
        self.head = nn.Sequential(
            nn.Linear(self.ENCODER_DIM, 256),
            nn.ReLU(),
            nn.Dropout(self.DROPOUT),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(self.DROPOUT),
            nn.Linear(64, 1),
        )

    def forward(self, images):
        batch_size = images.shape[0]
        patches = self._extract_patches(images)
        num_patches = patches.shape[1]
        
        patches_flat = patches.view(batch_size * num_patches, 3, 128, 128)
        patch_features = self.patch_encoder(patches_flat)
        patch_features = patch_features.view(batch_size * num_patches, self.ENCODER_DIM)
        patch_features = patch_features.view(batch_size, num_patches, self.ENCODER_DIM)
        
        attention_logits = self.attention(patch_features)
        attention_weights = attention_logits.squeeze(2)
        
        plot_features = torch.sum(
            attention_weights.unsqueeze(2) * patch_features,
            dim=1
        )
        predictions = self.head(plot_features).squeeze(1)
        return predictions

    def _extract_patches(self, images):
        batch_size, channels, height, width = images.shape
        patch_h, patch_w = self.PATCH_SIZE, self.PATCH_SIZE
        
        num_patches_h = height // patch_h
        num_patches_w = width // patch_w
        
        h_crop = num_patches_h * patch_h
        w_crop = num_patches_w * patch_w
        images_cropped = images[:, :, :h_crop, :w_crop]
        
        patches = images_cropped.view(
            batch_size, channels,
            num_patches_h, patch_h,
            num_patches_w, patch_w
        )
        
        patches = patches.permute(0, 2, 4, 1, 3, 5).contiguous()
        patches = patches.view(
            batch_size,
            num_patches_h * num_patches_w,
            channels,
            patch_h,
            patch_w
        )
        return patches


def build_model() -> nn.Module:
    return PatchAttentionModel()


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    residual = np.sum((y_true - y_pred) ** 2)
    total = np.sum((y_true - np.mean(y_true)) ** 2)
    return {
        "r2": float(1.0 - residual / (total + 1e-8)),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "error_pct": float(100.0 * np.mean(np.abs(y_true - y_pred)) / (np.mean(np.abs(y_true)) + 1e-8)),
    }
