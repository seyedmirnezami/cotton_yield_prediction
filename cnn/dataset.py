import io
from pathlib import Path

import boto3
import numpy as np
import pyarrow.ipc as ipc
import torch
from torch.utils.data import Dataset

BUCKET = "bay-biotech-cv-np-cvdata-511690853002"
DATA_PREFIX = "PBT-AI-CV-poc/cotton_yield_prediction/dataset/2025/preprocessed/2025_session1_MS-LiDAR_native"
TARGET_SIZE = (1526, 256)


def _load_and_resize_image(s3_client, shard: str) -> np.ndarray:
    key = f"{DATA_PREFIX}/{shard}"
    body = s3_client.get_object(Bucket=BUCKET, Key=key)["Body"].read()
    table = ipc.open_stream(io.BytesIO(body)).read_all()
    column = table["image"].combine_chunks()
    
    height = column.type.value_type.list_size
    width = column.type.value_type.value_type.list_size
    channels = column.type.list_size
    values = column.values.values.values.to_numpy(zero_copy_only=True)
    image = values.reshape(len(column), channels, height, width)[0, :3]
    image = np.nan_to_num(image, nan=0.0, posinf=255.0, neginf=0.0)
    
    with torch.no_grad():
        resized = torch.nn.functional.interpolate(
            torch.from_numpy(np.array(image, copy=True)).unsqueeze(0),
            size=TARGET_SIZE,
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).numpy()
    
    return np.clip(resized, 0, 255).astype(np.uint8)


class PlotDataset(Dataset):
    def __init__(self, metadata, cache_dir, label_mean=None, label_std=None, augment=False):
        self.metadata = metadata.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.label_mean = label_mean
        self.label_std = label_std
        self.augment = augment
        self.s3 = boto3.client("s3")

    def __len__(self):
        return len(self.metadata)

    def _cache_path(self, shard: str) -> Path:
        return self.cache_dir / f"{Path(shard).stem}_rgb_{TARGET_SIZE[0]}x{TARGET_SIZE[1]}.npy"

    def _load_image(self, shard: str) -> np.ndarray:
        cache_path = self._cache_path(shard)
        if cache_path.exists():
            return np.load(cache_path, mmap_mode="r")
        image = _load_and_resize_image(self.s3, shard)
        np.save(cache_path, image)
        return image

    def __getitem__(self, index):
        row = self.metadata.iloc[index]
        image = torch.from_numpy(np.array(self._load_image(row["shard"]), copy=True)).float() / 255.0
        
        if self.augment:
            if torch.rand(()) > 0.5:
                image = torch.flip(image, dims=[2])
            if torch.rand(()) > 0.5:
                image = torch.flip(image, dims=[1])

        if self.label_mean is None:
            return image

        label = (float(row["sdcyld"]) - self.label_mean) / self.label_std
        return image, torch.tensor(label, dtype=torch.float32)
