"""
Data generation and loading module for Deforestation Detection
"""

import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from config import DATASET_CONFIG, TRAINING_CONFIG


def smooth_noise(img, k=5):
    """Apply light box smoothing to reduce noise"""
    assert k % 2 == 1, "kernel size should be odd"
    pad = k // 2
    padded = np.pad(img, ((pad, pad), (pad, pad)), mode="reflect")
    out = np.zeros_like(img)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            out[i, j] = padded[i:i + k, j:j + k].mean()
    return out


def create_random_mask(h, w):
    """Create random rectangular or circular mask for deforestation"""
    mask = np.zeros((h, w), dtype=np.float32)
    if random.random() < 0.5:
        # Rectangle
        rh = random.randint(h // 5, h // 2)
        rw = random.randint(w // 5, w // 2)
        r0 = random.randint(0, h - rh)
        c0 = random.randint(0, w - rw)
        mask[r0:r0 + rh, c0:c0 + rw] = 1.0
    else:
        # Circle
        r = random.randint(min(h, w) // 6, min(h, w) // 3)
        cy = random.randint(r, h - r - 1)
        cx = random.randint(r, w - r - 1)
        yy, xx = np.ogrid[:h, :w]
        mask[(yy - cy)**2 + (xx - cx)**2 <= r**2] = 1.0
    
    mask = smooth_noise(mask, k=3)
    mask = np.clip(mask, 0.0, 1.0)
    return mask


def generate_satellite_patch(patch_size=32, noise_sigma=0.04, deforested=False):
    """Generate a single synthetic satellite patch"""
    # Base vegetation field with high stochastic scale/offset to increase intra-class variation.
    base = np.random.rand(patch_size, patch_size).astype(np.float32)
    k_size = random.choice([3, 5, 7, 9])
    base = smooth_noise(base, k=k_size)
    base = np.clip(base * np.random.uniform(0.5, 1.5) + np.random.uniform(-0.2, 0.2), 0, 1)
    base = (base - base.min()) / (base.max() - base.min() + 1e-6)
    
    # Base variations specific to classes
    bg_noise = noise_sigma * np.random.uniform(0.8, 1.5)
    
    # Before: reflectances influenced by vegetation
    RED_b = np.clip(
        0.25 + 0.25 * (1.0 - base) + bg_noise * np.random.randn(patch_size, patch_size),
        0, 1
    )
    NIR_b = np.clip(
        0.55 + 0.40 * base + bg_noise * np.random.randn(patch_size, patch_size),
        0, 1
    )
    
    # Structured Noise: Clouds / Shadows
    if random.random() < 0.2:  # 20% chance of clouds
        cloud_mask = create_random_mask(patch_size, patch_size) * np.random.uniform(0.1, 0.3)
        RED_b = np.clip(RED_b + cloud_mask, 0, 1)
        NIR_b = np.clip(NIR_b + cloud_mask, 0, 1)
    if random.random() < 0.15: # 15% chance of shadow
        shadow_mask = create_random_mask(patch_size, patch_size) * np.random.uniform(0.05, 0.2)
        RED_b = np.clip(RED_b - shadow_mask, 0, 1)
        NIR_b = np.clip(NIR_b - shadow_mask, 0, 1)
    
    # After: deforestation or natural variation
    RED_a = RED_b.copy()
    NIR_a = NIR_b.copy()
    
    if deforested:
        mask = create_random_mask(patch_size, patch_size)
        # Moderate deforestation signal with wide variance
        strength = np.random.uniform(0.5, 1.2)
        RED_a = np.clip(
            RED_a + (0.045 * strength) * mask + bg_noise * np.random.randn(patch_size, patch_size),
            0, 1
        )
        NIR_a = np.clip(
            NIR_a - (0.065 * strength) * mask + bg_noise * np.random.randn(patch_size, patch_size),
            0, 1
        )
    else:
        # Natural variability (sometimes visually looks like partial deforestation)
        if random.random() < 0.3:
            false_mask = create_random_mask(patch_size, patch_size) * np.random.uniform(0.1, 0.3)
            RED_a = np.clip(RED_a + 0.015 * false_mask, 0, 1)
            NIR_a = np.clip(NIR_a - 0.020 * false_mask, 0, 1)
            
        RED_a = np.clip(
            RED_a + bg_noise * np.random.randn(patch_size, patch_size),
            0, 1
        )
        NIR_a = np.clip(
            NIR_a + bg_noise * np.random.randn(patch_size, patch_size),
            0, 1
        )
    
    # Stack channels (4, H, W)
    X = np.stack([RED_b, NIR_b, RED_a, NIR_a], axis=0).astype(np.float32)
    y = int(deforested)
    
    return X, y


def generate_dataset(n_samples=1200, patch_size=32, pos_ratio=0.5, 
                     noise_sigma=0.04, seed=42, verbose=True):
    """Generate full synthetic dataset"""
    np.random.seed(seed)
    random.seed(seed)
    
    n_pos = int(n_samples * pos_ratio)
    n_neg = n_samples - n_pos
    
    data = []
    labels = []
    
    # Generate deforested samples
    for _ in range(n_pos):
        X, y = generate_satellite_patch(patch_size, noise_sigma, deforested=True)
        data.append(X)
        labels.append(y)
    
    # Generate non-deforested samples
    for _ in range(n_neg):
        X, y = generate_satellite_patch(patch_size, noise_sigma, deforested=False)
        data.append(X)
        labels.append(y)
    
    data = np.stack(data, axis=0)
    labels = np.array(labels, dtype=np.int64)
    
    # Shuffle
    idx = np.random.permutation(len(labels))
    
    if verbose:
        print(f"Generated dataset shape: {data.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Deforested samples: {labels.sum()}")
        print(f"Non-deforested samples: {(labels == 0).sum()}")
    
    return data[idx], labels[idx]


class SatelliteDataset(Dataset):
    """PyTorch Dataset for satellite patches"""
    def __init__(self, X, y, transform=None):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()
        self.transform = transform
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        x = self.X[idx]
        if self.transform:
            x = self.transform(x)
        return x, self.y[idx]


def create_data_loaders(X_data, y_data, batch_size=64, train_val_split=0.8, seed=42):
    """Create train and validation DataLoaders"""
    
    dataset = SatelliteDataset(X_data, y_data)
    
    n_total = len(dataset)
    n_train = int(train_val_split * n_total)
    n_val = n_total - n_train
    
    train_dataset, val_dataset = random_split(
        dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(seed)
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, val_loader, train_dataset, val_dataset


def load_or_generate_data(generate_new=True, verbose=True):
    """Load or generate dataset"""
    
    if generate_new or not os.path.exists('data/dataset.npz'):
        if verbose:
            print(f"Generating {DATASET_CONFIG['n_samples']} synthetic satellite patches...")
        
        X_data, y_data = generate_dataset(
            n_samples=DATASET_CONFIG['n_samples'],
            patch_size=DATASET_CONFIG['patch_size'],
            pos_ratio=DATASET_CONFIG['pos_ratio'],
            noise_sigma=DATASET_CONFIG['noise_sigma'],
            seed=DATASET_CONFIG['seed'],
            verbose=verbose
        )
        
        # Save dataset
        os.makedirs('data', exist_ok=True)
        np.savez('data/dataset.npz', X=X_data, y=y_data)
        if verbose:
            print("Dataset saved to data/dataset.npz")
    else:
        if verbose:
            print("Loading dataset from data/dataset.npz...")
        data = np.load('data/dataset.npz')
        X_data, y_data = data['X'], data['y']
        if verbose:
            print(f"Dataset loaded: {X_data.shape}")
    
    return X_data, y_data
