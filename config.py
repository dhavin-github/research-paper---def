"""
Configuration and constants for Deforestation Detection CNN Model
"""

# ============================================================================
# Dataset Configuration
# ============================================================================
DATASET_CONFIG = {
    'n_samples': 1200,
    'patch_size': 32,
    'pos_ratio': 0.5,  # Positive class ratio (deforested)
    'noise_sigma': 0.08,
    'seed': 42,
}

# ============================================================================
# Model Configuration
# ============================================================================
MODEL_CONFIG = {
    'in_channels': 4,
    'num_classes': 2,
    'num_filters': [16, 32, 64],
    'kernel_size': 3,
    'dropout_rate': 0.7,  # Increased from 0.5 for stronger regularization
}

# ============================================================================
# Training Configuration
# ============================================================================
TRAINING_CONFIG = {
    'num_epochs': 50,
    'batch_size': 64,
    'learning_rate': 0.001,
    'weight_decay': 0.0005,  # Added L2 regularization (increased from 0.0)
    'early_stopping_patience': 15,
    'scheduler_patience': 5,
    'scheduler_factor': 0.5,
    'train_val_split': 0.8,
    'num_workers': 0,
}

# ============================================================================
# Paths Configuration
# ============================================================================
PATHS = {
    'data_dir': 'data',
    'models_dir': 'models',
    'results_dir': 'results',
    'plots_dir': 'results/plots',
    'model_save': 'models/deforestation_cnn_model.pt',
    'report_save': 'results/model_report.txt',
}

# ============================================================================
# Device Configuration
# ============================================================================
DEVICE_CONFIG = {
    'use_cuda': True,
    'num_threads': 4,
}

# ============================================================================
# Visualization Configuration
# ============================================================================
VIS_CONFIG = {
    'sample_size': 12,
    'figsize': (16, 12),
    'dpi': 100,
    'colormap': 'RdYlGn',
    'ndvi_vmin': -1,
    'ndvi_vmax': 1,
}

# ============================================================================
# Data Channel Names
# ============================================================================
CHANNEL_NAMES = [
    'RED_before',
    'NIR_before',
    'RED_after',
    'NIR_after',
]

# ============================================================================
# Class Names
# ============================================================================
CLASS_NAMES = {
    0: 'Not Deforested',
    1: 'Deforested',
}
