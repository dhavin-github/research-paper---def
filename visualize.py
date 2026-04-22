"""
Visualization module for Deforestation Detection
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
import torch
from config import VIS_CONFIG, CLASS_NAMES


def _finalize_figure(output_path=None, default_filename="figure.png"):
    """
    Finalize matplotlib figure in a non-blocking way.

    Previously these plotting utilities ended with plt.show(), which blocks
    script execution in many environments and halted the training pipeline.
    The fix is to always persist the figure and close it explicitly.
    """
    if output_path is None:
        output_dir = "results"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, default_filename)
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.savefig(output_path, dpi=VIS_CONFIG['dpi'])
    plt.close()
    return output_path


def plot_training_history(history, output_path=None):
    """Plot training history curves"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    epochs_range = range(1, len(history['train_loss']) + 1)
    
    # Loss
    axes[0, 0].plot(epochs_range, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0, 0].plot(epochs_range, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Model Loss over Epochs')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[0, 1].plot(epochs_range, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    axes[0, 1].plot(epochs_range, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Model Accuracy over Epochs')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Precision & Recall
    axes[1, 0].plot(epochs_range, history['val_precision'], 'g-', label='Precision', linewidth=2)
    axes[1, 0].plot(epochs_range, history['val_recall'], 'm-', label='Recall', linewidth=2)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].set_title('Validation Precision & Recall')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # F1-Score
    best_f1 = max(history['val_f1'])
    axes[1, 1].plot(epochs_range, history['val_f1'], 'orange', label='F1-Score', linewidth=2)
    axes[1, 1].axhline(y=best_f1, color='r', linestyle='--', label=f'Best F1: {best_f1:.4f}')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('F1-Score')
    axes[1, 1].set_title('Validation F1-Score over Epochs')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Fixed: replaced blocking plt.show() with save + close so pipeline continues.
    saved_path = _finalize_figure(output_path, "training_history.png")
    print(f"Training history plot saved to {saved_path}")


def plot_confusion_matrix_and_roc(cm, y_true, y_probs, output_path=None):
    """Plot confusion matrix and ROC curve"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Not Deforested', 'Deforested'],
                yticklabels=['Not Deforested', 'Deforested'],
                cbar_kws={'label': 'Count'})
    axes[0].set_ylabel('True Label')
    axes[0].set_xlabel('Predicted Label')
    axes[0].set_title('Confusion Matrix')
    
    # ROC Curve
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    axes[1].plot(fpr, tpr, color='darkorange', lw=2.5, label=f'ROC curve (AUC = {roc_auc:.4f})')
    axes[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    axes[1].set_xlim([0.0, 1.0])
    axes[1].set_ylim([0.0, 1.05])
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('ROC Curve')
    axes[1].legend(loc="lower right", fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Fixed: avoid interactive blocking that prevented full pipeline execution.
    saved_path = _finalize_figure(output_path, "eval_metrics.png")
    print(f"Confusion matrix and ROC curve saved to {saved_path}")


def plot_sample_predictions(X_data, y_true, model, device, val_indices=None, 
                            num_samples=12, output_path=None):
    """Visualize sample predictions"""
    
    if val_indices is None:
        val_indices = list(range(len(X_data)))
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    fig.suptitle('Sample Predictions on Validation Set', fontsize=16)
    
    sample_indices = np.random.choice(len(X_data), min(num_samples, len(X_data)), replace=False)
    
    for idx, sample_idx in enumerate(sample_indices):
        row = idx // 4
        col = idx % 4
        
        # Get patch
        patch = X_data[val_indices[sample_idx]]  # (5, 32, 32)
        
        # Calculate NDVI_before for visualization
        eps = 1e-6
        NDVI_b = (patch[1] - patch[0]) / (patch[1] + patch[0] + eps)
        
        # Get model prediction
        model.eval()
        with torch.no_grad():
            patch_tensor = torch.from_numpy(patch).unsqueeze(0).float().to(device)
            outputs = model(patch_tensor)
            probs = torch.softmax(outputs, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
            confidence = probs[0, pred_class].item()
        
        true_class = y_true[sample_idx]
        
        # Plot
        im = axes[row, col].imshow(NDVI_b, cmap=VIS_CONFIG['colormap'],
                                   vmin=VIS_CONFIG['ndvi_vmin'],
                                   vmax=VIS_CONFIG['ndvi_vmax'])
        
        true_label = CLASS_NAMES[true_class]
        pred_label = CLASS_NAMES[pred_class]
        match = '✓' if true_class == pred_class else '✗'
        
        axes[row, col].set_title(f"True: {true_label}\nPred: {pred_label} ({confidence:.2%})\n{match}",
                                fontsize=10)
        axes[row, col].axis('off')
    
    plt.tight_layout()
    
    # Fixed: close figure after saving so script does not wait on GUI backend.
    saved_path = _finalize_figure(output_path, "sample_predictions.png")
    print(f"Sample predictions plot saved to {saved_path}")


def visualize_dataset_samples(X_data, y_data, num_samples=20, output_path=None):
    """Visualize dataset samples"""
    
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    fig.suptitle('Sample Satellite Image Patches (NDVI Visualization)', fontsize=16)
    
    sample_indices = np.random.choice(len(X_data), num_samples, replace=False)
    
    for idx, sample_idx in enumerate(sample_indices):
        row = idx // 5
        col = idx % 5
        
        # Get patch
        patch = X_data[sample_idx]  # (5, 32, 32)
        label = y_data[sample_idx]
        
        # Calculate NDVI_before for visualization
        eps = 1e-6
        NDVI_b = (patch[1] - patch[0]) / (patch[1] + patch[0] + eps)
        
        im = axes[row, col].imshow(NDVI_b, cmap=VIS_CONFIG['colormap'],
                                   vmin=VIS_CONFIG['ndvi_vmin'],
                                   vmax=VIS_CONFIG['ndvi_vmax'])
        axes[row, col].set_title(CLASS_NAMES[label])
        axes[row, col].axis('off')
    
    plt.tight_layout()
    
    # Fixed: non-blocking figure handling for automated pipeline runs.
    saved_path = _finalize_figure(output_path, "dataset_samples.png")
    print(f"Dataset samples plot saved to {saved_path}")
