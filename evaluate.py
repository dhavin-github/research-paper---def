"""
Evaluation and reporting module
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    roc_auc_score, roc_curve, auc
)
from train import validate
from config import CLASS_NAMES


def evaluate_model(model, val_loader, device):
    """Comprehensive model evaluation"""
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    
    val_loss, val_acc, val_prec, val_rec, val_f1, cm, y_true, y_pred, y_probs = validate(
        model, val_loader, criterion, device
    )
    
    # Fixed: guard ROC-AUC computation when validation labels are single-class.
    try:
        roc_auc = roc_auc_score(y_true, y_probs)
    except ValueError:
        roc_auc = float('nan')
    
    return {
        'loss': val_loss,
        'accuracy': val_acc,
        'precision': val_prec,
        'recall': val_rec,
        'f1_score': val_f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'y_true': y_true,
        'y_pred': y_pred,
        'y_probs': y_probs
    }


def print_metrics(metrics, title="Model Performance"):
    """Print evaluation metrics"""
    print("=" * 80)
    print(title)
    print("=" * 80)
    print(f"Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print("=" * 80)
    
    cm = metrics['confusion_matrix']
    print("\nConfusion Matrix:")
    print(cm)
    print(f"True Negatives:  {cm[0, 0]}")
    print(f"False Positives: {cm[0, 1]}")
    print(f"False Negatives: {cm[1, 0]}")
    print(f"True Positives:  {cm[1, 1]}")


def generate_report(model, metrics, history, model_config, training_config, report_path):
    """Generate detailed performance report"""
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    report_text = f"""
DEFORESTATION DETECTION CNN MODEL - RESULTS REPORT
===================================================

Model Architecture:
- Type: Convolutional Neural Network
- Input Channels: {model_config['in_channels']}
- Output Classes: {model_config['num_classes']}
- Conv Filters: {model_config['num_filters']}
- Dropout Rate: {model_config['dropout_rate']}
- Total Parameters: {total_params:,}
- Trainable Parameters: {trainable_params:,}

Training Configuration:
- Optimizer: Adam (lr={training_config['learning_rate']})
- Loss Function: CrossEntropyLoss
- Batch Size: {training_config['batch_size']}
- Epochs Trained: {len(history['train_loss'])}
- Early Stopping Patience: {training_config['early_stopping_patience']}
- Train/Val Split: {training_config['train_val_split']:.1%} / {1-training_config['train_val_split']:.1%}

Model Performance:
- Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)
- Precision: {metrics['precision']:.4f}
- Recall:    {metrics['recall']:.4f}
- F1-Score:  {metrics['f1_score']:.4f}
- ROC-AUC:   {metrics['roc_auc']:.4f}

Confusion Matrix:
                 Predicted
              Not Deforested  Deforested
True  Not Deforested     {metrics['confusion_matrix'][0, 0]:3d}          {metrics['confusion_matrix'][0, 1]:3d}
      Deforested         {metrics['confusion_matrix'][1, 0]:3d}          {metrics['confusion_matrix'][1, 1]:3d}

Training History:
- Initial Train Loss: {history['train_loss'][0]:.4f}
- Final Train Loss: {history['train_loss'][-1]:.4f}
- Best Val F1-Score: {max(history['val_f1']):.4f}
- Final Val Accuracy: {history['val_acc'][-1]:.4f}

Model Status: Successfully trained and evaluated
Report Generated: Yes
"""
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    return report_text


def get_roc_curve_data(y_true, y_probs):
    """Get ROC curve data"""
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, roc_auc
