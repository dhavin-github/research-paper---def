"""
Main training and evaluation script for Deforestation Detection Model
"""

import os
import sys
import argparse
from datetime import datetime
import numpy as np
import pandas as pd
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as T

from config import (
    DATASET_CONFIG, TRAINING_CONFIG, DEVICE_CONFIG, 
    MODEL_CONFIG, PATHS, CLASS_NAMES, VIS_CONFIG
)
from data import SatelliteDataset, generate_dataset
from model import SmallCNN, create_vgg16, create_resnet50, create_mobilenet_v2, count_parameters
from train import train_model
from evaluate import evaluate_model, generate_report
from utils import set_seed
from visualize import (
    plot_training_history,
    plot_confusion_matrix_and_roc,
    plot_sample_predictions,
    visualize_dataset_samples
)


def create_dataloaders(patches, labels, config):
    """
    Create train and validation dataloaders
    
    Args:
        patches: Array of satellite patches
        labels: Array of labels
        config: Configuration dictionary
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    np.random.seed(config['seed'])
    indices = np.random.permutation(len(labels))
    train_size = int(len(labels) * config['train_ratio'])
    
    train_idx = indices[:train_size]
    val_idx = indices[train_size:]
    
    train_labels = labels[train_idx].copy()
    flip_mask = np.random.rand(len(train_labels)) < 0.03
    train_labels[flip_mask] = 1 - train_labels[flip_mask]
    
    train_transform = T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(15)
    ])
    
    train_dataset = SatelliteDataset(patches[train_idx], train_labels, transform=train_transform)
    val_dataset = SatelliteDataset(patches[val_idx], labels[val_idx])
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, val_loader, train_dataset, val_dataset


def freeze_backbone(model, model_name):
    """Freeze all layers except the classifier head"""
    base = model.base_model
    for param in base.parameters():
        param.requires_grad = False
        
    if model_name == "VGG16":
        for param in base.classifier.parameters():
            param.requires_grad = True
    elif model_name == "ResNet50":
        for param in base.fc.parameters():
            param.requires_grad = True
    elif model_name == "MobileNetV2":
        for param in base.classifier.parameters():
            param.requires_grad = True


def unfreeze_layers(model, model_name):
    """Unfreeze specific layers for fine-tuning"""
    base = model.base_model
    if model_name == "VGG16":
        for param in base.features[24:].parameters():
            param.requires_grad = True
    elif model_name == "ResNet50":
        for param in base.layer4.parameters():
            param.requires_grad = True
    elif model_name == "MobileNetV2":
        for param in base.features[16:].parameters():
            param.requires_grad = True


def main():
    """Main training pipeline"""
    
    # Parse arguments
    parser = argparse.ArgumentParser(
        description='Train Deforestation Detection CNN Model'
    )
    parser.add_argument(
        '--n-samples',
        type=int,
        default=DATASET_CONFIG['n_samples'],
        help=f'Number of training samples (default: {DATASET_CONFIG["n_samples"]})'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=TRAINING_CONFIG['num_epochs'],
        help=f'Number of epochs (default: {TRAINING_CONFIG["num_epochs"]})'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=TRAINING_CONFIG['batch_size'],
        help=f'Batch size (default: {TRAINING_CONFIG["batch_size"]})'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=TRAINING_CONFIG['learning_rate'],
        help=f'Learning rate (default: {TRAINING_CONFIG["learning_rate"]})'
    )
    parser.add_argument(
        '--patience',
        type=int,
        default=TRAINING_CONFIG['early_stopping_patience'],
        help=f'Early stopping patience (default: {TRAINING_CONFIG["early_stopping_patience"]})'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=DATASET_CONFIG['seed'],
        help=f'Random seed (default: {DATASET_CONFIG["seed"]})'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='C:/ml_outputs/',
        help='Output directory for results (default: C:/ml_outputs/)'
    )
    parser.add_argument(
        '--device',
        type=str,
        choices=['cpu', 'cuda'],
        default='cpu',
        help='Device to use for training'
    )
    parser.add_argument(
        '--no-visualize',
        action='store_true',
        help='Skip visualization plots (default: visualize enabled)'
    )
    parser.add_argument(
        '--no-predictions',
        action='store_true',
        help='Skip sample predictions visualization (default: enabled)'
    )
    
    args = parser.parse_args()
    
    # Invert flags (visualize is ON by default)
    args.visualize = not args.no_visualize
    args.save_predictions = not args.no_predictions
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"experiment_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("Deforestation Detection CNN Training Pipeline")
    print("=" * 60)
    print(f"Timestamp: {timestamp}")
    print(f"Output Directory: {output_dir}")
    print(f"Number of Samples: {args.n_samples}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Learning Rate: {args.lr}")
    print(f"Epochs: {args.epochs}")
    print(f"Early Stopping Patience: {args.patience}")
    print(f"Device: {args.device}")
    print("=" * 60)
    
    # ==================== DATA GENERATION ====================
    print("\n[1/5] Generating synthetic satellite patches...")
    patches, labels = generate_dataset(
        n_samples=args.n_samples,
        patch_size=DATASET_CONFIG['patch_size'],
        pos_ratio=DATASET_CONFIG['pos_ratio'],
        noise_sigma=DATASET_CONFIG['noise_sigma'],
        seed=args.seed,
        verbose=True
    )
    print(f"  Generated {patches.shape[0]} patches of shape {patches.shape[1:]}")
    print("DEBUG SHAPE:", patches.shape)
    print(f"  Class distribution: {np.bincount(labels)}")
    
    # Save dataset info
    np.savez(
        os.path.join(output_dir, 'dataset.npz'),
        patches=patches,
        labels=labels
    )
    
    if args.visualize:
        print("  Saving dataset visualization...")
        visualize_dataset_samples(
            patches, labels,
            num_samples=20,
            output_path=os.path.join(output_dir, 'dataset_samples.png')
        )
    
    # ==================== DATA LOADING ====================
    print("\n[2/5] Creating data loaders...")
    
    # Prepare dataloaders config
    dataloaders_config = {
        'train_ratio': TRAINING_CONFIG['train_val_split'],
        'seed': args.seed,
        'batch_size': args.batch_size,
        'num_workers': TRAINING_CONFIG['num_workers']
    }
    
    train_loader, val_loader, train_dataset, val_dataset = create_dataloaders(
        patches, labels, dataloaders_config
    )
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")
    
    # ==================== MODEL INITIALIZATION ====================
    print("\n[3/5] Initializing models...")
    device = torch.device(args.device)
    
    models_dict = {
        "SmallCNN": SmallCNN(
            in_channels=MODEL_CONFIG['in_channels'],
            num_classes=MODEL_CONFIG['num_classes']
        ).to(device),
        "VGG16": create_vgg16(
            device,
            in_channels=MODEL_CONFIG['in_channels'],
            num_classes=MODEL_CONFIG['num_classes']
        ),
        "ResNet50": create_resnet50(
            device,
            in_channels=MODEL_CONFIG['in_channels'],
            num_classes=MODEL_CONFIG['num_classes']
        ),
        "MobileNetV2": create_mobilenet_v2(
            device,
            in_channels=MODEL_CONFIG['in_channels'],
            num_classes=MODEL_CONFIG['num_classes']
        )
    }
    
    comparison_results = []
    
    # ==================== TRAINING & EVALUATION LOOP ====================
    print("\n[4/5] Training and Evaluating models...")
    
    for model_name, model in models_dict.items():
        print(f"\n" + "="*60)
        print(f"Training {model_name}...")
        print("="*60)
        
        # Count parameters
        if hasattr(model, 'count_parameters'):
            total_params, trainable_params = model.count_parameters()
        else:
            total_params, trainable_params = count_parameters(model)
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        
        start_time = time.time()
        
        if model_name == "SmallCNN":
            trained_model, history, best_f1 = train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                num_epochs=args.epochs,
                learning_rate=1e-3,
                early_stopping_patience=args.patience,
                weight_decay=0.0,
                verbose=True
            )
        else:
            print(f"  Phase 1 training (classifier only)...")
            freeze_backbone(model, model_name)
            _, history1, _ = train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                num_epochs=5,
                learning_rate=1e-4,
                early_stopping_patience=5,
                weight_decay=1e-4,
                verbose=True
            )
            
            print(f"  Phase 2 fine-tuning (unfrozen layers)...")
            unfreeze_layers(model, model_name)
            trained_model, history2, best_f1 = train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                num_epochs=args.epochs,
                learning_rate=1e-5,
                early_stopping_patience=args.patience,
                weight_decay=1e-4,
                verbose=True
            )
            
            # Merge histories
            history = {k: history1[k] + history2[k] for k in history1.keys()}
        
        end_time = time.time()
        training_time = end_time - start_time
        
        print(f"  Training completed in {training_time:.2f} seconds!")
        
        # Save best model
        best_model_path = os.path.join(output_dir, f'{model_name}_best_model.pth')
        try:
            torch.save(trained_model.state_dict(), best_model_path)
            print(f"  Best model saved to: {best_model_path}")
        except Exception as e:
            print(f"  [WARNING] Standard torch.save failed for {model_name}: {e}")
            try:
                torch.save(trained_model.state_dict(), best_model_path, _use_new_zipfile_serialization=False)
                print(f"  Best model saved (legacy format) to: {best_model_path}")
            except Exception as e2:
                print(f"  [WARNING] Fallback torch.save also failed for {model_name}: {e2}. Continuing...")
                
        print(f"  Best F1-Score: {best_f1:.4f}")
        
        if args.visualize:
            print("  Saving training history plots...")
            plot_training_history(
                history,
                output_path=os.path.join(output_dir, f'{model_name}_training_history.png')
            )
        
        print(f"\n  Evaluating {model_name}...")
        
        # Model is already the best model from training
        model = trained_model
        model.eval()
        
        # Evaluate on validation set
        metrics = evaluate_model(model, val_loader, device)
        
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1-Score: {metrics['f1_score']:.4f}")
        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        
        # Generate visualization plots
        if args.visualize:
            print("  Saving evaluation plots...")
            
            plot_confusion_matrix_and_roc(
                metrics['confusion_matrix'],
                metrics['y_true'],
                metrics['y_probs'],
                output_path=os.path.join(output_dir, f'{model_name}_eval_metrics.png')
            )
            
            if args.save_predictions:
                print("  Saving prediction samples...")
                plot_sample_predictions(
                    patches,
                    labels,
                    model,
                    device,
                    num_samples=12,
                    output_path=os.path.join(output_dir, f'{model_name}_sample_predictions.png')
                )
        
        # Generate report
        report_path = os.path.join(output_dir, f'{model_name}_evaluation_report.txt')
        generate_report(
            model=model,
            metrics=metrics,
            history=history,
            model_config=MODEL_CONFIG,
            training_config=TRAINING_CONFIG,
            report_path=report_path
        )
        
        print(f"  Report saved to: {report_path}")
        
        # Collect results for comparison
        comparison_results.append({
            "Model": model_name,
            "Accuracy": metrics['accuracy'],
            "Precision": metrics['precision'],
            "Recall": metrics['recall'],
            "F1-score": metrics['f1_score'],
            "ROC-AUC": metrics['roc_auc'],
            "Total Parameters": total_params,
            "Training Time (s)": training_time
        })
    
    # ==================== SUMMARY & COMPARISON ====================
    print("\n[5/5] Generating Comparison Reports...")
    
    df_comparison = pd.DataFrame(comparison_results)
    
    csv_path = os.path.join(output_dir, 'comparison_results.csv')
    df_comparison.to_csv(csv_path, index=False)
    
    txt_path = os.path.join(output_dir, 'comparison_report.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("Deforestation Detection - Multi-Model Comparison Report\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Number of Samples: {args.n_samples}\n")
        f.write(f"Device: {args.device}\n\n")
        f.write(df_comparison.to_string(index=False))
        f.write("\n\n" + "=" * 80 + "\n")
    
    print("\n" + "=" * 60)
    print("Training Pipeline Completed Successfully!")
    print("=" * 60)
    print(f"Output Directory: {output_dir}")
    print(f"Comparison Results saved to: {csv_path}")
    print(f"Comparison Report saved to: {txt_path}")
    print("=" * 60)
    
    print(f"\nFiles generated in {output_dir}:")
    print("  - dataset.npz (Synthetic patches and labels)")
    print("  - comparison_results.csv (Metrics for all models)")
    print("  - comparison_report.txt (Text report of metrics)")
    print("  For each model:")
    print("    - <model>_best_model.pth")
    print("    - <model>_training_history.png")
    print("    - <model>_eval_metrics.png")
    if args.save_predictions:
        print("    - <model>_sample_predictions.png")
    print("    - <model>_evaluation_report.txt")
    
    return output_dir, comparison_results


if __name__ == '__main__':
    main()
