"""
Inference script for Deforestation Detection Model
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

from model import SmallCNN
from config import MODEL_CONFIG, CLASS_NAMES, DEVICE_CONFIG, DATASET_CONFIG
from data import generate_dataset


class DeforestationPredictor:
    """Class for making predictions with trained model"""
    
    def __init__(self, model_path, device=None):
        """
        Initialize predictor with trained model
        
        Args:
            model_path: Path to saved model checkpoint
            device: Device to use (cpu or cuda)
        """
        if device is None:
            # Create default device
            use_cuda = DEVICE_CONFIG['use_cuda'] and torch.cuda.is_available()
            device = torch.device('cuda' if use_cuda else 'cpu')
        elif isinstance(device, str):
            device = torch.device(device)
        
        self.device = device
        self.model = SmallCNN(
            in_channels=MODEL_CONFIG['in_channels'],
            num_classes=MODEL_CONFIG['num_classes']
        ).to(self.device)
        
        # Load trained weights
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Loaded model from {model_path}")
    
    def predict_single(self, patch):
        """
        Make prediction on single patch
        
        Args:
            patch: Input patch of shape (5, 32, 32) as numpy array or tensor
            
        Returns:
            Dictionary with prediction results
        """
        # Convert to tensor if needed
        if isinstance(patch, np.ndarray):
            patch = torch.from_numpy(patch).float()
        
        # Add batch dimension if needed
        if patch.dim() == 3:
            patch = patch.unsqueeze(0)
        
        patch = patch.to(self.device)
        
        # Forward pass
        with torch.no_grad():
            outputs = self.model(patch)
            probs = torch.softmax(outputs, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
            confidence = probs[0, pred_class].item()
            all_probs = probs[0].cpu().numpy()
        
        return {
            'predicted_class': pred_class,
            'predicted_label': CLASS_NAMES[pred_class],
            'confidence': confidence,
            'probabilities': {
                'not_deforested': float(all_probs[0]),
                'deforested': float(all_probs[1])
            }
        }
    
    def predict_batch(self, patches):
        """
        Make predictions on batch of patches
        
        Args:
            patches: Input patches of shape (B, 5, 32, 32)
            
        Returns:
            List of prediction dictionaries
        """
        if isinstance(patches, np.ndarray):
            patches = torch.from_numpy(patches).float()
        
        patches = patches.to(self.device)
        
        with torch.no_grad():
            outputs = self.model(patches)
            probs = torch.softmax(outputs, dim=1)
        
        results = []
        for i in range(patches.shape[0]):
            pred_class = torch.argmax(probs[i]).item()
            confidence = probs[i, pred_class].item()
            all_probs = probs[i].cpu().numpy()
            
            results.append({
                'predicted_class': pred_class,
                'predicted_label': CLASS_NAMES[pred_class],
                'confidence': confidence,
                'probabilities': {
                    'not_deforested': float(all_probs[0]),
                    'deforested': float(all_probs[1])
                }
            })
        
        return results
    
    def predict_from_file(self, input_file, output_file=None):
        """
        Make predictions from saved dataset file
        
        Args:
            input_file: Path to numpy file containing patches
            output_file: Optional path to save predictions
            
        Returns:
            Results and optional save path
        """
        data = np.load(input_file, allow_pickle=True)
        patches = data['patches']
        
        results = self.predict_batch(patches)
        
        if output_file:
            # Save results
            predictions_array = np.array([r['predicted_class'] for r in results])
            confidences_array = np.array([r['confidence'] for r in results])
            
            np.savez(
                output_file,
                predictions=predictions_array,
                confidences=confidences_array,
                results=results
            )
            print(f"Predictions saved to {output_file}")
            return results, output_file
        
        return results


def main():
    """Main function"""
    
    parser = argparse.ArgumentParser(
        description='Make predictions using trained Deforestation Detection model'
    )
    parser.add_argument(
        '--model-path',
        type=str,
        required=True,
        help='Path to trained model checkpoint'
    )
    parser.add_argument(
        '--input-file',
        type=str,
        help='Path to input dataset file (.npz format)'
    )
    parser.add_argument(
        '--output-file',
        type=str,
        help='Path to save predictions'
    )
    parser.add_argument(
        '--num-samples',
        type=int,
        default=10,
        help='Number of samples to predict (if generating random samples)'
    )
    parser.add_argument(
        '--device',
        type=str,
        choices=['cpu', 'cuda'],
        default='cpu',
        help='Device to run inference on'
    )
    
    args = parser.parse_args()
    
    # Initialize predictor
    device = torch.device(args.device)
    predictor = DeforestationPredictor(args.model_path, device=device)
    
    if args.input_file:
        # Predict from file
        print(f"Loading predictions from {args.input_file}...")
        results = predictor.predict_from_file(args.input_file, args.output_file)
        
        # Print results summary
        if isinstance(results, tuple):
            results = results[0]
        
        print(f"\nPrediction Results ({len(results)} samples):")
        print("-" * 50)
        
        deforested_count = sum(1 for r in results if r['predicted_class'] == 1)
        not_deforested_count = len(results) - deforested_count
        avg_confidence = np.mean([r['confidence'] for r in results])
        
        print(f"Deforested: {deforested_count} ({100*deforested_count/len(results):.1f}%)")
        print(f"Not Deforested: {not_deforested_count} ({100*not_deforested_count/len(results):.1f}%)")
        print(f"Average Confidence: {avg_confidence:.4f}")
        print("-" * 50)
        
        print("\nSample predictions:")
        for i, result in enumerate(results[:5]):
            print(f"\nSample {i+1}:")
            print(f"  Predicted: {result['predicted_label']} ({result['confidence']:.4f})")
            print(f"  Not Deforested: {result['probabilities']['not_deforested']:.4f}")
            print(f"  Deforested: {result['probabilities']['deforested']:.4f}")
    
    else:
        # Generate random samples and predict
        print(f"Generating {args.num_samples} random satellite patches...")
        patches, _ = generate_dataset(
            n_samples=args.num_samples,
            patch_size=DATASET_CONFIG['patch_size'],
            pos_ratio=DATASET_CONFIG['pos_ratio'],
            noise_sigma=DATASET_CONFIG['noise_sigma'],
            seed=42,
            verbose=False
        )
        
        print("Making predictions...")
        results = predictor.predict_batch(patches)
        
        # Print results summary
        print(f"\nPrediction Results ({len(results)} samples):")
        print("-" * 50)
        
        deforested_count = sum(1 for r in results if r['predicted_class'] == 1)
        not_deforested_count = len(results) - deforested_count
        avg_confidence = np.mean([r['confidence'] for r in results])
        
        print(f"Deforested: {deforested_count} ({100*deforested_count/len(results):.1f}%)")
        print(f"Not Deforested: {not_deforested_count} ({100*not_deforested_count/len(results):.1f}%)")
        print(f"Average Confidence: {avg_confidence:.4f}")
        print("-" * 50)
        
        print("\nSample predictions:")
        for i, result in enumerate(results[:5]):
            print(f"\nSample {i+1}:")
            print(f"  Predicted: {result['predicted_label']} ({result['confidence']:.4f})")
            print(f"  Not Deforested: {result['probabilities']['not_deforested']:.4f}")
            print(f"  Deforested: {result['probabilities']['deforested']:.4f}")
        
        # Save results if output file specified
        if args.output_file:
            predictions_array = np.array([r['predicted_class'] for r in results])
            confidences_array = np.array([r['confidence'] for r in results])
            
            save_dir = os.path.dirname(args.output_file)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            
            np.savez(
                args.output_file,
                predictions=predictions_array,
                confidences=confidences_array,
                results=results
            )
            print(f"\nPredictions saved to {args.output_file}")


if __name__ == '__main__':
    main()
