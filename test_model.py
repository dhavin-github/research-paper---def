"""
Unit tests for Deforestation Detection Model
"""

import unittest
import numpy as np
import torch
from model import SmallCNN
from data import SatelliteDataset, generate_dataset
from config import DATASET_CONFIG, TRAINING_CONFIG, MODEL_CONFIG, DEVICE_CONFIG


class TestDataGeneration(unittest.TestCase):
    """Test cases for data generation"""
    
    def test_generate_patches_shape(self):
        """Test if generated patches have correct shape"""
        patches, labels = generate_satellite_patches(100, 32)
        
        self.assertEqual(patches.shape, (100, 5, 32, 32))
        self.assertEqual(labels.shape, (100,))
        self.assertTrue(np.all((labels == 0) | (labels == 1)))
    
    def test_generate_patches_values(self):
        """Test if patch values are in valid range"""
        patches, labels = generate_satellite_patches(50, 32)
        
        # Values should be roughly in [-1, 1] range
        self.assertTrue(np.all(patches >= -1.5))
        self.assertTrue(np.all(patches <= 1.5))
    
    def test_dataset_indexing(self):
        """Test SatelliteDataset indexing"""
        patches, labels = generate_satellite_patches(10, 32)
        dataset = SatelliteDataset(patches, labels)
        
        self.assertEqual(len(dataset), 10)
        
        x, y = dataset[0]
        self.assertEqual(x.shape, (5, 32, 32))
        self.assertIn(y, [0, 1])
        self.assertEqual(x.dtype, torch.float32)


class TestModelArchitecture(unittest.TestCase):
    """Test cases for model architecture"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.device = torch.device('cpu')
        self.model = SmallCNN(
            in_channels=MODEL_CONFIG['in_channels'],
            num_classes=MODEL_CONFIG['num_classes']
        ).to(self.device)
    
    def test_model_forward_pass(self):
        """Test forward pass through model"""
        batch_size = 4
        x = torch.randn(batch_size, 5, 32, 32).to(self.device)
        
        with torch.no_grad():
            output = self.model(x)
        
        self.assertEqual(output.shape, (batch_size, 2))
    
    def test_model_parameters(self):
        """Test if model has trainable parameters"""
        params = list(self.model.parameters())
        self.assertGreater(len(params), 0)
        
        total_params = sum(p.numel() for p in params if p.requires_grad)
        self.assertGreater(total_params, 0)
        self.assertTrue(total_params > 10000)  # At least 10K parameters
    
    def test_model_training_mode(self):
        """Test if model training mode works"""
        x = torch.randn(4, 5, 32, 32).to(self.device)
        
        self.model.train()
        output1 = self.model(x)
        output2 = self.model(x)
        
        # Dropout should add randomness in training mode
        # (not guaranteed to be different, but model should be trainable)
        self.assertEqual(output1.shape, (4, 2))
        self.assertEqual(output2.shape, (4, 2))
    
    def test_model_eval_mode(self):
        """Test if model evaluation mode works"""
        x = torch.randn(4, 5, 32, 32).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            output1 = self.model(x)
            output2 = self.model(x)
        
        # Should be identical in eval mode (no dropout)
        torch.testing.assert_close(output1, output2)


class TestDeviceConfiguration(unittest.TestCase):
    """Test cases for device configuration"""
    
    def test_device_setting(self):
        """Test if device is properly set"""
        use_cuda = DEVICE_CONFIG['use_cuda'] and torch.cuda.is_available()
        device = torch.device('cuda' if use_cuda else 'cpu')
        self.assertIn(device.type, ['cpu', 'cuda'])
    
    def test_tensor_to_device(self):
        """Test tensor migration to device"""
        use_cuda = DEVICE_CONFIG['use_cuda'] and torch.cuda.is_available()
        device = torch.device('cuda' if use_cuda else 'cpu')
        x = torch.randn(4, 5, 32, 32)
        x = x.to(device)
        
        self.assertEqual(x.device.type, device.type)


class TestModelConfig(unittest.TestCase):
    """Test cases for model configuration"""
    
    def test_config_keys(self):
        """Test if all required config keys exist"""
        # Check training config
        required_training_keys = [
            'batch_size', 'learning_rate', 'num_epochs',
            'early_stopping_patience', 'train_val_split'
        ]
        for key in required_training_keys:
            self.assertIn(key, TRAINING_CONFIG)
        
        # Check dataset config
        required_dataset_keys = ['n_samples', 'patch_size', 'seed']
        for key in required_dataset_keys:
            self.assertIn(key, DATASET_CONFIG)
    
    def test_model_config_keys(self):
        """Test if all required model config keys exist"""
        required_keys = ['in_channels', 'num_classes']
        
        for key in required_keys:
            self.assertIn(key, MODEL_CONFIG)
    
    def test_valid_hyperparameters(self):
        """Test if hyperparameters are valid"""
        self.assertGreater(TRAINING_CONFIG['batch_size'], 0)
        self.assertGreater(TRAINING_CONFIG['learning_rate'], 0)
        self.assertGreater(TRAINING_CONFIG['num_epochs'], 0)
        self.assertGreater(TRAINING_CONFIG['early_stopping_patience'], 0)
        self.assertGreater(TRAINING_CONFIG['train_val_split'], 0)
        self.assertLess(TRAINING_CONFIG['train_val_split'], 1)


class TestIntegration(unittest.TestCase):
    """Integration tests"""
    
    def setUp(self):
        """Set up test fixtures"""
        use_cuda = DEVICE_CONFIG['use_cuda'] and torch.cuda.is_available()
        self.device = torch.device('cuda' if use_cuda else 'cpu')
        self.patches, self.labels = generate_satellite_patches(20, 32)
        self.dataset = SatelliteDataset(self.patches, self.labels)
        self.model = SmallCNN(
            in_channels=MODEL_CONFIG['in_channels'],
            num_classes=MODEL_CONFIG['num_classes']
        ).to(self.device)
    
    def test_full_pipeline(self):
        """Test full pipeline from data to model"""
        # Data
        self.assertEqual(len(self.dataset), 20)
        
        # DataLoader
        from torch.utils.data import DataLoader
        loader = DataLoader(self.dataset, batch_size=4)
        
        # Get batch
        batch_count = 0
        for x, y in loader:
            batch_count += 1
            self.assertEqual(x.shape[0], 4)
            self.assertEqual(x.shape[1:], (5, 32, 32))
            self.assertEqual(y.shape[0], 4)
            
            # Forward pass
            x = x.to(self.device)
            y = y.to(self.device)
            
            with torch.no_grad():
                outputs = self.model(x)
            
            self.assertEqual(outputs.shape, (4, 2))
            
            if batch_count >= 2:
                break
        
        self.assertGreaterEqual(batch_count, 1)


def run_tests():
    """Run all unit tests"""
    unittest.main(argv=[''], exit=False, verbosity=2)


if __name__ == '__main__':
    run_tests()
