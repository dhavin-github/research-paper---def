"""
CNN Model architecture for Deforestation Detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import MODEL_CONFIG
import torchvision.models as models

class PretrainedWrapper(nn.Module):
    """Wrapper to dynamically resize input to 224x224 for pretrained models"""
    def __init__(self, base_model):
        super(PretrainedWrapper, self).__init__()
        self.base_model = base_model
        
    def forward(self, x):
        # Resize from (N, C, 32, 32) to (N, C, 224, 224)
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        return self.base_model(x)

def count_parameters(model):
    """Count total and trainable parameters for any model"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


class SmallCNN(nn.Module):
    """Small Convolutional Neural Network for satellite image classification"""
    
    def __init__(self, in_channels=4, num_classes=2, num_filters=None, dropout_rate=0.5):
        super(SmallCNN, self).__init__()
        
        if num_filters is None:
            num_filters = [16, 32, 64]
        
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.num_filters = num_filters
        
        # Feature extraction layers
        self.features = nn.Sequential(
            # Conv block 1
            nn.Conv2d(in_channels, num_filters[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32 -> 16x16
            
            # Conv block 2
            nn.Conv2d(num_filters[0], num_filters[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[1]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16 -> 8x8
            
            # Conv block 3
            nn.Conv2d(num_filters[1], num_filters[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),  # 8x8 -> 1x1
        )
        
        # Classification layers
        self.classifier = nn.Sequential(
            nn.Linear(num_filters[2], num_filters[2] // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(num_filters[2] // 2, num_classes)
        )
    
    def forward(self, x):
        """Forward pass"""
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
    
    def count_parameters(self):
        """Count total and trainable parameters"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params, trainable_params


def create_model(device, in_channels=4, num_classes=2, num_filters=None, dropout_rate=0.5):
    """Create and initialize the model"""
    
    if num_filters is None:
        num_filters = MODEL_CONFIG['num_filters']
    
    model = SmallCNN(
        in_channels=in_channels,
        num_classes=num_classes,
        num_filters=num_filters,
        dropout_rate=dropout_rate
    )
    
    model = model.to(device)
    
    total_params, trainable_params = model.count_parameters()
    
    print("Model Architecture:")
    print(model)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    return model


def create_vgg16(device, in_channels=4, num_classes=2):
    """Create and initialize VGG16 model adapted for 4-channel input"""
    model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
    
    # Modify the first conv layer for 4 channels
    original_conv1 = model.features[0]
    new_conv1 = nn.Conv2d(in_channels, original_conv1.out_channels, 
                          kernel_size=original_conv1.kernel_size, 
                          stride=original_conv1.stride, 
                          padding=original_conv1.padding)
    # Copy weights for first 3 channels, initialize the 4th
    with torch.no_grad():
        new_conv1.weight[:, :3, :, :] = original_conv1.weight
        nn.init.kaiming_normal_(new_conv1.weight[:, 3:4, :, :])
        if original_conv1.bias is not None:
            new_conv1.bias = original_conv1.bias
    model.features[0] = new_conv1
    
    # Modify classifier for num_classes with dropout
    num_ftrs = model.classifier[6].in_features
    model.classifier[6] = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(num_ftrs, num_classes)
    )
    
    wrapper = PretrainedWrapper(model).to(device)
    total_params, trainable_params = count_parameters(wrapper)
    print("Model Architecture: VGG16")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    return wrapper


def create_resnet50(device, in_channels=4, num_classes=2):
    """Create and initialize ResNet50 model adapted for 4-channel input"""
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    
    original_conv1 = model.conv1
    new_conv1 = nn.Conv2d(in_channels, original_conv1.out_channels, 
                          kernel_size=original_conv1.kernel_size, 
                          stride=original_conv1.stride, 
                          padding=original_conv1.padding,
                          bias=original_conv1.bias is not None)
    with torch.no_grad():
        new_conv1.weight[:, :3, :, :] = original_conv1.weight
        nn.init.kaiming_normal_(new_conv1.weight[:, 3:4, :, :])
    model.conv1 = new_conv1
    
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(num_ftrs, num_classes)
    )
    
    wrapper = PretrainedWrapper(model).to(device)
    total_params, trainable_params = count_parameters(wrapper)
    print("Model Architecture: ResNet50")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    return wrapper


def create_mobilenet_v2(device, in_channels=4, num_classes=2):
    """Create and initialize MobileNetV2 model adapted for 4-channel input"""
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    
    original_conv1 = model.features[0][0]
    new_conv1 = nn.Conv2d(in_channels, original_conv1.out_channels, 
                          kernel_size=original_conv1.kernel_size, 
                          stride=original_conv1.stride, 
                          padding=original_conv1.padding,
                          bias=original_conv1.bias is not None)
    with torch.no_grad():
        new_conv1.weight[:, :3, :, :] = original_conv1.weight
        nn.init.kaiming_normal_(new_conv1.weight[:, 3:4, :, :])
    model.features[0][0] = new_conv1
    
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(num_ftrs, num_classes)
    )
    
    wrapper = PretrainedWrapper(model).to(device)
    total_params, trainable_params = count_parameters(wrapper)
    print("Model Architecture: MobileNetV2")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    return wrapper
