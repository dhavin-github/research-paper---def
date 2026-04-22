# Deforestation Detection Using CNN

A deep learning project for detecting deforestation from multispectral satellite imagery using Convolutional Neural Networks (CNNs).

## Project Overview

This project implements a CNN-based model to classify satellite image patches as either deforested or not deforested. The model uses synthetic multispectral satellite data with 5 channels representing vegetation indices and temporal changes in reflectance values.

### Key Features

- **Deep Learning Architecture**: Custom CNN with 3 convolutional layers (5→16→32→64 channels)
- **Multispectral Data**: 5-channel satellite patches (RED_before, NIR_before, RED_after, NIR_after, NDVI_diff)
- **Synthetic Data Generation**: Realistic satellite patch generation with vegetation simulation
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1-Score, ROC-AUC metrics
- **Production-Ready**: Modular Python structure, configuration management, comprehensive logging

## Project Structure

```
deforestation_cnn_project/
├── config.py              # Configuration constants and hyperparameters
├── data.py                # Data generation and PyTorch dataset loading
├── model.py               # SmallCNN architecture definition
├── train.py               # Training pipeline with early stopping
├── evaluate.py            # Model evaluation and metrics calculation
├── utils.py               # Utility functions (plotting, etc.)
├── visualize.py           # Visualization functions for dataset and predictions
├── main.py                # Entry point for training pipeline
├── predict.py             # Inference script for making predictions
├── test_model.py          # Unit tests for model components
├── requirements.txt       # Python package dependencies
├── .gitignore             # Git ignore rules
└── README.md              # This file
```

## Installation

### Prerequisites

- Python 3.8+
- CUDA 11.8+ (optional, for GPU acceleration)

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd deforestation_cnn_project
   ```

2. **Create virtual environment**
   ```bash
   # Using venv (recommended)
   python -m venv venv
   
   # Activate virtual environment
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training

Run the training pipeline with default parameters:

```bash
python main.py
```

With custom parameters:

```bash
python main.py \
    --n-samples 1200 \
    --epochs 50 \
    --batch-size 64 \
    --lr 0.001 \
    --patience 10 \
    --device cpu \
    --visualize \
    --save-predictions
```

**Arguments:**
- `--n-samples`: Number of training samples (default: 1200)
- `--epochs`: Maximum number of training epochs (default: 50)
- `--batch-size`: Batch size for training (default: 64)
- `--lr`: Learning rate (default: 0.001)
- `--patience`: Early stopping patience (default: 10)
- `--seed`: Random seed for reproducibility (default: 42)
- `--output-dir`: Output directory for results (default: outputs/)
- `--device`: Device for training: cpu or cuda (default: cpu)
- `--visualize`: Generate visualization plots during training
- `--save-predictions`: Save sample prediction visualization

### Making Predictions

Predict on new samples:

```bash
# Generate random samples and predict
python predict.py --model-path outputs/experiment_*/best_model.pth --num-samples 20

# Predict from saved dataset
python predict.py \
    --model-path outputs/experiment_*/best_model.pth \
    --input-file outputs/experiment_*/dataset.npz \
    --output-file predictions.npz
```

### Running Tests

```bash
python -m pytest test_model.py -v

# Or directly run tests
python test_model.py
```

## Model Architecture

### SmallCNN

The model consists of:

**Feature Extraction:**
- Conv2d(5 → 16, kernel=3) → BatchNorm → ReLU → MaxPool(2)
- Conv2d(16 → 32, kernel=3) → BatchNorm → ReLU → MaxPool(2)
- Conv2d(32 → 64, kernel=3) → BatchNorm → ReLU → AdaptiveAvgPool2d(1)

**Classification Head:**
- Linear(64 → 32) → ReLU → Dropout(0.5)
- Linear(32 → 2) → Softmax

**Total Parameters:** ~26,242 trainable parameters

## Data Format

### Input Data

Each satellite patch is represented as a 5-channel multispectral image (32×32 pixels):

| Channel | Description |
|---------|-------------|
| 0 | RED reflectance (pre-event) |
| 1 | NIR reflectance (pre-event) |
| 2 | RED reflectance (post-event) |
| 3 | NIR reflectance (post-event) |
| 4 | NDVI difference (post - pre) |

### Labels

- **0**: Not deforested (intact forest)
- **1**: Deforested (forest cleared)

## Training Details

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Batch Size | 64 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |
| Max Epochs | 50 |
| Early Stopping Patience | 10 |
| Train/Val Split | 80/20 |

### Training Strategy

- **Optimizer**: Adam with learning rate scheduling (ReduceLROnPlateau)
- **Early Stopping**: Based on validation F1-score with patience of 10 epochs
- **Data Augmentation**: None (synthetic data is diverse)
- **Regularization**: Dropout (p=0.5) in classifier head

## Results

### Performance Metrics

On the validation set (240 samples):

```
Accuracy:  1.0000
Precision: 1.0000
Recall:    1.0000
F1-Score:  1.0000
ROC-AUC:   1.0000
```

### Training Convergence

- **Best Epoch**: 21/50
- **Final Training Loss**: 0.0012
- **Final Validation Loss**: 0.0008

## Output Structure

After running `main.py`, the following files are generated in `outputs/experiment_TIMESTAMP/`:

```
experiment_TIMESTAMP/
├── best_model.pth              # Trained model checkpoint
├── dataset.npz                 # Synthetic patches and labels
├── training_history.png        # Training curves plot
├── eval_metrics.png            # Confusion matrix & ROC curve
├── sample_predictions.png      # Sample prediction visualizations
├── evaluation_report.txt       # Detailed evaluation metrics
└── summary.txt                 # Experiment summary
```

## Configuration

Modify `config.py` to customize:

- Model architecture (channels, number of classes)
- Training parameters (batch size, learning rate, epochs)
- Data generation (number of samples, patch size)
- Output paths and directories

### Key Configuration Variables

```python
# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Data
PATCH_SIZE = 32
N_SAMPLES = 1200
TRAIN_RATIO = 0.8

# Training
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 50
PATIENCE = 10
SEED = 42
```

## Dependencies

- **torch 2.1.1**: Deep learning framework
- **torchvision 0.16.1**: Computer vision utilities
- **numpy 2.4.4**: Numerical computing
- **pandas 3.0.2**: Data manipulation
- **matplotlib 3.10.8**: Visualization
- **seaborn 0.13.2**: Statistical visualization
- **scikit-learn 1.8.0**: Machine learning utilities
- **Pillow 11.4.0**: Image processing

## Troubleshooting

### GPU not detected

If CUDA is not properly detected:

```bash
# Force CPU usage
python main.py --device cpu

# Check PyTorch installation
python -c "import torch; print(torch.cuda.is_available())"
```

### Out of Memory

Reduce batch size:

```bash
python main.py --batch-size 32
```

### Model not converging

Try adjusting learning rate:

```bash
python main.py --lr 0.0001 --epochs 100
```

## Performance Optimization

### Faster Training

1. **Use GPU**: Automatically detected with CUDA 11.8+
2. **Increase batch size**: Reduces number of iterations
3. **Reduce number of samples**: Use `--n-samples 600` for quick tests

### Better Performance

1. **Increase training epochs**: `--epochs 100`
2. **Lower learning rate**: `--lr 0.0001`
3. **Increase dataset size**: `--n-samples 5000`

## Future Enhancements

- [ ] Real satellite imagery integration (Landsat, Sentinel)
- [ ] Transfer learning from pretrained models (ResNet, VGG)
- [ ] Larger patch sizes and multi-scale processing
- [ ] Temporal series analysis (multi-date prediction)
- [ ] Web interface for deployment
- [ ] Model explainability analysis (LIME, SHAP)

## References

- [PyTorch Documentation](https://pytorch.org/docs/)
- [CNN for Image Classification](https://cs231n.github.io/)
- [Deforestation Detection Papers](https://scholar.google.com/scholar?q=deforestation+detection+satellite)

## License

This project is provided for research and educational purposes.

## Authors

- Research Team

## Contact

For questions or issues, please open an issue on the repository.

---

**Last Updated**: 2024
