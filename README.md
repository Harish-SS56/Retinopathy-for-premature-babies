# HVDROPDB Segmentation Project

A complete PyTorch implementation for training and evaluating U-Net and TransUNet models on the HVDROPDB (Hemorrhage Vessel Density Retinopathy Of Prematurity Database) dataset for medical image segmentation.

## 🎯 Project Overview

This project provides a robust, modular framework for binary segmentation on three tasks:
- **BV (Blood Vessels)**: Retinal vessel segmentation
- **OD (Optic Disc)**: Optic disc segmentation  
- **RIDGE (Ridge)**: Ridge detection in retinal images

### Key Features

✅ **Modular Architecture**: Clean separation of concerns (dataset, models, training, evaluation)  
✅ **Two Models**: U-Net and TransUNet implementations  
✅ **Comprehensive Metrics**: Dice, IoU, Precision, Recall, F1, ROC AUC, PR AUC  
✅ **Mixed Precision Training**: Faster training with automatic mixed precision  
✅ **Robust Data Pipeline**: Albumentations for augmentation, automatic image-mask matching  
✅ **Visualization**: Overlay predictions with ground truth, contour visualization  
✅ **Checkpointing**: Save best and last models, resume training  
✅ **CSV Logging**: Track all metrics across epochs  
✅ **Configurable**: YAML config files + command-line overrides

## 📁 Project Structure

```
N:\GOAL\
├── HVDROPDB_RetCam_Neo_Segmentation/     # Dataset directory
│   ├── HVDROPDB-BV/                       # Blood vessels task
│   │   ├── RetCam_Vessels_images/
│   │   ├── RetCam_Vessels_masks/
│   │   ├── Neo_Vessels_images/
│   │   └── Neo_Vessels_masks/
│   ├── HVDROPDB-OD/                       # Optic disc task
│   │   ├── Retcam_OpticDisc_images/
│   │   ├── Retcam_OpticDisc_masks/
│   │   ├── Neo_OpticDisc_images/
│   │   └── Neo_OpticDisc_masks/
│   └── HVDROPDB-RIDGE/                    # Ridge task
│       ├── RetCam_Ridge_images/
│       ├── RetCam_Ridge_masks/
│       ├── Neo_Ridge_images/
│       └── Neo_Ridge_masks/
│
├── config/
│   └── default_config.yaml               # Default configuration
│
├── src/
│   ├── dataset.py                        # Dataset loader with augmentations
│   ├── models/
│   │   ├── __init__.py                   # Model factory
│   │   ├── unet.py                       # U-Net implementation
│   │   └── transunet.py                  # TransUNet implementation
│   ├── losses.py                         # Loss functions and metrics
│   ├── trainer.py                        # Training loop and utilities
│   ├── utils.py                          # Visualization and evaluation
│   ├── config.py                         # Config management
│   ├── train.py                          # Main training script
│   └── inference.py                      # Inference and visualization
│
├── checkpoints/                          # Saved model checkpoints
├── outputs/                              # Prediction visualizations
├── requirements.txt                      # Python dependencies
└── README.md                             # This file
```

## 🚀 Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended, but CPU is supported)
- 8GB+ RAM
- Dataset already downloaded to `N:\GOAL\HVDROPDB_RetCam_Neo_Segmentation\`

### Setup

1. **Install dependencies**:
```powershell
pip install -r requirements.txt
```

2. **Verify dataset structure**:
```powershell
# Check that images and masks exist
Get-ChildItem "N:\GOAL\HVDROPDB_RetCam_Neo_Segmentation\HVDROPDB-RIDGE\RetCam_Ridge_images" | Select-Object -First 5
```

## 📚 Usage

### Quick Start: Train U-Net on RIDGE

Train U-Net on the RIDGE task using both RetCam and Neo images:

```powershell
python src/train.py --task RIDGE --model unet --epochs 40 --batch-size 8 --combine True
```

### Train TransUNet on RIDGE

```powershell
python src/train.py --task RIDGE --model transunet --epochs 40 --batch-size 4 --lr 0.0001
```

### Train on Other Tasks

**Blood Vessels (BV)**:
```powershell
python src/train.py --task BV --model unet --epochs 40
```

**Optic Disc (OD)**:
```powershell
python src/train.py --task OD --model unet --epochs 40
```

### Using Configuration Files

Edit `config/default_config.yaml` and run:
```powershell
python src/train.py --config config/default_config.yaml
```

Or create a custom config:
```powershell
python src/train.py --config config/my_custom_config.yaml
```

### Resume Training

```powershell
python src/train.py --task RIDGE --model unet --resume checkpoints/RIDGE/unet/last_model.pth
```

### Run Inference

Generate predictions and visualizations:

```powershell
# Evaluate on test set
python src/inference.py --checkpoint checkpoints/RIDGE/unet/best_model.pth --task RIDGE --model unet --num-samples 20

# Evaluate on validation set
python src/inference.py --checkpoint checkpoints/RIDGE/unet/best_model.pth --task RIDGE --model unet --split val --num-samples 10
```

## 🎛️ Command-Line Arguments

### Training (`train.py`)

| Argument | Description | Default |
|----------|-------------|---------|
| `--config` | Path to YAML config file | `config/default_config.yaml` |
| `--task` | Task name: BV, OD, or RIDGE | From config |
| `--model` | Model: unet or transunet | From config |
| `--epochs` | Number of training epochs | From config |
| `--batch-size` | Batch size | From config |
| `--lr` | Learning rate | From config |
| `--img-size` | Image size (height=width) | From config |
| `--combine` | Combine RetCam + Neo (True/False) | From config |
| `--resume` | Path to checkpoint to resume | None |
| `--seed` | Random seed | 42 |

### Inference (`inference.py`)

| Argument | Description | Default |
|----------|-------------|---------|
| `--checkpoint` | Path to model checkpoint | **Required** |
| `--task` | Task name: BV, OD, or RIDGE | RIDGE |
| `--model` | Model: unet or transunet | unet |
| `--split` | Dataset split: train, val, test | test |
| `--num-samples` | Number of samples to visualize | 20 |
| `--threshold` | Probability threshold for masks | 0.5 |
| `--output-dir` | Output directory | outputs |

## 📊 Output Files

After training, you'll find:

```
checkpoints/RIDGE/unet/
├── best_model.pth              # Best model (highest val Dice)
├── last_model.pth              # Last epoch checkpoint
├── config.yaml                 # Saved configuration
├── training_log.csv            # Epoch-by-epoch metrics
└── training_history.png        # Training curves plot
```

After inference:

```
outputs/RIDGE/unet/test/
├── sample_000.png              # Prediction visualization
├── sample_001.png
└── ...
```

## 📈 Metrics

The following metrics are computed and logged:

- **Dice Coefficient**: Overlap between prediction and ground truth
- **IoU (Intersection over Union)**: Jaccard index
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1 Score**: Harmonic mean of precision and recall
- **ROC AUC**: Area under ROC curve
- **PR AUC**: Area under Precision-Recall curve (especially useful for imbalanced data)

## 🏗️ Model Architectures

### U-Net

Classic encoder-decoder architecture with skip connections:
- 4 encoder blocks with max pooling
- 4 decoder blocks with upsampling
- Skip connections preserve spatial information
- ~7.8M parameters (default config)

### TransUNet

Hybrid CNN-Transformer architecture:
- CNN encoder for low-level features and skip connections
- Vision Transformer for global context
- U-Net style decoder
- ~50M+ parameters (with ViT encoder)

## 🔧 Configuration

Key configuration options in `config/default_config.yaml`:

```yaml
data:
  task: RIDGE                   # BV, OD, or RIDGE
  img_size: 512                 # Input image size
  combine_sources: true         # Combine RetCam + Neo

model:
  name: unet                    # unet or transunet
  
training:
  epochs: 40
  batch_size: 8
  learning_rate: 0.0001
  optimizer: adam               # adam or sgd
  scheduler: reducelronplateau  # steplr, reducelronplateau, none
  use_amp: true                 # Mixed precision training
```

## 💡 Tips for Best Results

1. **Start with U-Net**: It's faster and more stable than TransUNet
2. **Batch Size**: Use 8 for U-Net, 4 for TransUNet on 8GB GPU
3. **Learning Rate**: 1e-4 (Adam) works well for most cases
4. **Data Augmentation**: Already configured (flips, rotation, brightness/contrast)
5. **Early Stopping**: Monitor validation Dice; typically converges in 20-40 epochs
6. **Combine Sources**: Using both RetCam and Neo improves generalization

## 🧪 Expected Results

Based on the dataset (100 images per task, 50 RetCam + 50 Neo):

| Model | Task | Train Dice | Val Dice | Test Dice |
|-------|------|------------|----------|-----------|
| U-Net | RIDGE | ~0.85-0.90 | ~0.75-0.85 | ~0.75-0.85 |
| U-Net | BV | ~0.80-0.85 | ~0.70-0.80 | ~0.70-0.80 |
| U-Net | OD | ~0.90-0.95 | ~0.85-0.90 | ~0.85-0.90 |
| TransUNet | RIDGE | ~0.85-0.92 | ~0.75-0.88 | ~0.75-0.88 |

*Note: Results depend on random seed, hyperparameters, and data split*

## 🐛 Troubleshooting

### Out of Memory Error
- Reduce batch size: `--batch-size 4` or `--batch-size 2`
- Reduce image size: `--img-size 256`
- Use gradient accumulation (modify trainer.py)

### Low Dice Score
- Train for more epochs: `--epochs 60`
- Check data augmentation (too aggressive?)
- Verify dataset (correct masks?)
- Try different learning rate: `--lr 0.00005`

### Slow Training
- Ensure CUDA is available: Check with `torch.cuda.is_available()`
- Reduce `num_workers` in config if CPU bottleneck
- Use smaller image size: `--img-size 256`

## 📝 Dataset Information

**HVDROPDB Dataset**: 
- 3 tasks: Blood Vessels (BV), Optic Disc (OD), Ridge (RIDGE)
- 2 sources per task: RetCam and Neo imaging
- 50 images per source (100 total per task)
- Image formats: PNG
- Mask format: Grayscale PNG (0=background, 255=foreground)

## 🔬 Example Workflow

**Complete pipeline for RIDGE segmentation:**

```powershell
# 1. Train U-Net
python src/train.py --task RIDGE --model unet --epochs 40 --batch-size 8 --combine True

# 2. Evaluate on test set
python src/inference.py --checkpoint checkpoints/RIDGE/unet/best_model.pth --task RIDGE --model unet --num-samples 20

# 3. Train TransUNet for comparison
python src/train.py --task RIDGE --model transunet --epochs 40 --batch-size 4

# 4. Evaluate TransUNet
python src/inference.py --checkpoint checkpoints/RIDGE/transunet/best_model.pth --task RIDGE --model transunet --num-samples 20
```

## 📊 Comparison Table Template

After training both models, create a comparison:

| Model | Dice | IoU | Precision | Recall | ROC AUC | PR AUC | F1 |
|-------|------|-----|-----------|--------|---------|--------|-----|
| U-Net | 0.XXX | 0.XXX | 0.XXX | 0.XXX | 0.XXX | 0.XXX | 0.XXX |
| TransUNet | 0.XXX | 0.XXX | 0.XXX | 0.XXX | 0.XXX | 0.XXX | 0.XXX |

*Values from `training_log.csv` in checkpoint directories*

## 🎨 Visualization Outputs

Each prediction visualization includes:
1. **Original Image**: Input retinal image
2. **Ground Truth**: Original mask
3. **Prediction (Probability)**: Raw model output (heatmap)
4. **Prediction (Binary)**: Thresholded mask
5. **Overlay**: GT (green) + Pred (red) + Overlap (yellow)
6. **Contours**: GT contours (green) + Pred contours (red)

## 🤝 Contributing

To extend this project:
- Add new models in `src/models/`
- Add new loss functions in `src/losses.py`
- Add new augmentations in `src/dataset.py`
- Modify config schema in `config/default_config.yaml`

## 📄 License

This is an educational/research project for medical image segmentation.

## 🙏 Acknowledgments

- HVDROPDB dataset creators
- U-Net: Ronneberger et al.
- TransUNet: Chen et al.
- PyTorch, Albumentations, timm libraries

## 📧 Support

For issues or questions:
1. Check the troubleshooting section
2. Review the configuration file
3. Verify dataset structure and paths

---

**Ready to start? Try this:**

```powershell
# Quick test run (1 epoch)
python src/train.py --task RIDGE --model unet --epochs 1 --batch-size 4

# Full training
python src/train.py --task RIDGE --model unet --epochs 40 --batch-size 8 --combine True
```

Good luck with your segmentation experiments! 🚀
