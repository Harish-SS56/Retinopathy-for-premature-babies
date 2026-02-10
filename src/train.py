"""
Main training script for HVDROPDB segmentation.

Usage:
    python src/train.py --task RIDGE --model unet --epochs 40 --batch-size 8
    python src/train.py --config config/my_config.yaml
"""

import argparse
import os
import sys
from pathlib import Path
import torch
import numpy as np
import random

# Add src to path
sys.path.append(str(Path(__file__).parent))

from config import load_config, save_config, merge_configs, Config
from dataset import create_dataloaders
from models import get_model
from losses import CombinedLoss
from trainer import Trainer, create_optimizer, create_scheduler
from utils import plot_training_history


def set_seed(seed=42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train segmentation model on HVDROPDB')
    
    # Config file
    parser.add_argument('--config', type=str, default='config/default_config.yaml',
                        help='Path to config file')
    
    # Override config options
    parser.add_argument('--task', type=str, choices=['BV', 'OD', 'RIDGE'],
                        help='Task name (BV, OD, or RIDGE)')
    parser.add_argument('--model', type=str, choices=['unet', 'transunet', 'segformer'],
                        help='Model name')
    parser.add_argument('--epochs', type=int,
                        help='Number of epochs')
    parser.add_argument('--batch-size', type=int,
                        help='Batch size')
    parser.add_argument('--lr', type=float,
                        help='Learning rate')
    parser.add_argument('--img-size', type=int,
                        help='Image size')
    parser.add_argument('--combine', type=lambda x: str(x).lower() == 'true',
                        help='Combine RetCam and Neo sources')
    parser.add_argument('--variant', type=str, default='b1',
                        help='SegFormer variant (b0-b5)')
    parser.add_argument('--resume', type=str,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--seed', type=int,
                        help='Random seed')
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    # Load config
    print("=" * 80)
    print("HVDROPDB Segmentation Training")
    print("=" * 80)
    
    if not Path(args.config).exists():
        print(f"⚠ Config file not found: {args.config}")
        print("Using default configuration")
        config = Config({
            'data': {
                'dataset_root': 'N:/GOAL/HVDROPDB_RetCam_Neo_Segmentation',
                'task': 'RIDGE',
                'combine_sources': True,
                'img_size': 512,
                'train_split': 0.8,
                'val_split': 0.1,
                'test_split': 0.1,
                'seed': 42,
                'num_workers': 4
            },
            'model': {
                'name': 'unet',
                'in_channels': 3,
                'out_channels': 1,
                'pretrained_encoder': False
            },
            'training': {
                'epochs': 40,
                'batch_size': 8,
                'learning_rate': 0.0001,
                'optimizer': 'adam',
                'scheduler': 'reducelronplateau',
                'use_amp': True,
                'save_dir': 'checkpoints'
            },
            'augmentation': {
                'normalize': {
                    'mean': [0.485, 0.456, 0.406],
                    'std': [0.229, 0.224, 0.225]
                }
            }
        })
    else:
        config = load_config(args.config)
    
    # Override config with command line arguments
    overrides = {}
    if args.task:
        overrides.setdefault('data', {})['task'] = args.task
    if args.model:
        overrides.setdefault('model', {})['name'] = args.model
    if args.epochs:
        overrides.setdefault('training', {})['epochs'] = args.epochs
    if args.batch_size:
        overrides.setdefault('training', {})['batch_size'] = args.batch_size
    if args.lr:
        overrides.setdefault('training', {})['learning_rate'] = args.lr
    if args.img_size:
        overrides.setdefault('data', {})['img_size'] = args.img_size
    if args.combine is not None:
        overrides.setdefault('data', {})['combine_sources'] = args.combine
    if args.variant:
        overrides.setdefault('model', {}).setdefault('segformer', {})['variant'] = args.variant
    if args.seed:
        overrides.setdefault('data', {})['seed'] = args.seed
    
    if overrides:
        config = merge_configs(config, overrides)
    
    # Set seed
    seed = config.data.seed if hasattr(config.data, 'seed') else 42
    set_seed(seed)
    print(f"\n✓ Random seed set to {seed}")
    
    # Print configuration
    print(f"\n📋 Configuration:")
    print(f"   Task: {config.data.task}")
    print(f"   Model: {config.model.name}")
    print(f"   Image size: {config.data.img_size}")
    print(f"   Combine sources: {config.data.combine_sources}")
    print(f"   Epochs: {config.training.epochs}")
    print(f"   Batch size: {config.training.batch_size}")
    print(f"   Learning rate: {config.training.learning_rate}")
    print(f"   Optimizer: {config.training.optimizer}")
    print(f"   Scheduler: {config.training.scheduler}")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n✓ Device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Create dataloaders
    print(f"\n📁 Loading dataset...")
    train_loader, val_loader, test_loader = create_dataloaders(
        root_dir=config.data.dataset_root,
        task=config.data.task,
        combine_sources=config.data.combine_sources,
        img_size=config.data.img_size,
        batch_size=config.training.batch_size,
        train_split=config.data.train_split,
        val_split=config.data.val_split,
        test_split=config.data.test_split,
        num_workers=config.data.num_workers,
        seed=seed,
        normalize_mean=config.augmentation.normalize.mean,
        normalize_std=config.augmentation.normalize.std
    )
    
    # Create model
    print(f"\n🏗️  Building model: {config.model.name.upper()}...")
    
    model_kwargs = {
        'in_channels': config.model.in_channels,
        'out_channels': config.model.out_channels
    }
    
    if config.model.name == 'unet':
        if hasattr(config.model, 'unet') and hasattr(config.model.unet, 'features'):
            model_kwargs['features'] = config.model.unet.features
    elif config.model.name == 'transunet':
        model_kwargs['img_size'] = config.data.img_size
        if hasattr(config.model, 'pretrained_encoder'):
            model_kwargs['use_pretrained'] = config.model.pretrained_encoder
    elif config.model.name == 'segformer':
        model_kwargs['img_size'] = config.data.img_size
        if hasattr(config.model, 'segformer') and hasattr(config.model.segformer, 'variant'):
            model_kwargs['variant'] = config.model.segformer.variant
        else:
            model_kwargs['variant'] = 'b1'  # Default variant
    
    model = get_model(config.model.name, **model_kwargs)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    # Create loss function
    criterion = CombinedLoss(
        dice_weight=config.training.loss_dice_weight if hasattr(config.training, 'loss_dice_weight') else 0.5,
        bce_weight=config.training.loss_bce_weight if hasattr(config.training, 'loss_bce_weight') else 0.5
    )
    
    # Create optimizer
    optimizer = create_optimizer(
        model,
        optimizer_name=config.training.optimizer,
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay if hasattr(config.training, 'weight_decay') else 1e-4,
        momentum=config.training.momentum if hasattr(config.training, 'momentum') else 0.9
    )
    
    # Create scheduler
    scheduler_kwargs = {}
    if hasattr(config.training, 'scheduler_step_size'):
        scheduler_kwargs['step_size'] = config.training.scheduler_step_size
    if hasattr(config.training, 'scheduler_gamma'):
        scheduler_kwargs['gamma'] = config.training.scheduler_gamma
    if hasattr(config.training, 'scheduler_patience'):
        scheduler_kwargs['patience'] = config.training.scheduler_patience
    if hasattr(config.training, 'scheduler_factor'):
        scheduler_kwargs['factor'] = config.training.scheduler_factor
    
    scheduler = create_scheduler(
        optimizer,
        scheduler_name=config.training.scheduler,
        **scheduler_kwargs
    )
    
    # Create save directory
    save_dir = Path(config.training.save_dir) / config.data.task / config.model.name
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config
    save_config(config, save_dir / 'config.yaml')
    print(f"\n✓ Configuration saved to {save_dir / 'config.yaml'}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        save_dir=save_dir,
        use_amp=config.training.use_amp
    )
    
    # Train
    print(f"\n🚀 Starting training...\n")
    resume_from = args.resume if args.resume else None
    trainer.train(num_epochs=config.training.epochs, resume_from=resume_from)
    
    # Plot training history
    print(f"\n📊 Plotting training history...")
    plot_training_history(
        trainer.history,
        save_path=save_dir / 'training_history.png'
    )
    
    print(f"\n✅ Training completed successfully!")
    print(f"   Best validation Dice: {trainer.best_val_dice:.4f}")
    print(f"   Checkpoints saved to: {save_dir}")
    print(f"   Training log: {save_dir / 'training_log.csv'}")


if __name__ == "__main__":
    main()
