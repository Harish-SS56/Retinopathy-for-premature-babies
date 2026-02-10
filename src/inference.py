"""
Inference script for generating predictions and visualizations.

Usage:
    python src/inference.py --checkpoint checkpoints/RIDGE/unet/best_model.pth --task RIDGE --model unet
"""

import argparse
import sys
from pathlib import Path
import torch

# Add src to path
sys.path.append(str(Path(__file__).parent))

from config import load_config
from dataset import create_dataloaders
from models import get_model
from losses import CombinedLoss
from utils import save_predictions, evaluate_model, print_metrics


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Run inference on HVDROPDB dataset')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--task', type=str, default='RIDGE',
                        choices=['BV', 'OD', 'RIDGE'],
                        help='Task name')
    parser.add_argument('--model', type=str, default='unet',
                        choices=['unet', 'transunet', 'segformer'],
                        help='Model name')
    parser.add_argument('--variant', type=str, default='b1',
                        help='SegFormer variant (b0-b5)')
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--img-size', type=int, default=512,
                        help='Image size')
    parser.add_argument('--dataset-root', type=str,
                        default='N:/GOAL/HVDROPDB_RetCam_Neo_Segmentation',
                        help='Dataset root directory')
    parser.add_argument('--combine', action='store_true',
                        help='Combine RetCam and Neo sources')
    parser.add_argument('--output-dir', type=str, default='outputs',
                        help='Output directory for predictions')
    parser.add_argument('--num-samples', type=int, default=20,
                        help='Number of samples to visualize')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Threshold for binarizing predictions')
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'val', 'test'],
                        help='Dataset split to evaluate')
    
    return parser.parse_args()


def main():
    """Main inference function."""
    args = parse_args()
    
    print("=" * 80)
    print("HVDROPDB Segmentation Inference")
    print("=" * 80)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n✓ Device: {device}")
    
    # Check checkpoint exists
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return
    
    print(f"\n📁 Loading checkpoint: {checkpoint_path}")
    
    # Create dataloaders
    print(f"\n📁 Loading dataset...")
    train_loader, val_loader, test_loader = create_dataloaders(
        root_dir=args.dataset_root,
        task=args.task,
        combine_sources=args.combine,
        img_size=args.img_size,
        batch_size=args.batch_size,
        train_split=0.8,
        val_split=0.1,
        test_split=0.1,
        num_workers=4,
        seed=42
    )
    
    # Select split
    if args.split == 'train':
        dataloader = train_loader
    elif args.split == 'val':
        dataloader = val_loader
    else:
        dataloader = test_loader
    
    print(f"   Using {args.split} split with {len(dataloader.dataset)} samples")
    
    # Create model
    print(f"\n🏗️  Building model: {args.model.upper()}...")
    
    model_kwargs = {
        'in_channels': 3,
        'out_channels': 1
    }
    
    if args.model == 'transunet':
        model_kwargs['img_size'] = args.img_size
    elif args.model == 'segformer':
        model_kwargs['img_size'] = args.img_size
        model_kwargs['variant'] = args.variant
    
    model = get_model(args.model, **model_kwargs)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print(f"   ✓ Loaded checkpoint from epoch {checkpoint['epoch']}")
    if 'best_val_dice' in checkpoint:
        print(f"   ✓ Best validation Dice: {checkpoint['best_val_dice']:.4f}")
    
    # Create loss function
    criterion = CombinedLoss()
    
    # Evaluate model
    print(f"\n🔍 Evaluating model on {args.split} set...")
    metrics = evaluate_model(model, dataloader, criterion, device)
    print_metrics(metrics, prefix=f"{args.split.capitalize()}")
    
    # Save predictions
    output_dir = Path(args.output_dir) / args.task / args.model / args.split
    print(f"\n💾 Saving predictions to {output_dir}...")
    save_predictions(
        model=model,
        dataloader=dataloader,
        device=device,
        save_dir=output_dir,
        num_samples=args.num_samples,
        threshold=args.threshold
    )
    
    print(f"\n✅ Inference completed successfully!")
    print(f"   Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
