"""
Dataset preview script - visualize samples from the dataset.

Usage:
    python preview_dataset.py --task RIDGE --num-samples 4
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from dataset import HVDROPDBDataset, get_task_directories, preview_dataset


def parse_args():
    parser = argparse.ArgumentParser(description='Preview HVDROPDB dataset')
    parser.add_argument('--task', type=str, default='RIDGE',
                        choices=['BV', 'OD', 'RIDGE'],
                        help='Task name')
    parser.add_argument('--num-samples', type=int, default=4,
                        help='Number of samples to display')
    parser.add_argument('--combine', action='store_true',
                        help='Combine RetCam and Neo sources')
    parser.add_argument('--save', type=str, default='dataset_preview.png',
                        help='Path to save preview image')
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 80)
    print(f"HVDROPDB Dataset Preview - Task: {args.task}")
    print("=" * 80)
    
    # Dataset root
    dataset_root = "N:/GOAL/HVDROPDB_RetCam_Neo_Segmentation"
    
    # Get directories
    image_dirs, mask_dirs = get_task_directories(args.task, combine_sources=args.combine)
    
    # Create dataset
    dataset = HVDROPDBDataset(
        root_dir=dataset_root,
        task=args.task,
        image_dirs=image_dirs,
        mask_dirs=mask_dirs,
        img_size=(512, 512)
    )
    
    # Print statistics
    stats = dataset.get_stats()
    print(f"\n📊 Dataset Statistics:")
    print(f"   Total samples: {stats['total_samples']}")
    print(f"   Sources: {stats['sources']}")
    print(f"   Sample image sizes: {stats['sample_sizes'][:5]}")
    
    # Preview samples
    print(f"\n🖼️  Displaying {args.num_samples} samples...")
    preview_dataset(dataset, num_samples=args.num_samples, save_path=args.save)
    
    print(f"\n✅ Preview completed!")


if __name__ == "__main__":
    main()
