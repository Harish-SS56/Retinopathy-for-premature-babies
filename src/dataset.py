"""
HVDROPDB Dataset Loader
Handles loading and preprocessing of HVDROPDB segmentation dataset.
Supports BV (Blood Vessels), OD (Optic Disc), and RIDGE tasks.
"""

import os
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt


class HVDROPDBDataset(Dataset):
    """
    Dataset class for HVDROPDB segmentation tasks.
    
    Args:
        root_dir: Root directory containing HVDROPDB dataset
        task: Task name - 'BV', 'OD', or 'RIDGE'
        image_dirs: List of image directories to load from
        mask_dirs: List of corresponding mask directories
        transform: Albumentations transform pipeline
        img_size: Target image size (height, width)
    """
    
    def __init__(
        self,
        root_dir: str,
        task: str,
        image_dirs: List[str],
        mask_dirs: List[str],
        transform: Optional[A.Compose] = None,
        img_size: Tuple[int, int] = (512, 512)
    ):
        self.root_dir = Path(root_dir)
        self.task = task.upper()
        self.image_dirs = image_dirs
        self.mask_dirs = mask_dirs
        self.transform = transform
        self.img_size = img_size
        
        # Load and match image-mask pairs
        self.samples = self._load_samples()
        
        print(f"✓ Loaded {len(self.samples)} samples for task {self.task}")
        
    def _load_samples(self) -> List[Dict[str, Path]]:
        """Load and match image-mask pairs from specified directories."""
        samples = []
        
        for img_dir, mask_dir in zip(self.image_dirs, self.mask_dirs):
            img_path = self.root_dir / img_dir
            mask_path = self.root_dir / mask_dir
            
            if not img_path.exists():
                print(f"⚠ Warning: Image directory not found: {img_path}")
                continue
            if not mask_path.exists():
                print(f"⚠ Warning: Mask directory not found: {mask_path}")
                continue
            
            # Get all image files
            image_files = self._get_image_files(img_path)
            mask_files = self._get_image_files(mask_path)
            
            # Create basename to file mapping
            image_map = {f.stem: f for f in image_files}
            mask_map = {f.stem: f for f in mask_files}
            
            # Match images with masks
            matched = 0
            for basename in image_map.keys():
                if basename in mask_map:
                    samples.append({
                        'image': image_map[basename],
                        'mask': mask_map[basename],
                        'basename': basename,
                        'source': img_dir
                    })
                    matched += 1
                else:
                    print(f"⚠ Warning: No mask found for image: {basename}")
            
            print(f"  {img_dir}: {matched}/{len(image_files)} images matched")
        
        if len(samples) == 0:
            raise ValueError(f"No valid image-mask pairs found for task {self.task}")
        
        return samples
    
    def _get_image_files(self, directory: Path) -> List[Path]:
        """Get all image files with supported extensions."""
        extensions = ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']
        files = []
        for ext in extensions:
            files.extend(directory.glob(ext))
        return sorted(files)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample.
        
        Returns:
            image: RGB image tensor [3, H, W]
            mask: Binary mask tensor [1, H, W]
        """
        sample = self.samples[idx]
        
        # Load image (convert to RGB)
        image = Image.open(sample['image']).convert('RGB')
        image = np.array(image)
        
        # Load mask (convert to grayscale)
        mask = Image.open(sample['mask']).convert('L')
        mask = np.array(mask)
        
        # Convert mask to binary (0 or 1)
        mask = (mask > 127).astype(np.float32)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        
        # Ensure mask has channel dimension [1, H, W]
        if isinstance(mask, torch.Tensor):
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
        else:
            mask = torch.from_numpy(mask).unsqueeze(0).float()
        
        return image, mask
    
    def get_sample_info(self, idx: int) -> Dict:
        """Get information about a specific sample."""
        return self.samples[idx]
    
    def get_stats(self) -> Dict:
        """Get dataset statistics."""
        sources = {}
        for sample in self.samples:
            source = sample['source']
            sources[source] = sources.get(source, 0) + 1
        
        # Sample a few images to get size statistics
        sizes = []
        for i in range(min(10, len(self.samples))):
            img = Image.open(self.samples[i]['image'])
            sizes.append(img.size)
        
        return {
            'total_samples': len(self.samples),
            'sources': sources,
            'sample_sizes': sizes
        }


def get_task_directories(task: str, combine_sources: bool = True) -> Tuple[List[str], List[str]]:
    """
    Get image and mask directories for a specific task.
    
    Args:
        task: Task name - 'BV', 'OD', or 'RIDGE'
        combine_sources: If True, combine RetCam and Neo sources
        
    Returns:
        image_dirs: List of image directory paths
        mask_dirs: List of mask directory paths
    """
    task = task.upper()
    
    task_mapping = {
        'BV': ('HVDROPDB-BV', 'Vessels'),
        'OD': ('HVDROPDB-OD', 'OpticDisc'),
        'RIDGE': ('HVDROPDB-RIDGE', 'Ridge')
    }
    
    if task not in task_mapping:
        raise ValueError(f"Unknown task: {task}. Must be one of {list(task_mapping.keys())}")
    
    folder, name = task_mapping[task]
    
    image_dirs = []
    mask_dirs = []
    
    if combine_sources:
        # Add both RetCam and Neo sources
        image_dirs.extend([
            f"{folder}/RetCam_{name}_images",
            f"{folder}/Neo_{name}_images"
        ])
        mask_dirs.extend([
            f"{folder}/RetCam_{name}_masks",
            f"{folder}/Neo_{name}_masks"
        ])
    else:
        # Only RetCam (default single source)
        image_dirs.append(f"{folder}/RetCam_{name}_images")
        mask_dirs.append(f"{folder}/RetCam_{name}_masks")
    
    return image_dirs, mask_dirs


def create_dataloaders(
    root_dir: str,
    task: str,
    combine_sources: bool = True,
    img_size: int = 512,
    batch_size: int = 8,
    train_split: float = 0.8,
    val_split: float = 0.1,
    test_split: float = 0.1,
    num_workers: int = 4,
    seed: int = 42,
    normalize_mean: List[float] = [0.485, 0.456, 0.406],
    normalize_std: List[float] = [0.229, 0.224, 0.225]
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train, validation, and test dataloaders.
    
    Args:
        root_dir: Root directory of dataset
        task: Task name (BV, OD, or RIDGE)
        combine_sources: Combine RetCam and Neo sources
        img_size: Target image size
        batch_size: Batch size
        train_split: Fraction for training
        val_split: Fraction for validation
        test_split: Fraction for testing
        num_workers: Number of workers for data loading
        seed: Random seed for reproducibility
        normalize_mean: Mean for normalization
        normalize_std: Std for normalization
        
    Returns:
        train_loader, val_loader, test_loader
    """
    # Get task directories
    image_dirs, mask_dirs = get_task_directories(task, combine_sources)
    
    # Define transforms
    train_transform = A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),
        A.Normalize(mean=normalize_mean, std=normalize_std),
        ToTensorV2()
    ])
    
    val_transform = A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=normalize_mean, std=normalize_std),
        ToTensorV2()
    ])
    
    # Create full dataset
    full_dataset = HVDROPDBDataset(
        root_dir=root_dir,
        task=task,
        image_dirs=image_dirs,
        mask_dirs=mask_dirs,
        transform=None,
        img_size=(img_size, img_size)
    )
    
    # Split dataset
    total_size = len(full_dataset)
    train_size = int(train_split * total_size)
    val_size = int(val_split * total_size)
    test_size = total_size - train_size - val_size
    
    # Use deterministic split
    torch.manual_seed(seed)
    train_indices, val_indices, test_indices = torch.utils.data.random_split(
        range(total_size),
        [train_size, val_size, test_size]
    )
    
    # Create subset datasets with appropriate transforms
    train_dataset = torch.utils.data.Subset(full_dataset, train_indices.indices)
    train_dataset.dataset.transform = train_transform
    
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices.indices)
    val_dataset.dataset.transform = val_transform
    
    test_dataset = torch.utils.data.Subset(full_dataset, test_indices.indices)
    test_dataset.dataset.transform = val_transform
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"\n📊 Dataset splits:")
    print(f"   Training:   {len(train_dataset)} samples")
    print(f"   Validation: {len(val_dataset)} samples")
    print(f"   Testing:    {len(test_dataset)} samples")
    
    return train_loader, val_loader, test_loader


def preview_dataset(dataset: HVDROPDBDataset, num_samples: int = 4, save_path: Optional[str] = None):
    """
    Preview dataset samples by displaying images and masks side by side.
    
    Args:
        dataset: HVDROPDBDataset instance
        num_samples: Number of samples to display
        save_path: Optional path to save the preview image
    """
    fig, axes = plt.subplots(num_samples, 2, figsize=(10, num_samples * 5))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(min(num_samples, len(dataset))):
        sample_info = dataset.get_sample_info(i)
        
        # Load raw image and mask
        image = Image.open(sample_info['image']).convert('RGB')
        mask = Image.open(sample_info['mask']).convert('L')
        
        # Display image
        axes[i, 0].imshow(image)
        axes[i, 0].set_title(f"Image: {sample_info['basename']}\nSource: {sample_info['source']}")
        axes[i, 0].axis('off')
        
        # Display mask
        axes[i, 1].imshow(mask, cmap='gray')
        axes[i, 1].set_title(f"Mask: {sample_info['basename']}")
        axes[i, 1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Preview saved to {save_path}")
    
    plt.show()


if __name__ == "__main__":
    # Test dataset loading
    root_dir = "N:/GOAL/HVDROPDB_RetCam_Neo_Segmentation"
    
    # Test RIDGE task
    print("=" * 60)
    print("Testing RIDGE task")
    print("=" * 60)
    
    image_dirs, mask_dirs = get_task_directories('RIDGE', combine_sources=True)
    dataset = HVDROPDBDataset(
        root_dir=root_dir,
        task='RIDGE',
        image_dirs=image_dirs,
        mask_dirs=mask_dirs,
        img_size=(512, 512)
    )
    
    # Print stats
    stats = dataset.get_stats()
    print(f"\n📈 Dataset Statistics:")
    print(f"   Total samples: {stats['total_samples']}")
    print(f"   Sources: {stats['sources']}")
    print(f"   Sample sizes: {stats['sample_sizes'][:5]}")
    
    # Test getting a sample
    image, mask = dataset[0]
    print(f"\n✓ Sample shape - Image: {image.shape}, Mask: {mask.shape}")
    
    # Preview samples
    preview_dataset(dataset, num_samples=4, save_path="dataset_preview.png")
