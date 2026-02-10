"""
Utilities for visualization and evaluation.
"""

import os
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
import cv2
from tqdm import tqdm

from losses import MetricsTracker, print_metrics


def denormalize_image(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """
    Denormalize image for visualization.
    
    Args:
        image: Normalized image tensor [C, H, W] or [H, W, C]
        mean: Mean used for normalization
        std: Std used for normalization
        
    Returns:
        Denormalized image as numpy array
    """
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
    
    # Handle [C, H, W] format
    if image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))
    
    mean = np.array(mean)
    std = np.array(std)
    
    image = std * image + mean
    image = np.clip(image, 0, 1)
    
    return image


def create_overlay(image, mask, pred_mask, alpha=0.5):
    """
    Create overlay visualization with ground truth and predicted masks.
    
    Args:
        image: Original image [H, W, 3]
        mask: Ground truth mask [H, W]
        pred_mask: Predicted mask [H, W]
        alpha: Transparency for overlay
        
    Returns:
        Overlay image
    """
    # Ensure image is in [0, 1] range
    if image.max() > 1.0:
        image = image / 255.0
    
    # Create colored masks
    overlay = image.copy()
    
    # Ground truth in green
    green_mask = np.zeros_like(image)
    green_mask[..., 1] = mask
    overlay = cv2.addWeighted(overlay, 1, green_mask, alpha, 0)
    
    # Prediction in red
    red_mask = np.zeros_like(image)
    red_mask[..., 0] = pred_mask
    overlay = cv2.addWeighted(overlay, 1, red_mask, alpha, 0)
    
    # Overlap in yellow (green + red)
    overlap = mask * pred_mask
    yellow_mask = np.zeros_like(image)
    yellow_mask[..., 0] = overlap
    yellow_mask[..., 1] = overlap
    overlay = cv2.addWeighted(overlay, 1, yellow_mask, alpha, 0)
    
    return overlay


def create_contour_overlay(image, mask, pred_mask):
    """
    Create overlay with contours of masks.
    
    Args:
        image: Original image [H, W, 3]
        mask: Ground truth mask [H, W]
        pred_mask: Predicted mask [H, W]
        
    Returns:
        Image with contours
    """
    # Ensure image is in [0, 255] range and uint8
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8)
    
    result = image.copy()
    
    # Convert masks to uint8
    mask_uint8 = (mask * 255).astype(np.uint8)
    pred_mask_uint8 = (pred_mask * 255).astype(np.uint8)
    
    # Find contours
    gt_contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pred_contours, _ = cv2.findContours(pred_mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Draw ground truth contours in green
    cv2.drawContours(result, gt_contours, -1, (0, 255, 0), 2)
    
    # Draw predicted contours in red
    cv2.drawContours(result, pred_contours, -1, (255, 0, 0), 2)
    
    return result


def save_predictions(
    model,
    dataloader,
    device,
    save_dir,
    num_samples=10,
    threshold=0.5,
    denorm_mean=[0.485, 0.456, 0.406],
    denorm_std=[0.229, 0.224, 0.225]
):
    """
    Save prediction visualizations.
    
    Args:
        model: Trained model
        dataloader: Data loader
        device: Device
        save_dir: Directory to save predictions
        num_samples: Number of samples to save
        threshold: Threshold for binarizing predictions
        denorm_mean: Mean for denormalization
        denorm_std: Std for denormalization
    """
    model.eval()
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    samples_saved = 0
    
    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc="Saving predictions"):
            if samples_saved >= num_samples:
                break
            
            images = images.to(device)
            masks = masks.to(device)
            
            # Get predictions
            logits = model(images)
            probs = torch.sigmoid(logits)
            
            # Process each image in batch
            for i in range(images.size(0)):
                if samples_saved >= num_samples:
                    break
                
                # Get single sample
                img = images[i]
                mask = masks[i, 0]
                pred_prob = probs[i, 0]
                pred_mask = (pred_prob > threshold).float()
                
                # Denormalize image
                img_denorm = denormalize_image(img, denorm_mean, denorm_std)
                
                # Convert to numpy
                mask_np = mask.cpu().numpy()
                pred_mask_np = pred_mask.cpu().numpy()
                pred_prob_np = pred_prob.cpu().numpy()
                
                # Create visualizations
                fig, axes = plt.subplots(2, 3, figsize=(15, 10))
                
                # Original image
                axes[0, 0].imshow(img_denorm)
                axes[0, 0].set_title('Original Image')
                axes[0, 0].axis('off')
                
                # Ground truth mask
                axes[0, 1].imshow(mask_np, cmap='gray')
                axes[0, 1].set_title('Ground Truth')
                axes[0, 1].axis('off')
                
                # Predicted probability
                axes[0, 2].imshow(pred_prob_np, cmap='hot', vmin=0, vmax=1)
                axes[0, 2].set_title('Prediction (Probability)')
                axes[0, 2].axis('off')
                
                # Predicted mask
                axes[1, 0].imshow(pred_mask_np, cmap='gray')
                axes[1, 0].set_title(f'Prediction (Threshold={threshold})')
                axes[1, 0].axis('off')
                
                # Overlay
                overlay = create_overlay(img_denorm, mask_np, pred_mask_np, alpha=0.4)
                axes[1, 1].imshow(overlay)
                axes[1, 1].set_title('Overlay (GT=Green, Pred=Red, Overlap=Yellow)')
                axes[1, 1].axis('off')
                
                # Contour overlay
                contour_overlay = create_contour_overlay(img_denorm, mask_np, pred_mask_np)
                axes[1, 2].imshow(contour_overlay)
                axes[1, 2].set_title('Contours (GT=Green, Pred=Red)')
                axes[1, 2].axis('off')
                
                plt.tight_layout()
                plt.savefig(save_dir / f'sample_{samples_saved:03d}.png', dpi=150, bbox_inches='tight')
                plt.close()
                
                samples_saved += 1
    
    print(f"✓ Saved {samples_saved} prediction visualizations to {save_dir}")


@torch.no_grad()
def evaluate_model(model, dataloader, criterion, device):
    """
    Evaluate model on a dataset.
    
    Args:
        model: Trained model
        dataloader: Data loader
        criterion: Loss function
        device: Device
        
    Returns:
        Dictionary of metrics
    """
    model.eval()
    tracker = MetricsTracker()
    
    for images, masks in tqdm(dataloader, desc="Evaluating"):
        images = images.to(device)
        masks = masks.to(device)
        
        # Forward pass
        logits = model(images)
        total_loss, dice_loss, bce_loss = criterion(logits, masks)
        
        # Update metrics
        probs = torch.sigmoid(logits)
        tracker.update(
            total_loss.item(),
            dice_loss.item(),
            bce_loss.item(),
            probs,
            masks
        )
    
    metrics = tracker.get_metrics()
    return metrics


def plot_training_history(history, save_path=None):
    """
    Plot training history.
    
    Args:
        history: Dictionary containing training history
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Dice
    axes[0, 1].plot(epochs, history['train_dice'], 'b-', label='Train Dice')
    axes[0, 1].plot(epochs, history['val_dice'], 'r-', label='Val Dice')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Dice Score')
    axes[0, 1].set_title('Training and Validation Dice Score')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # ROC AUC
    axes[1, 0].plot(epochs, history['val_roc_auc'], 'g-', label='Val ROC AUC')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('ROC AUC')
    axes[1, 0].set_title('Validation ROC AUC')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # PR AUC
    axes[1, 1].plot(epochs, history['val_pr_auc'], 'm-', label='Val PR AUC')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('PR AUC')
    axes[1, 1].set_title('Validation PR AUC')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Training history plot saved to {save_path}")
    
    plt.show()


if __name__ == "__main__":
    # Test visualization functions
    print("Testing visualization utilities...")
    
    # Create dummy data
    image = np.random.rand(256, 256, 3)
    mask = np.random.randint(0, 2, (256, 256)).astype(np.float32)
    pred_mask = np.random.randint(0, 2, (256, 256)).astype(np.float32)
    
    # Test overlay
    overlay = create_overlay(image, mask, pred_mask)
    print(f"Overlay shape: {overlay.shape}")
    
    # Test contour overlay
    contour = create_contour_overlay(image, mask, pred_mask)
    print(f"Contour overlay shape: {contour.shape}")
    
    print("✓ Visualization utilities test passed")
