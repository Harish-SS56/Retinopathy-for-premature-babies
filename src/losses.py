"""
Loss functions and evaluation metrics for segmentation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation.
    
    Dice coefficient measures overlap between prediction and ground truth.
    Dice = 2 * |A ∩ B| / (|A| + |B|)
    """
    
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predicted probabilities [B, 1, H, W]
            target: Ground truth masks [B, 1, H, W]
            
        Returns:
            Dice loss (1 - Dice coefficient)
        """
        pred = pred.view(-1)
        target = target.view(-1)
        
        intersection = (pred * target).sum()
        dice = (2.0 * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        
        return 1 - dice


class CombinedLoss(nn.Module):
    """
    Combined loss: Dice Loss + Binary Cross Entropy.
    
    Args:
        dice_weight: Weight for Dice loss
        bce_weight: Weight for BCE loss
    """
    
    def __init__(self, dice_weight=0.5, bce_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice_loss = DiceLoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
    
    def forward(self, pred_logits, target):
        """
        Args:
            pred_logits: Model output logits [B, 1, H, W]
            target: Ground truth masks [B, 1, H, W]
            
        Returns:
            Combined loss
        """
        # Apply sigmoid for Dice loss
        pred_probs = torch.sigmoid(pred_logits)
        
        # Calculate losses
        dice = self.dice_loss(pred_probs, target)
        bce = self.bce_loss(pred_logits, target)
        
        # Combine losses
        total_loss = self.dice_weight * dice + self.bce_weight * bce
        
        return total_loss, dice, bce


def dice_coefficient(pred, target, threshold=0.5, smooth=1.0):
    """
    Calculate Dice coefficient metric.
    
    Args:
        pred: Predicted probabilities [B, 1, H, W]
        target: Ground truth masks [B, 1, H, W]
        threshold: Threshold for binarizing predictions
        smooth: Smoothing factor
        
    Returns:
        Dice coefficient
    """
    # Binarize predictions
    pred_binary = (pred > threshold).float()
    
    pred_flat = pred_binary.view(-1)
    target_flat = target.view(-1)
    
    intersection = (pred_flat * target_flat).sum()
    dice = (2.0 * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    
    return dice.item()


def iou_score(pred, target, threshold=0.5, smooth=1e-6):
    """
    Calculate Intersection over Union (IoU) metric.
    
    Args:
        pred: Predicted probabilities [B, 1, H, W]
        target: Ground truth masks [B, 1, H, W]
        threshold: Threshold for binarizing predictions
        smooth: Smoothing factor
        
    Returns:
        IoU score
    """
    # Binarize predictions
    pred_binary = (pred > threshold).float()
    
    pred_flat = pred_binary.view(-1)
    target_flat = target.view(-1)
    
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    
    return iou.item()


def precision_recall_f1(pred, target, threshold=0.5):
    """
    Calculate precision, recall, and F1 score.
    
    Args:
        pred: Predicted probabilities [B, 1, H, W]
        target: Ground truth masks [B, 1, H, W]
        threshold: Threshold for binarizing predictions
        
    Returns:
        precision, recall, f1
    """
    # Binarize predictions
    pred_binary = (pred > threshold).float()
    
    pred_flat = pred_binary.view(-1).cpu().numpy()
    target_flat = target.view(-1).cpu().numpy()
    
    tp = ((pred_flat == 1) & (target_flat == 1)).sum()
    fp = ((pred_flat == 1) & (target_flat == 0)).sum()
    fn = ((pred_flat == 0) & (target_flat == 1)).sum()
    
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
    
    return precision, recall, f1


def compute_auc_metrics(pred, target):
    """
    Compute ROC AUC and PR AUC metrics.
    
    Args:
        pred: Predicted probabilities [B, 1, H, W]
        target: Ground truth masks [B, 1, H, W]
        
    Returns:
        roc_auc, pr_auc
    """
    pred_flat = pred.view(-1).cpu().numpy()
    target_flat = target.view(-1).cpu().numpy()
    
    # Check if we have both classes
    if len(np.unique(target_flat)) < 2:
        return 0.0, 0.0
    
    try:
        roc_auc = roc_auc_score(target_flat, pred_flat)
        pr_auc = average_precision_score(target_flat, pred_flat)
    except Exception as e:
        print(f"⚠ Warning: Could not compute AUC metrics: {e}")
        roc_auc = 0.0
        pr_auc = 0.0
    
    return roc_auc, pr_auc


class MetricsTracker:
    """Track and compute metrics during training/evaluation."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all metrics."""
        self.total_loss = 0.0
        self.total_dice_loss = 0.0
        self.total_bce_loss = 0.0
        self.total_dice_coef = 0.0
        self.total_iou = 0.0
        self.all_preds = []
        self.all_targets = []
        self.count = 0
    
    def update(self, loss, dice_loss, bce_loss, pred, target):
        """
        Update metrics with batch results.
        
        Args:
            loss: Total loss value
            dice_loss: Dice loss value
            bce_loss: BCE loss value
            pred: Predicted probabilities [B, 1, H, W]
            target: Ground truth masks [B, 1, H, W]
        """
        batch_size = pred.size(0)
        self.total_loss += loss * batch_size
        self.total_dice_loss += dice_loss * batch_size
        self.total_bce_loss += bce_loss * batch_size
        
        # Compute metrics
        dice = dice_coefficient(pred, target)
        iou = iou_score(pred, target)
        
        self.total_dice_coef += dice * batch_size
        self.total_iou += iou * batch_size
        
        # Store predictions and targets for AUC computation
        self.all_preds.append(pred.detach().cpu())
        self.all_targets.append(target.detach().cpu())
        
        self.count += batch_size
    
    def get_metrics(self):
        """
        Get average metrics.
        
        Returns:
            Dictionary of metrics
        """
        if self.count == 0:
            return {}
        
        # Concatenate all predictions and targets
        all_preds = torch.cat(self.all_preds, dim=0)
        all_targets = torch.cat(self.all_targets, dim=0)
        
        # Compute AUC metrics
        roc_auc, pr_auc = compute_auc_metrics(all_preds, all_targets)
        
        # Compute precision, recall, F1
        precision, recall, f1 = precision_recall_f1(all_preds, all_targets)
        
        metrics = {
            'loss': self.total_loss / self.count,
            'dice_loss': self.total_dice_loss / self.count,
            'bce_loss': self.total_bce_loss / self.count,
            'dice': self.total_dice_coef / self.count,
            'iou': self.total_iou / self.count,
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        
        return metrics


def print_metrics(metrics, prefix=""):
    """
    Print metrics in a formatted way.
    
    Args:
        metrics: Dictionary of metrics
        prefix: Prefix for the metrics (e.g., "Train", "Val")
    """
    print(f"{prefix} Metrics:")
    print(f"  Loss: {metrics['loss']:.4f} (Dice: {metrics['dice_loss']:.4f}, BCE: {metrics['bce_loss']:.4f})")
    print(f"  Dice: {metrics['dice']:.4f}")
    print(f"  IoU: {metrics['iou']:.4f}")
    print(f"  ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"  PR AUC: {metrics['pr_auc']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}, F1: {metrics['f1']:.4f}")


if __name__ == "__main__":
    # Test loss functions
    print("Testing loss functions and metrics...")
    
    # Create dummy predictions and targets
    pred_logits = torch.randn(2, 1, 256, 256)
    pred_probs = torch.sigmoid(pred_logits)
    target = torch.randint(0, 2, (2, 1, 256, 256)).float()
    
    # Test losses
    dice_loss_fn = DiceLoss()
    dice_loss_val = dice_loss_fn(pred_probs, target)
    print(f"Dice Loss: {dice_loss_val:.4f}")
    
    combined_loss_fn = CombinedLoss()
    total_loss, dice_loss, bce_loss = combined_loss_fn(pred_logits, target)
    print(f"Combined Loss: {total_loss:.4f} (Dice: {dice_loss:.4f}, BCE: {bce_loss:.4f})")
    
    # Test metrics
    dice = dice_coefficient(pred_probs, target)
    print(f"Dice Coefficient: {dice:.4f}")
    
    iou = iou_score(pred_probs, target)
    print(f"IoU Score: {iou:.4f}")
    
    roc_auc, pr_auc = compute_auc_metrics(pred_probs, target)
    print(f"ROC AUC: {roc_auc:.4f}, PR AUC: {pr_auc:.4f}")
    
    precision, recall, f1 = precision_recall_f1(pred_probs, target)
    print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
    
    # Test MetricsTracker
    tracker = MetricsTracker()
    tracker.update(total_loss.item(), dice_loss.item(), bce_loss.item(), pred_probs, target)
    metrics = tracker.get_metrics()
    print_metrics(metrics, prefix="Test")
