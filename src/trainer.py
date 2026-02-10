"""
Training utilities including trainer class and helper functions.
"""

import os
import csv
from pathlib import Path
from typing import Dict, Optional
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from losses import CombinedLoss, MetricsTracker, print_metrics


class Trainer:
    """
    Trainer class for segmentation models.
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss function
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        device: Device to train on
        save_dir: Directory to save checkpoints
        use_amp: Use automatic mixed precision
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler,
        device,
        save_dir: str = "checkpoints",
        use_amp: bool = True
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.use_amp = use_amp and torch.cuda.is_available()
        
        # Initialize gradient scaler for mixed precision
        self.scaler = GradScaler() if self.use_amp else None
        
        # Training state
        self.current_epoch = 0
        self.best_val_dice = 0.0
        self.history = {
            'train_loss': [],
            'train_dice': [],
            'val_loss': [],
            'val_dice': [],
            'val_roc_auc': [],
            'val_pr_auc': []
        }
        
        print(f"✓ Trainer initialized")
        print(f"  Device: {device}")
        print(f"  Mixed precision: {self.use_amp}")
        print(f"  Save directory: {self.save_dir}")
    
    def train_epoch(self) -> Dict:
        """Train for one epoch."""
        self.model.train()
        tracker = MetricsTracker()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1} [Train]")
        
        for images, masks in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.use_amp:
                with autocast():
                    logits = self.model(images)
                    total_loss, dice_loss, bce_loss = self.criterion(logits, masks)
                
                # Backward pass with gradient scaling
                self.scaler.scale(total_loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(images)
                total_loss, dice_loss, bce_loss = self.criterion(logits, masks)
                
                total_loss.backward()
                self.optimizer.step()
            
            # Update metrics
            with torch.no_grad():
                probs = torch.sigmoid(logits)
                tracker.update(
                    total_loss.item(),
                    dice_loss.item(),
                    bce_loss.item(),
                    probs,
                    masks
                )
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{total_loss.item():.4f}",
                'dice': f"{tracker.total_dice_coef / tracker.count:.4f}"
            })
        
        # Get epoch metrics
        metrics = tracker.get_metrics()
        return metrics
    
    @torch.no_grad()
    def validate(self) -> Dict:
        """Validate the model."""
        self.model.eval()
        tracker = MetricsTracker()
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch + 1} [Val]  ")
        
        for images, masks in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            # Forward pass
            if self.use_amp:
                with autocast():
                    logits = self.model(images)
                    total_loss, dice_loss, bce_loss = self.criterion(logits, masks)
            else:
                logits = self.model(images)
                total_loss, dice_loss, bce_loss = self.criterion(logits, masks)
            
            # Update metrics
            probs = torch.sigmoid(logits)
            tracker.update(
                total_loss.item(),
                dice_loss.item(),
                bce_loss.item(),
                probs,
                masks
            )
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{total_loss.item():.4f}",
                'dice': f"{tracker.total_dice_coef / tracker.count:.4f}"
            })
        
        # Get epoch metrics
        metrics = tracker.get_metrics()
        return metrics
    
    def train(self, num_epochs: int, resume_from: Optional[str] = None):
        """
        Train the model for multiple epochs.
        
        Args:
            num_epochs: Number of epochs to train
            resume_from: Path to checkpoint to resume from
        """
        # Resume from checkpoint if provided
        start_epoch = 0
        if resume_from and os.path.exists(resume_from):
            start_epoch = self.load_checkpoint(resume_from)
            print(f"✓ Resumed from epoch {start_epoch}")
        
        # CSV log file
        csv_path = self.save_dir / "training_log.csv"
        csv_exists = csv_path.exists()
        
        print(f"\n{'=' * 80}")
        print(f"Starting training for {num_epochs} epochs")
        print(f"{'=' * 80}\n")
        
        for epoch in range(start_epoch, num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update learning rate
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['dice'])
                else:
                    self.scheduler.step()
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_dice'].append(train_metrics['dice'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_dice'].append(val_metrics['dice'])
            self.history['val_roc_auc'].append(val_metrics['roc_auc'])
            self.history['val_pr_auc'].append(val_metrics['pr_auc'])
            
            # Print metrics
            print(f"\nEpoch {epoch + 1}/{num_epochs} - LR: {current_lr:.6f}")
            print_metrics(train_metrics, prefix="Train")
            print_metrics(val_metrics, prefix="Val  ")
            
            # Save to CSV
            with open(csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                if not csv_exists:
                    writer.writerow([
                        'epoch', 'lr',
                        'train_loss', 'train_dice', 'train_iou',
                        'val_loss', 'val_dice', 'val_iou',
                        'val_roc_auc', 'val_pr_auc',
                        'val_precision', 'val_recall', 'val_f1'
                    ])
                    csv_exists = True
                
                writer.writerow([
                    epoch + 1, current_lr,
                    train_metrics['loss'], train_metrics['dice'], train_metrics['iou'],
                    val_metrics['loss'], val_metrics['dice'], val_metrics['iou'],
                    val_metrics['roc_auc'], val_metrics['pr_auc'],
                    val_metrics['precision'], val_metrics['recall'], val_metrics['f1']
                ])
            
            # Save checkpoints
            is_best = val_metrics['dice'] > self.best_val_dice
            if is_best:
                self.best_val_dice = val_metrics['dice']
                self.save_checkpoint('best_model.pth', is_best=True)
                print(f"✓ Best model saved (Dice: {self.best_val_dice:.4f})")
            
            # Save last checkpoint
            self.save_checkpoint('last_model.pth')
            
            print(f"{'-' * 80}\n")
        
        print(f"\n{'=' * 80}")
        print(f"Training completed!")
        print(f"Best validation Dice: {self.best_val_dice:.4f}")
        print(f"{'=' * 80}\n")
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """
        Save model checkpoint.
        
        Args:
            filename: Checkpoint filename
            is_best: Whether this is the best checkpoint
        """
        checkpoint = {
            'epoch': self.current_epoch + 1,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_dice': self.best_val_dice,
            'history': self.history
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        save_path = self.save_dir / filename
        torch.save(checkpoint, save_path)
    
    def load_checkpoint(self, checkpoint_path: str) -> int:
        """
        Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
            
        Returns:
            Epoch number to resume from
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_dice = checkpoint['best_val_dice']
        self.history = checkpoint['history']
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        return checkpoint['epoch']


def create_optimizer(model, optimizer_name='adam', lr=1e-4, weight_decay=1e-4, momentum=0.9):
    """
    Create optimizer.
    
    Args:
        model: PyTorch model
        optimizer_name: Optimizer name ('adam' or 'sgd')
        lr: Learning rate
        weight_decay: Weight decay
        momentum: Momentum for SGD
        
    Returns:
        Optimizer
    """
    optimizer_name = optimizer_name.lower()
    
    if optimizer_name == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
    elif optimizer_name == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    return optimizer


def create_scheduler(optimizer, scheduler_name='reducelronplateau', **kwargs):
    """
    Create learning rate scheduler.
    
    Args:
        optimizer: Optimizer
        scheduler_name: Scheduler name ('steplr', 'reducelronplateau', or 'none')
        **kwargs: Additional scheduler parameters
        
    Returns:
        Scheduler or None
    """
    scheduler_name = scheduler_name.lower()
    
    if scheduler_name == 'none':
        return None
    elif scheduler_name == 'steplr':
        step_size = kwargs.get('step_size', 10)
        gamma = kwargs.get('gamma', 0.5)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma
        )
    elif scheduler_name == 'reducelronplateau':
        patience = kwargs.get('patience', 5)
        factor = kwargs.get('factor', 0.5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',  # Maximize Dice score
            patience=patience,
            factor=factor
        )
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")
    
    return scheduler
