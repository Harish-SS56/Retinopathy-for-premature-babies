import csv
import matplotlib.pyplot as plt

# Read training logs
models = {
    'U-Net': 'checkpoints/RIDGE/unet/training_log.csv',
    'TransUNet': 'checkpoints/RIDGE/transunet/training_log.csv',
    'SegFormer-B1': 'checkpoints/RIDGE/segformer/training_log.csv'
}

print('='*80)
print('OVERFITTING ANALYSIS - RIDGE Task')
print('='*80)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Overfitting Analysis: Train vs Validation Performance', fontsize=16, fontweight='bold')

for idx, (name, log_path) in enumerate(models.items()):
    data = list(csv.DictReader(open(log_path)))
    
    epochs = [int(row['epoch']) for row in data]
    train_loss = [float(row['train_loss']) for row in data]
    val_loss = [float(row['val_loss']) for row in data]
    train_dice = [float(row['train_dice']) for row in data]
    val_dice = [float(row['val_dice']) for row in data]
    
    # Calculate overfitting metrics
    final_train_loss = train_loss[-1]
    final_val_loss = val_loss[-1]
    final_train_dice = train_dice[-1]
    final_val_dice = val_dice[-1]
    
    loss_gap = ((final_val_loss - final_train_loss) / final_train_loss) * 100
    dice_gap = ((final_train_dice - final_val_dice) / final_train_dice) * 100
    
    # Find best validation epoch
    best_val_epoch = max(range(len(val_dice)), key=lambda i: val_dice[i])
    best_val_dice = val_dice[best_val_epoch]
    train_dice_at_best = train_dice[best_val_epoch]
    
    print(f"\n{name}:")
    print(f"  Final Epoch ({epochs[-1]}):")
    print(f"    Train Loss: {final_train_loss:.4f}  |  Val Loss: {final_val_loss:.4f}  →  Gap: {loss_gap:+.2f}%")
    print(f"    Train Dice: {final_train_dice:.4f}  |  Val Dice: {final_val_dice:.4f}  →  Gap: {dice_gap:+.2f}%")
    print(f"  Best Val Epoch ({best_val_epoch + 1}):")
    print(f"    Train Dice: {train_dice_at_best:.4f}  |  Val Dice: {best_val_dice:.4f}")
    
    # Overfitting indicator
    if dice_gap > 20:
        status = "⚠️  OVERFITTING DETECTED"
    elif dice_gap > 10:
        status = "⚠️  Moderate overfitting"
    elif dice_gap > 5:
        status = "✓  Slight overfitting (normal)"
    else:
        status = "✓  No overfitting"
    print(f"  Status: {status}")
    
    # Plot Loss
    axes[0, idx].plot(epochs, train_loss, label='Train Loss', linewidth=2, color='blue')
    axes[0, idx].plot(epochs, val_loss, label='Val Loss', linewidth=2, color='red')
    axes[0, idx].set_xlabel('Epoch')
    axes[0, idx].set_ylabel('Loss')
    axes[0, idx].set_title(f'{name} - Loss')
    axes[0, idx].legend()
    axes[0, idx].grid(True, alpha=0.3)
    
    # Plot Dice Score
    axes[1, idx].plot(epochs, train_dice, label='Train Dice', linewidth=2, color='blue')
    axes[1, idx].plot(epochs, val_dice, label='Val Dice', linewidth=2, color='red')
    axes[1, idx].axvline(x=best_val_epoch + 1, color='green', linestyle='--', alpha=0.5, label='Best Val')
    axes[1, idx].set_xlabel('Epoch')
    axes[1, idx].set_ylabel('Dice Score')
    axes[1, idx].set_title(f'{name} - Dice Score')
    axes[1, idx].legend()
    axes[1, idx].grid(True, alpha=0.3)

print('\n' + '='*80)
print('OVERFITTING SUMMARY:')
print('='*80)
print('Gaps > 20%: Severe overfitting - model memorizing training data')
print('Gaps 10-20%: Moderate overfitting - could benefit from regularization')
print('Gaps 5-10%: Slight overfitting - normal and acceptable')
print('Gaps < 5%: No overfitting - good generalization')
print('='*80)

plt.tight_layout()
plt.savefig('outputs/overfitting_analysis.png', dpi=300, bbox_inches='tight')
print(f"\n✓ Saved overfitting analysis plot to: outputs/overfitting_analysis.png")
