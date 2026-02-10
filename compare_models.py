"""
Compare U-Net and TransUNet performance on RIDGE task
"""
import matplotlib.pyplot as plt
import numpy as np
import csv

# Read training logs
def read_csv(filepath):
    data = {}
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        for key in reader.fieldnames:
            data[key] = []
        for row in reader:
            for key in row:
                data[key].append(float(row[key]))
    return data

unet_log = read_csv('checkpoints/RIDGE/unet/training_log.csv')
transunet_log = read_csv('checkpoints/RIDGE/transunet/training_log.csv')

# Create comparison plots
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('U-Net vs TransUNet Performance on RIDGE Task', fontsize=16, fontweight='bold')

# Plot 1: Training Loss
axes[0, 0].plot(unet_log['epoch'], unet_log['train_loss'], label='U-Net', linewidth=2, marker='o', markersize=3)
axes[0, 0].plot(transunet_log['epoch'], transunet_log['train_loss'], label='TransUNet', linewidth=2, marker='s', markersize=3)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Training Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Validation Loss
axes[0, 1].plot(unet_log['epoch'], unet_log['val_loss'], label='U-Net', linewidth=2, marker='o', markersize=3)
axes[0, 1].plot(transunet_log['epoch'], transunet_log['val_loss'], label='TransUNet', linewidth=2, marker='s', markersize=3)
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Loss')
axes[0, 1].set_title('Validation Loss')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Validation Dice Score
axes[0, 2].plot(unet_log['epoch'], unet_log['val_dice'], label='U-Net', linewidth=2, marker='o', markersize=3)
axes[0, 2].plot(transunet_log['epoch'], transunet_log['val_dice'], label='TransUNet', linewidth=2, marker='s', markersize=3)
axes[0, 2].set_xlabel('Epoch')
axes[0, 2].set_ylabel('Dice Score')
axes[0, 2].set_title('Validation Dice Score')
axes[0, 2].legend()
axes[0, 2].grid(True, alpha=0.3)

# Plot 4: Validation IoU
axes[1, 0].plot(unet_log['epoch'], unet_log['val_iou'], label='U-Net', linewidth=2, marker='o', markersize=3)
axes[1, 0].plot(transunet_log['epoch'], transunet_log['val_iou'], label='TransUNet', linewidth=2, marker='s', markersize=3)
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('IoU')
axes[1, 0].set_title('Validation IoU')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Plot 5: Validation ROC AUC
axes[1, 1].plot(unet_log['epoch'], unet_log['val_roc_auc'], label='U-Net', linewidth=2, marker='o', markersize=3)
axes[1, 1].plot(transunet_log['epoch'], transunet_log['val_roc_auc'], label='TransUNet', linewidth=2, marker='s', markersize=3)
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('ROC AUC')
axes[1, 1].set_title('Validation ROC AUC')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

# Plot 6: Validation F1 Score
axes[1, 2].plot(unet_log['epoch'], unet_log['val_f1'], label='U-Net', linewidth=2, marker='o', markersize=3)
axes[1, 2].plot(transunet_log['epoch'], transunet_log['val_f1'], label='TransUNet', linewidth=2, marker='s', markersize=3)
axes[1, 2].set_xlabel('Epoch')
axes[1, 2].set_ylabel('F1 Score')
axes[1, 2].set_title('Validation F1 Score')
axes[1, 2].legend()
axes[1, 2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/ridge_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved comparison plot to: outputs/ridge_comparison.png")
plt.show()

# Print comparison table
print("\n" + "="*80)
print("RIDGE Task - Model Comparison (Best Epoch)")
print("="*80)

# Get best epoch for each model
unet_best_idx = np.argmax(unet_log['val_dice'])
transunet_best_idx = np.argmax(transunet_log['val_dice'])

def get_row(log, idx):
    return {key: log[key][idx] for key in log}

unet_best = get_row(unet_log, unet_best_idx)
transunet_best = get_row(transunet_log, transunet_best_idx)

print(f"\n{'Metric':<20} {'U-Net':<15} {'TransUNet':<15} {'Winner':<10}")
print("-"*80)

metrics = [
    ('Best Epoch', 'epoch', '{:.0f}'),
    ('Val Dice Score', 'val_dice', '{:.4f}'),
    ('Val IoU', 'val_iou', '{:.4f}'),
    ('Val ROC AUC', 'val_roc_auc', '{:.4f}'),
    ('Val PR AUC', 'val_pr_auc', '{:.4f}'),
    ('Val Precision', 'val_precision', '{:.4f}'),
    ('Val Recall', 'val_recall', '{:.4f}'),
    ('Val F1 Score', 'val_f1', '{:.4f}'),
]

for metric_name, col_name, fmt in metrics:
    unet_val = unet_best[col_name]
    transunet_val = transunet_best[col_name]
    
    if metric_name == 'Best Epoch':
        winner = '-'
    else:
        winner = 'TransUNet' if transunet_val > unet_val else 'U-Net'
        if abs(transunet_val - unet_val) < 0.001:
            winner = 'Tie'
    
    print(f"{metric_name:<20} {fmt.format(unet_val):<15} {fmt.format(transunet_val):<15} {winner:<10}")

print("="*80)

# Calculate improvement
dice_improvement = ((transunet_best['val_dice'] - unet_best['val_dice']) / unet_best['val_dice']) * 100
iou_improvement = ((transunet_best['val_iou'] - unet_best['val_iou']) / unet_best['val_iou']) * 100

print(f"\nTransUNet Improvements over U-Net:")
print(f"  Dice Score: +{dice_improvement:.2f}%")
print(f"  IoU: +{iou_improvement:.2f}%")
print(f"\nModel Sizes:")
print(f"  U-Net: 17.3M parameters")
print(f"  TransUNet: 48.6M parameters (2.8× larger)")

print("\n✅ Comparison completed!")
