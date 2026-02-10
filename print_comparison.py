import csv

# Read training logs
unet = list(csv.DictReader(open('checkpoints/RIDGE/unet/training_log.csv')))
trans = list(csv.DictReader(open('checkpoints/RIDGE/transunet/training_log.csv')))

# Get best results
unet_best = max(unet, key=lambda x: float(x['val_dice']))
trans_best = max(trans, key=lambda x: float(x['val_dice']))

print('='*70)
print('RIDGE TASK - MODEL COMPARISON')
print('='*70)

print(f"\nU-Net (Best: Epoch {unet_best['epoch']})")
print(f"  Dice Score:  {float(unet_best['val_dice']):.4f} ({float(unet_best['val_dice'])*100:.2f}%)")
print(f"  IoU:         {float(unet_best['val_iou']):.4f} ({float(unet_best['val_iou'])*100:.2f}%)")
print(f"  ROC AUC:     {float(unet_best['val_roc_auc']):.4f} ({float(unet_best['val_roc_auc'])*100:.2f}%)")
print(f"  PR AUC:      {float(unet_best['val_pr_auc']):.4f} ({float(unet_best['val_pr_auc'])*100:.2f}%)")
print(f"  Precision:   {float(unet_best['val_precision']):.4f} ({float(unet_best['val_precision'])*100:.2f}%)")
print(f"  Recall:      {float(unet_best['val_recall']):.4f} ({float(unet_best['val_recall'])*100:.2f}%)")
print(f"  F1 Score:    {float(unet_best['val_f1']):.4f} ({float(unet_best['val_f1'])*100:.2f}%)")

print(f"\nTransUNet (Best: Epoch {trans_best['epoch']})")
print(f"  Dice Score:  {float(trans_best['val_dice']):.4f} ({float(trans_best['val_dice'])*100:.2f}%)")
print(f"  IoU:         {float(trans_best['val_iou']):.4f} ({float(trans_best['val_iou'])*100:.2f}%)")
print(f"  ROC AUC:     {float(trans_best['val_roc_auc']):.4f} ({float(trans_best['val_roc_auc'])*100:.2f}%)")
print(f"  PR AUC:      {float(trans_best['val_pr_auc']):.4f} ({float(trans_best['val_pr_auc'])*100:.2f}%)")
print(f"  Precision:   {float(trans_best['val_precision']):.4f} ({float(trans_best['val_precision'])*100:.2f}%)")
print(f"  Recall:      {float(trans_best['val_recall']):.4f} ({float(trans_best['val_recall'])*100:.2f}%)")
print(f"  F1 Score:    {float(trans_best['val_f1']):.4f} ({float(trans_best['val_f1'])*100:.2f}%)")

print('\n' + '='*70)
print('WINNER: TransUNet')
print(f'  Dice improvement: +{(float(trans_best["val_dice"])-float(unet_best["val_dice"]))/float(unet_best["val_dice"])*100:.2f}%')
print(f'  IoU improvement:  +{(float(trans_best["val_iou"])-float(unet_best["val_iou"]))/float(unet_best["val_iou"])*100:.2f}%')
print('='*70)
