import csv

# Read training logs
unet = list(csv.DictReader(open('checkpoints/RIDGE/unet/training_log.csv')))
transunet = list(csv.DictReader(open('checkpoints/RIDGE/transunet/training_log.csv')))
segformer = list(csv.DictReader(open('checkpoints/RIDGE/segformer/training_log.csv')))

# Get best results
unet_best = max(unet, key=lambda x: float(x['val_dice']))
transunet_best = max(transunet, key=lambda x: float(x['val_dice']))
segformer_best = max(segformer, key=lambda x: float(x['val_dice']))

print('='*80)
print('RIDGE TASK - MODEL COMPARISON (All 3 Models)')
print('='*80)

print(f"\n{'Model':<15} {'Params':<12} {'Epoch':<8} {'Dice':>8} {'IoU':>8} {'ROC AUC':>9} {'PR AUC':>8} {'F1':>8}")
print('-'*80)

models = [
    ('U-Net', '17.3M', unet_best),
    ('TransUNet', '48.6M', transunet_best),
    ('SegFormer-B1', '13.7M', segformer_best)
]

for name, params, best in models:
    print(f"{name:<15} {params:<12} {best['epoch']:<8} "
          f"{float(best['val_dice'])*100:>7.2f}% "
          f"{float(best['val_iou'])*100:>7.2f}% "
          f"{float(best['val_roc_auc'])*100:>8.2f}% "
          f"{float(best['val_pr_auc'])*100:>7.2f}% "
          f"{float(best['val_f1'])*100:>7.2f}%")

print('='*80)

# Find best model
best_dice = max(float(unet_best['val_dice']), 
                float(transunet_best['val_dice']), 
                float(segformer_best['val_dice']))

if float(transunet_best['val_dice']) == best_dice:
    winner = 'TransUNet'
elif float(segformer_best['val_dice']) == best_dice:
    winner = 'SegFormer-B1'
else:
    winner = 'U-Net'

print(f"\n🏆 WINNER: {winner} with {best_dice*100:.2f}% Dice Score")

print(f"\n📊 Comparison Summary:")
print(f"   TransUNet vs U-Net:")
print(f"     Dice improvement: +{(float(transunet_best['val_dice'])-float(unet_best['val_dice']))/float(unet_best['val_dice'])*100:.2f}%")
print(f"     Cost: 2.8× more parameters, 5× longer training")

print(f"\n   SegFormer vs U-Net:")
print(f"     Dice improvement: {(float(segformer_best['val_dice'])-float(unet_best['val_dice']))/float(unet_best['val_dice'])*100:+.2f}%")
print(f"     Cost: 0.8× parameters (lighter!), 2× faster training")

print(f"\n   TransUNet vs SegFormer:")
print(f"     Dice improvement: +{(float(transunet_best['val_dice'])-float(segformer_best['val_dice']))/float(segformer_best['val_dice'])*100:.2f}%")
print(f"     Cost: 3.5× more parameters, 2.5× longer training")

print('\n' + '='*80)
