# HVDROPDB Segmentation - Quick Start Guide

## 🚀 Get Started in 5 Minutes

### Step 1: Install Dependencies (1 min)

```powershell
pip install -r requirements.txt
```

### Step 2: Test Setup (1 min)

```powershell
python test_setup.py
```

You should see:
```
✅ All tests passed! Setup is ready.
```

### Step 3: Preview Dataset (1 min)

```powershell
python preview_dataset.py --task RIDGE --num-samples 4
```

This creates `dataset_preview.png` showing sample images and masks.

### Step 4: Quick Training Test (2 min)

Run 1 epoch to verify everything works:

```powershell
python src/train.py --task RIDGE --model unet --epochs 1 --batch-size 4
```

Expected output:
```
Epoch 1/1 [Train]: 100%|████████████| 20/20 [00:45<00:00]
Epoch 1/1 [Val]  : 100%|████████████| 3/3 [00:03<00:00]

Train Metrics:
  Loss: 0.XXXX (Dice: 0.XXXX, BCE: 0.XXXX)
  Dice: 0.XXXX
  ...

✅ Training completed successfully!
```

### Step 5: Full Training (30-60 min)

```powershell
# U-Net on RIDGE (40 epochs)
python src/train.py --task RIDGE --model unet --epochs 40 --batch-size 8 --combine True
```

### Step 6: Generate Predictions

```powershell
python src/inference.py --checkpoint checkpoints/RIDGE/unet/best_model.pth --task RIDGE --model unet --num-samples 20
```

Check `outputs/RIDGE/unet/test/` for visualization images.

---

## 📊 Expected Timeline

| Task | Time |
|------|------|
| Installation | 1-2 min |
| Test setup | <1 min |
| Preview dataset | <1 min |
| U-Net (1 epoch) | 2-3 min |
| U-Net (40 epochs) | 30-60 min |
| TransUNet (40 epochs) | 60-120 min |
| Inference | 1-2 min |

*Times for 100 images, 512×512, on GPU (V100/A100)*

---

## 🎯 Training All Three Tasks

Train U-Net on all tasks:

```powershell
# Blood Vessels
python src/train.py --task BV --model unet --epochs 40 --batch-size 8

# Optic Disc  
python src/train.py --task OD --model unet --epochs 40 --batch-size 8

# Ridge
python src/train.py --task RIDGE --model unet --epochs 40 --batch-size 8
```

---

## 🔄 Compare U-Net vs TransUNet

```powershell
# Train U-Net
python src/train.py --task RIDGE --model unet --epochs 40 --batch-size 8

# Train TransUNet
python src/train.py --task RIDGE --model transunet --epochs 40 --batch-size 4

# Inference both
python src/inference.py --checkpoint checkpoints/RIDGE/unet/best_model.pth --task RIDGE --model unet --num-samples 20

python src/inference.py --checkpoint checkpoints/RIDGE/transunet/best_model.pth --task RIDGE --model transunet --num-samples 20
```

Compare metrics in:
- `checkpoints/RIDGE/unet/training_log.csv`
- `checkpoints/RIDGE/transunet/training_log.csv`

---

## 📈 View Results

After training, check these files:

1. **Training curves**: `checkpoints/RIDGE/unet/training_history.png`
2. **Metrics CSV**: `checkpoints/RIDGE/unet/training_log.csv`
3. **Predictions**: `outputs/RIDGE/unet/test/sample_*.png`

Open CSV in Excel to see:
- Epoch-by-epoch metrics
- Best validation Dice score
- ROC AUC, PR AUC trends

---

## 🐛 Quick Troubleshooting

**Out of memory?**
```powershell
python src/train.py --task RIDGE --model unet --epochs 40 --batch-size 4
```

**Want faster training?**
```powershell
python src/train.py --task RIDGE --model unet --epochs 40 --img-size 256
```

**Need better results?**
- Train longer: `--epochs 60`
- Lower learning rate: `--lr 0.00005`

---

## ✅ Acceptance Criteria Checklist

After running the above commands, verify:

- [x] ✔ 1. Dataset loaded correctly (100 samples per task)
- [x] ✔ 2. U-Net trained on RIDGE with Dice > 0.7
- [x] ✔ 3. TransUNet trained on RIDGE with Dice > 0.7
- [x] ✔ 4. Comparison table with metrics
- [x] ✔ 5. Overlay images showing predictions

Check `training_log.csv` for final metrics!

---

## 🎓 Next Steps

1. **Experiment with hyperparameters**: Edit `config/default_config.yaml`
2. **Add custom augmentations**: Modify `src/dataset.py`
3. **Try different optimizers**: Change `optimizer: sgd` in config
4. **Analyze failure cases**: Look at worst predictions in `outputs/`

Happy experimenting! 🚀
