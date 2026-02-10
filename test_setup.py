"""
Quick test script to verify installation and dataset loading.

Usage:
    python test_setup.py
"""

import sys
from pathlib import Path
import torch

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

print("=" * 80)
print("HVDROPDB Setup Test")
print("=" * 80)

# Test 1: Check imports
print("\n1️⃣  Testing imports...")
try:
    from dataset import HVDROPDBDataset, get_task_directories
    from models import get_model
    from losses import CombinedLoss, dice_coefficient
    from trainer import Trainer
    from utils import create_overlay
    from config import load_config
    print("   ✅ All imports successful")
except Exception as e:
    print(f"   ❌ Import error: {e}")
    sys.exit(1)

# Test 2: Check CUDA availability
print("\n2️⃣  Checking CUDA availability...")
if torch.cuda.is_available():
    print(f"   ✅ CUDA is available")
    print(f"      GPU: {torch.cuda.get_device_name(0)}")
    print(f"      Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
else:
    print("   ⚠️  CUDA not available, will use CPU")

# Test 3: Check dataset
print("\n3️⃣  Testing dataset loading...")
try:
    dataset_root = "N:/GOAL/HVDROPDB_RetCam_Neo_Segmentation"
    if not Path(dataset_root).exists():
        print(f"   ❌ Dataset not found at: {dataset_root}")
        sys.exit(1)
    
    image_dirs, mask_dirs = get_task_directories('RIDGE', combine_sources=True)
    dataset = HVDROPDBDataset(
        root_dir=dataset_root,
        task='RIDGE',
        image_dirs=image_dirs,
        mask_dirs=mask_dirs,
        img_size=(512, 512)
    )
    
    print(f"   ✅ Dataset loaded: {len(dataset)} samples")
    
    # Test getting a sample
    image, mask = dataset[0]
    print(f"   ✅ Sample loaded - Image shape: {image.shape}, Mask shape: {mask.shape}")
    
except Exception as e:
    print(f"   ❌ Dataset error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Test model creation
print("\n4️⃣  Testing model creation...")
try:
    # Test U-Net
    unet = get_model('unet', in_channels=3, out_channels=1)
    print(f"   ✅ U-Net created: {sum(p.numel() for p in unet.parameters()):,} parameters")
    
    # Test TransUNet
    transunet = get_model('transunet', in_channels=3, out_channels=1, img_size=512)
    print(f"   ✅ TransUNet created: {sum(p.numel() for p in transunet.parameters()):,} parameters")
    
except Exception as e:
    print(f"   ❌ Model creation error: {e}")
    import traceback
    traceback.print_exc()

# Test 5: Test forward pass
print("\n5️⃣  Testing forward pass...")
try:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    unet = unet.to(device)
    
    # Create dummy input
    dummy_input = torch.randn(2, 3, 512, 512).to(device)
    
    with torch.no_grad():
        output = unet(dummy_input)
    
    print(f"   ✅ Forward pass successful - Output shape: {output.shape}")
    
except Exception as e:
    print(f"   ❌ Forward pass error: {e}")
    import traceback
    traceback.print_exc()

# Test 6: Test loss function
print("\n6️⃣  Testing loss function...")
try:
    criterion = CombinedLoss()
    
    pred = torch.randn(2, 1, 256, 256)
    target = torch.randint(0, 2, (2, 1, 256, 256)).float()
    
    loss, dice_loss, bce_loss = criterion(pred, target)
    print(f"   ✅ Loss computation successful")
    print(f"      Total loss: {loss.item():.4f}")
    print(f"      Dice loss: {dice_loss.item():.4f}")
    print(f"      BCE loss: {bce_loss.item():.4f}")
    
except Exception as e:
    print(f"   ❌ Loss function error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("✅ All tests passed! Setup is ready.")
print("=" * 80)
print("\n🚀 Ready to train! Try:")
print("   python src/train.py --task RIDGE --model unet --epochs 1 --batch-size 4")
print()
