# Activation script for PowerShell
Write-Host "Activating virtual environment..." -ForegroundColor Cyan
.\venv\Scripts\Activate.ps1

Write-Host ""
Write-Host "✓ Virtual environment activated!" -ForegroundColor Green
Write-Host ""
Write-Host "Ready to train. Example commands:" -ForegroundColor Yellow
Write-Host "  python src/train.py --task RIDGE --model unet --epochs 1 --batch-size 4"
Write-Host "  python src/train.py --task RIDGE --model unet --epochs 40 --batch-size 8"
Write-Host ""
