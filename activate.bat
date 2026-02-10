@echo off
REM Activation script for Windows CMD
echo Activating virtual environment...
call venv\Scripts\activate.bat
echo.
echo ✓ Virtual environment activated!
echo.
echo Ready to train. Example commands:
echo   python src\train.py --task RIDGE --model unet --epochs 1 --batch-size 4
echo   python src\train.py --task RIDGE --model unet --epochs 40 --batch-size 8
echo.
