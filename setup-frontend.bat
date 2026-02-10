@echo off
echo ================================================
echo   Frontend Setup - Installing Dependencies
echo ================================================
echo.

cd N:\GOAL\frontend

echo [1/3] Removing old node_modules...
if exist node_modules rmdir /s /q node_modules
if exist package-lock.json del package-lock.json

echo.
echo [2/3] Installing dependencies...
call npm install

echo.
echo [3/3] Installing additional required packages...
call npm install @types/node tailwindcss-animate

echo.
echo ================================================
echo   Setup Complete!
echo ================================================
echo.
echo To start the development server, run:
echo   cd N:\GOAL\frontend
echo   npm run dev
echo.
pause
