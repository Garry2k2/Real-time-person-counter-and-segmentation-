@echo off
REM Conclave Vision: installs every package with the tested versions, fixes the
REM onnxruntime GPU/CPU clash, checks the GPU and downloads the AI models.
REM
REM Run it inside an activated Python 3.11 environment, for example:
REM     conda create -n conclave python=3.11 -y
REM     conda activate conclave
REM     install.bat
REM or give the Python to use:  install.bat C:\path\to\python.exe

setlocal
cd /d "%~dp0"
set "PY=python"
if not "%~1"=="" set "PY=%~1"

echo === Python ===
"%PY%" --version || goto :fail

echo.
echo === 1/4 Upgrading pip (old pip versions crash on the PyTorch download) ===
"%PY%" -m pip install --upgrade pip || goto :fail

echo.
echo === 2/4 Installing requirements.txt (PyTorch alone is about 2.5 GB) ===
"%PY%" -m pip install -r requirements.txt || goto :fail

echo.
echo === 3/4 Making face analysis use the GPU build of ONNX Runtime ===
REM insightface pulls in the CPU-only "onnxruntime", which overwrites onnxruntime-gpu.
"%PY%" -m pip uninstall -y onnxruntime onnxruntime-gpu
"%PY%" -m pip install --no-deps onnxruntime-gpu==1.23.2 || goto :fail

echo.
echo === 4/4 Checking the installation and downloading the models ===
"%PY%" check_install.py --download || goto :fail

echo.
echo Installation complete. Start with:  python main_no_age.py   (or python main.py)
exit /b 0

:fail
echo.
echo Installation FAILED, see the messages above.
exit /b 1
