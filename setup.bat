@echo off
REM Setup script for MA-GRL Traffic Routing
REM This script creates a virtual environment and installs dependencies

echo ============================================================
echo MA-GRL Traffic Routing - Environment Setup
echo ============================================================

REM Check for Python
py -3.10 --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Python 3.10+ not found. Please install Python 3.10 or later.
    echo Download from: https://www.python.org/downloads/
    exit /b 1
)

REM Create virtual environment
echo.
echo Creating virtual environment...
py -3.10 -m venv venv
if %errorlevel% neq 0 (
    echo Failed to create virtual environment.
    exit /b 1
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo.
echo Upgrading pip...
python -m pip install --upgrade pip

REM Install PyTorch (CPU version - change for CUDA if needed)
echo.
echo Installing PyTorch...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

REM For CUDA 11.8, uncomment the line below instead:
REM pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

REM Install PyTorch Geometric
echo.
echo Installing PyTorch Geometric...
pip install torch-geometric torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cpu.html

REM Install remaining dependencies
echo.
echo Installing remaining dependencies...
pip install gymnasium numpy pandas networkx scipy matplotlib seaborn plotly pyyaml hydra-core omegaconf tqdm python-dotenv rich pytest pytest-cov jupyter ipykernel wandb tensorboard

REM Install SUMO Python packages
echo.
echo Installing SUMO Python packages...
pip install traci sumolib libsumo

echo.
echo ============================================================
echo Setup complete!
echo ============================================================
echo.
echo To activate the environment, run:
echo   venv\Scripts\activate
echo.
echo To verify SUMO installation:
echo   1. Download SUMO from: https://sumo.dlr.de/docs/Installing/index.html
echo   2. Set SUMO_HOME environment variable:
echo      set SUMO_HOME=C:\Program Files (x86)\Eclipse\Sumo
echo.
echo To run the experiment:
echo   python scripts/run_experiment.py --mode check
echo   python scripts/run_experiment.py --mode quick
echo.
pause
