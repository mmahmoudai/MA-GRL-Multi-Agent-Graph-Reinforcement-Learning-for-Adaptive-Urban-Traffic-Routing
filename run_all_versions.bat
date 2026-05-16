@echo off
echo ============================================
echo MA-GRL EXPERIMENTS - ALL VERSIONS
echo Order: Version 2 - Version 3 - Version 1
echo ============================================
echo.

set SUMO_HOME=C:\Program Files (x86)\Eclipse\Sumo
set PATH=%PATH%;%SUMO_HOME%\bin
cd /d "E:\papers new\Optimizing Urban Travel\ma_grl_traffic"

echo [1/3] VERSION 2: Quick Validation (2 seeds, 10 episodes)
echo ============================================
python scripts/run_full_publication.py --mode quick --device cpu --seeds 2 --config config/config_v2_quick.yaml --output outputs/v2_quick
if %ERRORLEVEL% NEQ 0 (
    echo VERSION 2 FAILED!
    pause
    exit /b 1
)
echo VERSION 2 DONE - Copying figures to paper_v2...
xcopy /Y /I outputs\v2_quick\figures\* "E:\papers new\Optimizing Urban Travel\paper_v2\figures\"
echo.

echo [2/3] VERSION 3: Medium Run (3 seeds, 50 episodes)
echo ============================================
python scripts/run_full_publication.py --mode main --device cpu --seeds 3 --config config/config_v3_medium.yaml --output outputs/v3_medium
if %ERRORLEVEL% NEQ 0 (
    echo VERSION 3 FAILED!
    pause
    exit /b 1
)
echo VERSION 3 DONE - Copying figures to paper_v3...
xcopy /Y /I outputs\v3_medium\figures\* "E:\papers new\Optimizing Urban Travel\paper_v3\figures\"
echo.

echo [3/3] VERSION 1: Full Training (5 seeds, 200 episodes)
echo ============================================
python scripts/run_full_publication.py --mode full --device cpu --seeds 5 --config config/config_v1_full.yaml --output outputs/v1_full
if %ERRORLEVEL% NEQ 0 (
    echo VERSION 1 FAILED!
    pause
    exit /b 1
)
echo VERSION 1 DONE - Copying figures to paper_v1...
xcopy /Y /I outputs\v1_full\figures\* "E:\papers new\Optimizing Urban Travel\paper_v1\figures\"
echo.

echo ============================================
echo ALL VERSIONS COMPLETE!
echo ============================================
echo Results:
echo   V2 Quick:  outputs/v2_quick/  - paper_v2/
echo   V3 Medium: outputs/v3_medium/ - paper_v3/
echo   V1 Full:   outputs/v1_full/   - paper_v1/
echo ============================================
pause
