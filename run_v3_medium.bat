@echo off
echo ============================================
echo VERSION 3: Medium Run (3 seeds, 50 episodes)
echo ============================================
set SUMO_HOME=C:\Program Files (x86)\Eclipse\Sumo
set PATH=%PATH%;%SUMO_HOME%\bin
cd /d "E:\papers new\Optimizing Urban Travel\ma_grl_traffic"
python scripts/run_full_publication.py --mode main --device cpu --seeds 3 --config config/config_v3_medium.yaml --output outputs/v3_medium
echo.
echo VERSION 3 COMPLETE
echo Results in: outputs/v3_medium/
