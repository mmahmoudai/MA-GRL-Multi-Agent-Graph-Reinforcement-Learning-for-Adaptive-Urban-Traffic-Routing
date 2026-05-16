@echo off
echo ============================================
echo VERSION 1: Full Training (5 seeds, 200 episodes)
echo MAIN PUBLICATION VERSION
echo ============================================
set SUMO_HOME=C:\Program Files (x86)\Eclipse\Sumo
set PATH=%PATH%;%SUMO_HOME%\bin
cd /d "E:\papers new\Optimizing Urban Travel\ma_grl_traffic"
python scripts/run_full_publication.py --mode full --device cpu --seeds 5 --config config/config_v1_full.yaml --output outputs/v1_full
echo.
echo VERSION 1 COMPLETE
echo Results in: outputs/v1_full/
