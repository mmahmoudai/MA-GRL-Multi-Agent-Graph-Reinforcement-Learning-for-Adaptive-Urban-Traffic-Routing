@echo off
echo ============================================
echo VERSION 2: Quick Validation (2 seeds, 10 episodes)
echo ============================================

cd /d "E:\papers new\Optimizing Urban Travel\ma_grl_traffic"
python scripts/run_with_sumo.py --mode quick --device cpu --seeds 2 --config config/config_v2_quick.yaml --output outputs/v2_quick

echo.
echo VERSION 2 COMPLETE
echo Results in: outputs/v2_quick/
pause
