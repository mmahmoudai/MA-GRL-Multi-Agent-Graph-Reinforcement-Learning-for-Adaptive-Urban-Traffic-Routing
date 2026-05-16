@echo off
set SUMO_HOME=C:\Program Files (x86)\Eclipse\Sumo
set PATH=%PATH%;%SUMO_HOME%\bin
cd /d "E:\papers new\Optimizing Urban Travel\ma_grl_traffic"
python scripts/run_full_publication.py --mode quick --device cpu --seeds 2
