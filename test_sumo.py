"""Quick test to verify SUMO and environment work."""
import os
import sys

# Unbuffered output
sys.stdout = sys.stderr

# Set SUMO_HOME
os.environ['SUMO_HOME'] = r'C:\Program Files (x86)\Eclipse\Sumo'
os.environ['PATH'] = os.environ['PATH'] + r';C:\Program Files (x86)\Eclipse\Sumo\bin'

print("Starting SUMO test...", flush=True)

from src.envs.traffic_env import MultiAgentTrafficEnv

print("Imports done!", flush=True)

# Simple test config
cfg_path = r"E:\papers new\Optimizing Urban Travel\ma_grl_traffic\data\networks\monaco\scenario\most.sumocfg"

print(f"Using config: {cfg_path}", flush=True)

try:
    print("Creating environment (this may take a moment)...", flush=True)
    env = MultiAgentTrafficEnv(
        sumo_cfg=cfg_path,
        num_agents=10,  # Small number for quick test
        gui=False,
        seed=42
    )
    print("Environment created successfully!", flush=True)

    # Try reset
    print("Resetting environment...", flush=True)
    obs, info = env.reset()
    print(f"Reset successful! Got {len(obs)} agent observations", flush=True)

    # Take a few steps
    print("Taking 10 steps...", flush=True)
    for i in range(10):
        actions = {aid: env.action_space.sample() for aid in obs.keys()}
        obs, rewards, dones, truncs, info = env.step(actions)
        total_r = sum(rewards.values()) if rewards else 0
        print(f"  Step {i+1}: {len(obs)} agents, reward: {total_r:.2f}", flush=True)

    env.close()
    print("\nSUMO test PASSED!", flush=True)

except Exception as e:
    print(f"Error: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)
