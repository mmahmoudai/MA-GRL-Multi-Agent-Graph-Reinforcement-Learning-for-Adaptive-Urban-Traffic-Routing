# SUMO Installation and Setup Guide

This guide explains how to install and configure SUMO (Simulation of Urban Mobility) for running MA-GRL traffic simulations with real scenarios.

## Prerequisites

- Windows 10/11, Linux, or macOS
- Python 3.10+
- At least 4GB RAM (8GB+ recommended for large scenarios)
- 2GB free disk space for SUMO + scenarios

## Installation

### Windows

1. **Download SUMO:**
   - Visit: https://eclipse.dev/sumo/
   - Download the latest Windows installer (e.g., `sumo-win64-1.x.x.msi`)

2. **Install SUMO:**
   - Run the installer
   - Default location: `C:\Program Files (x86)\Eclipse\Sumo`
   - **Important:** Check "Add SUMO to PATH" during installation

3. **Set Environment Variable:**
   ```powershell
   # Add to System Environment Variables
   $env:SUMO_HOME = "C:\Program Files (x86)\Eclipse\Sumo"
   
   # Or set permanently via System Properties > Environment Variables
   [Environment]::SetEnvironmentVariable("SUMO_HOME", "C:\Program Files (x86)\Eclipse\Sumo", "User")
   ```

4. **Verify Installation:**
   ```powershell
   sumo --version
   # Should show: Eclipse SUMO sumo Version X.X.X
   ```

### Linux (Ubuntu/Debian)

```bash
# Add SUMO repository
sudo add-apt-repository ppa:sumo/stable
sudo apt update

# Install SUMO
sudo apt install sumo sumo-tools sumo-doc

# Set environment variable
export SUMO_HOME="/usr/share/sumo"
echo 'export SUMO_HOME="/usr/share/sumo"' >> ~/.bashrc
```

### macOS

```bash
# Using Homebrew
brew tap dlr-ts/sumo
brew install sumo

# Set environment variable
export SUMO_HOME="/usr/local/opt/sumo/share/sumo"
echo 'export SUMO_HOME="/usr/local/opt/sumo/share/sumo"' >> ~/.zshrc
```

## Python Integration

After installing SUMO, verify the Python bindings work:

```bash
# Activate the project virtual environment
# Windows:
.\venv\Scripts\activate

# Linux/macOS:
source venv/bin/activate

# Test SUMO Python integration
python -c "import traci; import sumolib; print('SUMO Python bindings OK')"
```

## Project Configuration

### 1. Update config.yaml

Edit `config/config.yaml` to point to your SUMO installation:

```yaml
sumo:
  binary: "sumo"  # or full path: "C:/Program Files (x86)/Eclipse/Sumo/bin/sumo"
  gui_binary: "sumo-gui"  # for visualization
  network_file: "data/networks/monaco/scenario/most.net.xml"
  route_file: "data/networks/monaco/scenario/most.rou.xml"
  additional_files: []
  step_length: 1.0  # seconds per simulation step
  max_steps: 3600   # 1 hour simulation
```

### 2. Available Scenarios

The project includes three real-world traffic scenarios:

#### Monaco (MoST) - Recommended for Testing
- **Location:** Monaco city center
- **Size:** ~14MB network file
- **Complexity:** Medium (good for development)
- **Path:** `data/networks/monaco/scenario/`

```yaml
# config.yaml for Monaco
network_file: "data/networks/monaco/scenario/most.net.xml"
route_file: "data/networks/monaco/scenario/most.rou.xml"
```

#### Luxembourg (LuST) - Production Scale
- **Location:** Luxembourg City
- **Size:** Large scenario
- **Complexity:** High (realistic traffic patterns)
- **Path:** `data/networks/lust/scenario/`

```yaml
# config.yaml for LuST
network_file: "data/networks/lust/scenario/lust.net.xml"
route_file: "data/networks/lust/scenario/local.0.rou.xml"
```

#### Bologna - Academic Reference
- **Location:** Bologna, Italy
- **Size:** Various sub-scenarios
- **Path:** `data/networks/bologna/bologna/`

## Running Simulations

### Test SUMO Setup

```bash
# Run environment check
python scripts/run_experiment.py --mode check

# Expected output:
# ✓ SUMO found at: C:\Program Files (x86)\Eclipse\Sumo
# ✓ Network file exists: data/networks/monaco/scenario/most.net.xml
# ✓ Route file exists: data/networks/monaco/scenario/most.rou.xml
```

### Quick Test Run

```bash
# Run short training session
python scripts/run_experiment.py --mode quick

# This runs:
# - 10 training episodes
# - Saves checkpoint to outputs/checkpoints/
# - Generates basic metrics
```

### Full Training

```bash
# Full training with Monaco scenario
python scripts/train.py --config config/config.yaml --episodes 1000

# Training with LuST scenario
python scripts/train.py --config config/config_lust.yaml --episodes 500
```

### Visual Debugging

To see the simulation in the SUMO GUI:

```python
# In your code or config:
sumo_config = {
    'gui': True,  # Opens SUMO-GUI window
    'delay': 100  # Slow down for visualization (ms)
}
```

Or run SUMO-GUI directly:

```bash
sumo-gui -n data/networks/monaco/scenario/most.net.xml -r data/networks/monaco/scenario/most.rou.xml
```

## Troubleshooting

### Common Issues

1. **"SUMO_HOME not set"**
   ```bash
   # Set the environment variable:
   export SUMO_HOME="/path/to/sumo"  # Linux/macOS
   set SUMO_HOME=C:\Path\to\Sumo     # Windows CMD
   $env:SUMO_HOME="C:\Path\to\Sumo"  # Windows PowerShell
   ```

2. **"sumo command not found"**
   - Add SUMO's `bin` directory to your PATH
   - Verify installation: check if `sumo.exe` exists in `$SUMO_HOME/bin/`

3. **"No module named 'traci'"**
   ```bash
   pip install traci sumolib
   ```

4. **Network file not found**
   - Check the path in config.yaml
   - Ensure you've downloaded the scenario files

5. **Slow simulation**
   - Use `sumo` instead of `sumo-gui`
   - Reduce `max_steps` for testing
   - Use a smaller network (Monaco vs LuST)

### Performance Tips

- **CPU-bound simulations:** SUMO is single-threaded; use multiple parallel environments
- **Memory usage:** Large scenarios (LuST) may need 4GB+ RAM
- **Training speed:** Start with Monaco (faster), then scale to LuST

## Without SUMO (Demo Mode)

SUMO is required to run all experiments. After installation, verify with:

```bash
# Verify SUMO and run quick test
python scripts/run_experiment.py --mode check

# Then run the full pipeline:
# - GAT encoding of traffic graphs
# - Multi-agent PPO training
# - Metric logging and visualization
```

## Next Steps

1. Install SUMO and verify with `sumo --version`
2. Run `python scripts/run_experiment.py --mode check`
3. Start with Monaco scenario for development
4. Scale to LuST for production experiments

## References

- SUMO Documentation: https://sumo.dlr.de/docs/
- TraCI Python: https://sumo.dlr.de/docs/TraCI/Interfacing_TraCI_from_Python.html
- MoST Scenario: https://github.com/lcodeca/MoSTScenario
- LuST Scenario: https://github.com/lcodeca/LuSTScenario
