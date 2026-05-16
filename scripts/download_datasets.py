"""
Dataset Download Helper Script

Downloads and sets up SUMO scenarios for traffic routing experiments.

Usage:
    python scripts/download_datasets.py --dataset lust
    python scripts/download_datasets.py --all
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
import urllib.request
import zipfile
import shutil

PROJECT_ROOT = Path(__file__).parent.parent


DATASETS = {
    'lust': {
        'name': 'Luxembourg SUMO Traffic (LuST)',
        'url': 'https://github.com/lcodeca/LuSTScenario.git',
        'type': 'git',
        'description': '24-hour traffic scenario for Luxembourg City',
        'size': '~500 MB',
    },
    'monaco': {
        'name': 'Monaco SUMO Traffic (MoST)',
        'url': 'https://github.com/lcodeca/MoSTScenario.git',
        'type': 'git',
        'description': 'Traffic scenario for Monaco',
        'size': '~200 MB',
    },
    'cologne': {
        'name': 'TAPASCologne',
        'url': 'https://sumo.dlr.de/docs/Data/Scenarios/TAPASCologne.html',
        'type': 'manual',
        'description': 'Large-scale scenario for Cologne, Germany',
        'size': '~2 GB',
        'instructions': '''
To download TAPASCologne:
1. Visit: https://sumo.dlr.de/docs/Data/Scenarios/TAPASCologne.html
2. Download the scenario files
3. Extract to: data/networks/cologne/
'''
    },
    'bologna': {
        'name': 'Bologna Scenario',
        'url': 'https://github.com/DLR-TS/sumo-scenarios',
        'type': 'git',
        'description': 'Traffic scenario for Bologna, Italy',
        'size': '~100 MB',
    },
}

TRAJECTORY_DATASETS = {
    'nyc_taxi': {
        'name': 'NYC Taxi Trip Data',
        'url': 'https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page',
        'type': 'manual',
        'description': 'NYC taxi trip records (1.1B+ trips)',
        'instructions': '''
To download NYC Taxi data:
1. Visit: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
2. Select year and month
3. Download Yellow/Green taxi trip data
4. Save to: data/raw/nyc_taxi/
'''
    },
    'porto_taxi': {
        'name': 'Porto Taxi Trajectory',
        'url': 'https://www.kaggle.com/datasets/crailtap/taxi-trajectory',
        'type': 'manual',
        'description': 'Porto taxi GPS trajectories',
        'instructions': '''
To download Porto Taxi data:
1. Visit: https://www.kaggle.com/datasets/crailtap/taxi-trajectory
2. Sign in to Kaggle
3. Download train.csv.zip
4. Extract to: data/raw/porto_taxi/
'''
    },
    't_drive': {
        'name': 'T-Drive Beijing',
        'url': 'https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/',
        'type': 'manual',
        'description': 'Beijing taxi GPS trajectories',
        'instructions': '''
To download T-Drive data:
1. Visit: https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/
2. Download the dataset
3. Extract to: data/raw/t_drive/
'''
    },
}


def clone_git_repo(url: str, target_dir: Path) -> bool:
    """Clone a git repository."""
    try:
        if target_dir.exists():
            print(f"  Directory already exists: {target_dir}")
            return True
        
        print(f"  Cloning {url}...")
        subprocess.run(
            ['git', 'clone', '--depth', '1', url, str(target_dir)],
            check=True,
            capture_output=True
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"  Error cloning: {e}")
        return False
    except FileNotFoundError:
        print("  Error: git not found. Please install git.")
        return False


def download_file(url: str, target_path: Path) -> bool:
    """Download a file from URL."""
    try:
        print(f"  Downloading {url}...")
        urllib.request.urlretrieve(url, target_path)
        return True
    except Exception as e:
        print(f"  Error downloading: {e}")
        return False


def setup_directories():
    """Create necessary directories."""
    dirs = [
        PROJECT_ROOT / 'data' / 'networks',
        PROJECT_ROOT / 'data' / 'routes',
        PROJECT_ROOT / 'data' / 'raw',
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def download_dataset(name: str) -> bool:
    """Download a specific dataset."""
    if name not in DATASETS:
        print(f"Unknown dataset: {name}")
        print(f"Available: {list(DATASETS.keys())}")
        return False
    
    info = DATASETS[name]
    print(f"\n{'='*60}")
    print(f"Dataset: {info['name']}")
    print(f"Description: {info['description']}")
    print(f"Size: {info['size']}")
    print('='*60)
    
    target_dir = PROJECT_ROOT / 'data' / 'networks' / name
    
    if info['type'] == 'git':
        success = clone_git_repo(info['url'], target_dir)
        if success:
            print(f"  ✓ Downloaded to: {target_dir}")
        return success
    
    elif info['type'] == 'manual':
        print(info.get('instructions', 'Manual download required.'))
        target_dir.mkdir(parents=True, exist_ok=True)
        print(f"  Target directory created: {target_dir}")
        return True
    
    return False


def list_datasets():
    """Print available datasets."""
    print("\n" + "="*70)
    print("AVAILABLE SUMO SCENARIOS")
    print("="*70)
    
    for name, info in DATASETS.items():
        print(f"\n{name}:")
        print(f"  Name: {info['name']}")
        print(f"  Description: {info['description']}")
        print(f"  Size: {info['size']}")
        print(f"  Type: {info['type']}")
    
    print("\n" + "="*70)
    print("TRAJECTORY DATASETS (for validation)")
    print("="*70)
    
    for name, info in TRAJECTORY_DATASETS.items():
        print(f"\n{name}:")
        print(f"  Name: {info['name']}")
        print(f"  Description: {info['description']}")


def verify_sumo_installation():
    """Check if SUMO is installed correctly."""
    print("\nVerifying SUMO installation...")
    
    sumo_home = os.environ.get('SUMO_HOME')
    if not sumo_home:
        print("  ⚠ SUMO_HOME not set")
        print("  Please set SUMO_HOME environment variable")
        print("  Example: set SUMO_HOME=C:\\Program Files (x86)\\Eclipse\\Sumo")
        return False
    
    print(f"  SUMO_HOME: {sumo_home}")
    
    # Check SUMO binaries
    sumo_bin = Path(sumo_home) / 'bin' / 'sumo.exe'
    if not sumo_bin.exists():
        sumo_bin = Path(sumo_home) / 'bin' / 'sumo'
    
    if sumo_bin.exists():
        print(f"  ✓ SUMO binary found: {sumo_bin}")
    else:
        print(f"  ⚠ SUMO binary not found")
        return False
    
    # Check TraCI
    try:
        import traci
        print("  ✓ TraCI module available")
    except ImportError:
        print("  ⚠ TraCI module not found")
        print("  Install with: pip install traci")
        return False
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Download Traffic Datasets')
    parser.add_argument('--dataset', type=str, help='Dataset to download')
    parser.add_argument('--all', action='store_true', help='Download all datasets')
    parser.add_argument('--list', action='store_true', help='List available datasets')
    parser.add_argument('--verify', action='store_true', help='Verify SUMO installation')
    args = parser.parse_args()
    
    setup_directories()
    
    if args.verify:
        verify_sumo_installation()
        return
    
    if args.list:
        list_datasets()
        return
    
    if args.all:
        print("Downloading all git-based datasets...")
        for name in DATASETS:
            if DATASETS[name]['type'] == 'git':
                download_dataset(name)
        
        print("\n" + "="*60)
        print("MANUAL DOWNLOADS REQUIRED")
        print("="*60)
        for name in DATASETS:
            if DATASETS[name]['type'] == 'manual':
                print(f"\n{name}:")
                print(DATASETS[name].get('instructions', ''))
        return
    
    if args.dataset:
        download_dataset(args.dataset)
        return
    
    # Default: show help
    print("Traffic Dataset Download Helper")
    print("\nUsage:")
    print("  python download_datasets.py --list           # List all datasets")
    print("  python download_datasets.py --dataset lust   # Download LuST scenario")
    print("  python download_datasets.py --all            # Download all datasets")
    print("  python download_datasets.py --verify         # Verify SUMO installation")
    print("\nRecommended for quick start:")
    print("  python download_datasets.py --dataset monaco")
    print("\nDataset Links:")
    print("  LuST:     https://github.com/lcodeca/LuSTScenario")
    print("  Monaco:   https://github.com/lcodeca/MoSTScenario")
    print("  Cologne:  https://sumo.dlr.de/docs/Data/Scenarios/TAPASCologne.html")
    print("  NYC Taxi: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page")


if __name__ == '__main__':
    main()
