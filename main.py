"""
main.py

Brahmaputra River Flood Susceptibility — Full Workflow
======================================================
Runs the complete pipeline:
  1. clean_water_level.py       -> Clean WSE observations and generate WSE graphs
  2. precipitation_analysis.py  -> Generate corrected precipitation graph
  3. data_prep.py               -> Label flood rasters, build and align model features
  4. cnn_lstm_model.py          -> Cross-validate, train and calibrate the models
  5. evaluate_model.py          -> Compare the models with classical and trivial baselines


Run:
  python main.py
"""

from pathlib import Path
import subprocess
import sys

BASE_DIR = Path(__file__).resolve().parent

SCRIPTS = [
    ("clean_water_level.py", []),
    ("precipitation_analysis.py", []),
    ("data_prep.py", []),
    ("cnn_lstm_model.py", []),
    ("evaluate_model.py", []),
]


def run_script(script_name, extra_args=None):
    script_path = BASE_DIR / script_name
    if not script_path.exists():
        print(f"\n[MISSING] {script_name} not found at {script_path}")
        return False

    print(f"\n{'=' * 70}")
    print(f"RUNNING: {script_name}")
    if extra_args:
        print(f"Args: {' '.join(extra_args)}")
    print(f"{'=' * 70}\n")

    cmd = [sys.executable, str(script_path)] + (extra_args or [])
    result = subprocess.run(cmd, cwd=str(BASE_DIR))

    if result.returncode != 0:
        print(f"\n[FAILED] {script_name} exited with code {result.returncode}\n")
        return False
    print(f"\n[OK] {script_name} completed successfully.\n")
    return True


def main():
    print("=" * 70)
    print("Brahmaputra River Flood Susceptibility — Full Workflow")
    print("=" * 70)

    for script, extra_args in SCRIPTS:
        ok = run_script(script, extra_args)
        if not ok:
            print("WORKFLOW STOPPED: fix the failed step before continuing.")
            print(f"\nOutputs are located in: {BASE_DIR / 'clean_graphs'}")
            return 1

    print("=" * 70)
    print("WORKFLOW COMPLETE: all scripts ran successfully.")
    print("=" * 70)
    print(f"\nOutputs are located in: {BASE_DIR / 'clean_graphs'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
