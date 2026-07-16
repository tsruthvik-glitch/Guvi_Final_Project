"""
=============================================================================
Run Full Pipeline
=============================================================================
Runs the complete financial market prediction pipeline end-to-end:
1. Data Collection & Preprocessing
2. Sentiment Analysis
3. Model Training & Evaluation

Usage:
    python run_pipeline.py
=============================================================================
"""

import os
import sys
import time
import subprocess
import io

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Ensure we're in the project root
project_root = os.path.dirname(os.path.abspath(__file__))
os.chdir(project_root)
sys.path.insert(0, project_root)


def run_step(script_path: str, step_name: str):
    """Run a pipeline step as a subprocess."""
    print(f"\n\n{'#' * 70}")
    print(f"  {step_name}")
    print(f"{'#' * 70}\n")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    result = subprocess.run(
        [sys.executable, script_path],
        cwd=project_root,
        capture_output=False,
        env=env,
    )

    if result.returncode != 0:
        print(f"\n  [FAILED] {step_name} failed with exit code {result.returncode}")
        sys.exit(1)


def main():
    """Run the full pipeline."""
    print("\n")
    print("=" * 70)
    print("   FINANCIAL MARKET MOVEMENT PREDICTION SYSTEM")
    print("   Complete Pipeline Execution")
    print("=" * 70)

    start_time = time.time()

    # Step 1: Data Preprocessing
    run_step(
        os.path.join("notebooks", "01_data_preprocessing.py"),
        "PIPELINE STEP 1/3: Data Collection & Preprocessing",
    )

    # Step 2: Sentiment Analysis
    run_step(
        os.path.join("notebooks", "02_sentiment_analysis.py"),
        "PIPELINE STEP 2/3: Sentiment Analysis",
    )

    # Step 3: Model Training
    run_step(
        os.path.join("notebooks", "03_model_training.py"),
        "PIPELINE STEP 3/3: Model Training & Evaluation",
    )

    elapsed = time.time() - start_time

    print("\n\n")
    print("=" * 70)
    print("   PIPELINE COMPLETE!")
    print(f"   Total time: {elapsed:.1f} seconds")
    print("")
    print("   Next steps:")
    print("     1. Review reports in reports/")
    print("     2. Launch dashboard: streamlit run app/streamlit_app.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
