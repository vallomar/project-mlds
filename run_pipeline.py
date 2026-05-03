import subprocess
import sys
import os

def run_step(command, description):
    print(f"\n--- {description} ---")
    try:
        subprocess.run(command, check=True, shell=True)
    except subprocess.CalledProcessError as e:
        print(f"Error during {description}: {e}")
        sys.exit(1)

def main():
    print("🚀 Starting SmartCorrect-MR Full Pipeline...")
    
    # Step 1: Preprocessing
    run_step("python -m src.preprocessing", "Step 1: Downloading & Preprocessing Data")
    
    # Step 2: ML Training
    run_step("python -m src.train_ml", "Step 2: Training Supervised ML Models")
    
    # Step 3: Optimization Lab
    run_step("python -m src.train_nn_numpy", "Step 3: Running Optimizer Comparison (Numpy NN)")
    
    print("\n✅ Pipeline complete! All models and plots are generated.")
    print("Now run: streamlit run app.py")

if __name__ == "__main__":
    main()
