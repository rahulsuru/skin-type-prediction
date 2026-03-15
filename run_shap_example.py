"""
Example script to run SHAP analysis on sample images
"""

import os
import subprocess
import sys
from pathlib import Path

def find_sample_image():
    """Find a sample image from the test dataset"""
    test_dirs = [
        'prepared_dataset/split_dataset/test',
        'skin-type-dataset'
    ]
    
    for test_dir in test_dirs:
        if os.path.exists(test_dir):
            # Look for an image in any subdirectory
            for root, dirs, files in os.walk(test_dir):
                for file in files:
                    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        return os.path.join(root, file)
    
    return None

def main():
    print("="*60)
    print("SHAP ANALYSIS EXAMPLE")
    print("="*60)
    
    # Find a sample image
    sample_image = find_sample_image()
    
    if sample_image is None:
        print("❌ No sample image found in the dataset directories.")
        print("Please provide an image path manually.")
        print("\nUsage:")
        print("  python shap_analysis.py --image_path path/to/your/image.jpg")
        return
    
    print(f"\n✅ Found sample image: {sample_image}")
    print(f"Running SHAP analysis...\n")
    
    # Run SHAP analysis
    cmd = [
        sys.executable,
        "shap_analysis.py",
        "--image_path", sample_image,
        "--model_path", "skin_type_models/best_model.pth",
        "--dataset_path", "prepared_dataset/split_dataset/train",
        "--output_dir", "shap_results",
        "--num_background", "50"
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print("\n" + "="*60)
        print("✅ SHAP analysis completed successfully!")
        print("Check the 'shap_results' directory for visualizations.")
        print("="*60)
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error running SHAP analysis: {e}")
        print("\nMake sure you have installed the required packages:")
        print("  pip install -r shap_requirements.txt")
    except FileNotFoundError:
        print(f"\n❌ Could not find shap_analysis.py")
        print("Make sure you're running this from the project root directory.")

if __name__ == "__main__":
    main()


