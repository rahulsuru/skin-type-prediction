"""
Quick Usage Examples for SHAP Analysis
========================================
"""

# Example 1: Basic usage with default settings
# ----------------------------------------------
# python shap_analysis.py --image_path path/to/image.jpg


# Example 2: Specify custom model
# ----------------------------------------------
# python shap_analysis.py \
#     --image_path path/to/image.jpg \
#     --model_path skin_type_models/skin_type_model_complete.pth


# Example 3: Custom output directory and fewer background samples
# ----------------------------------------------
# python shap_analysis.py \
#     --image_path path/to/image.jpg \
#     --output_dir my_shap_results \
#     --num_background 30


# Example 4: Using a test image from the dataset
# ----------------------------------------------
# python shap_analysis.py \
#     --image_path prepared_dataset/split_dataset/test/acne/image_001.jpg


# Example 5: Batch analysis (requires custom script)
# ----------------------------------------------
"""
import os
import subprocess

test_dir = 'prepared_dataset/split_dataset/test/acne'
output_base = 'shap_results_batch'

# Get first 5 images
images = [f for f in os.listdir(test_dir) if f.endswith(('.jpg', '.png'))][:5]

for i, img_file in enumerate(images):
    img_path = os.path.join(test_dir, img_file)
    output_dir = f'{output_base}/image_{i+1}'
    
    cmd = [
        'python', 'shap_analysis.py',
        '--image_path', img_path,
        '--output_dir', output_dir,
        '--num_background', '25'  # Fewer for speed
    ]
    
    print(f"Processing {img_file}...")
    subprocess.run(cmd)
"""


# Example 6: Check available models
# ----------------------------------------------
"""
import os
print("Available models:")
for f in os.listdir('skin_type_models'):
    if f.endswith('.pth'):
        size = os.path.getsize(f'skin_type_models/{f}') / (1024*1024)
        print(f"  - {f} ({size:.1f} MB)")
"""


# Example 7: Programmatic usage (import as module)
# ----------------------------------------------
"""
from shap_analysis import (
    load_model, 
    load_and_preprocess_image,
    predict_image,
    create_background_dataset,
    perform_shap_analysis
)

# Load model
model = load_model('skin_type_models/best_model.pth')

# Load image
image_tensor, original_image = load_and_preprocess_image('test.jpg')

# Get prediction
predicted_class, confidence, probabilities = predict_image(model, image_tensor)
print(f"Predicted: {predicted_class} with {confidence:.2%} confidence")

# SHAP analysis
background = create_background_dataset('prepared_dataset/split_dataset/train')
shap_values = perform_shap_analysis(model, image_tensor, background)
"""
