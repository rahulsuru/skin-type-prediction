"""
SHAP ANALYSIS SETUP - COMPLETE
================================

✅ All files created successfully!

FILES CREATED:
--------------
1. shap_analysis.py          - Main SHAP analysis script
2. shap_requirements.txt     - Required Python packages
3. run_shap_example.py       - Quick example runner
4. shap_usage_examples.py    - Usage examples and patterns
5. SHAP_README.md            - Complete documentation
6. SETUP_SUMMARY.md          - This file

QUICK START GUIDE:
------------------

Step 1: Install Dependencies
   pip install shap

   Or install all requirements:
   pip install -r shap_requirements.txt

Step 2: Run SHAP Analysis

   Option A - Automated (finds a test image automatically):
   python run_shap_example.py

   Option B - Specify your own image:
   python shap_analysis.py --image_path "prepared_dataset/split_dataset/test/acne/07Acne0811011.jpg"

   Option C - Full control:
   python shap_analysis.py \
       --image_path "your_image.jpg" \
       --model_path "skin_type_models/best_model.pth" \
       --output_dir "shap_results" \
       --num_background 50

Step 3: View Results
   Results will be saved in the 'shap_results' directory:
   - prediction.png                    (Model prediction with probabilities)
   - shap_analysis_predicted.png       (SHAP explanation for predicted class)
   - shap_analysis_all_classes.png     (SHAP for all 5 classes)

WHAT THE SCRIPT DOES:
---------------------

1. INPUT PROCESSING
   ✓ Loads your image
   ✓ Resizes to 224x224 pixels
   ✓ Normalizes with ImageNet statistics
   ✓ Converts to tensor format

2. MODEL PREDICTION
   ✓ Loads trained EfficientNet model
   ✓ Generates prediction
   ✓ Calculates probabilities for all 5 skin types:
     - acne
     - combination
     - dry
     - normal
     - oily

3. SHAP ANALYSIS
   ✓ Creates background dataset from training images
   ✓ Uses GradientExplainer to calculate SHAP values
   ✓ Identifies which pixels influenced the prediction
   ✓ Generates heatmaps for visualization

4. VISUALIZATION
   ✓ Creates publication-quality figures
   ✓ Shows original image and model's view
   ✓ Highlights important regions with color coding:
     RED = Strong positive contribution
     BLUE = Strong negative contribution
     WHITE = Neutral/no contribution

UNDERSTANDING SHAP OUTPUT:
--------------------------

The SHAP heatmaps answer: "Which parts of the image made the model 
predict this class?"

Example Interpretations:
- For "acne" prediction: Red regions on blemishes/spots
- For "oily" prediction: Red regions on shiny/glossy areas
- For "dry" prediction: Red regions on rough/flaky texture
- For "normal" prediction: Distributed red across smooth skin
- For "combination" prediction: Multiple red regions in different areas

MODELS AVAILABLE:
-----------------
✓ best_model.pth                - Best validation performance (RECOMMENDED)
✓ skin_type_model_complete.pth  - Full checkpoint with training state
✓ skin_type_model_weights.pth   - Weights only

MODEL ARCHITECTURE:
-------------------
- Base: EfficientNet-B0 (pretrained on ImageNet)
- Custom Head:
  Input (1280 features)
    ↓
  Dropout(0.3)
    ↓
  Linear(1280 → 512)
    ↓
  ReLU + BatchNorm
    ↓
  Dropout(0.3)
    ↓
  Linear(512 → 5 classes)

SYSTEM REQUIREMENTS:
--------------------
- Python 3.8+
- PyTorch 2.0+
- SHAP 0.42+
- 4GB+ RAM (8GB recommended)
- GPU optional (speeds up analysis)

TYPICAL EXECUTION TIME:
-----------------------
- CPU: 2-5 minutes per image
- GPU: 30 seconds - 1 minute per image
- Most time spent on SHAP calculation

TROUBLESHOOTING:
----------------

Problem: "ImportError: No module named 'shap'"
Solution: pip install shap

Problem: "CUDA out of memory"
Solution: Reduce --num_background to 20 or use CPU

Problem: "Model file not found"
Solution: Check that best_model.pth exists in skin_type_models/

Problem: "No background images found"
Solution: Ensure prepared_dataset/split_dataset/train exists

Problem: Too slow on CPU
Solution: 
  - Reduce --num_background to 20
  - Use GPU if available
  - Process fewer images

INTEGRATION WITH YOUR WORKFLOW:
-------------------------------

1. Research/Analysis:
   Use shap_analysis.py to understand model decisions

2. Model Validation:
   Check if model focuses on medically relevant features

3. Debugging:
   Identify why model misclassified certain images

4. Reporting:
   Use generated visualizations in papers/presentations

5. API Integration:
   Import functions from shap_analysis.py in your API code

EXAMPLE API INTEGRATION:
------------------------

from shap_analysis import load_model, predict_image, load_and_preprocess_image

# One-time setup
model = load_model('skin_type_models/best_model.pth')

# For each request
def predict_skin_type(image_path):
    image_tensor, _ = load_and_preprocess_image(image_path)
    predicted_class, confidence, probabilities = predict_image(model, image_tensor)
    
    return {
        'class': Config.CLASS_NAMES[predicted_class],
        'confidence': confidence,
        'probabilities': dict(zip(Config.CLASS_NAMES, probabilities))
    }

ADVANCED USAGE:
---------------

1. Batch Processing:
   See shap_usage_examples.py for batch processing script

2. Custom Background:
   Modify create_background_dataset() to use specific images

3. Different SHAP Methods:
   Replace GradientExplainer with DeepExplainer or KernelExplainer

4. Fine-grained Analysis:
   Access raw SHAP values for quantitative analysis

GETTING HELP:
-------------

1. Read SHAP_README.md for detailed documentation
2. Check shap_usage_examples.py for code examples
3. Review the original notebook: skin_type_classifier_v1.ipynb
4. SHAP documentation: https://shap.readthedocs.io/

TESTING YOUR SETUP:
-------------------

Test command (replace with your image path):
python shap_analysis.py --image_path "prepared_dataset/split_dataset/test/acne/07Acne0811011.jpg" --num_background 25

Expected output:
- Script completes without errors
- Shows prediction with confidence score
- Creates 3 PNG files in shap_results/
- Displays visualizations (if running interactively)

SUCCESS CRITERIA:
-----------------
✅ Script runs without errors
✅ Prediction matches expected class (or makes sense)
✅ SHAP heatmaps highlight relevant image regions
✅ Visualizations are clear and interpretable
✅ Output files are created in shap_results/

NEXT STEPS:
-----------

1. Test the script with the command above
2. Review the generated visualizations
3. Try with different images from each class
4. Analyze patterns in SHAP explanations
5. Use insights to improve model or dataset

NOTES:
------

- The script matches exactly the architecture from skin_type_classifier_v1.ipynb
- All preprocessing steps are identical to training
- SHAP values are calculated relative to the background distribution
- Results are deterministic given the same random seed

CITATION:
---------

If using SHAP in research, please cite:
Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting 
model predictions. Advances in Neural Information Processing Systems, 30.

================================
Setup Complete! Ready to analyze.
================================
