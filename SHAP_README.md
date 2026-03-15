# SHAP Analysis for Skin Type Classifier

This module provides SHAP (SHapley Additive exPlanations) analysis for the trained EfficientNet-based skin type classifier. It helps explain which parts of an image contribute to the model's predictions.

## 📋 Overview

The SHAP analysis script:
1. Loads a trained model from the `skin_type_models` directory
2. Takes an input image
3. Generates a prediction with class probabilities
4. Uses SHAP GradientExplainer to explain the prediction
5. Creates visualizations showing which image regions influenced the decision

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r shap_requirements.txt
```

Or install in your existing environment:
```bash
pip install shap
```

### 2. Run SHAP Analysis

**Option A: Using the example script (easiest)**
```bash
python run_shap_example.py
```

**Option B: Run directly with a specific image**
```bash
python shap_analysis.py --image_path path/to/your/image.jpg
```

**Option C: Full customization**
```bash
python shap_analysis.py \
    --image_path path/to/image.jpg \
    --model_path skin_type_models/best_model.pth \
    --dataset_path prepared_dataset/split_dataset/train \
    --output_dir shap_results \
    --num_background 50
```

## 📊 Understanding the Output

The script generates three visualizations in the `shap_results` directory:

### 1. `prediction.png`
- Shows the input image
- Displays predicted class and confidence
- Shows probability distribution across all classes

### 2. `shap_analysis_predicted.png`
- **Original Image**: The input image before preprocessing
- **Normalized Input**: The image after preprocessing (as seen by the model)
- **SHAP Importance**: Heatmap showing which regions influenced the prediction
  - Red areas: Strong positive contribution to the predicted class
  - Blue areas: Strong negative contribution
  - White areas: Neutral contribution
- **RGB Channel Analysis**: SHAP values for individual color channels

### 3. `shap_analysis_all_classes.png`
- Shows SHAP importance maps for all 5 skin type classes
- Helps understand why the model chose one class over others
- Useful for identifying model biases or decision patterns

## 🎯 How to Interpret SHAP Values

### High Positive SHAP Values (Red)
- These image regions **increase** the probability of the predicted class
- The model focuses on these areas when making the prediction
- Example: For "acne" prediction, blemished areas show high positive values

### High Negative SHAP Values (Blue)
- These image regions **decrease** the probability of the predicted class
- The model sees these features as evidence against the class
- Example: Smooth skin areas might have negative values for "acne"

### Low SHAP Values (White/Gray)
- These regions don't significantly affect the prediction
- Background areas typically have low SHAP values

## 🔧 Command Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--image_path` | Path to input image (required) | - |
| `--model_path` | Path to trained model checkpoint | `skin_type_models/best_model.pth` |
| `--dataset_path` | Path to training data for background samples | `prepared_dataset/split_dataset/train` |
| `--output_dir` | Directory to save visualizations | `shap_results` |
| `--num_background` | Number of background samples for SHAP | 50 |

## 📁 Model Files

The script can load models from:
- `skin_type_models/best_model.pth` (recommended - best validation performance)
- `skin_type_models/skin_type_model_complete.pth` (complete checkpoint with optimizer state)
- `skin_type_models/skin_type_model_weights.pth` (weights only)

## 🔍 Technical Details

### Model Architecture
- **Base Model**: EfficientNet-B0 (pretrained on ImageNet)
- **Custom Classifier**: 
  - Dropout(0.3) → Linear(1280→512) → ReLU → BatchNorm → Dropout(0.3) → Linear(512→5)
- **Input Size**: 224×224×3
- **Classes**: acne, combination, dry, normal, oily

### SHAP Explainer
- **Method**: GradientExplainer
- **Background Dataset**: Random samples from training data
- **How it works**: 
  1. Uses gradients to approximate Shapley values
  2. Compares input image against background distribution
  3. Calculates contribution of each pixel to the prediction

### Preprocessing
- Resize to 224×224
- Normalize with ImageNet statistics:
  - Mean: [0.485, 0.456, 0.406]
  - Std: [0.229, 0.224, 0.225]

## 💡 Use Cases

1. **Model Debugging**: Identify if model focuses on relevant features
2. **Bias Detection**: Check if model relies on spurious correlations
3. **Medical Validation**: Verify model looks at clinically relevant regions
4. **Trust Building**: Show stakeholders how the model makes decisions
5. **Error Analysis**: Understand why model misclassified certain images

## 🛠️ Troubleshooting

### Issue: "CUDA out of memory"
**Solution**: Reduce `--num_background` to 20 or 30

### Issue: "No background images found"
**Solution**: Verify the `--dataset_path` points to the training data directory

### Issue: "Model file not found"
**Solution**: Check that the model file exists in `skin_type_models/`

### Issue: "Import error: No module named 'shap'"
**Solution**: Install dependencies: `pip install -r shap_requirements.txt`

## 📚 References

- [SHAP Documentation](https://shap.readthedocs.io/)
- [SHAP Paper](https://arxiv.org/abs/1705.07874)
- [EfficientNet Paper](https://arxiv.org/abs/1905.11946)

## 🤝 Integration with Notebook

The script is designed to work with the model trained in `skin_type_classifier_v1.ipynb`. The architecture and preprocessing are identical to ensure consistency.

## 📝 Example Output

```
============================================================
SHAP ANALYSIS FOR SKIN TYPE CLASSIFIER
============================================================
Device: cuda
Model: efficientnet_b0
Image: test_image.jpg
============================================================

Loading model from: skin_type_models/best_model.pth
✅ Model loaded successfully on cuda

Loading image: test_image.jpg
✅ Image loaded: (800, 600, 3) -> torch.Size([3, 224, 224])

Generating prediction...
✅ Predicted class: acne (87.32%)

Class probabilities:
  acne        : 0.8732 <-- Predicted
  combination : 0.0512
  dry         : 0.0234
  normal      : 0.0311
  oily        : 0.0211

Creating background dataset for SHAP...
Created background dataset with 50 images

Performing SHAP analysis...
✅ SHAP analysis complete

Saved prediction visualization to: shap_results/prediction.png
Saved SHAP visualization to: shap_results/shap_analysis_predicted.png
Saved all-classes SHAP visualization to: shap_results/shap_analysis_all_classes.png

============================================================
✅ SHAP ANALYSIS COMPLETED
Results saved to: shap_results
============================================================
```

---

**Author**: Generated for Skin Type Prediction Project  
**Model**: Based on skin_type_classifier_v1.ipynb  
**Date**: 2026
