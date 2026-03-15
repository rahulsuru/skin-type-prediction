# Skin Type Prediction

A deep learning system for classifying skin types from facial images using EfficientNet-B0. Includes model training, REST API deployment, and SHAP-based explainability.

## Features

- **5-Class Classification**: Acne, Combination, Dry, Normal, Oily
- **EfficientNet-B0 Architecture**: Transfer learning from ImageNet
- **FastAPI REST API**: Production-ready inference endpoint
- **SHAP Explainability**: Visual explanations of model predictions
- **Dataset Tools**: Class balancing, augmentation, train/val/test splits

## Project Structure

```
skin-type-prediction/
├── api/                          # FastAPI REST API
│   ├── main.py                   # API endpoints
│   └── requirements.txt          # API dependencies
├── notebooks/                    # Jupyter notebooks for training
│   ├── skin_type_classifier.ipynb
│   └── skin_type_classifier_v*.ipynb
├── prepared_dataset/             # Processed dataset
│   ├── split_dataset/            # Train/Val/Test splits
│   ├── oversampled_duplicate/    # Oversampled for class balance
│   └── undersampled/             # Undersampled variant
├── skin_type_models/             # Trained model weights
│   ├── best_model.pth            # Best validation checkpoint
│   ├── skin_type_model.onnx      # ONNX export
│   └── *.png                     # Training visualizations
├── shap_results/                 # SHAP analysis outputs
├── prepare_dataset.py            # Dataset preparation script
├── shap_analysis.py              # SHAP explainability analysis
└── run_shap_example.py           # Quick SHAP demo
```

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/shiva0022/skin-type-prediction.git
cd skin-type-prediction

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\Activate.ps1

# Activate (Linux/Mac)
source .venv/bin/activate

# Install dependencies
pip install -r api/requirements.txt
```

### 2. Run the API

```bash
cd api
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

API available at: `http://localhost:8000`

### 3. Make a Prediction

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_image.jpg"
```

**Response:**
```json
{
  "predicted_class": "oily",
  "confidence": 0.87,
  "probabilities": {
    "acne": 0.02,
    "combination": 0.05,
    "dry": 0.01,
    "normal": 0.05,
    "oily": 0.87
  },
  "description": "Excess oil production, shiny appearance"
}
```

## Model Training

### Dataset Preparation

```bash
# Prepare dataset with class balancing
python prepare_dataset.py
```

This creates:
- `prepared_dataset/split_dataset/` - Train (70%), Val (15%), Test (15%) splits
- `prepared_dataset/oversampled_duplicate/` - Class-balanced via oversampling
- `prepared_dataset/undersampled/` - Class-balanced via undersampling

### Training

Open and run the Jupyter notebooks in order:
1. `notebooks/skin_type_classifier.ipynb` - Main training notebook

**Training Configuration:**
- Model: EfficientNet-B0 (pretrained on ImageNet)
- Input Size: 224×224 RGB
- Optimizer: AdamW
- Learning Rate: 1e-4 with cosine annealing
- Augmentations: Flip, rotate, brightness, contrast, blur

### Model Outputs

After training, models are saved to `skin_type_models/`:
- `best_model.pth` - Best validation accuracy checkpoint
- `skin_type_model_complete.pth` - Full training state
- `skin_type_model_weights.pth` - Model weights only
- `skin_type_model.onnx` - ONNX format for deployment
- `training_history.png` - Loss/accuracy curves
- `confusion_matrix.png` - Test set confusion matrix

## SHAP Explainability

Generate visual explanations for model predictions:

```bash
# Quick demo (auto-selects test image)
python run_shap_example.py

# Specific image
python shap_analysis.py --image_path "path/to/image.jpg"

# Full options
python shap_analysis.py \
    --image_path "image.jpg" \
    --model_path "skin_type_models/best_model.pth" \
    --output_dir "shap_results" \
    --num_background 50
```

### Generated Visualizations

| Output File | Description |
|-------------|-------------|
| `prediction.png` | Model prediction with confidence bars |
| `shap_analysis_predicted.png` | SHAP heatmap for predicted class |
| `shap_analysis_all_classes.png` | SHAP comparison across all 5 classes |
| `shap_summary_bar.png` | Feature importance by class |
| `shap_force_plot.png` | Force/waterfall plot showing region contributions |
| `shap_image_overlay.png` | Red/blue overlay on original image |
| `shap_beeswarm.png` | Beeswarm summary plot |
| `shap_dependence.png` | Pixel intensity vs SHAP value scatter |

### Interpreting SHAP Results

- **Red regions**: Push prediction toward the class (positive contribution)
- **Blue regions**: Push prediction away from the class (negative contribution)
- **White regions**: Neutral / no significant contribution

## API Reference

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | API info and health check |
| `GET` | `/health` | Health status |
| `POST` | `/predict` | Classify skin type from image |
| `GET` | `/classes` | List available skin type classes |

### POST /predict

**Request:**
- Content-Type: `multipart/form-data`
- Body: `file` - Image file (JPG, PNG)

**Response:**
```json
{
  "predicted_class": "string",
  "confidence": 0.0,
  "probabilities": {
    "acne": 0.0,
    "combination": 0.0,
    "dry": 0.0,
    "normal": 0.0,
    "oily": 0.0
  },
  "description": "string"
}
```

### Interactive Docs

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Requirements

### Core Dependencies

```
torch>=2.0.0
torchvision>=0.15.0
timm>=0.9.0
albumentations>=1.3.0
Pillow>=10.0.0
numpy>=1.24.0
```

### API Dependencies

```
fastapi>=0.109.0
uvicorn[standard]>=0.27.0
python-multipart>=0.0.6
pydantic>=2.0.0
```

### SHAP Analysis Dependencies

```
shap>=0.42.0
matplotlib>=3.7.0
```

### Install All

```bash
pip install -r api/requirements.txt
pip install -r shap_requirements.txt
```

## Model Architecture

```
SkinTypeClassifier
├── EfficientNet-B0 (backbone)
│   └── Pretrained on ImageNet
└── Custom Classifier Head
    ├── Dropout(0.3)
    ├── Linear(1280 → 512)
    ├── ReLU
    ├── BatchNorm1d(512)
    ├── Dropout(0.3)
    └── Linear(512 → 5)
```

**Input:** 224×224×3 RGB image  
**Output:** 5-class probability distribution

## Class Descriptions

| Class | Description |
|-------|-------------|
| **Acne** | Skin with visible breakouts, pimples, or blemishes |
| **Combination** | Mix of oily T-zone and dry cheeks |
| **Dry** | Flaky, rough, or tight-feeling skin |
| **Normal** | Balanced, healthy skin without excess oil or dryness |
| **Oily** | Shiny appearance with excess sebum production |

## Performance

Evaluated on held-out test set:

| Metric | Value |
|--------|-------|
| Accuracy | ~85% |
| F1-Score (macro) | ~0.83 |

*See `skin_type_models/confusion_matrix.png` for detailed per-class metrics.*

## Development

### Run Tests

```bash
pytest tests/
```

### Code Style

```bash
# Format
black .

# Lint
flake8 .
```

### Export to ONNX

```python
import torch
from api.main import SkinTypeClassifier, config

model = SkinTypeClassifier(config.MODEL_NAME, config.NUM_CLASSES)
model.load_state_dict(torch.load("skin_type_models/best_model.pth"))
model.eval()

dummy_input = torch.randn(1, 3, 224, 224)
torch.onnx.export(model, dummy_input, "model.onnx", opset_version=11)
```

## Deployment

### Docker

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY api/ ./api/
COPY skin_type_models/ ./skin_type_models/

RUN pip install -r api/requirements.txt

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
docker build -t skin-type-api .
docker run -p 8000:8000 skin-type-api
```

### Cloud Deployment

Compatible with:
- AWS Lambda (via Mangum adapter)
- Google Cloud Run
- Azure Container Apps
- Heroku

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- [EfficientNet](https://arxiv.org/abs/1905.11946) - Tan & Le, 2019
- [timm](https://github.com/huggingface/pytorch-image-models) - PyTorch Image Models
- [SHAP](https://github.com/slundberg/shap) - SHapley Additive exPlanations
- [FastAPI](https://fastapi.tiangolo.com/) - Modern Python web framework
