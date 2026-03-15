"""
SHAP Analysis for Skin Type Classifier
=======================================
This script loads the trained EfficientNet model and performs SHAP analysis
to explain model predictions on skin type images.

Usage:
    python shap_analysis.py --image_path path/to/image.jpg
    python shap_analysis.py --image_path path/to/image.jpg --model_path skin_type_models/best_model.pth
"""

import os
import argparse
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn as nn
import timm
import shap
from pathlib import Path

# Transformations
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ============== CONFIGURATION ==============
class Config:
    """Model configuration matching training setup"""
    MODEL_NAME = 'efficientnet_b0'
    NUM_CLASSES = 5
    IMAGE_SIZE = 224
    CLASS_NAMES = ['acne', 'combination', 'dry', 'normal', 'oily']
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============== MODEL ARCHITECTURE ==============
class SkinTypeClassifier(nn.Module):
    """EfficientNet-based skin type classifier"""
    
    def __init__(self, model_name, num_classes, pretrained=False):
        super(SkinTypeClassifier, self).__init__()
        
        # Load EfficientNet
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes
        )
        
        # Replace classifier with custom head
        if hasattr(self.model, 'classifier'):
            in_features = self.model.classifier.in_features
            self.model.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, 512),
                nn.ReLU(),
                nn.BatchNorm1d(512),
                nn.Dropout(0.3),
                nn.Linear(512, num_classes)
            )
        elif hasattr(self.model, 'fc'):
            in_features = self.model.fc.in_features
            self.model.fc = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, 512),
                nn.ReLU(),
                nn.BatchNorm1d(512),
                nn.Dropout(0.3),
                nn.Linear(512, num_classes)
            )
    
    def forward(self, x):
        return self.model(x)


# ============== PREPROCESSING ==============
def get_transforms():
    """Get image preprocessing transforms"""
    return A.Compose([
        A.Resize(Config.IMAGE_SIZE, Config.IMAGE_SIZE),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])


def load_and_preprocess_image(image_path):
    """Load and preprocess a single image"""
    # Load image
    image = Image.open(image_path).convert('RGB')
    image_array = np.array(image)
    
    # Store original for visualization
    original_image = image_array.copy()
    
    # Apply transforms
    transform = get_transforms()
    transformed = transform(image=image_array)
    image_tensor = transformed['image']
    
    return image_tensor, original_image


# ============== MODEL LOADING ==============
def load_model(model_path):
    """Load trained model from checkpoint"""
    print(f"Loading model from: {model_path}")
    
    # Create model architecture
    model = SkinTypeClassifier(
        model_name=Config.MODEL_NAME,
        num_classes=Config.NUM_CLASSES,
        pretrained=False
    )
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=Config.DEVICE)
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(Config.DEVICE)
    model.eval()
    
    print(f"✅ Model loaded successfully on {Config.DEVICE}")
    return model


# ============== PREDICTION ==============
def predict_image(model, image_tensor):
    """Generate prediction for an image"""
    with torch.no_grad():
        image_tensor = image_tensor.unsqueeze(0).to(Config.DEVICE)
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()
    
    return predicted_class, confidence, probabilities[0].cpu().numpy()


# ============== SHAP ANALYSIS ==============
class ModelWrapper(nn.Module):
    """Wrapper for model to work with SHAP"""
    
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    def forward(self, x):
        return self.model(x)


def normalize_shap_values(shap_values, num_classes):
    """Normalize SHAP outputs to a list of per-class arrays with shape [B, C, H, W]."""
    if hasattr(shap_values, 'values'):
        shap_values = shap_values.values

    if isinstance(shap_values, list):
        return [np.asarray(class_values) for class_values in shap_values]

    shap_array = np.asarray(shap_values)

    if shap_array.ndim == 4:
        return [shap_array]

    if shap_array.ndim < 5:
        raise ValueError(f"Unsupported SHAP output shape: {shap_array.shape}")

    if shap_array.shape[1] == num_classes:
        class_axis = 1
    elif shap_array.shape[-1] == num_classes:
        class_axis = shap_array.ndim - 1
    else:
        candidate_axes = [axis for axis, size in enumerate(shap_array.shape) if size == num_classes]
        if not candidate_axes:
            raise ValueError(
                f"Could not infer class axis for SHAP output shape {shap_array.shape} "
                f"with num_classes={num_classes}"
            )
        class_axis = candidate_axes[0]

    shap_array = np.moveaxis(shap_array, class_axis, 1)

    if shap_array.ndim != 5:
        raise ValueError(f"Unsupported normalized SHAP output shape: {shap_array.shape}")

    return [shap_array[:, class_index, ...] for class_index in range(shap_array.shape[1])]


def create_background_dataset(data_dir, num_samples=50):
    """Create background dataset for SHAP from training data"""
    background_images = []
    transform = get_transforms()
    
    # Try to load from split_dataset/train
    if os.path.exists(data_dir):
        for class_name in Config.CLASS_NAMES:
            class_dir = os.path.join(data_dir, class_name)
            if os.path.exists(class_dir):
                image_files = [f for f in os.listdir(class_dir) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                # Sample a few images from each class
                num_per_class = max(1, num_samples // len(Config.CLASS_NAMES))
                sampled_files = np.random.choice(image_files, 
                                                min(num_per_class, len(image_files)), 
                                                replace=False)
                
                for img_file in sampled_files:
                    img_path = os.path.join(class_dir, img_file)
                    try:
                        image = Image.open(img_path).convert('RGB')
                        image_array = np.array(image)
                        transformed = transform(image=image_array)
                        background_images.append(transformed['image'])
                    except Exception as e:
                        print(f"Error loading {img_path}: {e}")
                        continue
    
    if len(background_images) == 0:
        print("⚠️ Could not load background images from dataset. Creating synthetic background.")
        # Create synthetic background
        for _ in range(num_samples):
            synthetic = torch.randn(3, Config.IMAGE_SIZE, Config.IMAGE_SIZE)
            background_images.append(synthetic)
    
    background_tensor = torch.stack(background_images)
    print(f"Created background dataset with {len(background_images)} images")
    return background_tensor


def perform_shap_analysis(model, image_tensor, background_data):
    """Perform SHAP analysis using GradientExplainer"""
    print("\nPerforming SHAP analysis...")
    
    # Wrap model
    wrapped_model = ModelWrapper(model)
    
    # Move to device
    background_data = background_data.to(Config.DEVICE)
    image_tensor = image_tensor.unsqueeze(0).to(Config.DEVICE)
    
    # Create SHAP explainer
    explainer = shap.GradientExplainer(wrapped_model, background_data)
    
    # Calculate SHAP values
    shap_values = explainer.shap_values(image_tensor)
    shap_values = normalize_shap_values(shap_values, Config.NUM_CLASSES)
    
    print("✅ SHAP analysis complete")
    return shap_values


# ============== VISUALIZATION ==============
def denormalize_image(image_tensor):
    """Denormalize image for visualization"""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = image_tensor * std + mean
    image = torch.clamp(image, 0, 1)
    return image.permute(1, 2, 0).numpy()


def visualize_prediction(original_image, predicted_class, confidence, probabilities, save_path=None):
    """Visualize prediction results"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(original_image)
    axes[0].set_title(f'Input Image\nPredicted: {Config.CLASS_NAMES[predicted_class]} ({confidence:.2%})', 
                     fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Probability distribution
    colors = ['#FF6B6B' if i == predicted_class else '#4ECDC4' for i in range(Config.NUM_CLASSES)]
    bars = axes[1].barh(Config.CLASS_NAMES, probabilities, color=colors)
    axes[1].set_xlabel('Probability', fontsize=11)
    axes[1].set_title('Class Probabilities', fontsize=12, fontweight='bold')
    axes[1].set_xlim(0, 1)
    
    # Add value labels on bars
    for bar, prob in zip(bars, probabilities):
        width = bar.get_width()
        axes[1].text(width, bar.get_y() + bar.get_height()/2, 
                    f'{prob:.3f}', ha='left', va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved prediction visualization to: {save_path}")
    
    plt.show()


def visualize_shap_analysis(shap_values, image_tensor, predicted_class, original_image, save_path=None):
    """Visualize SHAP analysis results"""
    # Get SHAP values for the predicted class
    shap_for_class = shap_values[predicted_class][0]
    
    # Denormalize image
    denorm_image = denormalize_image(image_tensor.cpu())
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Original Image
    axes[0, 0].imshow(original_image)
    axes[0, 0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # 2. Normalized Input
    axes[0, 1].imshow(denorm_image)
    axes[0, 1].set_title('Normalized Input', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    # 3. SHAP values (mean across channels)
    shap_mean = np.mean(np.abs(shap_for_class), axis=0)
    im3 = axes[0, 2].imshow(shap_mean, cmap='RdBu_r')
    axes[0, 2].set_title(f'SHAP Importance\n(Class: {Config.CLASS_NAMES[predicted_class]})', 
                        fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    plt.colorbar(im3, ax=axes[0, 2], fraction=0.046)
    
    # 4-6. SHAP values per channel (R, G, B)
    channels = ['Red', 'Green', 'Blue']
    for i, (channel_name, color) in enumerate(zip(channels, ['Reds', 'Greens', 'Blues'])):
        im = axes[1, i].imshow(shap_for_class[i], cmap=color)
        axes[1, i].set_title(f'SHAP - {channel_name} Channel', fontsize=12, fontweight='bold')
        axes[1, i].axis('off')
        plt.colorbar(im, ax=axes[1, i], fraction=0.046)
    
    plt.suptitle(f'SHAP Analysis for Skin Type Classification\nPredicted Class: {Config.CLASS_NAMES[predicted_class]}',
                fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved SHAP visualization to: {save_path}")
    
    plt.show()


def visualize_shap_all_classes(shap_values, image_tensor, original_image, save_path=None):
    """Visualize SHAP values for all classes"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    # Original image in first subplot
    axes[0].imshow(original_image)
    axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # SHAP values for each class
    num_classes_to_plot = min(Config.NUM_CLASSES, len(shap_values))
    for i in range(num_classes_to_plot):
        shap_for_class = shap_values[i][0]
        shap_mean = np.mean(np.abs(shap_for_class), axis=0)
        
        im = axes[i + 1].imshow(shap_mean, cmap='RdBu_r')
        axes[i + 1].set_title(f'SHAP: {Config.CLASS_NAMES[i]}', 
                             fontsize=12, fontweight='bold')
        axes[i + 1].axis('off')
        plt.colorbar(im, ax=axes[i + 1], fraction=0.046)
    
    plt.suptitle('SHAP Analysis - All Classes',
                fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved all-classes SHAP visualization to: {save_path}")
    
    plt.show()


def visualize_shap_summary_bar(shap_values, predicted_class, probabilities, save_path=None):
    """
    Create a summary bar plot showing mean |SHAP| values per class.
    Similar to SHAP beeswarm/summary plots but adapted for image classification.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Calculate mean absolute SHAP importance per class
    class_importance = []
    for i in range(len(shap_values)):
        shap_for_class = shap_values[i][0]
        mean_importance = np.mean(np.abs(shap_for_class))
        class_importance.append(mean_importance)
    
    class_importance = np.array(class_importance)
    sorted_indices = np.argsort(class_importance)[::-1]
    
    # Plot 1: Class importance bar chart
    colors = ['#e74c3c' if i == predicted_class else '#3498db' for i in sorted_indices]
    y_pos = np.arange(len(Config.CLASS_NAMES))
    bars = axes[0].barh(y_pos, class_importance[sorted_indices], color=colors, edgecolor='white', linewidth=0.7)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([Config.CLASS_NAMES[i] for i in sorted_indices], fontsize=11)
    axes[0].set_xlabel('Mean |SHAP Value|', fontsize=11)
    axes[0].set_title('Feature Importance by Class', fontsize=13, fontweight='bold')
    axes[0].invert_yaxis()
    
    # Add value labels
    for bar, val in zip(bars, class_importance[sorted_indices]):
        axes[0].text(val + 0.001, bar.get_y() + bar.get_height()/2, 
                    f'{val:.4f}', va='center', fontsize=9)
    
    # Plot 2: Probability distribution with styled bars
    prob_colors = ['#e74c3c' if i == predicted_class else '#95a5a6' for i in range(len(probabilities))]
    bars2 = axes[1].barh(Config.CLASS_NAMES, probabilities, color=prob_colors, edgecolor='white', linewidth=0.7)
    axes[1].set_xlabel('Probability', fontsize=11)
    axes[1].set_title('Model Confidence by Class', fontsize=13, fontweight='bold')
    axes[1].set_xlim(0, 1)
    
    for bar, prob in zip(bars2, probabilities):
        axes[1].text(prob + 0.02, bar.get_y() + bar.get_height()/2, 
                    f'{prob:.3f}', va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved summary bar plot to: {save_path}")
    
    plt.show()


def visualize_shap_force_plot(shap_values, image_tensor, predicted_class, base_value, probabilities, save_path=None):
    """
    Create a force plot / waterfall plot showing how features push the prediction.
    Adapted for image classification - shows contribution of spatial regions.
    """
    shap_for_class = shap_values[predicted_class][0]
    
    # Compute contribution per region (divide image into grid)
    grid_size = 7  # 7x7 grid
    h, w = shap_for_class.shape[1], shap_for_class.shape[2]
    region_h, region_w = h // grid_size, w // grid_size
    
    region_contributions = []
    region_labels = []
    
    for i in range(grid_size):
        for j in range(grid_size):
            h_start, h_end = i * region_h, (i + 1) * region_h
            w_start, w_end = j * region_w, (j + 1) * region_w
            region_shap = shap_for_class[:, h_start:h_end, w_start:w_end]
            contribution = np.sum(region_shap)
            region_contributions.append(contribution)
            region_labels.append(f'R({i},{j})')
    
    region_contributions = np.array(region_contributions)
    
    # Sort by absolute contribution and take top 15
    top_k = 15
    sorted_indices = np.argsort(np.abs(region_contributions))[::-1][:top_k]
    top_contributions = region_contributions[sorted_indices]
    top_labels = [region_labels[i] for i in sorted_indices]
    
    # Create force-style waterfall plot
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Waterfall plot
    ax = axes[0]
    colors = ['#e74c3c' if c > 0 else '#3498db' for c in top_contributions]
    
    # Calculate cumulative positions
    base = base_value if base_value is not None else 1.0 / len(Config.CLASS_NAMES)
    cumsum = np.cumsum(top_contributions)
    positions = base + np.concatenate([[0], cumsum[:-1]])
    
    # Draw bars
    bars = ax.barh(range(top_k), top_contributions, left=positions, color=colors, edgecolor='white', linewidth=0.5, height=0.7)
    
    # Draw connecting lines
    for i in range(top_k - 1):
        end_pos = positions[i] + top_contributions[i]
        ax.plot([end_pos, end_pos], [i - 0.35, i + 1 + 0.35], 'k-', linewidth=0.8, alpha=0.5)
    
    # Labels
    ax.set_yticks(range(top_k))
    ax.set_yticklabels(top_labels, fontsize=10)
    ax.invert_yaxis()
    
    # Add base value and final value annotations
    final_value = base + np.sum(top_contributions)
    ax.axvline(x=base, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.axvline(x=final_value, color='#2ecc71', linestyle='-', linewidth=2)
    
    ax.set_xlabel('SHAP Value Contribution', fontsize=11)
    ax.set_title(f'Force Plot: How Regions Push Prediction Toward "{Config.CLASS_NAMES[predicted_class]}"\n' +
                f'Base Value: {base:.3f} → Final: {final_value:.3f}', fontsize=12, fontweight='bold')
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#e74c3c', label='Pushes toward prediction (positive)'),
        Patch(facecolor='#3498db', label='Pushes away from prediction (negative)')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)
    
    # Horizontal stacked force plot (like the reference image)
    ax2 = axes[1]
    
    # Sort for horizontal display
    pos_mask = top_contributions >= 0
    neg_mask = top_contributions < 0
    
    pos_contribs = top_contributions[pos_mask]
    neg_contribs = top_contributions[neg_mask]
    pos_labels = [top_labels[i] for i in range(len(top_labels)) if pos_mask[i]]
    neg_labels = [top_labels[i] for i in range(len(top_labels)) if neg_mask[i]]
    
    # Sort by magnitude
    pos_sorted = np.argsort(pos_contribs)[::-1]
    neg_sorted = np.argsort(np.abs(neg_contribs))[::-1]
    
    pos_contribs = pos_contribs[pos_sorted]
    neg_contribs = neg_contribs[neg_sorted]
    pos_labels = [pos_labels[i] for i in pos_sorted]
    neg_labels = [neg_labels[i] for i in neg_sorted]
    
    # Draw horizontal force plot
    current_pos = base
    
    # Draw negative contributions (pushing left)
    for i, (contrib, label) in enumerate(zip(neg_contribs, neg_labels)):
        ax2.barh(0, abs(contrib), left=current_pos + contrib, color='#3498db', edgecolor='white', height=0.5)
        if abs(contrib) > 0.01:
            ax2.text(current_pos + contrib + abs(contrib)/2, 0.35, label, ha='center', fontsize=8, rotation=45)
        current_pos += contrib
    
    current_pos = base
    # Draw positive contributions (pushing right)
    for i, (contrib, label) in enumerate(zip(pos_contribs, pos_labels)):
        ax2.barh(0, contrib, left=current_pos, color='#e74c3c', edgecolor='white', height=0.5)
        if contrib > 0.01:
            ax2.text(current_pos + contrib/2, 0.35, label, ha='center', fontsize=8, rotation=45)
        current_pos += contrib
    
    # Add markers
    ax2.axvline(x=base, color='gray', linestyle='--', linewidth=2, label=f'Base: {base:.3f}')
    ax2.axvline(x=probabilities[predicted_class], color='#2ecc71', linestyle='-', linewidth=2, 
               label=f'Output: {probabilities[predicted_class]:.3f}')
    
    ax2.set_ylim(-0.8, 1)
    ax2.set_yticks([])
    ax2.set_xlabel('Model Output Value', fontsize=11)
    ax2.set_title(f'Horizontal Force Plot: {Config.CLASS_NAMES[predicted_class]}', fontsize=12, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved force plot to: {save_path}")
    
    plt.show()


def visualize_shap_image_overlay(shap_values, image_tensor, predicted_class, original_image, save_path=None):
    """
    Create SHAP image overlay plot with red/blue highlighting.
    Red = positive SHAP (pushes toward prediction), Blue = negative SHAP (pushes away).
    """
    from matplotlib.colors import LinearSegmentedColormap
    
    shap_for_class = shap_values[predicted_class][0]
    
    # Compute the mean SHAP value across channels (preserving sign)
    shap_mean = np.mean(shap_for_class, axis=0)
    
    # Denormalize image for visualization
    denorm_image = denormalize_image(image_tensor.cpu())
    
    # Create custom colormap (blue-white-red)
    colors = ['#3498db', '#ffffff', '#e74c3c']
    cmap = LinearSegmentedColormap.from_list('shap_colormap', colors, N=256)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Row 1: Original, SHAP heatmap, Overlay
    axes[0, 0].imshow(original_image)
    axes[0, 0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # SHAP heatmap with custom colormap
    vmax = np.max(np.abs(shap_mean))
    vmin = -vmax
    im1 = axes[0, 1].imshow(shap_mean, cmap=cmap, vmin=vmin, vmax=vmax)
    axes[0, 1].set_title(f'SHAP Values\n(Class: {Config.CLASS_NAMES[predicted_class]})', 
                        fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    cbar1 = plt.colorbar(im1, ax=axes[0, 1], fraction=0.046)
    cbar1.set_label('SHAP Value', fontsize=10)
    
    # Overlay: Original + SHAP
    axes[0, 2].imshow(denorm_image)
    im2 = axes[0, 2].imshow(shap_mean, cmap=cmap, alpha=0.6, vmin=vmin, vmax=vmax)
    axes[0, 2].set_title('SHAP Overlay', fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    
    # Row 2: Positive only, Negative only, Absolute importance
    # Positive SHAP (red regions)
    shap_positive = np.where(shap_mean > 0, shap_mean, 0)
    axes[1, 0].imshow(denorm_image)
    im3 = axes[1, 0].imshow(shap_positive, cmap='Reds', alpha=0.7)
    axes[1, 0].set_title('Positive SHAP\n(Supports Prediction)', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    plt.colorbar(im3, ax=axes[1, 0], fraction=0.046)
    
    # Negative SHAP (blue regions)
    shap_negative = np.where(shap_mean < 0, -shap_mean, 0)
    axes[1, 1].imshow(denorm_image)
    im4 = axes[1, 1].imshow(shap_negative, cmap='Blues', alpha=0.7)
    axes[1, 1].set_title('Negative SHAP\n(Against Prediction)', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    plt.colorbar(im4, ax=axes[1, 1], fraction=0.046)
    
    # Absolute SHAP importance (where model is focusing)
    shap_abs = np.abs(shap_mean)
    axes[1, 2].imshow(denorm_image)
    im5 = axes[1, 2].imshow(shap_abs, cmap='hot', alpha=0.6)
    axes[1, 2].set_title('Absolute Importance\n(Model Focus)', fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')
    plt.colorbar(im5, ax=axes[1, 2], fraction=0.046)
    
    plt.suptitle(f'SHAP Image Explanation: Predicted "{Config.CLASS_NAMES[predicted_class]}"', 
                fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved SHAP image overlay to: {save_path}")
    
    plt.show()


def visualize_shap_beeswarm(shap_values, predicted_class, save_path=None):
    """
    Create a beeswarm-style plot for image classification.
    Shows SHAP value distribution across spatial regions for each class.
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # Create data points from SHAP values
    all_shap_data = []
    
    for class_idx in range(len(shap_values)):
        shap_for_class = shap_values[class_idx][0]
        # Flatten spatial dimensions, keeping channel separation
        shap_flat = shap_for_class.reshape(3, -1)  # [3, H*W]
        mean_per_location = np.mean(shap_flat, axis=0)  # [H*W]
        
        # Sample points for visualization
        sample_size = min(500, len(mean_per_location))
        indices = np.random.choice(len(mean_per_location), sample_size, replace=False)
        sampled_values = mean_per_location[indices]
        
        # Get feature values for coloring (use pixel intensity from shap magnitude)
        pixel_intensities = np.abs(sampled_values)
        pixel_intensities = (pixel_intensities - pixel_intensities.min()) / (pixel_intensities.max() - pixel_intensities.min() + 1e-8)
        
        all_shap_data.append({
            'values': sampled_values,
            'intensities': pixel_intensities,
            'class_idx': class_idx
        })
    
    # Create beeswarm-like scatter plot
    y_positions = []
    x_values = []
    colors = []
    
    for class_idx, data in enumerate(all_shap_data):
        n_points = len(data['values'])
        y_base = class_idx
        
        # Add jitter to y-values for beeswarm effect
        y_jitter = np.random.uniform(-0.3, 0.3, n_points)
        
        y_positions.extend(y_base + y_jitter)
        x_values.extend(data['values'])
        colors.extend(data['intensities'])
    
    # Plot
    scatter = ax.scatter(x_values, y_positions, c=colors, cmap='coolwarm', 
                        alpha=0.6, s=10, edgecolors='none')
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Feature Value\n(High → Low)', fontsize=10)
    cbar.ax.set_yticklabels(['Low', '', '', '', 'High'])
    
    # Labels
    ax.set_yticks(range(len(Config.CLASS_NAMES)))
    ax.set_yticklabels(Config.CLASS_NAMES, fontsize=11)
    ax.set_xlabel('SHAP Value (Impact on Model Output)', fontsize=11)
    ax.set_title('SHAP Summary Plot (Beeswarm)\nSpatial Region Importance by Class', 
                fontsize=13, fontweight='bold')
    
    # Add vertical line at 0
    ax.axvline(x=0, color='gray', linestyle='-', linewidth=1, alpha=0.5)
    
    # Highlight predicted class
    ax.axhline(y=predicted_class, color='#2ecc71', linestyle='--', linewidth=2, alpha=0.5)
    ax.text(ax.get_xlim()[1], predicted_class, ' ← Predicted', va='center', fontsize=10, color='#2ecc71')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved beeswarm plot to: {save_path}")
    
    plt.show()


def visualize_shap_dependence(shap_values, image_tensor, predicted_class, save_path=None):
    """
    Create a dependence-style scatter plot showing SHAP values vs pixel intensity.
    Adapted from tabular dependence plots to work with image data.
    """
    shap_for_class = shap_values[predicted_class][0]
    denorm_image = denormalize_image(image_tensor.cpu())
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    channel_names = ['Red', 'Green', 'Blue']
    cmaps = ['Reds', 'Greens', 'Blues']
    
    for idx, (channel_name, cmap_name) in enumerate(zip(channel_names, cmaps)):
        ax = axes[idx]
        
        # Get channel data
        pixel_values = denorm_image[:, :, idx].flatten()
        shap_channel = shap_for_class[idx].flatten()
        
        # Get values from another channel for coloring (interaction effect)
        color_channel_idx = (idx + 1) % 3
        color_values = denorm_image[:, :, color_channel_idx].flatten()
        
        # Sample for readability
        sample_size = min(2000, len(pixel_values))
        indices = np.random.choice(len(pixel_values), sample_size, replace=False)
        
        scatter = ax.scatter(pixel_values[indices], shap_channel[indices], 
                           c=color_values[indices], cmap='coolwarm', alpha=0.5, s=8)
        
        ax.set_xlabel(f'{channel_name} Channel Pixel Intensity', fontsize=10)
        ax.set_ylabel(f'SHAP Value for {channel_name}', fontsize=10)
        ax.set_title(f'{channel_name} Channel Dependence', fontsize=11, fontweight='bold')
        
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label(f'{channel_names[color_channel_idx]} intensity', fontsize=9)
        
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    
    plt.suptitle(f'SHAP Dependence Plots: {Config.CLASS_NAMES[predicted_class]}\n' +
                'Showing relationship between pixel values and SHAP importance',
                fontsize=12, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved dependence plot to: {save_path}")
    
    plt.show()


# ============== MAIN ==============
def main():
    parser = argparse.ArgumentParser(description='SHAP Analysis for Skin Type Classifier')
    parser.add_argument('--image_path', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--model_path', type=str, 
                       default='skin_type_models/best_model.pth',
                       help='Path to trained model')
    parser.add_argument('--dataset_path', type=str,
                       default='prepared_dataset/split_dataset/train',
                       help='Path to training dataset for background samples')
    parser.add_argument('--output_dir', type=str, default='shap_results',
                       help='Directory to save output visualizations')
    parser.add_argument('--num_background', type=int, default=50,
                       help='Number of background samples for SHAP')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("="*60)
    print("SHAP ANALYSIS FOR SKIN TYPE CLASSIFIER")
    print("="*60)
    print(f"Device: {Config.DEVICE}")
    print(f"Model: {Config.MODEL_NAME}")
    print(f"Image: {args.image_path}")
    print("="*60)
    
    # Load model
    model = load_model(args.model_path)
    
    # Load and preprocess image
    print(f"\nLoading image: {args.image_path}")
    image_tensor, original_image = load_and_preprocess_image(args.image_path)
    print(f"✅ Image loaded: {original_image.shape} -> {image_tensor.shape}")
    
    # Generate prediction
    print("\nGenerating prediction...")
    predicted_class, confidence, probabilities = predict_image(model, image_tensor)
    print(f"✅ Predicted class: {Config.CLASS_NAMES[predicted_class]} ({confidence:.2%})")
    print("\nClass probabilities:")
    for i, (class_name, prob) in enumerate(zip(Config.CLASS_NAMES, probabilities)):
        print(f"  {class_name:12s}: {prob:.4f} {'<-- Predicted' if i == predicted_class else ''}")
    
    # Visualize prediction
    pred_save_path = os.path.join(args.output_dir, 'prediction.png')
    visualize_prediction(original_image, predicted_class, confidence, probabilities, pred_save_path)
    
    # Create background dataset
    print("\nCreating background dataset for SHAP...")
    background_data = create_background_dataset(args.dataset_path, args.num_background)
    
    # Perform SHAP analysis
    shap_values = perform_shap_analysis(model, image_tensor, background_data)
    
    # Compute base value (average probability across classes)
    base_value = 1.0 / Config.NUM_CLASSES
    
    # Visualize SHAP for predicted class
    shap_save_path = os.path.join(args.output_dir, 'shap_analysis_predicted.png')
    visualize_shap_analysis(shap_values, image_tensor, predicted_class, original_image, shap_save_path)
    
    # Visualize SHAP for all classes
    shap_all_save_path = os.path.join(args.output_dir, 'shap_analysis_all_classes.png')
    visualize_shap_all_classes(shap_values, image_tensor, original_image, shap_all_save_path)
    
    # NEW: Summary bar plot (feature importance)
    summary_save_path = os.path.join(args.output_dir, 'shap_summary_bar.png')
    visualize_shap_summary_bar(shap_values, predicted_class, probabilities, summary_save_path)
    
    # NEW: Force/Waterfall plot
    force_save_path = os.path.join(args.output_dir, 'shap_force_plot.png')
    visualize_shap_force_plot(shap_values, image_tensor, predicted_class, base_value, probabilities, force_save_path)
    
    # NEW: SHAP image overlay with positive/negative highlighting
    overlay_save_path = os.path.join(args.output_dir, 'shap_image_overlay.png')
    visualize_shap_image_overlay(shap_values, image_tensor, predicted_class, original_image, overlay_save_path)
    
    # NEW: Beeswarm plot
    beeswarm_save_path = os.path.join(args.output_dir, 'shap_beeswarm.png')
    visualize_shap_beeswarm(shap_values, predicted_class, beeswarm_save_path)
    
    # NEW: Dependence plot
    dependence_save_path = os.path.join(args.output_dir, 'shap_dependence.png')
    visualize_shap_dependence(shap_values, image_tensor, predicted_class, dependence_save_path)
    
    print("\n" + "="*60)
    print("✅ SHAP ANALYSIS COMPLETED")
    print(f"Results saved to: {args.output_dir}")
    print("\nGenerated visualizations:")
    print("  1. prediction.png              - Model prediction with confidence")
    print("  2. shap_analysis_predicted.png - SHAP heatmap for predicted class")
    print("  3. shap_analysis_all_classes.png - SHAP comparison across all classes")
    print("  4. shap_summary_bar.png        - Feature importance bar chart")
    print("  5. shap_force_plot.png         - Force/Waterfall plot (region contributions)")
    print("  6. shap_image_overlay.png      - Red/Blue SHAP overlay on image")
    print("  7. shap_beeswarm.png           - Beeswarm summary plot")
    print("  8. shap_dependence.png         - Pixel intensity vs SHAP scatter plot")
    print("="*60)


if __name__ == "__main__":
    main()
