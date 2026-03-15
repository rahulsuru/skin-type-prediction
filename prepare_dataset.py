"""
Skin Type Dataset Preparation Script
=====================================
This script:
1. Analyzes the dataset distribution
2. Validates images
3. Handles class imbalance through multiple strategies
4. Prepares data for training
"""

import os
import shutil
from pathlib import Path
from collections import Counter
import random

# Try importing optional dependencies
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("Warning: PIL not installed. Install with: pip install Pillow")

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    print("Warning: NumPy not installed. Install with: pip install numpy")


# ============== CONFIGURATION ==============
DATASET_PATH = Path("skin-type-dataset")
OUTPUT_PATH = Path("prepared_dataset")
VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
IMAGE_SIZE = (224, 224)  # Standard size for most models
RANDOM_SEED = 42

# Class mapping (you can modify this)
CLASS_MAPPING = {
    'acne': 0,
    'combination': 1,
    'dry': 2,
    'normal': 3,
    'oily': 4
}


def get_image_files(folder_path):
    """Get all valid image files from a folder."""
    image_files = []
    for file in folder_path.iterdir():
        if file.is_file() and file.suffix.lower() in VALID_EXTENSIONS:
            image_files.append(file)
    return image_files


def validate_image(image_path):
    """Check if an image is valid and can be opened."""
    if not PIL_AVAILABLE:
        return True  # Skip validation if PIL not available
    
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True
    except Exception:
        return False


def analyze_dataset():
    """Analyze the dataset and return statistics."""
    print("\n" + "="*60)
    print("📊 DATASET ANALYSIS")
    print("="*60)
    
    stats = {}
    total_images = 0
    invalid_images = []
    
    for class_name in CLASS_MAPPING.keys():
        class_path = DATASET_PATH / class_name
        if class_path.exists():
            images = get_image_files(class_path)
            valid_count = 0
            
            for img_path in images:
                if validate_image(img_path):
                    valid_count += 1
                else:
                    invalid_images.append(img_path)
            
            stats[class_name] = {
                'total': len(images),
                'valid': valid_count,
                'invalid': len(images) - valid_count
            }
            total_images += valid_count
        else:
            stats[class_name] = {'total': 0, 'valid': 0, 'invalid': 0}
    
    # Print statistics
    print(f"\n{'Class':<15} {'Total':<10} {'Valid':<10} {'Invalid':<10} {'Percentage':<10}")
    print("-" * 55)
    
    for class_name, data in stats.items():
        pct = (data['valid'] / total_images * 100) if total_images > 0 else 0
        print(f"{class_name:<15} {data['total']:<10} {data['valid']:<10} {data['invalid']:<10} {pct:.1f}%")
    
    print("-" * 55)
    print(f"{'TOTAL':<15} {sum(d['total'] for d in stats.values()):<10} {total_images:<10}")
    
    # Calculate imbalance ratio
    valid_counts = [d['valid'] for d in stats.values() if d['valid'] > 0]
    if valid_counts:
        max_count = max(valid_counts)
        min_count = min(valid_counts)
        imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
        
        print(f"\n⚠️  Class Imbalance Ratio: {imbalance_ratio:.2f}:1")
        print(f"   (Max class: {max_count} images, Min class: {min_count} images)")
    
    if invalid_images:
        print(f"\n❌ Found {len(invalid_images)} invalid/corrupted images")
    
    return stats, invalid_images


def remove_invalid_images(invalid_images, backup=True):
    """Remove or backup invalid images."""
    if not invalid_images:
        print("\n✅ No invalid images to remove")
        return
    
    print(f"\n🗑️  Handling {len(invalid_images)} invalid images...")
    
    if backup:
        backup_dir = Path("invalid_images_backup")
        backup_dir.mkdir(exist_ok=True)
        
        for img_path in invalid_images:
            try:
                shutil.move(str(img_path), str(backup_dir / img_path.name))
            except Exception as e:
                print(f"   Error moving {img_path.name}: {e}")
        
        print(f"   Moved to: {backup_dir}")
    else:
        for img_path in invalid_images:
            try:
                img_path.unlink()
            except Exception as e:
                print(f"   Error removing {img_path.name}: {e}")


def strategy_undersample(stats, target_count=None):
    """
    Undersampling: Reduce majority classes to match minority class.
    Pros: Fast, simple, no synthetic data
    Cons: Loses potentially valuable data
    """
    print("\n" + "="*60)
    print("📉 STRATEGY 1: UNDERSAMPLING")
    print("="*60)
    
    valid_counts = {k: v['valid'] for k, v in stats.items() if v['valid'] > 0}
    
    if target_count is None:
        target_count = min(valid_counts.values())
    
    print(f"Target samples per class: {target_count}")
    
    output_dir = OUTPUT_PATH / "undersampled"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    random.seed(RANDOM_SEED)
    
    for class_name in CLASS_MAPPING.keys():
        class_input = DATASET_PATH / class_name
        class_output = output_dir / class_name
        class_output.mkdir(exist_ok=True)
        
        if class_input.exists():
            images = get_image_files(class_input)
            valid_images = [img for img in images if validate_image(img)]
            
            # Randomly sample
            selected = random.sample(valid_images, min(target_count, len(valid_images)))
            
            for img_path in selected:
                shutil.copy2(str(img_path), str(class_output / img_path.name))
            
            print(f"   {class_name}: {len(selected)} images")
    
    print(f"\n✅ Undersampled dataset saved to: {output_dir}")
    return output_dir


def strategy_oversample_duplicate(stats, target_count=None):
    """
    Oversampling by Duplication: Duplicate minority class images.
    Pros: Simple, preserves all original data
    Cons: May cause overfitting
    """
    print("\n" + "="*60)
    print("📈 STRATEGY 2: OVERSAMPLING (Duplication)")
    print("="*60)
    
    valid_counts = {k: v['valid'] for k, v in stats.items() if v['valid'] > 0}
    
    if target_count is None:
        target_count = max(valid_counts.values())
    
    print(f"Target samples per class: {target_count}")
    
    output_dir = OUTPUT_PATH / "oversampled_duplicate"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    random.seed(RANDOM_SEED)
    
    for class_name in CLASS_MAPPING.keys():
        class_input = DATASET_PATH / class_name
        class_output = output_dir / class_name
        class_output.mkdir(exist_ok=True)
        
        if class_input.exists():
            images = get_image_files(class_input)
            valid_images = [img for img in images if validate_image(img)]
            
            # Copy all original images
            for img_path in valid_images:
                shutil.copy2(str(img_path), str(class_output / img_path.name))
            
            # Duplicate if needed
            if len(valid_images) < target_count:
                additional_needed = target_count - len(valid_images)
                duplicates = random.choices(valid_images, k=additional_needed)
                
                for i, img_path in enumerate(duplicates):
                    new_name = f"dup_{i}_{img_path.name}"
                    shutil.copy2(str(img_path), str(class_output / new_name))
            
            final_count = len(list(class_output.iterdir()))
            print(f"   {class_name}: {len(valid_images)} → {final_count} images")
    
    print(f"\n✅ Oversampled dataset saved to: {output_dir}")
    return output_dir


def strategy_augmentation_config():
    """
    Generate augmentation configuration for use with training frameworks.
    This creates a config file that can be used with PyTorch/TensorFlow.
    """
    print("\n" + "="*60)
    print("🔄 STRATEGY 3: DATA AUGMENTATION CONFIG")
    print("="*60)
    
    augmentation_config = '''"""
Data Augmentation Configuration for Skin Type Classification
============================================================
Use this with your training pipeline (PyTorch/TensorFlow/Keras)
"""

# For PyTorch with torchvision
PYTORCH_TRANSFORMS = """
from torchvision import transforms

train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(degrees=20),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.1
    ),
    transforms.RandomAffine(
        degrees=0,
        translate=(0.1, 0.1),
        scale=(0.9, 1.1)
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
"""

# For TensorFlow/Keras
TENSORFLOW_AUGMENTATION = """
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest',
    validation_split=0.2
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)
"""

# For albumentations (advanced augmentation library)
ALBUMENTATIONS_CONFIG = """
import albumentations as A
from albumentations.pytorch import ToTensorV2

train_transform = A.Compose([
    A.Resize(256, 256),
    A.RandomCrop(224, 224),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.3),
    A.Rotate(limit=20, p=0.5),
    A.OneOf([
        A.GaussNoise(var_limit=(10, 50)),
        A.GaussianBlur(blur_limit=3),
        A.MotionBlur(blur_limit=3),
    ], p=0.3),
    A.OneOf([
        A.OpticalDistortion(p=0.3),
        A.GridDistortion(p=0.1),
        A.ElasticTransform(p=0.3),
    ], p=0.2),
    A.OneOf([
        A.CLAHE(clip_limit=2),
        A.Sharpen(),
        A.Emboss(),
        A.RandomBrightnessContrast(),
    ], p=0.3),
    A.HueSaturationValue(p=0.3),
    A.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    ToTensorV2()
])
"""
'''
    
    config_path = OUTPUT_PATH / "augmentation_config.py"
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        f.write(augmentation_config)
    
    print(f"✅ Augmentation config saved to: {config_path}")
    print("   Includes configurations for:")
    print("   - PyTorch (torchvision.transforms)")
    print("   - TensorFlow/Keras (ImageDataGenerator)")
    print("   - Albumentations (advanced)")
    
    return config_path


def calculate_class_weights(stats):
    """
    Calculate class weights for weighted loss functions.
    This is often the best approach for imbalanced datasets.
    """
    print("\n" + "="*60)
    print("⚖️  STRATEGY 4: CLASS WEIGHTS")
    print("="*60)
    
    valid_counts = {k: v['valid'] for k, v in stats.items() if v['valid'] > 0}
    total = sum(valid_counts.values())
    n_classes = len(valid_counts)
    
    # Method 1: Inverse frequency
    weights_inverse = {}
    for class_name, count in valid_counts.items():
        weights_inverse[class_name] = total / (n_classes * count)
    
    # Method 2: Sklearn-style balanced weights
    weights_balanced = {}
    for class_name, count in valid_counts.items():
        weights_balanced[class_name] = total / (n_classes * count)
    
    # Normalize weights
    max_weight = max(weights_balanced.values())
    weights_normalized = {k: v/max_weight for k, v in weights_balanced.items()}
    
    print("\nClass Weights (for weighted loss function):")
    print(f"{'Class':<15} {'Count':<10} {'Weight':<10} {'Normalized':<10}")
    print("-" * 45)
    
    for class_name in CLASS_MAPPING.keys():
        if class_name in valid_counts:
            print(f"{class_name:<15} {valid_counts[class_name]:<10} "
                  f"{weights_balanced[class_name]:.4f}    {weights_normalized[class_name]:.4f}")
    
    # Generate code snippet
    weights_code = f'''
# Class weights for PyTorch
import torch
class_weights = torch.tensor([{", ".join(f"{weights_normalized[c]:.4f}" for c in CLASS_MAPPING.keys() if c in weights_normalized)}])
criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

# Class weights for TensorFlow/Keras
class_weight_dict = {{{", ".join(f"{CLASS_MAPPING[c]}: {weights_normalized[c]:.4f}" for c in CLASS_MAPPING.keys() if c in weights_normalized)}}}
# Use in model.fit(): model.fit(x, y, class_weight=class_weight_dict)

# Class weights for sklearn
sample_weights = {{{", ".join(f"'{c}': {weights_normalized[c]:.4f}" for c in CLASS_MAPPING.keys() if c in weights_normalized)}}}
'''
    
    weights_path = OUTPUT_PATH / "class_weights.py"
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    
    with open(weights_path, 'w') as f:
        f.write(weights_code)
    
    print(f"\n✅ Class weights code saved to: {weights_path}")
    
    return weights_normalized


def create_train_val_test_split(stats, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Create train/validation/test splits while maintaining class distribution.
    """
    print("\n" + "="*60)
    print("📂 CREATING TRAIN/VAL/TEST SPLIT")
    print("="*60)
    
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.001, "Ratios must sum to 1"
    
    output_dir = OUTPUT_PATH / "split_dataset"
    
    for split in ['train', 'val', 'test']:
        for class_name in CLASS_MAPPING.keys():
            (output_dir / split / class_name).mkdir(parents=True, exist_ok=True)
    
    random.seed(RANDOM_SEED)
    
    split_stats = {'train': {}, 'val': {}, 'test': {}}
    
    for class_name in CLASS_MAPPING.keys():
        class_input = DATASET_PATH / class_name
        
        if class_input.exists():
            images = get_image_files(class_input)
            valid_images = [img for img in images if validate_image(img)]
            
            # Shuffle
            random.shuffle(valid_images)
            
            # Calculate split indices
            n = len(valid_images)
            train_end = int(n * train_ratio)
            val_end = train_end + int(n * val_ratio)
            
            train_imgs = valid_images[:train_end]
            val_imgs = valid_images[train_end:val_end]
            test_imgs = valid_images[val_end:]
            
            # Copy files
            for img in train_imgs:
                shutil.copy2(str(img), str(output_dir / 'train' / class_name / img.name))
            for img in val_imgs:
                shutil.copy2(str(img), str(output_dir / 'val' / class_name / img.name))
            for img in test_imgs:
                shutil.copy2(str(img), str(output_dir / 'test' / class_name / img.name))
            
            split_stats['train'][class_name] = len(train_imgs)
            split_stats['val'][class_name] = len(val_imgs)
            split_stats['test'][class_name] = len(test_imgs)
    
    # Print split statistics
    print(f"\nSplit ratios: Train={train_ratio:.0%}, Val={val_ratio:.0%}, Test={test_ratio:.0%}")
    print(f"\n{'Class':<15} {'Train':<10} {'Val':<10} {'Test':<10}")
    print("-" * 45)
    
    for class_name in CLASS_MAPPING.keys():
        print(f"{class_name:<15} {split_stats['train'].get(class_name, 0):<10} "
              f"{split_stats['val'].get(class_name, 0):<10} {split_stats['test'].get(class_name, 0):<10}")
    
    print("-" * 45)
    print(f"{'TOTAL':<15} {sum(split_stats['train'].values()):<10} "
          f"{sum(split_stats['val'].values()):<10} {sum(split_stats['test'].values()):<10}")
    
    print(f"\n✅ Split dataset saved to: {output_dir}")
    
    return output_dir, split_stats


def generate_dataloader_code():
    """Generate ready-to-use dataloader code for PyTorch and TensorFlow."""
    
    code = '''"""
Ready-to-use DataLoader code for Skin Type Classification
=========================================================
"""

# ============== PyTorch DataLoader ==============
PYTORCH_DATALOADER = """
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Define transforms
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load datasets
train_dataset = datasets.ImageFolder('prepared_dataset/split_dataset/train', transform=train_transform)
val_dataset = datasets.ImageFolder('prepared_dataset/split_dataset/val', transform=val_transform)
test_dataset = datasets.ImageFolder('prepared_dataset/split_dataset/test', transform=val_transform)

# Create dataloaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)

# Class names
class_names = train_dataset.classes
print(f"Classes: {class_names}")
print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
"""

# ============== TensorFlow/Keras DataLoader ==============
TENSORFLOW_DATALOADER = """
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Define augmentation for training
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

# Load data
train_generator = train_datagen.flow_from_directory(
    'prepared_dataset/split_dataset/train',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    'prepared_dataset/split_dataset/val',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

test_generator = val_datagen.flow_from_directory(
    'prepared_dataset/split_dataset/test',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

print(f"Classes: {train_generator.class_indices}")
"""
'''
    
    code_path = OUTPUT_PATH / "dataloader_code.py"
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    
    with open(code_path, 'w') as f:
        f.write(code)
    
    return code_path


def main():
    """Main function to run all preparation steps."""
    print("\n" + "="*60)
    print("🔬 SKIN TYPE DATASET PREPARATION TOOL")
    print("="*60)
    
    # Check if dataset exists
    if not DATASET_PATH.exists():
        print(f"❌ Dataset not found at: {DATASET_PATH}")
        return
    
    # Step 1: Analyze dataset
    stats, invalid_images = analyze_dataset()
    
    # Step 2: Handle invalid images (optional)
    if invalid_images:
        response = input("\nRemove invalid images? (y/n): ").lower().strip()
        if response == 'y':
            remove_invalid_images(invalid_images, backup=True)
            stats, _ = analyze_dataset()  # Re-analyze
    
    # Step 3: Choose strategy
    print("\n" + "="*60)
    print("🎯 CLASS IMBALANCE STRATEGIES")
    print("="*60)
    print("""
Choose how to handle class imbalance:

1. Undersampling - Reduce all classes to match the smallest
   ✓ Fast, simple
   ✗ Loses data from majority classes

2. Oversampling (Duplication) - Duplicate minority class images
   ✓ Preserves all data
   ✗ May cause overfitting

3. Data Augmentation - Apply transformations during training
   ✓ Best for deep learning, creates variety
   ✗ Requires more computation

4. Class Weights - Weight the loss function
   ✓ No data modification needed
   ✓ Works well with neural networks

5. ALL - Apply all strategies (recommended)

6. Just split the data (no balancing)
""")
    
    choice = input("Enter your choice (1-6) [default=5]: ").strip() or "5"
    
    if choice in ['1', '5']:
        strategy_undersample(stats)
    
    if choice in ['2', '5']:
        strategy_oversample_duplicate(stats)
    
    if choice in ['3', '5']:
        strategy_augmentation_config()
    
    if choice in ['4', '5']:
        calculate_class_weights(stats)
    
    # Always create train/val/test split
    if choice in ['5', '6']:
        create_train_val_test_split(stats)
    
    # Generate dataloader code
    generate_dataloader_code()
    
    print("\n" + "="*60)
    print("✅ DATASET PREPARATION COMPLETE!")
    print("="*60)
    print(f"""
Output directory: {OUTPUT_PATH}/

Generated files:
  - split_dataset/       : Train/Val/Test splits
  - undersampled/        : Balanced by undersampling
  - oversampled_duplicate/: Balanced by oversampling
  - augmentation_config.py: Augmentation code snippets
  - class_weights.py     : Class weights for loss function
  - dataloader_code.py   : Ready-to-use dataloader code

Recommended next steps:
  1. Use 'split_dataset' for training with class weights
  2. Apply data augmentation during training (see augmentation_config.py)
  3. Use class weights in your loss function (see class_weights.py)
""")


if __name__ == "__main__":
    main()
