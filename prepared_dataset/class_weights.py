
# Class weights for PyTorch
import torch
class_weights = torch.tensor([0.2236, 1.0000, 1.0000, 1.0000, 1.0000])
criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

# Class weights for TensorFlow/Keras
class_weight_dict = {0: 0.2236, 1: 1.0000, 2: 1.0000, 3: 1.0000, 4: 1.0000}
# Use in model.fit(): model.fit(x, y, class_weight=class_weight_dict)

# Class weights for sklearn
sample_weights = {'acne': 0.2236, 'combination': 1.0000, 'dry': 1.0000, 'normal': 1.0000, 'oily': 1.0000}
