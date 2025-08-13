import json
import os
import hashlib
from dataclasses import dataclass
from typing import List, Dict, Optional
import glob

import numpy as np

# Optional torch import
try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
except Exception:  # pragma: no cover
    torch = None
    nn = None
    models = None
    transforms = None

# Path to disease info JSON
DISEASE_INFO_PATH = os.path.join(os.path.dirname(__file__), "disease_info.json")
WEIGHTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "model", "weights"))
DATASETS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "datasets"))


@dataclass
class PredictionResult:
    label: str
    confidence: float  # 0..1
    description: str
    measures: List[str]
    model_info: Optional[str] = None


def _load_disease_info() -> Dict[str, dict]:
    try:
        with open(DISEASE_INFO_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except:
        return {}


DISEASE_INFO = _load_disease_info()
DEFAULT_CLASSES = list(DISEASE_INFO.keys()) if DISEASE_INFO else ["Unknown"]


class MockModel:
    def __init__(self, classes: List[str]):
        self.classes = classes

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        h = hashlib.sha1(x.tobytes()).digest()
        rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
        logits = rng.normal(size=len(self.classes))
        exp = np.exp(logits - np.max(logits))
        probs = exp / exp.sum()
        return probs


class TorchModelWrapper:
    def __init__(self, model, classes: List[str], model_name: str = "Unknown"):
        self.model = model
        self.model.eval()
        self.classes = classes
        self.model_name = model_name
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict_proba(self, x_chw: np.ndarray) -> np.ndarray:
        # x_chw is our legacy preprocessed image [C,H,W] in [0,1]; convert back to PIL with HWC
        import PIL.Image as Image
        x_hwc = np.transpose(x_chw, (1, 2, 0))
        img = Image.fromarray((x_hwc * 255).astype(np.uint8))
        with torch.no_grad():
            t = self.transform(img).unsqueeze(0)
            logits = self.model(t)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        return probs


def _build_model(num_classes: int, model_name: str = 'resnet18'):
    """Build model with specified architecture"""
    if model_name == 'resnet18':
        model = models.resnet18(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif model_name == 'resnet50':
        model = models.resnet50(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif model_name == 'efficientnet_b0':
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    else:
        # Default to ResNet18
        model = models.resnet18(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    
    return model


def find_trained_models():
    """Find all trained models in the weights directory"""
    models_found = []
    
    if not os.path.exists(WEIGHTS_DIR):
        return models_found
    
    # Look for model files
    model_files = glob.glob(os.path.join(WEIGHTS_DIR, "*_model.pt"))
    
    for model_file in model_files:
        # Extract model name from filename
        model_name = os.path.basename(model_file).replace("_model.pt", "")
        
        # Look for corresponding labels file
        labels_file = os.path.join(WEIGHTS_DIR, f"{model_name}_labels.json")
        
        if os.path.exists(labels_file):
            try:
                with open(labels_file, 'r', encoding='utf-8') as f:
                    labels_data = json.load(f)
                
                models_found.append({
                    'name': model_name,
                    'model_path': model_file,
                    'labels_path': labels_file,
                    'classes': labels_data.get('classes', []),
                    'architecture': labels_data.get('model_architecture', 'unknown'),
                    'training_date': labels_data.get('training_date', 'unknown'),
                    'num_classes': labels_data.get('num_classes', 0)
                })
            except Exception as e:
                print(f"Error loading labels for {model_name}: {e}")
    
    return models_found


def load_best_model():
    """Load the best available trained model"""
    trained_models = find_trained_models()
    
    if not trained_models:
        print("No trained models found, using default model")
        return MockModel(DEFAULT_CLASSES)
    
    # Sort by training date (newest first) and number of classes
    trained_models.sort(key=lambda x: (x['training_date'], x['num_classes']), reverse=True)
    best_model = trained_models[0]
    
    print(f"Loading best model: {best_model['name']} with {best_model['num_classes']} classes")
    
    try:
        if torch:
            model = _build_model(best_model['num_classes'], best_model['architecture'])
            state = torch.load(best_model['model_path'], map_location='cpu')
            model.load_state_dict(state)
            return TorchModelWrapper(model, best_model['classes'], best_model['name'])
        else:
            return MockModel(best_model['classes'])
    except Exception as e:
        print(f"Error loading model {best_model['name']}: {e}")
        return MockModel(best_model['classes'])


def load_model():
    """Load the best available model (trained or default)"""
    return load_best_model()


def predict_image(model_any, x: np.ndarray) -> PredictionResult:
    probs = model_any.predict_proba(x)
    top_idx = int(np.argmax(probs))
    label = model_any.classes[top_idx]
    confidence = float(probs[top_idx])
    
    # Try to get info from disease_info.json first
    info = DISEASE_INFO.get(label, {})
    description = info.get("description", "")
    measures = info.get("measures", [])
    
    # If no description in disease_info, create a generic one
    if not description:
        description = f"Image classified as {label} with {confidence:.1%} confidence"
    
    if not measures:
        measures = ["Consult a healthcare professional for accurate diagnosis"]
    
    # Add model information
    model_info = None
    if hasattr(model_any, 'model_name'):
        model_info = f"Trained model: {model_any.model_name}"
    
    return PredictionResult(
        label=label,
        confidence=confidence,
        description=description,
        measures=measures,
        model_info=model_info
    )


def get_model_status():
    """Get information about available models"""
    trained_models = find_trained_models()
    
    return {
        'available_models': trained_models,
        'current_model': {
            'name': 'default',
            'classes': DEFAULT_CLASSES,
            'type': 'mock'
        } if not trained_models else {
            'name': trained_models[0]['name'],
            'classes': trained_models[0]['classes'],
            'type': 'trained',
            'architecture': trained_models[0]['architecture'],
            'training_date': trained_models[0]['training_date']
        }
    } 